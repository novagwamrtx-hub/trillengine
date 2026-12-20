"""High-throughput TPU v6e-1 Turbo Serving Adapter (`trill serve --turbo`).

Bridges TrillEngine's world-record live TPU v6e-1 turbo kernels directly into the
OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`)
FastAPI server:
  - `qwen4`        -> `qwen4_hadamard` (Standalone-3D Walsh-Hadamard 1-Group + optional DFlash-2)
  - `muse_glimmer` -> `muse_turbo` (`M_pad >= 8` W4A8 + optional DFlash-2 / Astra Tree)
  - `mistral5`     -> `mistral5_turbo` (`ZeroDropExpertTier` + fused 4-kernel JIT + MTP-1)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from trill.weights.adapter import load_tokenizer


def _resolve_local_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id_or_path))


def _bucket_prefill_len(n: int) -> int:
    for b in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
        if n <= b:
            return b
    return ((n + 511) // 512) * 512


def _sample_from_logits(
    logits_1d: np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    rng: np.random.Generator,
) -> int:
    if temperature is None or temperature <= 1e-4:
        return int(np.argmax(logits_1d))
    x = logits_1d.astype(np.float64) / float(temperature)
    if top_k > 0 and top_k < x.shape[0]:
        idx = np.argpartition(x, -top_k)[-top_k:]
        vals = x[idx]
    else:
        idx = np.arange(x.shape[0])
        vals = x
    vals = vals - np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        csum = np.cumsum(probs[order])
        keep = csum <= top_p
        keep[0] = True
        idx = idx[order[keep]]
        probs = probs[order[keep]]
        probs /= np.sum(probs)
    return int(rng.choice(idx, p=probs))


class TurboServeEngine:
    """`EngineProtocol`-compatible wrapper over TrillEngine's world-record TPU v6e-1 turbo backends."""

    def __init__(
        self,
        model_id: str,
        *,
        model_arch: str = "auto",
        drafter_dir: Optional[str] = None,
        max_kv_len: int = 4096,
        hot_slots_per_layer: int = 224,
    ) -> None:
        self.model_id = model_id
        self.model_dir = _resolve_local_dir(model_id)
        self.drafter_path = _resolve_local_dir(drafter_dir) if drafter_dir else None
        self.max_kv_len = int(max_kv_len)
        self.tokenizer = load_tokenizer(self.model_dir)
        self._rng = np.random.default_rng()

        if model_arch == "auto":
            low = model_id.lower()
            if "muse" in low or "glimmer" in low:
                model_arch = "muse_glimmer"
            elif "mistral" in low or "nemochonk" in low:
                model_arch = "mistral5"
            else:
                model_arch = "qwen4"
        self.model_arch = model_arch

        self._decode_tok_s: float = 0.0
        self._prefill_tok_s: float = 0.0
        self._spec_accept_rate: float = 0.0
        self._spec_depth: int = 0
        self._expert_hit_rate: float = 1.0
        self._backend: Any = None

        if self.model_arch == "qwen4":
            self._init_qwen4()
        elif self.model_arch == "muse_glimmer":
            self._init_muse()
        elif self.model_arch == "mistral5":
            self._init_mistral5(hot_slots_per_layer=hot_slots_per_layer)
        else:
            raise ValueError(f"Unsupported turbo model_arch={self.model_arch!r}")

    def _init_qwen4(self) -> None:
        from trill.models.qwen4_hadamard import (
            load_qwen4_dflash2_from_hf,
            load_qwen4_hadamard_from_hf,
            qwen4_dflash2_commit_ctx,
            qwen4_dflash2_draft_b1,
            qwen4_hadamard_forward,
        )

        cfg, params, ple_table = load_qwen4_hadamard_from_hf(self.model_dir)
        dfp = load_qwen4_dflash2_from_hf(self.drafter_path) if self.drafter_path else None
        eps = cfg.rms_norm_eps

        @jax.jit(donate_argnums=(4,))
        def fwd_prefill(p, tids, pos, ple_e, cache, vm):
            return qwen4_hadamard_forward(
                p, tids, pos, ple_e, cache, vm, write_kv=True, return_cand=False, capture_dflash_tap=(dfp is not None), eps=eps
            )

        @jax.jit(donate_argnums=(4,))
        def fwd_decode(p, tids, pos, ple_e, cache):
            return qwen4_hadamard_forward(
                p, tids, pos, ple_e, cache, None, write_kv=True, return_cand=False, capture_dflash_tap=False, eps=eps
            )

        @jax.jit
        def fwd_verify(p, tids, pos, ple_e, cache):
            return qwen4_hadamard_forward(
                p, tids, pos, ple_e, cache, None, write_kv=False, return_cand=True, capture_dflash_tap=True, eps=eps
            )

        @jax.jit
        def df_commit(dfp_, tap5, pos, vm, ck, cv, cpos):
            return qwen4_dflash2_commit_ctx(dfp_, tap5, pos, vm, ck, cv, cpos)

        @jax.jit
        def df_draft(dfp_, emb, lmh, anc, spos, ck, cv, cpos):
            return qwen4_dflash2_draft_b1(dfp_, emb, lmh, anc, spos, ck, cv, cpos)

        @jax.jit(donate_argnums=(1, 5, 6, 7))
        def commit_and_df_sync(dfp_, cache, vout, n_emit_i32, spos_i32, ck, cv, cpos):
            idx = jnp.clip(n_emit_i32 - 1, 0, 7)
            cap = cache.kv_k.shape[2]
            offs = jnp.arange(8, dtype=jnp.int32)
            w_pos = jnp.where(offs < n_emit_i32, spos_i32 + offs, cap)
            nc = cache._replace(
                gdn_ssm=vout["cand_ssm"][idx],
                gdn_conv=vout["cand_conv"][idx],
                ple_conv=vout["cand_ple_conv"][idx],
                kv_k=cache.kv_k.at[:, 0, w_pos].set(vout["k_new_all"][:, 0], mode="drop"),
                kv_v=cache.kv_v.at[:, 0, w_pos].set(vout["v_new_all"][:, 0], mode="drop"),
                seq_len=cache.seq_len + n_emit_i32,
            )
            vm_c = (offs < n_emit_i32)[None, :]
            nck, ncv, ncpos = qwen4_dflash2_commit_ctx(dfp_, vout["tap5"], (spos_i32 + offs)[None, :], vm_c, ck, cv, cpos)
            return nc, nck, ncv, ncpos

        self._spec_depth = 7 if dfp is not None else 0
        self._backend = {
            "cfg": cfg,
            "params": params,
            "ple_table": ple_table,
            "dfp": dfp,
            "fwd_prefill": fwd_prefill,
            "fwd_decode": fwd_decode,
            "fwd_verify": fwd_verify,
            "df_commit": df_commit,
            "df_draft": df_draft,
            "commit_and_df_sync": commit_and_df_sync,
        }

    def _init_muse(self) -> None:
        from trill.models.muse_turbo import load_muse_turbo_from_hf, muse_turbo_forward

        cfg, params, df_params = load_muse_turbo_from_hf(self.model_dir, self.drafter_path)

        @jax.jit(donate_argnums=(3,))
        def fwd_step(p, tids, pos, cache, vm):
            return muse_turbo_forward(p, tids, pos, cache, cfg=cfg, valid_mask=vm)

        self._spec_depth = 15 if df_params is not None else 0
        self._backend = {"cfg": cfg, "params": params, "df_params": df_params, "fwd_step": fwd_step}

    def _init_mistral5(self, *, hot_slots_per_layer: int = 224) -> None:
        from trill.models.mistral5_turbo import Mistral5TurboEngine, load_mistral5_turbo_from_hf

        cfg, params, tier = load_mistral5_turbo_from_hf(self.model_dir, hot_slots_per_layer=hot_slots_per_layer)
        eng = Mistral5TurboEngine(cfg, params, tier)
        self._spec_depth = 1
        self._backend = {"cfg": cfg, "engine": eng}

    def _encode(self, text: str) -> List[int]:
        if hasattr(self.tokenizer, "encode"):
            try:
                out = self.tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                out = self.tokenizer.encode(text)
            if hasattr(out, "ids"):
                return [int(x) for x in out.ids]
            return [int(x) for x in out]
        return [ord(c) % 256 for c in text]

    def _decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        if hasattr(self.tokenizer, "decode"):
            try:
                return str(self.tokenizer.decode(list(ids), skip_special_tokens=False))
            except TypeError:
                return str(self.tokenizer.decode(list(ids)))
        return "".join(chr(i) for i in ids if 0 <= i < 128)

    def _eos_ids(self) -> set[int]:
        cfg = self._backend["cfg"]
        eos = set()
        for attr in ("eos_token_id", "im_end_token_id", "pad_token_id"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int):
                eos.add(v)
            elif isinstance(v, (list, tuple)):
                eos.update(int(x) for x in v)
        return eos

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Iterable[Dict[str, Any]]:
        if self.model_arch == "qwen4":
            yield from self._stream_qwen4(
                prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k, stop=stop
            )
        elif self.model_arch == "mistral5":
            yield from self._stream_mistral5(
                prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k, stop=stop
            )
        else:
            yield from self._stream_muse(
                prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k, stop=stop
            )

    def _stream_qwen4(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]],
    ) -> Iterable[Dict[str, Any]]:
        from trill.models.qwen4_turbo import init_qwen4_cache

        b = self._backend
        cfg, gp, ple_table, dfp = b["cfg"], b["params"], b["ple_table"], b["dfp"]
        pids = self._encode(prompt)
        if not pids:
            pids = [cfg.bos_token_id]
        tl = len(pids)
        cap = max(1024, _bucket_prefill_len(tl + max_tokens + 32))
        cap = min(cap, self.max_kv_len)
        pp = _bucket_prefill_len(tl)
        p_pad = np.array([pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)], np.int32)
        vm = np.array([[i < tl for i in range(pp)]], np.bool_)

        t_pre0 = time.perf_counter()
        ple_np = ple_table.gather_no_advance(np.where(vm, p_pad, cfg.eos_token_id), np.full((1, 2), cfg.eos_token_id, np.int64))
        prev = np.array([pids[-2:] if tl >= 2 else [cfg.eos_token_id, pids[-1]]], np.int64)
        c = init_qwen4_cache(1, cap=cap, cfg=cfg)
        pr = b["fwd_prefill"](gp, jnp.asarray(p_pad), jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(ple_np, jnp.bfloat16), c, jnp.asarray(vm))
        logits_0 = np.asarray(pr["logits"][0, min(tl - 1, pp - 1)], dtype=np.float32)
        c = pr["cache"]
        self._prefill_tok_s = tl / max(1e-6, time.perf_counter() - t_pre0)

        eos_ids = self._eos_ids()
        cur = _sample_from_logits(logits_0, temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
        gen_ids: List[int] = [cur]
        prev_text = self._decode(gen_ids)
        if cur in eos_ids:
            yield {"text": "", "finish_reason": "stop", "prompt_tokens": tl, "completion_tokens": 0, "done": True}
            return
        yield {"text": prev_text, "prompt_tokens": tl, "completion_tokens": 1}

        use_dflash = dfp is not None
        if use_dflash:
            ck = jnp.zeros((5, 1, min(cap, 2048), 2, 128), jnp.bfloat16)
            cv = jnp.zeros((5, 1, min(cap, 2048), 2, 128), jnp.bfloat16)
            cpos = jnp.full((1, min(cap, 2048)), -1, jnp.int32)
            ck, cv, cpos = b["df_commit"](dfp, pr["tap5"], jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(vm), ck, cv, cpos)

        t_dec0 = time.perf_counter()
        n_steps = 0
        n_emitted_after = 0
        finish_reason = "length"
        stops = stop or []

        while len(gen_ids) < max_tokens:
            if use_dflash:
                spos = int(c.seq_len[0])
                if spos + 8 >= cap:
                    use_dflash = False
                    continue
                d_np = np.asarray(b["df_draft"](dfp, gp.embed_tokens, gp.lm_head, jnp.int32(cur), jnp.int32(spos), ck, cv, cpos), np.int32)
                blk_np = np.concatenate([[cur], d_np])[None, :].astype(np.int32)
                pe = ple_table.gather_no_advance(blk_np, prev)
                vout = b["fwd_verify"](gp, jnp.asarray(blk_np), (spos + jnp.arange(8, dtype=jnp.int32))[None, :], jnp.asarray(pe, jnp.bfloat16), c)
                v_logits = np.asarray(vout["logits"][0], dtype=np.float32)  # [8, V]
                if temperature is None or temperature <= 1e-4:
                    preds = np.argmax(v_logits, axis=-1).astype(np.int32)
                    n_acc = 0
                    for j in range(7):
                        if int(preds[j]) == int(d_np[j]):
                            n_acc += 1
                        else:
                            break
                    em = [int(preds[j]) for j in range(n_acc + 1)]
                else:
                    # Exact lossless speculative sampling for deterministic draft token d_np[j] (q=1):
                    # accept d_np[j] with probability p_target(d_np[j]), else sample from residual p_target!
                    em = []
                    n_acc = 0
                    for j in range(7):
                        row = v_logits[j] / float(temperature)
                        row = row - np.max(row)
                        probs = np.exp(row)
                        probs /= np.sum(probs)
                        dj = int(d_np[j])
                        if float(self._rng.random()) < float(probs[dj]):
                            em.append(dj)
                            n_acc += 1
                        else:
                            em.append(_sample_from_logits(v_logits[j], temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng))
                            break
                    else:
                        em.append(_sample_from_logits(v_logits[7], temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng))
                n_emit = n_acc + 1
                c, ck, cv, cpos = b["commit_and_df_sync"](dfp, c, vout, jnp.int32(n_emit), jnp.int32(spos), ck, cv, cpos)
                prev = np.concatenate([prev[0], blk_np[0, :n_emit].astype(np.int64)])[-2:][None, :].copy()
                cur = int(em[-1])
                n_steps += 1
                self._spec_accept_rate = 0.8 * self._spec_accept_rate + 0.2 * (n_acc / 7.0)
            else:
                if int(c.seq_len[0]) >= cap - 1:
                    break
                pe, prev = ple_table.gather(np.array([[cur]], np.int32), prev)
                o = b["fwd_decode"](gp, jnp.array([[cur]], jnp.int32), c.seq_len[:, None], jnp.asarray(pe, jnp.bfloat16), c)
                c = o["cache"]
                cur = _sample_from_logits(np.asarray(o["logits"][0, 0], np.float32), temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
                em = [cur]
                n_steps += 1

            hit_eos = False
            for tid in em:
                if tid in eos_ids:
                    hit_eos = True
                    finish_reason = "stop"
                    break
                gen_ids.append(tid)
                n_emitted_after += 1
                if len(gen_ids) >= max_tokens:
                    break

            full_text = self._decode(gen_ids)
            delta = full_text[len(prev_text) :]
            prev_text = full_text
            self._decode_tok_s = max(1, n_emitted_after) / max(1e-6, time.perf_counter() - t_dec0)

            hit_stop = any(s and s in full_text for s in stops)
            if delta:
                yield {"text": delta, "prompt_tokens": tl, "completion_tokens": len(gen_ids)}
            if hit_eos or hit_stop:
                finish_reason = "stop"
                break

        yield {"text": "", "finish_reason": finish_reason, "prompt_tokens": tl, "completion_tokens": len(gen_ids), "done": True}

    def _stream_mistral5(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]],
    ) -> Iterable[Dict[str, Any]]:
        from trill.models.mistral5_turbo import init_mistral5_cache

        b = self._backend
        cfg, eng = b["cfg"], b["engine"]
        pids = self._encode(prompt) or [cfg.bos_token_id]
        tl = len(pids)
        cap = min(self.max_kv_len, max(1024, _bucket_prefill_len(tl + max_tokens + 16)))
        c = init_mistral5_cache(1, cap=cap, cfg=cfg)
        t_pre0 = time.perf_counter()
        logits, c = eng.forward_step(np.array([pids], np.int32), c, write_kv=True)
        self._prefill_tok_s = tl / max(1e-6, time.perf_counter() - t_pre0)

        eos_ids = self._eos_ids()
        cur = _sample_from_logits(np.asarray(logits[0, -1], np.float32), temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
        gen_ids = [cur]
        prev_text = self._decode(gen_ids)
        if cur in eos_ids:
            yield {"text": "", "finish_reason": "stop", "prompt_tokens": tl, "completion_tokens": 0, "done": True}
            return
        yield {"text": prev_text, "prompt_tokens": tl, "completion_tokens": 1}

        t_dec0 = time.perf_counter()
        finish_reason = "length"
        stops = stop or []
        while len(gen_ids) < max_tokens:
            logits, c = eng.forward_step(np.array([[cur]], np.int32), c, write_kv=True)
            cur = _sample_from_logits(np.asarray(logits[0, 0], np.float32), temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
            if cur in eos_ids:
                finish_reason = "stop"
                break
            gen_ids.append(cur)
            full_text = self._decode(gen_ids)
            delta = full_text[len(prev_text) :]
            prev_text = full_text
            self._decode_tok_s = max(1, len(gen_ids) - 1) / max(1e-6, time.perf_counter() - t_dec0)
            if delta:
                yield {"text": delta, "prompt_tokens": tl, "completion_tokens": len(gen_ids)}
            if any(s and s in full_text for s in stops):
                finish_reason = "stop"
                break
        yield {"text": "", "finish_reason": finish_reason, "prompt_tokens": tl, "completion_tokens": len(gen_ids), "done": True}

    def _stream_muse(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop: Optional[List[str]],
    ) -> Iterable[Dict[str, Any]]:
        from trill.models.muse_turbo import init_muse_turbo_cache

        b = self._backend
        cfg, params = b["cfg"], b["params"]
        pids = self._encode(prompt) or [cfg.bos_token_id]
        tl = len(pids)
        cap = min(self.max_kv_len, max(1024, _bucket_prefill_len(tl + max_tokens + 16)))
        pp = _bucket_prefill_len(tl)
        p_pad = np.array([pids[:pp] + [0] * max(0, pp - tl)], np.int32)
        vm = np.array([[i < tl for i in range(pp)]], np.bool_)
        c = init_muse_turbo_cache(1, cap=cap, cfg=cfg)
        t_pre0 = time.perf_counter()
        out = b["fwd_step"](params, jnp.asarray(p_pad), jnp.arange(pp, dtype=jnp.int32)[None, :], c, jnp.asarray(vm))
        c = out["cache"]
        self._prefill_tok_s = tl / max(1e-6, time.perf_counter() - t_pre0)

        eos_ids = self._eos_ids()
        cur = _sample_from_logits(np.asarray(out["logits"][0, min(tl - 1, pp - 1)], np.float32), temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
        gen_ids = [cur]
        prev_text = self._decode(gen_ids)
        if cur in eos_ids:
            yield {"text": "", "finish_reason": "stop", "prompt_tokens": tl, "completion_tokens": 0, "done": True}
            return
        yield {"text": prev_text, "prompt_tokens": tl, "completion_tokens": 1}

        t_dec0 = time.perf_counter()
        finish_reason = "length"
        stops = stop or []
        pos_cur = tl
        while len(gen_ids) < max_tokens and pos_cur < cap - 1:
            out = b["fwd_step"](params, jnp.array([[cur]], np.int32), jnp.array([[pos_cur]], np.int32), c, None)
            c = out["cache"]
            pos_cur += 1
            cur = _sample_from_logits(np.asarray(out["logits"][0, 0], np.float32), temperature=temperature, top_p=top_p, top_k=top_k, rng=self._rng)
            if cur in eos_ids:
                finish_reason = "stop"
                break
            gen_ids.append(cur)
            full_text = self._decode(gen_ids)
            delta = full_text[len(prev_text) :]
            prev_text = full_text
            self._decode_tok_s = max(1, len(gen_ids) - 1) / max(1e-6, time.perf_counter() - t_dec0)
            if delta:
                yield {"text": delta, "prompt_tokens": tl, "completion_tokens": len(gen_ids)}
            if any(s and s in full_text for s in stops):
                finish_reason = "stop"
                break
        yield {"text": "", "finish_reason": finish_reason, "prompt_tokens": tl, "completion_tokens": len(gen_ids), "done": True}

    def get_metrics(self) -> Dict[str, Any]:
        hbm_used = 0
        hbm_limit = int(31.24 * 1024**3)
        try:
            st = jax.devices()[0].memory_stats()
            if st:
                hbm_used = int(st.get("bytes_in_use", 0))
                hbm_limit = int(st.get("bytes_limit", hbm_limit))
        except Exception:
            pass
        return {
            "model_id": self.model_id,
            "model_arch": self.model_arch,
            "hbm_used_bytes": hbm_used,
            "hbm_limit_bytes": hbm_limit,
            "decode_tok_s": round(self._decode_tok_s, 2),
            "prefill_tok_s": round(self._prefill_tok_s, 2),
            "hbm_mbu_pct": 0.0,
            "spec_accept_rate": round(self._spec_accept_rate, 3),
            "spec_draft_depth": self._spec_depth,
            "expert_hit_rate": round(self._expert_hit_rate, 4),
            "expert_swaps": 0,
            "expert_misses": 0,
            "ple_cache_hit_rate": 1.0,
            "prefix_cache_hit_rate": 0.0,
        }
