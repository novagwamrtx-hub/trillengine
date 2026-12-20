"""LIVE TPU v6e-1 Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B-FP8`) End-to-End Benchmark!

Tests REAL 56.8B-total / 35B-text Qwen4-35B-A3B (100% ALL-IN-HBM, ZERO expert offloading!):
  1. Coherence & quality check on real Math, Coding, JSON, and Reasoning prompts
     (using official Qwen4 chat template + `tokenizer-compat/tokenizer.json`!)
  2. Raw B=1 speed (ms/tok & tok/s)
  3. Native 1-layer HF MTP speculative decoding (depth=1, depth=2, depth=3) with exact
     GDN SSM + GDN conv + PLE conv + PLE token-history rollback!
  4. High-batch multi-stream throughput scaling: B=8, B=16, B=32, B=64, B=128!
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
sys.path.insert(0, "/content/trill-engine/src")

import jax
import jax.numpy as jnp
import numpy as np

import trill.models.qwen4_turbo as _q4
importlib.reload(_q4)
from trill.models.qwen4_turbo import (
    Qwen4TurboEngine,
    init_qwen4_cache,
    load_qwen4_turbo_from_hf,
)


def _load_qwen4_tokenizer(model_dir: str):
    from tokenizers import Tokenizer

    p = Path(model_dir)
    for cand in (p / "tokenizer-compat" / "tokenizer.json", p / "tokenizer.json"):
        if cand.is_file():
            return Tokenizer.from_file(str(cand))
    raise FileNotFoundError(f"No tokenizer.json found in {model_dir}")


def _encode(tok, text: str) -> list[int]:
    return list(tok.encode(text, add_special_tokens=False).ids)


def _decode(tok, ids: list[int]) -> str:
    return tok.decode([int(i) for i in ids], skip_special_tokens=False)


def _format_qwen4_chat(user_prompt: str, *, thinking: bool = False) -> str:
    # Exact Qwen4 ChatML format (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`)
    # When thinking=False, append empty `<think>\n\n</think>\n\n` so model answers directly!
    base = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    if not thinking:
        base += "<think>\n\n</think>\n\n"
    return base


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__}", flush=True)
    q4_dir = "/content/models/qwen4-35b"
    tok = _load_qwen4_tokenizer(q4_dir)

    _G = globals()
    if "_CACHED_Q4" not in _G:
        cfg, params, ple_table = load_qwen4_turbo_from_hf(q4_dir, load_mtp=True)
        _G["_CACHED_Q4"] = (cfg, params, ple_table)
    else:
        print("Reusing persistent _CACHED_Q4 weights/PLE (0.00s load)!", flush=True)
        cfg, params, ple_table = _G["_CACHED_Q4"]
    eng = Qwen4TurboEngine(cfg, params, ple_table)

    prompts = [
        ("Math", _format_qwen4_chat("A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed for the entire trip? Show brief steps and the final answer.")),
        ("Code", _format_qwen4_chat("Write a clean Python function `lis_length(nums)` to compute the longest increasing subsequence length in O(n log n) time.")),
        ("JSON", _format_qwen4_chat('Return ONLY a valid JSON array of 3 planets with keys "name", "radius_km", "moons".')),
        ("Explain", _format_qwen4_chat("Explain in 3 clear sentences why Google TPU v6e excels at large-batch MoE inference.")),
    ]

    # ------------------------------------------------------------------
    # TEST 1: RAW B=1 DECODE (Verify 100% Coherence + Baseline Speed!)
    # ------------------------------------------------------------------
    print("\n=== TEST 1: QWEN4-35B-A3B RAW B=1 DECODE (100% ALL-IN-HBM + HOST PLE!) ===", flush=True)
    for pname, ptxt in prompts:
        pids = _encode(tok, ptxt)
        tl = len(pids)
        pp = 64 if tl <= 64 else 128
        p_pad = np.array([pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)], dtype=np.int32)
        vm = np.array([[i < min(tl, pp) for i in range(pp)]], dtype=np.bool_)
        prev = np.full((1, 2), cfg.eos_token_id, dtype=np.int64)

        c = init_qwen4_cache(1, cap=1024, cfg=cfg)
        t_pre0 = time.perf_counter()
        pr, prev = eng.prefill(p_pad, c, prev, valid_mask_np=vm, sync_mtp_kv=False)
        jax.block_until_ready(pr["logits"])
        t_pre = (time.perf_counter() - t_pre0) * 1e3
        last_pos = min(tl, pp) - 1
        cur_tok = int(jnp.argmax(pr["logits"][0, last_pos]))
        c = pr["cache"]

        # Warmup 4 decode steps (compiles B=1 T=1 once!)
        gen = [cur_tok]
        for _ in range(4):
            out, prev = eng.decode_step(np.array([[cur_tok]], dtype=np.int32), c, prev)
            cur_tok = int(jnp.argmax(out["logits"][0, 0]))
            c = out["cache"]
            gen.append(cur_tok)

        n_bench = 60
        t0 = time.perf_counter()
        for _ in range(n_bench):
            out, prev = eng.decode_step(np.array([[cur_tok]], dtype=np.int32), c, prev)
            cur_tok = int(jnp.argmax(out["logits"][0, 0]))
            c = out["cache"]
            gen.append(cur_tok)
            if cur_tok in (cfg.eos_token_id, cfg.im_end_token_id):
                break
        dt = time.perf_counter() - t0
        n_done = len(gen) - 5
        print(
            f"  >>> [{pname:7s}] RAW B=1: {n_done/dt:6.1f} tok/s ({dt*1e3/max(1,n_done):5.2f} ms/tok) | prefill({tl})={t_pre:.1f}ms",
            flush=True,
        )
        print(f"      OUTPUT: {_decode(tok, gen[:90])!r}", flush=True)

    # ------------------------------------------------------------------
    # TEST 2: EXACT 4-STREAM NATIVE HF MTP SPECULATIVE DECODING (depth=1..7!)
    # ------------------------------------------------------------------
    if params.mtp is not None:
        for depth in (2, 3, 4, 5, 7):
            print(f"\n=== TEST 2 (depth={depth}, M={depth+1} verify): QWEN4-35B-A3B EXACT 4-STREAM MTP-{depth} B=1 ===", flush=True)
            for pname, ptxt in prompts:
                pids = _encode(tok, ptxt)
                tl = len(pids)
                pp = 64 if tl <= 64 else 128
                p_pad = np.array([pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)], dtype=np.int32)
                vm = np.array([[i < min(tl, pp) for i in range(pp)]], dtype=np.bool_)
                prev = np.full((1, 2), cfg.eos_token_id, dtype=np.int64)

                c = init_qwen4_cache(1, cap=1024, cfg=cfg)
                pr, prev = eng.prefill(p_pad, c, prev, valid_mask_np=vm, sync_mtp_kv=True)
                last_pos = min(tl, pp) - 1
                anc = int(jnp.argmax(pr["logits"][0, last_pos]))
                last_h = pr["pre_mix_hyper"][:, last_pos : last_pos + 1]
                c = pr["cache"]

                # Warmup 3 MTP steps
                gen_mtp = [anc]
                for _ in range(3):
                    emitted, anc, last_h, c, prev, _ = eng.mtp_step_b1(anc, last_h, c, prev, depth=depth)
                    gen_mtp.extend(emitted)

                n_steps = 30
                t_draft_tot = 0.0
                n_gen = 0
                steps_exec = 0
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    emitted, anc, last_h, c, prev, td = eng.mtp_step_b1(anc, last_h, c, prev, depth=depth)
                    t_draft_tot += td
                    gen_mtp.extend(emitted)
                    n_gen += len(emitted)
                    steps_exec += 1
                    if any(x in (cfg.eos_token_id, cfg.im_end_token_id) for x in emitted):
                        break
                dt = time.perf_counter() - t0
                print(
                    f"  >>> [{pname:7s}] MTP-{depth}: {n_gen/dt:6.1f} tok/s | avg_emit={n_gen/max(1, steps_exec):.2f} tok/step | "
                    f"{dt*1e3/max(1, steps_exec):5.2f} ms/step (draft={t_draft_tot*1e3/max(1, steps_exec):.2f}ms)",
                    flush=True,
                )
                if depth == 5 and pname in ("Math", "Code"):
                    print(f"      OUTPUT: {_decode(tok, gen_mtp[:90])!r}", flush=True)

    # ------------------------------------------------------------------
    # TEST 3: HIGH-BATCH MULTI-STREAM SCALING (B=8, 16, 32, 64, 128!)
    # ------------------------------------------------------------------
    print("\n=== TEST 3: QWEN4-35B-A3B HIGH-BATCH MULTI-STREAM DECODE (ZERO-COPY + DONATED CACHE!) ===", flush=True)
    for B in (8, 16, 32, 64, 128):
        cap = 512 if B <= 32 else (256 if B == 64 else 128)
        cb = init_qwen4_cache(B, cap=cap, cfg=cfg)
        prev_b = np.full((B, 2), cfg.eos_token_id, dtype=np.int64)
        # Distinct seed token per concurrent user so routing is realistic & diverse!
        tb = np.arange(1000, 1000 + B, dtype=np.int32)[:, None]
        for _ in range(3):
            ob, prev_b = eng.decode_step(tb, cb, prev_b)
            tb = np.asarray(jnp.argmax(ob["logits"], axis=-1), dtype=np.int32)
            cb = ob["cache"]
        n_b = 20
        t0 = time.perf_counter()
        for _ in range(n_b):
            ob, prev_b = eng.decode_step(tb, cb, prev_b)
            tb = np.asarray(jnp.argmax(ob["logits"], axis=-1), dtype=np.int32)
            cb = ob["cache"]
        jax.block_until_ready(ob["logits"])
        dt = time.perf_counter() - t0
        print(
            f"  >>> B={B:3d}: {B*n_b/dt:7.1f} AGG tok/s ({n_b/dt:5.1f} tok/s/user | {dt*1e3/n_b:5.2f} ms/step)",
            flush=True,
        )
        del cb, ob


if __name__ == "__main__":
    main()
