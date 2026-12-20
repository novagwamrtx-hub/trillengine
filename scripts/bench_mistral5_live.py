"""LIVE TPU v6e-1 Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Optimized Benchmark!

Tests the Fused-Segment Zero-Drop Engine (29 JIT dispatches, closure-captured weights,
zero-copy single-miss DMA, single-JIT MTP commit, pre-warmed scatter buckets):
  1. Raw B=1 speed + coherence on Math & Code (zero compile leak!)
  2. Native MTP depth=1 (M=2), depth=2 (M=3), depth=3 (M=4) on Math, Code, JSON!
  3. Honest diverse-prompt Batched B=8 & B=16 multi-stream throughput!
"""
from __future__ import annotations

import importlib
import os
import sys
import time

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
sys.path.insert(0, "/content/trill-engine/src")

import jax
import jax.numpy as jnp
import numpy as np

import trill.models.mistral5_turbo as _m5
importlib.reload(_m5)
from trill.models.mistral5_turbo import (
    Mistral5TurboEngine,
    init_mistral5_cache,
    load_mistral5_turbo_from_hf,
)
from trill.weights.adapter import load_tokenizer


def _encode_inst(tok, user_prompt: str) -> list[int]:
    return [1, 3] + tok.encode(user_prompt) + [4]


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__}", flush=True)
    m5_dir = "/content/models/mistral5-nano"
    tok = load_tokenizer(m5_dir)

    _G = globals()
    if "_CACHED_M5" not in _G:
        cfg, params, tier = load_mistral5_turbo_from_hf(
            m5_dir,
            expert_format="w4_g32",
            hot_slots_per_layer=224,
            load_mtp=True,
        )
        _G["_CACHED_M5"] = (cfg, params, tier)
    else:
        print("Reusing persistent _CACHED_M5 weights/tier (0.00s load)!", flush=True)
        cached = _G["_CACHED_M5"]
        cfg, params, tier = cached[0], cached[1], cached[2]
    eng = Mistral5TurboEngine(cfg, params, tier)

    t_w0 = time.perf_counter()
    eng.warmup_scatter_kernels((1, 2, 4, 8, 16, 32))
    print(f"Pre-compiled scatter kernels (kb=1..32) in {(time.perf_counter()-t_w0)*1e3:.0f} ms!", flush=True)

    prompts = [
        ("Math", "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed for the entire trip? Show brief steps and final answer."),
        ("Code", "Write a clean Python function `lis_length(nums)` to compute the longest increasing subsequence length in O(n log n) time."),
        ("JSON", 'Return ONLY a valid JSON array of 3 planets with keys "name", "radius_km", "moons".'),
    ]

    # ------------------------------------------------------------------
    # TEST 1: RAW B=1 DECODE (Fused 29-dispatch pipeline, zero compile leak!)
    # ------------------------------------------------------------------
    print("\n=== TEST 1: MISTRAL 5 NANO 95B-A7B FUSED RAW B=1 DECODE ===", flush=True)
    for pname, ptxt in prompts:
        pids = _encode_inst(tok, ptxt)
        tl = len(pids)
        pp = 32 if tl <= 32 else 64
        p_pad = pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)
        ta = jnp.asarray([p_pad], dtype=jnp.int32)
        pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
        va = jnp.asarray([[i < min(tl, pp) for i in range(pp)]], dtype=jnp.bool_)

        c = init_mistral5_cache(1, cap=1024, cfg=cfg)
        pr = eng.forward(ta, pa, c, valid_mask=va, write_kv=True)
        last_pos = min(tl, pp) - 1
        cur_tok = int(jnp.argmax(pr["logits"][0, last_pos]))
        c = pr["cache"]

        # Warmup 4 decode tokens
        gen = [cur_tok]
        for _ in range(4):
            pos = jnp.asarray([[int(c.seq_len[0])]], dtype=jnp.int32)
            out = eng.forward(jnp.asarray([[cur_tok]], dtype=jnp.int32), pos, c, write_kv=True)
            cur_tok = int(jnp.argmax(out["logits"][0, 0]))
            c = out["cache"]
            gen.append(cur_tok)

        tier.total_hits = tier.total_misses = 0
        tier.total_dma_s = 0.0
        n_bench = 50
        t0 = time.perf_counter()
        for _ in range(n_bench):
            pos = jnp.asarray([[int(c.seq_len[0])]], dtype=jnp.int32)
            out = eng.forward(jnp.asarray([[cur_tok]], dtype=jnp.int32), pos, c, write_kv=True)
            cur_tok = int(jnp.argmax(out["logits"][0, 0]))
            c = out["cache"]
            gen.append(cur_tok)
            if cur_tok == 2:
                break
        dt = time.perf_counter() - t0
        n_done = len(gen) - 5
        print(
            f"  >>> [{pname:4s}] RAW B=1: {n_done/dt:5.1f} tok/s ({dt*1e3/max(1,n_done):5.1f} ms/tok) | "
            f"HBM hit={tier.hit_rate()*100:5.1f}% | DMA={tier.total_dma_s*1e3/max(1,n_done):5.1f} ms/tok",
            flush=True,
        )
        if pname == "Math":
            print(f"      OUTPUT: {tok.decode(gen[:65])!r}", flush=True)

    # ------------------------------------------------------------------
    # TEST 2: REAL MTP (depth=1, 2, 3) WITH SINGLE-JIT COMMIT & PRE-WARMED BUCKETS!
    # ------------------------------------------------------------------
    for depth in (1, 2, 3):
        m_ver = depth + 1
        print(f"\n=== TEST 2 (MTP-{depth}, M={m_ver} verify): MISTRAL 5 NANO 95B-A7B ===", flush=True)
        for pname, ptxt in prompts:
            pids = _encode_inst(tok, ptxt)
            tl = len(pids)
            pp = 32 if tl <= 32 else 64
            p_pad = pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)
            ta = jnp.asarray([p_pad], dtype=jnp.int32)
            pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
            va = jnp.asarray([[i < min(tl, pp) for i in range(pp)]], dtype=jnp.bool_)

            c = init_mistral5_cache(1, cap=1024, cfg=cfg)
            pr = eng.forward(ta, pa, c, valid_mask=va, write_kv=True)
            last_pos = min(tl, pp) - 1
            anc = int(jnp.argmax(pr["logits"][0, last_pos]))
            last_h = pr["hidden"][0, last_pos : last_pos + 1]
            c = pr["cache"]

            # Warmup 4 MTP steps (compiles ALL u_buckets 20/30/40 + MTP + commit!)
            gen_mtp = [anc]
            for _ in range(4):
                draft = eng.draft_mtp3_b1(last_h, jnp.int32(anc), depth=depth)
                blk_ids = jnp.concatenate([jnp.asarray([anc], dtype=jnp.int32), draft])[None, :]
                spos = int(c.seq_len[0])
                blk_pos = (spos + jnp.arange(m_ver, dtype=jnp.int32))[None, :]
                vout = eng.forward(blk_ids, blk_pos, c, write_kv=False)
                preds = np.asarray(jnp.argmax(vout["logits"][0], axis=-1))
                d_np = np.asarray(draft)
                n_acc = 0
                for j in range(depth):
                    if int(preds[j]) == int(d_np[j]):
                        n_acc += 1
                    else:
                        break
                n_emit = n_acc + 1
                c = eng.commit_mtp_b1(c, vout, n_emit, spos)
                gen_mtp.extend(int(preds[j]) for j in range(n_emit))
                anc = int(preds[n_acc])
                last_h = vout["hidden"][0, n_acc : n_acc + 1]

            tier.total_hits = tier.total_misses = 0
            tier.total_dma_s = 0.0
            n_steps = 25
            n_gen = 0
            steps_exec = 0
            t_draft_tot = 0.0
            t0 = time.perf_counter()
            for _ in range(n_steps):
                td0 = time.perf_counter()
                draft = eng.draft_mtp3_b1(last_h, jnp.int32(anc), depth=depth)
                jax.block_until_ready(draft)
                t_draft_tot += time.perf_counter() - td0

                blk_ids = jnp.concatenate([jnp.asarray([anc], dtype=jnp.int32), draft])[None, :]
                spos = int(c.seq_len[0])
                blk_pos = (spos + jnp.arange(m_ver, dtype=jnp.int32))[None, :]
                vout = eng.forward(blk_ids, blk_pos, c, write_kv=False)
                preds = np.asarray(jnp.argmax(vout["logits"][0], axis=-1))
                d_np = np.asarray(draft)
                n_acc = 0
                for j in range(depth):
                    if int(preds[j]) == int(d_np[j]):
                        n_acc += 1
                    else:
                        break
                n_emit = n_acc + 1
                c = eng.commit_mtp_b1(c, vout, n_emit, spos)
                emitted = [int(preds[j]) for j in range(n_emit)]
                gen_mtp.extend(emitted)
                n_gen += n_emit
                steps_exec += 1
                anc = int(preds[n_acc])
                last_h = vout["hidden"][0, n_acc : n_acc + 1]
                if 2 in emitted:
                    break
            dt = time.perf_counter() - t0
            print(
                f"  >>> [{pname:4s}] MTP-{depth}: {n_gen/dt:5.1f} tok/s | avg_emit={n_gen/max(1,steps_exec):.2f} tok/step | "
                f"{dt*1e3/max(1,steps_exec):5.1f} ms/step (draft={t_draft_tot*1e3/max(1,steps_exec):.2f}ms, DMA={tier.total_dma_s*1e3/max(1,steps_exec):.1f}ms) | "
                f"HBM hit={tier.hit_rate()*100:5.1f}%",
                flush=True,
            )
            if depth == 2 and pname == "Code":
                print(f"      OUTPUT: {tok.decode(gen_mtp[:65])!r}", flush=True)

    # ------------------------------------------------------------------
    # TEST 3: HONEST DIVERSE-PROMPT BATCHED MULTI-STREAM (B=8, B=16!)
    # ------------------------------------------------------------------
    print("\n=== TEST 3: MISTRAL 5 NANO 95B-A7B DIVERSE-PROMPT BATCHED MULTI-STREAM ===", flush=True)
    seed_texts = [
        "Explain relativity", "Write binary search", "What is 17*23?", "List 5 countries",
        "Summarize Hamlet", "How does TCP work?", "Define entropy", "Write SQL join",
        "Explain photosynthesis", "What is a mutex?", "Solve x^2=49", "Describe Mars",
        "Write quicksort", "What is DNA?", "Explain inflation", "How do TPUs work?",
    ]
    for B in (8, 16):
        cb = init_mistral5_cache(B, cap=512, cfg=cfg)
        # Prefill diverse 8-token prompts for each concurrent user!
        p_mat = []
        for bi in range(B):
            ids = _encode_inst(tok, seed_texts[bi % len(seed_texts)])
            ids = (ids + [cfg.pad_token_id] * 16)[:16]
            p_mat.append(ids)
        pa_b = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (B, 16))
        pr_b = eng.forward(jnp.asarray(p_mat, dtype=jnp.int32), pa_b, cb, write_kv=True)
        t_b = jnp.argmax(pr_b["logits"][:, -1:], axis=-1).astype(jnp.int32)
        cb = pr_b["cache"]
        # Warmup 6 decode steps (warms up u_buckets for diverse batch!)
        for _ in range(6):
            ob = eng.forward(t_b, cb.seq_len[:, None], cb, write_kv=True)
            t_b = jnp.argmax(ob["logits"], axis=-1).astype(jnp.int32)
            cb = ob["cache"]
        tier.total_hits = tier.total_misses = 0
        tier.total_dma_s = 0.0
        n_b = 20
        t0 = time.perf_counter()
        for _ in range(n_b):
            ob = eng.forward(t_b, cb.seq_len[:, None], cb, write_kv=True)
            t_b = jnp.argmax(ob["logits"], axis=-1).astype(jnp.int32)
            cb = ob["cache"]
        jax.block_until_ready(ob["logits"])
        dt = time.perf_counter() - t0
        print(
            f"  >>> DIVERSE B={B:2d}: {B*n_b/dt:6.1f} AGG tok/s ({n_b/dt:5.1f} tok/s/user, {dt*1e3/n_b:5.1f} ms/step) | "
            f"HBM hit={tier.hit_rate()*100:5.1f}% | DMA={tier.total_dma_s*1e3/n_b:.1f} ms/step",
            flush=True,
        )


if __name__ == "__main__":
    main()
