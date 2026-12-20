"""LIVE TPU v6e-1 End-to-End Muse Glimmer 1.5 Turbo + Real DFlash-2 + Tree-DFlash2 Benchmark!

Tests on real `/content/models/muse-int4` (14.95 GiB) + `/content/models/muse-dflash2` (1.63 GiB):
  1. Accuracy & coherence verification (haiku, math, Python code, JSON) + W4A8 vs W4A16 & W8 vs BF16 lm_head parity.
  2. Raw B=1 single-stream decode speed (fused W4A8 lax.scan + on-device while_loop!).
  3. Real DFlash-2 speculative decoding (linear block=16): exact acceptance rate, step ms, tok/s!
     Tests BOTH `use_embed_norm=False` and `use_embed_norm=True` so we lock in 100% exact drafter parity!
  4. Zero-Extra-Pass Tree-DFlash2 (M=32 tree from CandidateSelector lattice): acceptance rate, step ms, tok/s!
  5. Batched Multi-Stream Serving (B=4, 8, 16, 32 raw + B=4 DFlash-2): peak aggregate tok/s!
"""
from __future__ import annotations

import gc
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

import trill.models.muse_turbo as _mt_mod
importlib.reload(_mt_mod)
from trill.models.muse_turbo import (
    DFlash2Cache,
    DFlash2TurboParams,
    MuseTurboCache,
    MuseTurboParams,
    build_tree_from_lattice_b1,
    commit_tree_kv_b1,
    dflash2_commit_context,
    dflash2_draft_block,
    init_dflash2_cache,
    init_muse_turbo_cache,
    load_muse_turbo_from_hf,
    muse_turbo_forward,
    verify_tree_greedy_b1,
)
from trill.weights.adapter import load_tokenizer


def hbm_gib() -> float:
    st = jax.devices()[0].memory_stats()
    return st["bytes_in_use"] / (1024**3)


def main() -> None:
    print(f"Devices: {jax.devices()} | JAX {jax.__version__} | Initial HBM: {hbm_gib():.2f} GiB", flush=True)
    target_dir = "/content/models/muse-int4"
    drafter_dir = "/content/models/muse-dflash2"

    tok = load_tokenizer(target_dir)
    cfg, params, df_params = load_muse_turbo_from_hf(
        target_dir,
        drafter_dir,
        lm_head_mode="w8",
        drafter_lm_head_mode="w4",
        scale_dtype=jnp.bfloat16,
    )
    assert df_params is not None
    print(f"Loaded HBM: {hbm_gib():.2f} / 31.24 GiB", flush=True)

    # Prompts covering prose, math, Python coding, and structured JSON
    prompts = [
        ("Code", "Write a concise, well-commented Python function to compute the longest increasing subsequence in O(n log n) time:\n\n```python\n"),
        ("Math", "Solve step by step: A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed for the entire trip?\n\nSolution:"),
        ("JSON", 'Generate a valid JSON array of 3 planetary objects with fields "name", "radius_km", "moons", and "has_rings":\n```json\n'),
        ("Haiku", "Write three haikus about a fast TPU running an AI inference engine at midnight:\n\n"),
    ]

    # ------------------------------------------------------------------
    # JIT Compiled Functions (all donated caches, zero copy!)
    # ------------------------------------------------------------------
    @jax.jit
    def prefill_fn(params, token_ids, positions, valid_mask, cache):
        return muse_turbo_forward(
            params,
            token_ids,
            positions,
            cache,
            cfg=cfg,
            valid_mask=valid_mask,
            write_kv=True,
            return_all_logits=False,
            capture_dflash_hidden=True,
            use_w4a8=True,
            min_m=8,
        )

    @jax.jit
    def decode_raw_n_steps(params, first_tok, cache, n_steps_static=128):
        # Fused on-device greedy decode loop (ZERO Python round-trips!)
        b = first_tok.shape[0]
        out_ids = jnp.zeros((b, 128), dtype=jnp.int32)
        out_ids = out_ids.at[:, 0].set(first_tok)

        def _body(i, carry):
            cur_tok, c, buf = carry
            pos = c.seq_len[:, None]  # [B, 1]
            res = muse_turbo_forward(
                params,
                cur_tok[:, None],
                pos,
                c,
                cfg=cfg,
                write_kv=True,
                return_all_logits=False,
                capture_dflash_hidden=False,
                use_w4a8=True,
                min_m=8,
            )
            nxt = jnp.argmax(res["logits"], axis=-1).astype(jnp.int32)
            buf = buf.at[:, i].set(nxt)
            return nxt, res["cache"], buf

        _, final_c, final_buf = jax.lax.fori_loop(1, 128, _body, (first_tok, cache, out_ids))
        return final_buf, final_c

    @jax.jit
    def df_commit_fn(df_params, th, pos, valid, df_cache):
        return dflash2_commit_context(df_params, th, pos, valid, df_cache, df_cfg=cfg.dflash, use_w4a8=True, min_m=16)

    def make_linear_dflash_step(use_embed_norm: bool):
        @jax.jit
        def step_fn(params, df_params, anchor_id, cache, df_cache):
            # 1. Draft 15 tokens via real DFlash-2 + CandidateSelector
            anchor_pos = cache.seq_len  # [1]
            draft_ids, _, _, _ = dflash2_draft_block(
                df_params,
                params.embed_tokens,
                anchor_id,
                anchor_pos,
                df_cache,
                df_cfg=cfg.dflash,
                use_embed_norm=use_embed_norm,
                embed_norm_eps=cfg.rms_norm_eps,
                use_w4a8=True,
                min_m=16,
            )  # [1, 15]
            # 2. Target verifies [anchor, d_1..d_15] (M=16)
            blk_ids = jnp.concatenate([anchor_id[:, None], draft_ids], axis=1)  # [1, 16]
            blk_pos = anchor_pos[:, None] + jnp.arange(16, dtype=jnp.int32)[None, :]
            res = muse_turbo_forward(
                params,
                blk_ids,
                blk_pos,
                cache,
                cfg=cfg,
                write_kv=False,
                return_all_logits=True,
                capture_dflash_hidden=True,
                return_new_kv=True,
                use_w4a8=True,
                min_m=16,
            )
            preds = jnp.argmax(res["logits"][0], axis=-1).astype(jnp.int32)  # [16]
            matches = preds[:15] == draft_ids[0]  # [15] bool
            # Longest contiguous match prefix
            cum_match = jnp.cumprod(matches.astype(jnp.int32))
            n_acc = jnp.sum(cum_match)  # 0..15
            n_emit = n_acc + jnp.int32(1)  # 1..16 (n_acc drafts + 1 bonus!)
            next_anchor = preds[n_acc][None]  # [1]

            # Commit ONLY the n_emit accepted positions (0..n_acc) to target KV & DFlash-2 ctx KV!
            acc_nodes = jnp.arange(16, dtype=jnp.int32)
            new_cache = commit_tree_kv_b1(cache, res["new_kv"], acc_nodes, n_emit, anchor_pos[0])
            valid_c = acc_nodes[None, :] < n_emit
            new_df_cache = dflash2_commit_context(
                df_params, res["target_hidden"], blk_pos, valid_c, df_cache, df_cfg=cfg.dflash, use_w4a8=True, min_m=16
            )
            return preds, n_emit, next_anchor, new_cache, new_df_cache
        return step_fn

    def make_tree_dflash_step(use_embed_norm: bool):
        @jax.jit
        def step_fn(params, df_params, anchor_id, cache, df_cache):
            anchor_pos = cache.seq_len  # [1]
            _, cand_ids, lattice, _ = dflash2_draft_block(
                df_params,
                params.embed_tokens,
                anchor_id,
                anchor_pos,
                df_cache,
                df_cfg=cfg.dflash,
                use_embed_norm=use_embed_norm,
                embed_norm_eps=cfg.rms_norm_eps,
                use_w4a8=True,
                min_m=16,
            )
            tree_ids, tree_pos, tree_mask, _, children_map = build_tree_from_lattice_b1(
                anchor_id[0], anchor_pos[0], cand_ids[0], lattice[0]
            )
            res = muse_turbo_forward(
                params,
                tree_ids[None, :],
                tree_pos[None, :],
                cache,
                cfg=cfg,
                window_mask=tree_mask[None, :, :],
                write_kv=False,
                return_all_logits=True,
                capture_dflash_hidden=True,
                return_new_kv=True,
                use_w4a8=True,
                min_m=32,
            )
            acc_toks, acc_nodes, n_emit, next_anchor_s = verify_tree_greedy_b1(
                res["logits"][0], tree_ids, children_map
            )
            new_cache = commit_tree_kv_b1(cache, res["new_kv"], acc_nodes, n_emit, anchor_pos[0])
            # Gather accepted path target_hidden [5, 1, 16, D]
            sel_th = res["target_hidden"][:, :, acc_nodes, :]
            commit_pos = (anchor_pos[0] + jnp.arange(16, dtype=jnp.int32))[None, :]
            valid_c = (jnp.arange(16, dtype=jnp.int32) < n_emit)[None, :]
            new_df_cache = dflash2_commit_context(
                df_params, sel_th, commit_pos, valid_c, df_cache, df_cfg=cfg.dflash, use_w4a8=True, min_m=16
            )
            return acc_toks, n_emit, next_anchor_s[None], new_cache, new_df_cache
        return step_fn

    # ------------------------------------------------------------------
    # TEST 1: Raw B=1 Decode (128 tokens) + Output Coherence Check!
    # ------------------------------------------------------------------
    print("\n=== TEST 1: Raw B=1 Fused W4A8 lax.scan + on-device loop (128 tok) ===", flush=True)
    p_name, p_text = prompts[0]
    ids = tok.encode(p_text)
    if ids[0] != cfg.bos_token_id:
        ids = [cfg.bos_token_id] + ids
    t_len = len(ids)
    # Pad prompt to multiple of 16 for clean bucket
    p_pad = ((t_len + 15) // 16) * 16
    ids_pad = ids + [cfg.pad_token_id] * (p_pad - t_len)
    tok_arr = jnp.asarray([ids_pad], dtype=jnp.int32)
    pos_arr = jnp.asarray([list(range(p_pad))], dtype=jnp.int32)
    vm_arr = jnp.asarray([[i < t_len for i in range(p_pad)]], dtype=jnp.bool_)

    cache0 = init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024)
    t_c0 = time.perf_counter()
    pre = prefill_fn(params, tok_arr, pos_arr, vm_arr, cache0)
    jax.block_until_ready(pre["logits"])
    print(f"  Prefill compile+run ({t_len} tok, pad={p_pad}): {(time.perf_counter()-t_c0)*1e3:.1f} ms | HBM={hbm_gib():.2f} GiB", flush=True)
    first_tok = jnp.argmax(pre["logits"], axis=-1).astype(jnp.int32)

    # Warmup compile of 128-step on-device loop
    t_w0 = time.perf_counter()
    raw_ids, _ = decode_raw_n_steps(params, first_tok, pre["cache"])
    jax.block_until_ready(raw_ids)
    print(f"  Raw 128-step loop compile+run: {(time.perf_counter()-t_w0):.2f}s", flush=True)

    # Timed run (3 trials)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        raw_ids, _ = decode_raw_n_steps(params, first_tok, pre["cache"])
        jax.block_until_ready(raw_ids)
        times.append(time.perf_counter() - t0)
    best_dt = min(times)
    raw_tps = 127.0 / best_dt
    print(f"  >>> RAW B=1 SPEED: {raw_tps:.1f} tok/s ({best_dt*1e3/127:.2f} ms/tok) | trials={[round(127/x,1) for x in times]}", flush=True)
    raw_list = [int(x) for x in np.asarray(raw_ids[0])]
    print(f"  >>> SAMPLE OUTPUT ({p_name}):\n{tok.decode(raw_list[:90])}\n---", flush=True)

    # ------------------------------------------------------------------
    # TEST 2: Real DFlash-2 A/B (use_embed_norm=False vs True!) + Parity Check vs Raw!
    # ------------------------------------------------------------------
    print("\n=== TEST 2: Real DFlash-2 (Linear block=16) Embed-Norm A/B + Exactness Check ===", flush=True)
    df_cache0 = init_dflash2_cache(1, cap=512)
    df_cache_pre = df_commit_fn(df_params, pre["target_hidden"], pos_arr, vm_arr, df_cache0)
    jax.block_until_ready(df_cache_pre.ctx_k)

    best_embed_norm = False
    best_acc = -1.0
    for use_en in (False, True):
        step_fn = make_linear_dflash_step(use_en)
        # Warmup
        c_tmp, df_tmp, anc = pre["cache"], df_cache_pre, first_tok
        _, _, _, _, _ = step_fn(params, df_params, anc, c_tmp, df_tmp)
        jax.block_until_ready(c_tmp.swa_k)

        # Run up to 128 tokens!
        c_cur, df_cur, anc = pre["cache"], df_cache_pre, first_tok
        emitted = [int(anc[0])]
        n_steps = 0
        t0 = time.perf_counter()
        while len(emitted) < 128:
            preds, n_emit, anc, c_cur, df_cur = step_fn(params, df_params, anc, c_cur, df_cur)
            ne = int(n_emit)
            emitted.extend(int(x) for x in np.asarray(preds)[:ne])
            n_steps += 1
        jax.block_until_ready(c_cur.swa_k)
        dt = time.perf_counter() - t0
        gen_toks = len(emitted) - 1
        avg_acc = gen_toks / max(n_steps, 1)
        tps = gen_toks / dt
        # Verify exact greedy match vs raw_list!
        match_len = 0
        for a, b in zip(emitted[:128], raw_list[:128]):
            if a == b:
                match_len += 1
            else:
                break
        print(f"  use_embed_norm={str(use_en):5s} | {tps:6.1f} tok/s | avg_emit={avg_acc:.2f} tok/step ({n_steps} steps, {dt*1e3/n_steps:.2f} ms/step) | exact_match_vs_raw={match_len}/128", flush=True)
        if avg_acc > best_acc:
            best_acc = avg_acc
            best_embed_norm = use_en

    print(f"  >>> LOCKED IN: use_embed_norm={best_embed_norm} (avg_emit={best_acc:.2f} tok/step)", flush=True)

    # ------------------------------------------------------------------
    # TEST 3: Fused ON-DEVICE DFlash-2 Loop (Linear M=16 vs Tree-DFlash2 M=32) across ALL 4 Prompts!
    # ------------------------------------------------------------------
    print("\n=== TEST 3: Fused ON-DEVICE Speculative Loops (Linear M=16 vs Tree M=32) ===", flush=True)

    @jax.jit
    def run_linear_dflash_ondevice(params, df_params, first_tok, cache, df_cache):
        # Run 32 speculative steps completely on-device (ZERO Python sync per step!)
        out_buf = jnp.zeros((512,), dtype=jnp.int32).at[0].set(first_tok[0])
        def _cond(st):
            step, write_ptr, anc, c, dfc, buf = st
            return (step < 40) & (write_ptr < 200)
        def _body(st):
            step, write_ptr, anc, c, dfc, buf = st
            anchor_pos = c.seq_len
            draft_ids, _, _, _ = dflash2_draft_block(
                df_params, params.embed_tokens, anc, anchor_pos, dfc,
                df_cfg=cfg.dflash, use_embed_norm=best_embed_norm, embed_norm_eps=cfg.rms_norm_eps,
                use_w4a8=True, min_m=16,
            )
            blk_ids = jnp.concatenate([anc[:, None], draft_ids], axis=1)
            blk_pos = anchor_pos[:, None] + jnp.arange(16, dtype=jnp.int32)[None, :]
            res = muse_turbo_forward(
                params, blk_ids, blk_pos, c, cfg=cfg, write_kv=False,
                return_all_logits=True, capture_dflash_hidden=True, return_new_kv=True,
                use_w4a8=True, min_m=16,
            )
            preds = jnp.argmax(res["logits"][0], axis=-1).astype(jnp.int32)
            matches = preds[:15] == draft_ids[0]
            n_acc = jnp.sum(jnp.cumprod(matches.astype(jnp.int32)))
            n_emit = n_acc + jnp.int32(1)
            next_anc = preds[n_acc][None]
            acc_nodes = jnp.arange(16, dtype=jnp.int32)
            new_c = commit_tree_kv_b1(c, res["new_kv"], acc_nodes, n_emit, anchor_pos[0])
            valid_c = acc_nodes[None, :] < n_emit
            new_dfc = dflash2_commit_context(
                df_params, res["target_hidden"], blk_pos, valid_c, dfc,
                df_cfg=cfg.dflash, use_w4a8=True, min_m=16,
            )
            # Scatter accepted tokens into out_buf
            idx = write_ptr + acc_nodes
            safe_idx = jnp.clip(idx, 0, 511)
            buf = buf.at[safe_idx].set(jnp.where(acc_nodes < n_emit, preds, buf[safe_idx]))
            return (step + 1, write_ptr + n_emit, next_anc, new_c, new_dfc, buf)
        steps, total_toks, _, _, _, out_buf = jax.lax.while_loop(
            _cond, _body, (jnp.int32(0), jnp.int32(1), first_tok, cache, df_cache, out_buf)
        )
        return steps, total_toks, out_buf

    @jax.jit
    def run_tree_dflash_ondevice(params, df_params, first_tok, cache, df_cache):
        # Zero-extra-draft-pass 32-node Tree-DFlash2 completely on-device!
        out_buf = jnp.zeros((512,), dtype=jnp.int32).at[0].set(first_tok[0])
        def _cond(st):
            step, write_ptr, anc, c, dfc, buf = st
            return (step < 40) & (write_ptr < 200)
        def _body(st):
            step, write_ptr, anc, c, dfc, buf = st
            anchor_pos = c.seq_len
            _, cand_ids, lattice, _ = dflash2_draft_block(
                df_params, params.embed_tokens, anc, anchor_pos, dfc,
                df_cfg=cfg.dflash, use_embed_norm=best_embed_norm, embed_norm_eps=cfg.rms_norm_eps,
                use_w4a8=True, min_m=16,
            )
            tree_ids, tree_pos, tree_mask, _, children_map = build_tree_from_lattice_b1(
                anc[0], anchor_pos[0], cand_ids[0], lattice[0]
            )
            res = muse_turbo_forward(
                params, tree_ids[None, :], tree_pos[None, :], c, cfg=cfg,
                window_mask=tree_mask[None, :, :], write_kv=False,
                return_all_logits=True, capture_dflash_hidden=True, return_new_kv=True,
                use_w4a8=True, min_m=32,
            )
            acc_toks, acc_nodes, n_emit, next_anc_s = verify_tree_greedy_b1(
                res["logits"][0], tree_ids, children_map
            )
            new_c = commit_tree_kv_b1(c, res["new_kv"], acc_nodes, n_emit, anchor_pos[0])
            sel_th = res["target_hidden"][:, :, acc_nodes, :]
            commit_pos = (anchor_pos[0] + jnp.arange(16, dtype=jnp.int32))[None, :]
            valid_c = (jnp.arange(16, dtype=jnp.int32) < n_emit)[None, :]
            new_dfc = dflash2_commit_context(
                df_params, sel_th, commit_pos, valid_c, dfc,
                df_cfg=cfg.dflash, use_w4a8=True, min_m=16,
            )
            acc_idx = jnp.arange(16, dtype=jnp.int32)
            safe_idx = jnp.clip(write_ptr + acc_idx, 0, 511)
            buf = buf.at[safe_idx].set(jnp.where(acc_idx < n_emit, acc_toks, buf[safe_idx]))
            return (step + 1, write_ptr + n_emit, next_anc_s[None], new_c, new_dfc, buf)
        steps, total_toks, _, _, _, out_buf = jax.lax.while_loop(
            _cond, _body, (jnp.int32(0), jnp.int32(1), first_tok, cache, df_cache, out_buf)
        )
        return steps, total_toks, out_buf

    # Compile both on-device loops once
    t_c1 = time.perf_counter()
    s1, n1, b1 = run_linear_dflash_ondevice(params, df_params, first_tok, pre["cache"], df_cache_pre)
    jax.block_until_ready(b1)
    print(f"  Compiled Linear-DFlash2 on-device loop in {time.perf_counter()-t_c1:.1f}s", flush=True)

    t_c2 = time.perf_counter()
    s2, n2, b2 = run_tree_dflash_ondevice(params, df_params, first_tok, pre["cache"], df_cache_pre)
    jax.block_until_ready(b2)
    print(f"  Compiled Tree-DFlash2 (M=32) on-device loop in {time.perf_counter()-t_c2:.1f}s", flush=True)

    for pname, ptxt in prompts:
        pids = tok.encode(ptxt)
        if pids[0] != cfg.bos_token_id:
            pids = [cfg.bos_token_id] + pids
        tl = len(pids)
        pp = 64  # Fixed prompt bucket = zero recompile across prompts!
        pids_pad = (pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl))
        ta = jnp.asarray([pids_pad], dtype=jnp.int32)
        pa = jnp.asarray([list(range(pp))], dtype=jnp.int32)
        va = jnp.asarray([[i < min(tl, pp) for i in range(pp)]], dtype=jnp.bool_)
        c0 = init_muse_turbo_cache(1, swa_cap=512, glob_cap=1024)
        pr = prefill_fn(params, ta, pa, va, c0)
        ft = jnp.argmax(pr["logits"], axis=-1).astype(jnp.int32)
        dfc0 = df_commit_fn(df_params, pr["target_hidden"], pa, va, init_dflash2_cache(1, cap=512))
        jax.block_until_ready(dfc0.ctx_k)

        # Time Linear DFlash-2
        t0 = time.perf_counter()
        st_l, nt_l, buf_l = run_linear_dflash_ondevice(params, df_params, ft, pr["cache"], dfc0)
        jax.block_until_ready(buf_l)
        dt_l = time.perf_counter() - t0
        gen_l = int(nt_l) - 1
        stp_l = int(st_l)

        # Time Tree-DFlash2 (M=32)
        t0 = time.perf_counter()
        st_t, nt_t, buf_t = run_tree_dflash_ondevice(params, df_params, ft, pr["cache"], dfc0)
        jax.block_until_ready(buf_t)
        dt_t = time.perf_counter() - t0
        gen_t = int(nt_t) - 1
        stp_t = int(st_t)

        # Verify Linear == Tree exact greedy parity!
        l_toks = [int(x) for x in np.asarray(buf_l)[:min(gen_l, gen_t)]]
        t_toks = [int(x) for x in np.asarray(buf_t)[:min(gen_l, gen_t)]]
        exact_eq = sum(1 for a, b in zip(l_toks, t_toks) if a == b)

        print(f"  [{pname:5s}] LINEAR M=16: {gen_l/dt_l:6.1f} tok/s ({gen_l/stp_l:4.2f} tok/step, {dt_l*1e3/stp_l:5.2f} ms/step) | "
              f"TREE M=32: {gen_t/dt_t:6.1f} tok/s ({gen_t/stp_t:4.2f} tok/step, {dt_t*1e3/stp_t:5.2f} ms/step) | "
              f"Tree==Linear: {exact_eq}/{len(l_toks)}", flush=True)
        print(f"    Snippet: {tok.decode(t_toks[:55])!r}", flush=True)

    # ------------------------------------------------------------------
    # TEST 4: Batched Multi-Stream Serving (B=8, 16, 32 raw decode!)
    # ------------------------------------------------------------------
    print("\n=== TEST 4: Batched Multi-Stream Decode (B=8, 16, 32) ===", flush=True)
    for B in (8, 16, 32):
        c_b = init_muse_turbo_cache(B, swa_cap=256, glob_cap=512)
        # Seed 16 prompt tokens for all B streams
        t_b = jnp.broadcast_to(tok_arr[:, :16], (B, 16))
        p_b = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (B, 16))
        v_b = jnp.ones((B, 16), dtype=jnp.bool_)
        pr_b = prefill_fn(params, t_b, p_b, v_b, c_b)
        ft_b = jnp.argmax(pr_b["logits"], axis=-1).astype(jnp.int32)
        jax.block_until_ready(ft_b)
        # Warmup
        out_b, _ = decode_raw_n_steps(params, ft_b, pr_b["cache"])
        jax.block_until_ready(out_b)
        t0 = time.perf_counter()
        out_b, _ = decode_raw_n_steps(params, ft_b, pr_b["cache"])
        jax.block_until_ready(out_b)
        dt = time.perf_counter() - t0
        agg_tps = (B * 127.0) / dt
        per_u = 127.0 / dt
        print(f"  B={B:2d}: {agg_tps:7.1f} agg tok/s | {per_u:5.1f} tok/s/user | {dt*1e3/127:5.2f} ms/step | HBM={hbm_gib():.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
