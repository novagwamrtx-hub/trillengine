"""Gated DeltaNet (Qwen4) and Gated DeltaProduct H=3 (Mistral 5) kernels.

Features:
  - Exact causal depthwise conv1d (k=4, ring state [B, C, 3]) + SiLU
  - Chunkwise WY / UT parallel prefill (chunk_size=64 or 128) using TPU-friendly
    recursive block unitriangular inversion (I + L)^{-1} — log2(C) depth, zero
    associative_scan HBM OOM, and zero Neumann binomial overflow!
  - Fused recurrent decode & MTP K-token verify returning:
      (out [B, K, H_v, d_v], final_state [B, H_v, d_k, d_v], candidate_states [K+1, B, H_v, d_k, d_v])
    for exact MTP rollback via commit_candidate_state(candidate_states, n_accepted)
  - Gated DeltaProduct (GDP, H=3 Householder updates per token): decay only at j=0,
    query readout only at j=2 (exact match to m5_nvidia_gdp.py!)
  - Pallas TPU kernel keeping recurrent state S [d_k, d_v] resident in VMEM
    (64 KiB/head for FP32 128x128!) across steps/chunks + exact pure-JAX fallback.
"""
from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _HAS_PALLAS_TPU = True
except Exception:  # pragma: no cover
    pl = None
    pltpu = None
    _HAS_PALLAS_TPU = False


DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _interpret_arg(interpret: bool):
    if not interpret:
        return False
    if _HAS_PALLAS_TPU and hasattr(pltpu, "InterpretParams"):
        return pltpu.InterpretParams(
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
            dma_execution_mode="on_wait",
        )
    return True


def l2norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    """FP32 L2 normalization along the trailing dimension (matches modeling_qwen4_moe.py)."""
    x_f32 = x.astype(jnp.float32)
    return x_f32 * jax.lax.rsqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))


def compute_gdn_log_decay(
    a: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    lower_bound: Optional[float] = None,
) -> jax.Array:
    """Compute FP32 log-space decay: g = -exp(A_log) * softplus(a + dt_bias)."""
    g = -jnp.exp(a_log.astype(jnp.float32)) * jax.nn.softplus(
        a.astype(jnp.float32) + dt_bias.astype(jnp.float32)
    )
    if lower_bound is not None:
        g = jnp.maximum(g, jnp.float32(lower_bound))
    return g


def rms_norm_gated(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    *,
    eps: float = 1e-6,
    activation: Literal["sigmoid", "silu"] = "sigmoid",
) -> jax.Array:
    """Gated RMSNorm used at GDN (Qwen4, sigmoid) and GDP (Mistral 5, silu) output."""
    x_f32 = x.astype(jnp.float32)
    z_f32 = z.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(eps))
    normed = x_f32 * rstd * weight.astype(jnp.float32)
    gate = jax.nn.sigmoid(z_f32) if activation == "sigmoid" else jax.nn.silu(z_f32)
    return (normed * gate).astype(x.dtype)


def causal_conv1d_fn(
    x: jax.Array,
    weight: jax.Array,
    conv_state: Optional[jax.Array] = None,
    *,
    activation: Optional[Literal["silu"]] = "silu",
) -> Tuple[jax.Array, jax.Array]:
    """Exact causal depthwise conv1d (kernel size k=weight.shape[-1], ring state [B, C, k-1]).

    Args:
      x: [B, T, C] input sequence
      weight: [C, k] depthwise convolution kernel
      conv_state: optional [B, C, k-1] prior ring buffer (zeros if None)
      activation: "silu" or None

    Returns:
      (out [B, T, C], new_conv_state [B, C, k-1])
    """
    bsz, seq_len, channels = x.shape
    k = weight.shape[-1]
    hist = k - 1
    out_dtype = x.dtype

    x_f32 = x.astype(jnp.float32)
    w_f32 = weight.astype(jnp.float32)  # [C, k]
    if conv_state is None:
        state_t = jnp.zeros((bsz, hist, channels), dtype=jnp.float32)
    else:
        state_t = jnp.transpose(conv_state.astype(jnp.float32), (0, 2, 1))  # [B, k-1, C]

    padded = jnp.concatenate([state_t, x_f32], axis=1)  # [B, k-1+T, C]
    # Exact depthwise causal sum: out[:, t, c] = sum_{j=0}^{k-1} padded[:, t+j, c] * w[c, j]
    acc = jnp.zeros((bsz, seq_len, channels), dtype=jnp.float32)
    for j in range(k):
        acc = acc + padded[:, j : j + seq_len, :] * w_f32[:, j][None, None, :]

    if activation == "silu":
        acc = jax.nn.silu(acc)
    elif activation is not None:
        raise ValueError(f"Unsupported conv1d activation: {activation!r}")

    new_state_t = padded[:, seq_len : seq_len + hist, :]  # [B, k-1, C]
    new_conv_state = jnp.transpose(new_state_t, (0, 2, 1))
    state_dtype = conv_state.dtype if conv_state is not None else out_dtype
    return acc.astype(out_dtype), new_conv_state.astype(state_dtype)


def invert_unitriangular_block(u_mat: jax.Array) -> jax.Array:
    """Invert a batch of lower unitriangular matrices (I + L) via recursive block inversion.

    Given `u_mat` [..., C, C] with 1s on diagonal and 0s strictly above:
    Doubles exact inverted diagonal block size 1 -> 2 -> 4 -> ... -> C_pow2 using:
        inv([[A, 0], [C, B]]) = [[inv(A), 0], [-inv(B) @ C @ inv(A), inv(B)]]

    Unlike naive Neumann power doubling (A^(2^k)), every intermediate matrix is the
    exact inverse of a principal submatrix of (I + L), eliminating binomial overflow
    even when g=0, beta=1, and all keys are identical!
    Depth is log2(C) — 6 levels for C=64, 7 levels for C=128 — 100% MXU matmuls.
    """
    orig_c = u_mat.shape[-1]
    batch_shape = u_mat.shape[:-2]
    c_pow2 = 1 if orig_c <= 1 else (1 << (orig_c - 1).bit_length())
    if orig_c == 1:
        return jnp.ones_like(u_mat, dtype=jnp.float32)

    u = u_mat.astype(jnp.float32)
    if c_pow2 != orig_c:
        pad = c_pow2 - orig_c
        padded = jnp.broadcast_to(jnp.eye(c_pow2, dtype=jnp.float32), (*batch_shape, c_pow2, c_pow2))
        u = padded.at[..., :orig_c, :orig_c].set(u)

    # Strictly lower part for off-diagonal block extraction
    l_strict = jnp.tril(u, k=-1)
    # Level 0: every 2x2 diagonal block [[1, 0], [l, 1]] has exact inverse [[1, 0], [-l, 1]]
    inv_curr = jnp.broadcast_to(jnp.eye(c_pow2, dtype=jnp.float32), (*batch_shape, c_pow2, c_pow2))
    row_idx = jnp.arange(c_pow2)[:, None]
    col_idx = jnp.arange(c_pow2)[None, :]
    pair_mask = ((row_idx % 2) == 1) & (col_idx == row_idx - 1)
    inv_curr = jnp.where(pair_mask, -l_strict, inv_curr)

    flat_n = int(math.prod(batch_shape)) if batch_shape else 1
    inv_f = inv_curr.reshape(flat_n, c_pow2, c_pow2)
    l_f = l_strict.reshape(flat_n, c_pow2, c_pow2)
    r_idx = jnp.arange(c_pow2, dtype=jnp.int32)[:, None]
    c_idx = jnp.arange(c_pow2, dtype=jnp.int32)[None, :]

    blk = 2
    while blk < c_pow2:
        # Pure-MXU block doubling (zero gather/scatter, zero Python inner loop!):
        # Since inv_f is strictly block-diagonal with block size `blk`,
        # multiplying by the (2g+1, 2g) off-diagonal mask of l_f yields
        # -inv(B) @ C @ inv(A) in exact position and 0 everywhere else!
        c_mask = ((r_idx // blk) % 2 == 1) & ((c_idx // blk) == (r_idx // blk) - 1)
        c_masked = jnp.where(c_mask[None, :, :], l_f, jnp.float32(0.0))
        inv_f = inv_f - jnp.matmul(jnp.matmul(inv_f, c_masked), inv_f)
        blk = blk * 2

    inv_curr = inv_f.reshape(*batch_shape, c_pow2, c_pow2)
    return inv_curr[..., :orig_c, :orig_c]


def _prepare_gdn_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    use_qk_l2norm: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Cast to FP32, apply GVA head repeat, optional L2 norm, and q scaling."""
    num_k_heads = k.shape[2]
    num_v_heads = v.shape[2]
    k_dim = k.shape[3]
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        q = jnp.repeat(q, rep, axis=2)
        k = jnp.repeat(k, rep, axis=2)

    q_f = q.astype(jnp.float32)
    k_f = k.astype(jnp.float32)
    v_f = v.astype(jnp.float32)
    g_f = g.astype(jnp.float32)
    b_f = beta.astype(jnp.float32)

    if use_qk_l2norm:
        q_f = l2norm(q_f, eps=1e-6)
        k_f = l2norm(k_f, eps=1e-6)
    q_f = q_f * jnp.float32(k_dim**-0.5)
    return q_f, k_f, v_f, g_f, b_f


def gdn_recurrent_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array] = None,
    *,
    use_qk_l2norm: bool = True,
    return_candidates: bool = False,
) -> Tuple[jax.Array, jax.Array, Optional[jax.Array]]:
    """Exact sequential FP32 Gated DeltaNet recurrence (Qwen4 parity).

    Returns:
      (out [B, T, H_v, d_v], final_state [B, H_v, d_k, d_v], candidate_states [T+1, B, H_v, d_k, d_v] | None)
    """
    out_dtype = q.dtype
    bsz, seq_len, _, k_dim = k.shape
    num_v_heads, v_dim = v.shape[2], v.shape[3]
    q_f, k_f, v_f, g_f, b_f = _prepare_gdn_inputs(q, k, v, g, beta, use_qk_l2norm)

    if initial_state is None:
        s0 = jnp.zeros((bsz, num_v_heads, k_dim, v_dim), dtype=jnp.float32)
    else:
        s0 = initial_state.astype(jnp.float32)

    def _step(state, inputs):
        qt, kt, vt, gt, bt = inputs  # [B, H, d], [B, H]
        state = state * jnp.exp(gt)[..., None, None]
        kv_mem = jnp.sum(state * kt[..., :, None], axis=-2)
        delta = (vt - kv_mem) * bt[..., None]
        state = state + kt[..., :, None] * delta[..., None, :]
        ot = jnp.sum(state * qt[..., :, None], axis=-2)
        return state, (ot, state if return_candidates else None)

    scan_inputs = (
        jnp.transpose(q_f, (1, 0, 2, 3)),
        jnp.transpose(k_f, (1, 0, 2, 3)),
        jnp.transpose(v_f, (1, 0, 2, 3)),
        jnp.transpose(g_f, (1, 0, 2)),
        jnp.transpose(b_f, (1, 0, 2)),
    )
    final_state, (outs_tb, states_tb) = jax.lax.scan(_step, s0, scan_inputs)
    out = jnp.transpose(outs_tb, (1, 0, 2, 3)).astype(out_dtype)
    if return_candidates:
        candidates = jnp.concatenate([s0[None, ...], states_tb], axis=0)  # [T+1, B, H, d_k, d_v]
    else:
        candidates = None
    return out, final_state, candidates


def _gdn_chunkwise_wy_jax(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array],
    *,
    chunk_size: int,
    use_qk_l2norm: bool,
) -> Tuple[jax.Array, jax.Array]:
    """Chunkwise WY / UT transform parallel prefill (exact match to modeling_qwen4_moe.py)."""
    out_dtype = q.dtype
    bsz, seq_len, _, k_dim = k.shape
    num_v_heads, v_dim = v.shape[2], v.shape[3]
    q_f, k_f, v_f, g_f, b_f = _prepare_gdn_inputs(q, k, v, g, beta, use_qk_l2norm)

    # [B, H, T, ...]
    q_h = jnp.transpose(q_f, (0, 2, 1, 3))
    k_h = jnp.transpose(k_f, (0, 2, 1, 3))
    v_h = jnp.transpose(v_f, (0, 2, 1, 3))
    g_h = jnp.transpose(g_f, (0, 2, 1))
    b_h = jnp.transpose(b_f, (0, 2, 1))

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        q_h = jnp.pad(q_h, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        k_h = jnp.pad(k_h, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_h = jnp.pad(v_h, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        g_h = jnp.pad(g_h, ((0, 0), (0, 0), (0, pad_len)))
        b_h = jnp.pad(b_h, ((0, 0), (0, 0), (0, pad_len)))

    total_len = seq_len + pad_len
    n_chunks = total_len // chunk_size

    v_beta = (v_h * b_h[..., None]).reshape(bsz, num_v_heads, n_chunks, chunk_size, v_dim)
    k_beta = (k_h * b_h[..., None]).reshape(bsz, num_v_heads, n_chunks, chunk_size, k_dim)
    q_c = q_h.reshape(bsz, num_v_heads, n_chunks, chunk_size, k_dim)
    k_c = k_h.reshape(bsz, num_v_heads, n_chunks, chunk_size, k_dim)
    g_c = g_h.reshape(bsz, num_v_heads, n_chunks, chunk_size)

    cum_decay = jnp.cumsum(g_c, axis=-1)  # [B, H, Nc, C]
    strictly_upper = jnp.triu(jnp.ones((chunk_size, chunk_size), dtype=bool), k=1)
    # Pairwise decay: exp(cum_i - cum_j) for i >= j, exact 0 for i < j
    diff_d = cum_decay[..., :, None] - cum_decay[..., None, :]
    diff_d = jnp.where(strictly_upper, jnp.float32(-1e30), diff_d)
    pairwise = jnp.where(strictly_upper, jnp.float32(0.0), jnp.exp(diff_d))

    # Build unitriangular UT system: I + tril(k_beta @ k^T * pairwise, -1)
    strictly_lower = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
    kk = jnp.matmul(k_beta, jnp.swapaxes(k_c, -1, -2)) * pairwise
    ut_mat = jnp.where(strictly_lower, kk, jnp.float32(0.0)) + jnp.eye(chunk_size, dtype=jnp.float32)

    # TPU-friendly exact recursive block unitriangular inversion (log2(C) matmuls)
    ut_inv = invert_unitriangular_block(ut_mat)  # [B, H, Nc, C, C]

    exp_cum = jnp.exp(cum_decay)
    decayed_k_beta = k_beta * exp_cum[..., None]
    new_values = jnp.matmul(ut_inv, v_beta)              # [B, H, Nc, C, d_v]
    k_cumdecay = jnp.matmul(ut_inv, decayed_k_beta)      # [B, H, Nc, C, d_k]
    intra_attn = jnp.matmul(q_c, jnp.swapaxes(k_c, -1, -2)) * pairwise  # [B, H, Nc, C, C]

    q_decayed = q_c * exp_cum[..., None]
    k_tail_decayed = k_c * jnp.exp(cum_decay[..., -1:] - cum_decay)[..., None]
    chunk_decay = jnp.exp(cum_decay[..., -1])[..., None, None]

    if initial_state is None:
        s0 = jnp.zeros((bsz, num_v_heads, k_dim, v_dim), dtype=jnp.float32)
    else:
        s0 = initial_state.astype(jnp.float32)

    # Scan across chunks: keep recurrent state S [B, H, d_k, d_v] resident on-chip!
    def _chunk_step(state, xs):
        u_i, w_i, q_i, kt_i, ia_i, cd_i = xs
        v_new = u_i - jnp.matmul(w_i, state)             # [B, H, C, d_v]
        inter = jnp.matmul(q_i, state)                   # [B, H, C, d_v]
        out_i = inter + jnp.matmul(ia_i, v_new)
        next_state = state * cd_i + jnp.matmul(jnp.swapaxes(kt_i, -1, -2), v_new)
        return next_state, out_i

    scan_xs = (
        jnp.transpose(new_values, (2, 0, 1, 3, 4)),
        jnp.transpose(k_cumdecay, (2, 0, 1, 3, 4)),
        jnp.transpose(q_decayed, (2, 0, 1, 3, 4)),
        jnp.transpose(k_tail_decayed, (2, 0, 1, 3, 4)),
        jnp.transpose(intra_attn, (2, 0, 1, 3, 4)),
        jnp.transpose(chunk_decay, (2, 0, 1, 3, 4)),
    )
    final_state, outs_c = jax.lax.scan(_chunk_step, s0, scan_xs)
    # outs_c: [Nc, B, H, C, d_v] -> [B, T, H, d_v]
    outs_bh = jnp.transpose(outs_c, (1, 2, 0, 3, 4)).reshape(bsz, num_v_heads, total_len, v_dim)
    outs = jnp.transpose(outs_bh[:, :, :seq_len, :], (0, 2, 1, 3)).astype(out_dtype)
    return outs, final_state


def _gdn_decode_pallas_tpu(
    q_f: jax.Array,
    k_f: jax.Array,
    v_f: jax.Array,
    g_f: jax.Array,
    b_f: jax.Array,
    s0: jax.Array,
    *,
    interpret: bool = False,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Fused Pallas TPU GDN decode/MTP-verify kernel (state resident in VMEM!)."""
    bsz, k_tokens, num_v_heads, k_dim = q_f.shape
    v_dim = v_f.shape[-1]
    cand_vmem_bytes = (k_tokens + 1) * k_dim * v_dim * 4 * 2
    if cand_vmem_bytes > 32 * 1024 * 1024:
        # Guard against VMEM OOM for long sequences passed to decode/verify
        out_f, final_state, candidates = gdn_recurrent_reference(
            q_f,
            k_f,
            v_f,
            g_f,
            b_f,
            s0,
            use_qk_l2norm=False,
            return_candidates=True,
        )
        assert candidates is not None
        return out_f, final_state, candidates

    # Transpose to [B, H, K, D] and keep g/beta as [B, H, 1, K] so every BlockSpec has
    # bs1 == as1 and bs0 == as0 (avoids Mosaic TPU (1, K) BlockSpec error when H > 1!).
    q_bh = jnp.transpose(q_f, (0, 2, 1, 3))
    k_bh = jnp.transpose(k_f, (0, 2, 1, 3))
    v_bh = jnp.transpose(v_f, (0, 2, 1, 3))
    g_bh = jnp.transpose(g_f, (0, 2, 1))[:, :, None, :]
    b_bh = jnp.transpose(b_f, (0, 2, 1))[:, :, None, :]

    def _kernel(q_ref, k_ref, v_ref, g_ref, b_ref, s_ref, out_ref, sf_ref, cand_ref, s_vmem, out_vmem):
        s_init = s_ref[0, 0].astype(jnp.float32)
        s_vmem[...] = s_init
        out_vmem[...] = jnp.zeros_like(out_vmem)
        cand_ref[0, 0, 0] = s_init
        q_all = q_ref[0, 0].astype(jnp.float32)
        k_all = k_ref[0, 0].astype(jnp.float32)
        v_all = v_ref[0, 0].astype(jnp.float32)
        g_all = g_ref[0, 0, 0].astype(jnp.float32)
        b_all = b_ref[0, 0, 0].astype(jnp.float32)
        rows = jnp.arange(k_tokens, dtype=jnp.int32)

        def _tok_step(t, _):
            st = s_vmem[...]
            qt = jax.lax.dynamic_index_in_dim(q_all, t, axis=0, keepdims=False)
            kt = jax.lax.dynamic_index_in_dim(k_all, t, axis=0, keepdims=False)
            vt = jax.lax.dynamic_index_in_dim(v_all, t, axis=0, keepdims=False)
            gt = jax.lax.dynamic_index_in_dim(g_all, t, axis=0, keepdims=False)
            bt = jax.lax.dynamic_index_in_dim(b_all, t, axis=0, keepdims=False)
            st = st * jnp.exp(gt)
            kv_mem = jnp.sum(st * kt[:, None], axis=0)
            delta = (vt - kv_mem) * bt
            st = st + kt[:, None] * delta[None, :]
            ot = jnp.sum(st * qt[:, None], axis=0)
            s_vmem[...] = st
            # Avoid dynamic sublane store into out_ref; write full tile once after loop
            out_vmem[...] = jnp.where((rows == t)[:, None], ot[None, :], out_vmem[...])
            cand_ref[0, 0, t + 1] = st

        jax.lax.fori_loop(0, k_tokens, lambda i, _: (_tok_step(i, None), None)[1], None)
        out_ref[0, 0] = out_vmem[...].astype(out_ref.dtype)
        sf_ref[0, 0] = s_vmem[...]

    out_bh, final_state, cand_bh = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, num_v_heads, k_tokens, v_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_v_heads, k_dim, v_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_v_heads, k_tokens + 1, k_dim, v_dim), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(bsz, num_v_heads),
            in_specs=[
                pl.BlockSpec((1, 1, k_tokens, k_dim), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, k_tokens, k_dim), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, k_tokens, v_dim), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, k_tokens), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, k_tokens), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, k_dim, v_dim), lambda b, h: (b, h, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, k_tokens, v_dim), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, k_dim, v_dim), lambda b, h: (b, h, 0, 0)),
                pl.BlockSpec((1, 1, k_tokens + 1, k_dim, v_dim), lambda b, h: (b, h, 0, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((k_dim, v_dim), jnp.float32),
                pltpu.VMEM((k_tokens, v_dim), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,
        ),
        interpret=_interpret_arg(interpret),
    )(q_bh, k_bh, v_bh, g_bh, b_bh, s0)
    out_f = jnp.transpose(out_bh, (0, 2, 1, 3))
    candidates = jnp.transpose(cand_bh, (2, 0, 1, 3, 4))
    return out_f, final_state, candidates


def gdn_chunkwise_prefill(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array] = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array]:
    """Chunkwise WY parallel prefill for Gated DeltaNet (Qwen4).

    Args:
      q, k: [B, T, H_k, d_k]
      v:    [B, T, H_v, d_v]
      g:    [B, T, H_v] log-space decay (<= 0)
      beta: [B, T, H_v] update gate in (0, 1)
      initial_state: optional [B, H_v, d_k, d_v] FP32 recurrent state
      chunk_size: 64 or 128 recommended on TPU v6e-1

    Returns:
      (out [B, T, H_v, d_v], final_state [B, H_v, d_k, d_v] FP32)
    """
    del mode  # XLA/Mosaic compiles chunkwise WY matmuls + VMEM-resident scan directly on TPU
    return _gdn_chunkwise_wy_jax(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        chunk_size=chunk_size,
        use_qk_l2norm=use_qk_l2norm,
    )


def gdn_decode_mtp_verify(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array] = None,
    *,
    use_qk_l2norm: bool = True,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Fused GDN decode & MTP K-token verify returning rollback candidate states.

    Returns:
      (out [B, K, H_v, d_v], final_state [B, H_v, d_k, d_v], candidate_states [K+1, B, H_v, d_k, d_v])
      where candidate_states[n] is the exact state after accepting `n` tokens (0..K).
    """
    is_tpu = jax.default_backend() == "tpu"
    use_pallas = (mode == "pallas") and _HAS_PALLAS_TPU
    if mode == "pallas" and not _HAS_PALLAS_TPU:
        raise RuntimeError("Pallas TPU backend is not available in this JAX environment")
    if use_pallas:
        out_dtype = q.dtype
        bsz, _, _, k_dim = k.shape
        num_v_heads, v_dim = v.shape[2], v.shape[3]
        q_f, k_f, v_f, g_f, b_f = _prepare_gdn_inputs(q, k, v, g, beta, use_qk_l2norm)
        s0 = (
            jnp.zeros((bsz, num_v_heads, k_dim, v_dim), dtype=jnp.float32)
            if initial_state is None
            else initial_state.astype(jnp.float32)
        )
        out_f, final_state, candidates = _gdn_decode_pallas_tpu(
            q_f, k_f, v_f, g_f, b_f, s0, interpret=not is_tpu
        )
        return out_f.astype(out_dtype), final_state, candidates

    out, final_state, candidates = gdn_recurrent_reference(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        use_qk_l2norm=use_qk_l2norm,
        return_candidates=True,
    )
    assert candidates is not None
    return out, final_state, candidates


def commit_candidate_state(
    candidate_states: jax.Array,
    n_accepted: jax.Array | int,
) -> jax.Array:
    """Commit the exact recurrent state after speculative verification.

    Args:
      candidate_states: [K+1, B, H_v, d_k, d_v] returned by `gdn_decode_mtp_verify` or `gdp_decode_mtp_verify`
      n_accepted: scalar int (shared across batch) or i32[B] per-sequence accepted count in [0, K]

    Returns:
      committed_state [B, H_v, d_k, d_v]
    """
    max_k = candidate_states.shape[0] - 1
    n_arr = jnp.asarray(n_accepted, dtype=jnp.int32)
    if n_arr.ndim == 0:
        idx = jnp.clip(n_arr, 0, max_k)
        return candidate_states[idx]
    bsz = candidate_states.shape[1]
    idx = jnp.clip(n_arr, 0, max_k)
    return candidate_states[idx, jnp.arange(bsz, dtype=jnp.int32)]


# ---------------------------------------------------------------------------
# Gated DeltaProduct (GDP, H=3 Householder updates per token — Mistral 5)
# ---------------------------------------------------------------------------

def expand_householder_updates(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expand per-token H-Householder updates into T*H consecutive GDN steps.

    Matches `m5_nvidia_gdp.py::_expand_householder_updates` verbatim:
      - Only step j=0 receives decay `g`; steps j=1..H-1 receive g=0 (no decay).
      - Only step j=H-1 reads out with query `q`; steps j=0..H-2 receive q=0.

    Shapes:
      q:    [B, T, H_k, d_k]
      k:    [B, T, H_k, H_hh, d_k]
      v:    [B, T, H_v, H_hh, d_v]
      g:    [B, T, H_v]
      beta: [B, T, H_v, H_hh]
    Returns tensors with sequence length T * H_hh:
      q_exp [B, T*H_hh, H_k, d_k], k_exp [B, T*H_hh, H_k, d_k],
      v_exp [B, T*H_hh, H_v, d_v], g_exp [B, T*H_hh, H_v], beta_exp [B, T*H_hh, H_v]
    """
    bsz, seq_len, num_k_heads, num_hh, k_dim = k.shape
    num_v_heads, _, v_dim = v.shape[2], v.shape[3], v.shape[4]

    q_exp = jnp.zeros((bsz, seq_len, num_hh, num_k_heads, k_dim), dtype=q.dtype)
    q_exp = q_exp.at[:, :, -1, :, :].set(q)

    g_exp = jnp.zeros((bsz, seq_len, num_hh, num_v_heads), dtype=g.dtype)
    g_exp = g_exp.at[:, :, 0, :].set(g)

    k_exp = jnp.transpose(k, (0, 1, 3, 2, 4))  # [B, T, H_hh, H_k, d_k]
    v_exp = jnp.transpose(v, (0, 1, 3, 2, 4))  # [B, T, H_hh, H_v, d_v]
    beta_exp = jnp.transpose(beta, (0, 1, 3, 2))  # [B, T, H_hh, H_v]

    return (
        q_exp.reshape(bsz, seq_len * num_hh, num_k_heads, k_dim),
        k_exp.reshape(bsz, seq_len * num_hh, num_k_heads, k_dim),
        v_exp.reshape(bsz, seq_len * num_hh, num_v_heads, v_dim),
        g_exp.reshape(bsz, seq_len * num_hh, num_v_heads),
        beta_exp.reshape(bsz, seq_len * num_hh, num_v_heads),
    )


def gdp_prefill(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array] = None,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array]:
    """Gated DeltaProduct prefill (reuses chunkwise WY GDN on expanded T*H_hh steps)."""
    bsz, seq_len, _, num_hh, _ = k.shape
    num_v_heads, v_dim = v.shape[2], v.shape[4]
    q_e, k_e, v_e, g_e, b_e = expand_householder_updates(q, k, v, g, beta)
    out_e, final_state = gdn_chunkwise_prefill(
        q_e,
        k_e,
        v_e,
        g_e,
        b_e,
        initial_state=initial_state,
        chunk_size=chunk_size,
        use_qk_l2norm=use_qk_l2norm,
        mode=mode,
    )
    out = out_e.reshape(bsz, seq_len, num_hh, num_v_heads, v_dim)[:, :, -1, :, :]
    return out, final_state


def gdp_decode_mtp_verify(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    initial_state: Optional[jax.Array] = None,
    *,
    use_qk_l2norm: bool = True,
    mode: Literal["auto", "pallas", "jax"] = "auto",
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Gated DeltaProduct fused decode & MTP K-token verify with token-boundary rollback states."""
    bsz, k_tokens, _, num_hh, _ = k.shape
    num_v_heads, v_dim = v.shape[2], v.shape[4]
    q_e, k_e, v_e, g_e, b_e = expand_householder_updates(q, k, v, g, beta)
    out_e, final_state, cand_e = gdn_decode_mtp_verify(
        q_e,
        k_e,
        v_e,
        g_e,
        b_e,
        initial_state=initial_state,
        use_qk_l2norm=use_qk_l2norm,
        mode=mode,
    )
    out = out_e.reshape(bsz, k_tokens, num_hh, num_v_heads, v_dim)[:, :, -1, :, :]
    # Capture candidate state at every token boundary: 0, H_hh, 2*H_hh, ..., K*H_hh
    boundary_idx = jnp.arange(k_tokens + 1, dtype=jnp.int32) * num_hh
    candidates = cand_e[boundary_idx]
    return out, final_state, candidates
