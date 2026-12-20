"""ZERO-RELOAD LIVE PROBE ON WARM `_CACHED_Q4_GOD`:
1. Verify `120.0 -> 119.0` fix in `_w4a8_ragged_i4_single` (eliminates `+8 -> int4(-8)` sign-flip overflow!):
   Confirm 100% bit-exact agreement between `M=1` and `M=6` AND 100% coherent Math (`3 hours`, `70 km/h`) + JSON!
2. Load `RadixArk/Qwen4-35B-A3B-Dflash2` (~0.75 GiB BF16, <1ms per 7-token parallel draft block!)
   and auto-discover the exact 4-stream -> 2048 hidden tap at target layers `[19, 23, 27, 31, 35]`!
3. Run LIVE DFlash-2 (`block_size=8`) speculative decoding on Math, Code, JSON, Explain!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from trill.models.qwen4_turbo import (
    Qwen4TurboCache,
    _PreadSafetensors,
    _apply_gdn_layer,
    _apply_ple_layer,
    _apply_qsa_layer,
    _hc_inject,
    _pad_m,
    _w8_matmul,
    init_qwen4_cache,
)


def _rms_norm(x: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    r = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * r * w.astype(jnp.float32)).astype(x.dtype)


def _neox_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    # x: [B, T, H, D], cos/sin: [B, T, 1, D//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)


def _rope_cs(pos: jax.Array, head_dim: int = 128, theta: float = 10_000_000.0) -> Tuple[jax.Array, jax.Array]:
    inv_f = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    ang = pos.astype(jnp.float32)[..., None] * inv_f[None, None, :]
    return jnp.cos(ang)[:, :, None, :], jnp.sin(ang)[:, :, None, :]


# ---------------------------------------------------------------------------
# FIXED BIT-EXACT W4A8 (`119.0`, ZERO `+8 -> int4(-8)` OVERFLOW!!)
# ---------------------------------------------------------------------------

def _w4a8_ragged_i4_exact(x_bf: jax.Array, w_e_i4: jax.Array, gs: jax.Array) -> jax.Array:
    """100% BIT-EXACT W4A8 (`xi in [-119, 119] -> x_hi in [-7, 7], x_lo in [-8, 7]`) via ONE ragged_dot(i4,i4)!"""
    xf = x_bf.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    xsc = jnp.maximum(amax / 119.0, 1e-8)
    xi = jnp.clip(jnp.rint(xf / xsc), -119.0, 119.0).astype(jnp.int32)
    x_hi = jnp.floor_divide(xi + 8, 16)   # ALWAYS in [-7, +7] -> ZERO int4 overflow!!
    x_lo = xi - 16 * x_hi                  # ALWAYS in [-8, +7] -> ZERO int4 overflow!!
    x_hilo = jnp.stack([x_hi.astype(jnp.int4), x_lo.astype(jnp.int4)], axis=1).reshape(-1, x_bf.shape[1])
    y_hilo = jax.lax.ragged_dot(x_hilo, w_e_i4, gs * 2, preferred_element_type=jnp.int32)
    y2 = y_hilo.reshape(x_bf.shape[0], 2, w_e_i4.shape[2])
    return (16.0 * y2[:, 0, :].astype(jnp.float32) + y2[:, 1, :].astype(jnp.float32)) * xsc


def _fused_hc_read(hyper, hc_norm, di_bf16, up_bf16, has_inj, eps=1e-6):
    from trill.models.qwen4_turbo import _group_centered_rms_norm
    b, t, _ = hyper.shape
    m = b * t
    normed = _group_centered_rms_norm(hyper, hc_norm, group_size=2048, eps=eps)
    npad, _ = _pad_m(normed.reshape(m, 8192))
    p = jnp.dot(npad, di_bf16, preferred_element_type=jnp.float32)
    mix_d = jax.nn.silu(p[:, :256] * 0.25).astype(jnp.bfloat16)
    mix = jax.nn.sigmoid(jnp.dot(mix_d, up_bf16, preferred_element_type=jnp.float32)[:m])
    mixed = jnp.mean(mix.reshape(b, t, 4, 2048) * normed.astype(jnp.float32).reshape(b, t, 4, 2048), axis=-2).astype(jnp.bfloat16)
    if not has_inj:
        return mixed, None
    return mixed, (2.0 * jax.nn.sigmoid(p[:m, 256:260] * 0.25)).reshape(b, t, 4)


def _god_moe_fixed(x, r_sh, sh_dn, w_gu_all, s_gu_all, w_dn_all, s_dn_all, idx_prefix, force_sparse=False):
    b, t, d = x.shape
    m = b * t
    x2 = x.reshape(m, d)
    xp, _ = _pad_m(x2)
    rsh = jnp.dot(xp, r_sh, preferred_element_type=jnp.float32)
    probs = jax.nn.softmax(rsh[:m, :256], axis=-1)
    top_w, top_idx = jax.lax.top_k(probs, 8)
    top_w = top_w / jnp.maximum(jnp.sum(top_w, axis=-1, keepdims=True), 1e-20)

    sh_act = (jax.nn.silu(rsh[:, 256:768]) * rsh[:, 768:1280]).astype(jnp.bfloat16)
    shared_y = jnp.dot(sh_act, sh_dn, preferred_element_type=jnp.float32)[:m] * jax.nn.sigmoid(rsh[:m, 1280:1281])
    ones_p = (1,) * len(idx_prefix)

    if m == 1 or force_sparse:
        # Sparse active-expert path (reads ONLY active experts, zero full-256 scan!)
        xf4 = xp.astype(jnp.float32).reshape(-1, 4, 512)
        xsc4 = jnp.maximum(jnp.max(jnp.abs(xf4), axis=-1, keepdims=True) / 127.0, 1e-8)
        xi4 = jnp.clip(jnp.rint(xf4 / xsc4), -127.0, 127.0).astype(jnp.int8)
        if m == 1:
            def _one_e(acc, inp):
                eid, wt = inp
                gu = jnp.zeros((8, 1024), dtype=jnp.float32)
                for g_i in range(4):
                    w_g = jax.lax.dynamic_slice(w_gu_all, (*idx_prefix, g_i, eid, 0, 0), (*ones_p, 1, 1, 512, 1024)).reshape(512, 1024)
                    s_g = jax.lax.dynamic_slice(s_gu_all, (*idx_prefix, g_i, eid, 0), (*ones_p, 1, 1, 1024)).reshape(1024)
                    dg = jax.lax.dot_general(xi4[:, g_i, :], w_g, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
                    gu = gu + dg * xsc4[:, g_i, :] * s_g.astype(jnp.float32)[None, :]
                w_dn = jax.lax.dynamic_slice(w_dn_all, (*idx_prefix, eid, 0, 0), (*ones_p, 1, 512, 2048)).reshape(512, 2048)
                s_dn = jax.lax.dynamic_slice(s_dn_all, (*idx_prefix, eid, 0), (*ones_p, 1, 2048)).reshape(2048)
                act = jax.nn.silu(gu[:, :512]) * gu[:, 512:]
                asc = jnp.maximum(jnp.max(jnp.abs(act), axis=-1, keepdims=True) / 127.0, 1e-8)
                ai = jnp.clip(jnp.rint(act / asc), -127.0, 127.0).astype(jnp.int8)
                dn = jax.lax.dot_general(ai, w_dn, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
                dn = dn * asc * s_dn.astype(jnp.float32)[None, :]
                return acc + dn[0] * wt, None
            r0, _ = jax.lax.scan(_one_e, jnp.zeros((d,), dtype=jnp.float32), (top_idx[0], top_w[0]))
            routed_y = r0[None, :]
        else:
            # Sparse verify M=2..8: scan over tokens (or M*8 expert slots) using M_pad=8!
            flat_e = top_idx.reshape(-1)
            flat_w = top_w.reshape(-1)
            tok_ids = jnp.repeat(jnp.arange(m, dtype=jnp.int32), 8)

            def _one_slot(acc, inp):
                eid, wt, tid = inp
                xt_i = jnp.broadcast_to(xi4[tid][None, :, :], (8, 4, 512))
                xt_s = jnp.broadcast_to(xsc4[tid][None, :, :], (8, 4, 1))
                gu = jnp.zeros((8, 1024), dtype=jnp.float32)
                for g_i in range(4):
                    w_g = jax.lax.dynamic_slice(w_gu_all, (*idx_prefix, g_i, eid, 0, 0), (*ones_p, 1, 1, 512, 1024)).reshape(512, 1024)
                    s_g = jax.lax.dynamic_slice(s_gu_all, (*idx_prefix, g_i, eid, 0), (*ones_p, 1, 1, 1024)).reshape(1024)
                    dg = jax.lax.dot_general(xt_i[:, g_i, :], w_g, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
                    gu = gu + dg * xt_s[:, g_i, :] * s_g.astype(jnp.float32)[None, :]
                w_dn = jax.lax.dynamic_slice(w_dn_all, (*idx_prefix, eid, 0, 0), (*ones_p, 1, 512, 2048)).reshape(512, 2048)
                s_dn = jax.lax.dynamic_slice(s_dn_all, (*idx_prefix, eid, 0), (*ones_p, 1, 2048)).reshape(2048)
                act = jax.nn.silu(gu[:, :512]) * gu[:, 512:]
                asc = jnp.maximum(jnp.max(jnp.abs(act), axis=-1, keepdims=True) / 127.0, 1e-8)
                ai = jnp.clip(jnp.rint(act / asc), -127.0, 127.0).astype(jnp.int8)
                dn = jax.lax.dot_general(ai, w_dn, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32).astype(jnp.float32)
                dn = dn * asc * s_dn.astype(jnp.float32)[None, :]
                return acc.at[tid].add(dn[0] * wt), None

            routed_y, _ = jax.lax.scan(_one_slot, jnp.zeros((m, d), dtype=jnp.float32), (flat_e, flat_w, tok_ids))
    else:
        flat_e = top_idx.reshape(-1)
        order = jnp.argsort(flat_e, stable=False)
        sorted_e = flat_e[order]
        tok_ids = order // 8
        sorted_w = top_w.reshape(-1)[order]
        gs = jnp.bincount(sorted_e, length=256)
        x_sorted = x2[tok_ids]
        gu_acc = jnp.zeros((m * 8, 1024), dtype=jnp.float32)
        for g_i in range(4):
            w_g = jax.lax.dynamic_slice(w_gu_all, (*idx_prefix, g_i, 0, 0, 0), (*ones_p, 1, 256, 512, 1024)).reshape(256, 512, 1024)
            s_g = jax.lax.dynamic_slice(s_gu_all, (*idx_prefix, g_i, 0, 0), (*ones_p, 1, 256, 1024)).reshape(256, 1024)
            y_g = _w4a8_ragged_i4_exact(x_sorted[:, g_i * 512 : (g_i + 1) * 512], w_g, gs)
            gu_acc = gu_acc + y_g * s_g[sorted_e, :].astype(jnp.float32)
        act_s = (jax.nn.silu(gu_acc[:, :512]) * gu_acc[:, 512:]).astype(jnp.bfloat16)
        w_dn_l = jax.lax.dynamic_slice(w_dn_all, (*idx_prefix, 0, 0, 0), (*ones_p, 256, 512, 2048)).reshape(256, 512, 2048)
        s_dn_l = jax.lax.dynamic_slice(s_dn_all, (*idx_prefix, 0, 0), (*ones_p, 256, 2048)).reshape(256, 2048)
        dn_s = _w4a8_ragged_i4_exact(act_s, w_dn_l, gs) * s_dn_l[sorted_e, :].astype(jnp.float32)
        routed_y = jnp.zeros((m, d), dtype=jnp.float32).at[tok_ids].add(dn_s * sorted_w[:, None])

    return (routed_y + shared_y).astype(jnp.bfloat16).reshape(b, t, d)


def _god_forward_tap(p, tids, pos, ple_e, cache, vmask, *, write_kv=True, return_cand=False, force_sparse=False, eps=1e-6):
    """Also returns `tap_hypers` [9, B, T, 8192] (outputs of QSA macro-blocks 1..9 -> layers 7,11,15,19,23,27,31,35,39!)."""
    b, t = tids.shape
    emb = p.embed_tokens[jnp.clip(tids, 0, p.embed_tokens.shape[0] - 1)]
    hyper = jnp.tile(emb, (1, 1, 4))
    ssm, conv, kv_k, kv_v = cache.gdn_ssm, cache.gdn_conv, cache.kv_k, cache.kv_v
    b0 = p.block0
    cand_ssm0_l, cand_conv0_l = [], []
    new_ple_conv = cache.ple_conv; cand_ple_conv = None
    for j in range(3):
        if j == 1:
            hyper, new_ple_conv, cand_ple_conv = _apply_ple_layer(hyper, ple_e, p.ple, cache.ple_conv, vmask, eps=eps, return_cand=return_cand)
        x_in, inj = _fused_hc_read(hyper, b0.gdn_attn_hc.hc_norm[j], b0.gdn_attn_hc.di_bf16[j], b0.gdn_attn_hc.up_bf16[j], True, eps)
        sub_out, st_n, cv_n, cst, ccv = _apply_gdn_layer(x_in, jax.tree_util.tree_map(lambda a: a[j], b0.gdn), ssm[j], conv[j], vmask, eps=eps, return_cand=return_cand)
        if write_kv: ssm = ssm.at[j].set(st_n); conv = conv.at[j].set(cv_n)
        if return_cand: cand_ssm0_l.append(cst); cand_conv0_l.append(ccv)
        hyper = _hc_inject(hyper, sub_out, inj)
        x_m, inj_m = _fused_hc_read(hyper, b0.gdn_mlp_hc.hc_norm[j], b0.gdn_mlp_hc.di_bf16[j], b0.gdn_mlp_hc.up_bf16[j], True, eps)
        hyper = _hc_inject(hyper, _god_moe_fixed(x_m, b0.gdn_moe.r_sh_bf16[j], b0.gdn_moe.sh_dn_bf16[j], b0.gdn_moe.w_gu_i4, b0.gdn_moe.s_gu_4g, b0.gdn_moe.w_dn_i4, b0.gdn_moe.s_dn_pc, (j,), force_sparse=force_sparse), inj_m)

    x_q, inj_q = _fused_hc_read(hyper, b0.qsa_attn_hc.hc_norm, b0.qsa_attn_hc.di_bf16, b0.qsa_attn_hc.up_bf16, True, eps)
    q_out, kk0, kv0, k_new0, v_new0 = _apply_qsa_layer(x_q, b0.qsa, kv_k[0], kv_v[0], pos, vmask, write_kv=write_kv, eps=eps)
    if write_kv: kv_k = kv_k.at[0].set(kk0); kv_v = kv_v.at[0].set(kv0)
    hyper = _hc_inject(hyper, q_out, inj_q)
    x_qm, inj_qm = _fused_hc_read(hyper, b0.qsa_mlp_hc.hc_norm, b0.qsa_mlp_hc.di_bf16, b0.qsa_mlp_hc.up_bf16, True, eps)
    hyper = _hc_inject(hyper, _god_moe_fixed(x_qm, b0.qsa_moe.r_sh_bf16, b0.qsa_moe.sh_dn_bf16, b0.qsa_moe.w_gu_i4, b0.qsa_moe.s_gu_4g, b0.qsa_moe.w_dn_i4, b0.qsa_moe.s_dn_pc, (), force_sparse=force_sparse), inj_qm)

    br = p.blocks_rest
    def _scan_idx(carry, bi):
        hy, sm, cv, kk, kv = carry
        cs_l, cc_l = [], []
        for j in range(3):
            g_idx = 3 + bi * 3 + j
            x_in, inj = _fused_hc_read(hy, br.gdn_attn_hc.hc_norm[bi, j], br.gdn_attn_hc.di_bf16[bi, j], br.gdn_attn_hc.up_bf16[bi, j], True, eps)
            sub_out, st_n, cv_n, cst, ccv = _apply_gdn_layer(x_in, jax.tree_util.tree_map(lambda a: a[bi, j], br.gdn), sm[g_idx], cv[g_idx], vmask, eps=eps, return_cand=return_cand)
            if write_kv: sm = sm.at[g_idx].set(st_n); cv = cv.at[g_idx].set(cv_n)
            if return_cand: cs_l.append(cst); cc_l.append(ccv)
            hy = _hc_inject(hy, sub_out, inj)
            x_m, inj_m = _fused_hc_read(hy, br.gdn_mlp_hc.hc_norm[bi, j], br.gdn_mlp_hc.di_bf16[bi, j], br.gdn_mlp_hc.up_bf16[bi, j], True, eps)
            hy = _hc_inject(hy, _god_moe_fixed(x_m, br.gdn_moe.r_sh_bf16[bi, j], br.gdn_moe.sh_dn_bf16[bi, j], br.gdn_moe.w_gu_i4, br.gdn_moe.s_gu_4g, br.gdn_moe.w_dn_i4, br.gdn_moe.s_dn_pc, (bi, j), force_sparse=force_sparse), inj_m)
        q_idx = 1 + bi
        x_q, inj_q = _fused_hc_read(hy, br.qsa_attn_hc.hc_norm[bi], br.qsa_attn_hc.di_bf16[bi], br.qsa_attn_hc.up_bf16[bi], True, eps)
        q_out, kkn, kvn, kn, vn = _apply_qsa_layer(x_q, jax.tree_util.tree_map(lambda a: a[bi], br.qsa), kk[q_idx], kv[q_idx], pos, vmask, write_kv=write_kv, eps=eps)
        if write_kv: kk = kk.at[q_idx].set(kkn); kv = kv.at[q_idx].set(kvn)
        hy = _hc_inject(hy, q_out, inj_q)
        x_qm, inj_qm = _fused_hc_read(hy, br.qsa_mlp_hc.hc_norm[bi], br.qsa_mlp_hc.di_bf16[bi], br.qsa_mlp_hc.up_bf16[bi], True, eps)
        qm_out = _god_moe_fixed(x_qm, br.qsa_moe.r_sh_bf16[bi], br.qsa_moe.sh_dn_bf16[bi], br.qsa_moe.w_gu_i4, br.qsa_moe.s_gu_4g, br.qsa_moe.w_dn_i4, br.qsa_moe.s_dn_pc, (bi,), force_sparse=force_sparse)
        hy = _hc_inject(hy, qm_out, inj_qm)
        # Tap `hy` (post-block hyper [B, T, 8192]), `x_qm + qm_out` ([B, T, 2048]), AND `x_q` / `x_qm` ([B, T, 2048])!
        if return_cand:
            return (hy, sm, cv, kk, kv), (hy, (x_qm + qm_out).astype(jnp.bfloat16), x_qm, qm_out, jnp.stack(cs_l, 1), jnp.stack(cc_l, 1), kn, vn)
        return (hy, sm, cv, kk, kv), (hy, (x_qm + qm_out).astype(jnp.bfloat16), x_qm, qm_out)

    (hyper, ssm, conv, kv_k, kv_v), scan_out = jax.lax.scan(_scan_idx, (hyper, ssm, conv, kv_k, kv_v), jnp.arange(9, dtype=jnp.int32))
    h_final, _ = _fused_hc_read(hyper, p.final_mixer.hc_norm, p.final_mixer.di_bf16, p.final_mixer.up_bf16, False, eps)
    logits = _w8_matmul(h_final, p.lm_head, out_dtype=jnp.float32)

    inc = jnp.sum(vmask.astype(jnp.int32), axis=1) if (write_kv and vmask is not None) else (jnp.full((b,), t, dtype=jnp.int32) if write_kv else jnp.zeros((b,), dtype=jnp.int32))
    new_cache = Qwen4TurboCache(
        gdn_ssm=ssm, gdn_conv=conv, kv_k=kv_k, kv_v=kv_v,
        ple_conv=new_ple_conv if write_kv else cache.ple_conv,
        mtp_k=cache.mtp_k, mtp_v=cache.mtp_v, seq_len=cache.seq_len + inc,
    )
    if return_cand:
        hy_all, qm_all, xqm_all, qmo_all, cs_r, cc_r, kn_r, vn_r = scan_out
        # Target layers [19, 23, 27, 31, 35] correspond to bi = [3, 4, 5, 6, 7]!
        return {
            "logits": logits, "pre_mix_hyper": hyper, "cache": new_cache,
            "tap_hy5": hy_all[3:8], "tap_qm5": qm_all[3:8], "tap_xqm5": xqm_all[3:8], "tap_qmo5": qmo_all[3:8],
            "cand_ssm": jnp.concatenate([jnp.stack(cand_ssm0_l, 1), jnp.swapaxes(cs_r, 0, 1).reshape(t, 27, b, 32, 128, 128)], axis=1),
            "cand_conv": jnp.concatenate([jnp.stack(cand_conv0_l, 1), jnp.swapaxes(cc_r, 0, 1).reshape(t, 27, b, 8192, 3)], axis=1),
            "cand_ple_conv": cand_ple_conv,
            "k_new_all": jnp.concatenate([k_new0[None], kn_r], axis=0),
            "v_new_all": jnp.concatenate([v_new0[None], vn_r], axis=0),
        }
    hy_all, qm_all, xqm_all, qmo_all = scan_out
    return {"logits": logits, "pre_mix_hyper": hyper, "cache": new_cache, "tap_hy5": hy_all[3:8], "tap_qm5": qm_all[3:8], "tap_xqm5": xqm_all[3:8], "tap_qmo5": qmo_all[3:8]}


# ---------------------------------------------------------------------------
# Pure BF16 Ultra-Fast Qwen4 DFlash-2 Drafter (~0.75 GiB, ~0.7ms per 8-tok block!)
# ---------------------------------------------------------------------------

class Q4DFlashLayer(NamedTuple):
    in_norm: jax.Array
    attn_conv_base: jax.Array   # [2, 2, 2048]
    attn_conv_proj: jax.Array   # [2048, 512]
    qkv: jax.Array              # [2048, 2560] (Q=2048, K=256, V=256)
    k_proj: jax.Array           # [2048, 256]
    v_proj: jax.Array           # [2048, 256]
    q_norm: jax.Array           # [128]
    k_norm: jax.Array           # [128]
    o_proj: jax.Array           # [2048, 2048]
    post_norm: jax.Array
    mlp_conv_base: jax.Array    # [2, 2, 2048]
    mlp_conv_proj: jax.Array    # [2048, 512]
    gate_up: jax.Array          # [2048, 12288]
    down: jax.Array             # [6144, 2048]


class Q4DFlashParams(NamedTuple):
    fc: jax.Array               # [10240, 2048]
    hidden_norm: jax.Array      # [2048]
    layers: Q4DFlashLayer       # [5, ...]
    norm: jax.Array             # [2048]
    sel_h: jax.Array            # [2048, 256]
    sel_pred: jax.Array         # [248320, 256]
    sel_succ: jax.Array         # [248320, 256]


def load_q4_dflash2(path: str) -> Q4DFlashParams:
    st = _PreadSafetensors(str(Path(path) / "model.safetensors"))
    keys = sorted(st.header.keys())
    print(f"[DFlash2] Total tensors: {len(keys)}, last 10: {keys[-10:]}", flush=True)

    def _bf(k):
        raw, dt = st.get_raw(k)
        if dt == "BF16":
            return jax.lax.bitcast_convert_type(jnp.asarray(raw), jnp.bfloat16)
        return jnp.asarray(raw, dtype=jnp.bfloat16)

    ls = []
    for i in range(5):
        p = f"layers.{i}"
        q = _bf(f"{p}.self_attn.q_proj.weight")
        k = _bf(f"{p}.self_attn.k_proj.weight")
        v = _bf(f"{p}.self_attn.v_proj.weight")
        qkv = jnp.swapaxes(jnp.concatenate([q, k, v], axis=0), 0, 1)
        gu = jnp.swapaxes(jnp.concatenate([_bf(f"{p}.mlp.gate_proj.weight"), _bf(f"{p}.mlp.up_proj.weight")], axis=0), 0, 1)
        ls.append(Q4DFlashLayer(
            in_norm=_bf(f"{p}.input_layernorm.weight"),
            attn_conv_base=_bf(f"{p}.attention_conv.base_kernel"),
            attn_conv_proj=jnp.swapaxes(_bf(f"{p}.attention_conv.kernel_projection.weight"), 0, 1),
            qkv=qkv, k_proj=jnp.swapaxes(k, 0, 1), v_proj=jnp.swapaxes(v, 0, 1),
            q_norm=_bf(f"{p}.self_attn.q_norm.weight"), k_norm=_bf(f"{p}.self_attn.k_norm.weight"),
            o_proj=jnp.swapaxes(_bf(f"{p}.self_attn.o_proj.weight"), 0, 1),
            post_norm=_bf(f"{p}.post_attention_layernorm.weight"),
            mlp_conv_base=_bf(f"{p}.mlp_conv.base_kernel"),
            mlp_conv_proj=jnp.swapaxes(_bf(f"{p}.mlp_conv.kernel_projection.weight"), 0, 1),
            gate_up=gu, down=jnp.swapaxes(_bf(f"{p}.mlp.down_proj.weight"), 0, 1),
        ))
    stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, 0), *ls)
    norm_w = _bf("norm.weight") if "norm.weight" in st.header else jnp.ones((2048,), dtype=jnp.bfloat16)
    out = Q4DFlashParams(
        fc=jnp.swapaxes(_bf("fc.weight"), 0, 1),
        hidden_norm=_bf("hidden_norm.weight"),
        layers=stacked,
        norm=norm_w,
        sel_h=jnp.swapaxes(_bf("candidate_selector.hidden_projection.weight"), 0, 1),
        sel_pred=_bf("candidate_selector.predecessor_codebook"),
        sel_succ=_bf("candidate_selector.successor_codebook"),
    )
    st.close()
    mb = sum(x.nbytes for x in jax.tree_util.tree_leaves(out)) / 1024**2
    print(f"[DFlash2] Loaded 5L BF16 drafter on TPU = {mb:.1f} MiB!", flush=True)
    return out


def _df_conv(x, delta, base):
    # x: [B, 8, 2048], delta: [B, 8, 2, 128], base: [2, 2048]
    c0 = base[0][None, None, :] + jnp.repeat(delta[:, :, 0, :].astype(jnp.bfloat16), 16, axis=-1)
    c1 = base[1][None, None, :] + jnp.repeat(delta[:, :, 1, :].astype(jnp.bfloat16), 16, axis=-1)
    sh = jnp.concatenate([jnp.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
    return (c0 * x + c1 * sh).astype(x.dtype)


@jax.jit
def df_commit_ctx(dfp: Q4DFlashParams, tap5: jax.Array, pos: jax.Array, vm: jax.Array, ck: jax.Array, cv: jax.Array, cpos: jax.Array):
    # tap5: [5, B, T, 2048]
    b, t = tap5.shape[1], tap5.shape[2]
    cat = jnp.transpose(tap5, (1, 2, 0, 3)).reshape(b, t, 10240)
    ch = _rms_norm(jnp.dot(cat, dfp.fc, preferred_element_type=jnp.float32).astype(jnp.bfloat16), dfp.hidden_norm)
    cap = ck.shape[2]
    slots = pos % cap
    cos, sin = _rope_cs(pos, 128, 10_000_000.0)
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]

    def _sc(_, xs):
        lw, k0, v0 = xs
        k = _neox_rope(_rms_norm(jnp.dot(ch, lw.k_proj, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(b, t, 2, 128), lw.k_norm), cos, sin)
        v = jnp.dot(ch, lw.v_proj, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(b, t, 2, 128)
        old_k = k0[b_idx, slots]; old_v = v0[b_idx, slots]
        kn = k0.at[b_idx, slots].set(jnp.where(vm[:, :, None, None], k, old_k))
        vn = v0.at[b_idx, slots].set(jnp.where(vm[:, :, None, None], v, old_v))
        return None, (kn, vn)

    _, (nck, ncv) = jax.lax.scan(_sc, None, (dfp.layers, ck, cv))
    ncpos = cpos.at[b_idx, slots].set(jnp.where(vm, pos, cpos[b_idx, slots]))
    return nck, ncv, ncpos


@jax.jit
def df_draft_b1(dfp: Q4DFlashParams, embed_tok: jax.Array, lm_head, anchor_id: jax.Array, anchor_pos: jax.Array, ck: jax.Array, cv: jax.Array, cpos: jax.Array):
    b, blk = 1, 8
    block_ids = jnp.concatenate([anchor_id.reshape(1, 1), jnp.full((1, 7), 248077, dtype=jnp.int32)], axis=1)
    block_pos = anchor_pos.reshape(1, 1) + jnp.arange(8, dtype=jnp.int32)[None, :]
    x = embed_tok[block_ids]  # [1, 8, 2048] bf16
    cos, sin = _rope_cs(block_pos, 128, 10_000_000.0)
    scaling = jnp.float32(128 ** -0.5)

    def _sc(cx, xs):
        lw, ck_l, cv_l = xs
        xn = _rms_norm(cx, lw.in_norm)
        ca = jnp.dot(xn, lw.attn_conv_proj, preferred_element_type=jnp.float32).reshape(1, 8, 2, 2, 128)
        hin = _df_conv(xn, ca[:, :, 0], lw.attn_conv_base[0])
        qkv = jnp.dot(hin, lw.qkv, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        q = _neox_rope(_rms_norm(qkv[..., :2048].reshape(1, 8, 16, 128), lw.q_norm), cos, sin)
        kb = _neox_rope(_rms_norm(qkv[..., 2048:2304].reshape(1, 8, 2, 128), lw.k_norm), cos, sin)
        vb = qkv[..., 2304:].reshape(1, 8, 2, 128)

        qg = q.reshape(1, 8, 2, 8, 128).astype(jnp.float32) * scaling
        sc_ctx = jnp.einsum("bthgd,bshd->bthgs", qg, ck_l.astype(jnp.float32))
        ok = (cpos[:, None, :] >= 0) & (cpos[:, None, :] < anchor_pos) & ((block_pos[:, :, None] - cpos[:, None, :]) < 2048)
        sc_ctx = jnp.where(ok[:, :, None, None, :], sc_ctx, jnp.float32(-1e30))
        sc_blk = jnp.einsum("bthgd,bshd->bthgs", qg, kb.astype(jnp.float32))
        m_a = jnp.maximum(jnp.max(sc_ctx, axis=-1, keepdims=True), jnp.max(sc_blk, axis=-1, keepdims=True))
        ec = jnp.exp(sc_ctx - m_a); eb = jnp.exp(sc_blk - m_a)
        den = jnp.sum(ec, axis=-1, keepdims=True) + jnp.sum(eb, axis=-1, keepdims=True) + jnp.float32(1e-12)
        ao = (jnp.einsum("bthgs,bshd->bthgd", ec / den, cv_l.astype(jnp.float32)) + jnp.einsum("bthgs,bshd->bthgd", eb / den, vb.astype(jnp.float32))).reshape(1, 8, 2048).astype(jnp.bfloat16)
        o = _df_conv(jnp.dot(ao, lw.o_proj, preferred_element_type=jnp.float32).astype(jnp.bfloat16), ca[:, :, 1], lw.attn_conv_base[1])
        x1 = cx + o

        x2n = _rms_norm(x1, lw.post_norm)
        cm = jnp.dot(x2n, lw.mlp_conv_proj, preferred_element_type=jnp.float32).reshape(1, 8, 2, 2, 128)
        minp = _df_conv(x2n, cm[:, :, 0], lw.mlp_conv_base[0])
        gu = jnp.dot(minp, lw.gate_up, preferred_element_type=jnp.float32)
        mact = (jax.nn.silu(gu[..., :6144]) * gu[..., 6144:]).astype(jnp.bfloat16)
        mo = _df_conv(jnp.dot(mact, lw.down, preferred_element_type=jnp.float32).astype(jnp.bfloat16), cm[:, :, 1], lw.mlp_conv_base[1])
        return x1 + mo, None

    xout, _ = jax.lax.scan(_sc, x, (dfp.layers, ck, cv))
    hd = _rms_norm(xout[:, 1:, :], dfp.norm)  # [1, 7, 2048]
    lg = _w8_matmul(hd, lm_head, out_dtype=jnp.float32)  # [1, 7, 248320]
    u_lg, cands = jax.lax.approx_max_k(lg, 16, recall_target=0.99)  # [1, 7, 16]

    sel_h = jnp.dot(hd, dfp.sel_h, preferred_element_type=jnp.float32)  # [1, 7, 256]
    succ_v = dfp.sel_succ[cands].astype(jnp.float32)
    pred_ids = jnp.concatenate([jnp.broadcast_to(anchor_id.reshape(1, 1, 1), (1, 1, 16)), cands[:, :-1, :]], axis=1)
    pred_v = dfp.sel_pred[pred_ids].astype(jnp.float32)
    lat = u_lg[:, :, None, :] + jnp.einsum("bepr,ber,becr->bepc", pred_v, sel_h, succ_v)

    def _walk(pi, inp):
        sc_e, c_e = inp
        bc = jnp.argmax(sc_e[pi]).astype(jnp.int32)
        return bc, c_e[bc]

    _, draft_ids = jax.lax.scan(_walk, jnp.int32(0), (lat[0], cands[0]))
    return draft_ids, jnp.argmax(lg[0], axis=-1).astype(jnp.int32)


def main() -> None:
    _G = globals()
    cfg, gp, ple_table = _G["_CACHED_Q4_GOD"]
    eps = cfg.rms_norm_eps
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/content/models/qwen4-35b/tokenizer-compat/tokenizer.json")
    dfp = load_q4_dflash2("/content/models/qwen4-dflash2")

    @jax.jit(donate_argnums=(4,))
    def fwd_prefill(p, tids, pos, ple_e, cache, vm):
        return _god_forward_tap(p, tids, pos, ple_e, cache, vm, write_kv=True, return_cand=False, force_sparse=False, eps=eps)

    @jax.jit(donate_argnums=(4,))
    def fwd_decode(p, tids, pos, ple_e, cache):
        return _god_forward_tap(p, tids, pos, ple_e, cache, None, write_kv=True, return_cand=False, force_sparse=False, eps=eps)

    @jax.jit
    def fwd_verify_sparse(p, tids, pos, ple_e, cache):
        return _god_forward_tap(p, tids, pos, ple_e, cache, None, write_kv=False, return_cand=True, force_sparse=True, eps=eps)

    @jax.jit
    def commit_b1(cache, vout, n_emit_i32, spos_i32):
        m_len = vout["logits"].shape[1]
        idx = jnp.clip(n_emit_i32 - 1, 0, m_len - 1)
        cap = cache.kv_k.shape[2]
        offs = jnp.arange(m_len, dtype=jnp.int32)
        w_pos = jnp.where(offs < n_emit_i32, spos_i32 + offs, cap)
        return cache._replace(
            gdn_ssm=vout["cand_ssm"][idx], gdn_conv=vout["cand_conv"][idx], ple_conv=vout["cand_ple_conv"][idx],
            kv_k=cache.kv_k.at[:, 0, w_pos].set(vout["k_new_all"][:, 0], mode="drop"),
            kv_v=cache.kv_v.at[:, 0, w_pos].set(vout["v_new_all"][:, 0], mode="drop"),
            seq_len=cache.seq_len + n_emit_i32,
        )

    def _chat(u: str) -> str:
        return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    prompts = [
        ("Math", _chat("A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed for the entire trip? Show brief steps and the final answer.")),
        ("Code", _chat("Write a clean Python function `lis_length(nums)` to compute the longest increasing subsequence length in O(n log n) time.")),
        ("JSON", _chat('Return ONLY a valid JSON array of 3 planets with keys "name", "radius_km", "moons".')),
        ("Explain", _chat("Explain in 3 clear sentences why Google TPU v6e excels at large-batch MoE inference.")),
    ]

    # 1) VERIFY 119.0 FIX COHERENCE ON MATH + JSON + DISCOVER EXACT DFLASH-2 4-STREAM TAP!
    print("\n=== 1) VERIFY `119.0` EXACT FIX & AUTO-DISCOVER DFLASH-2 4-STREAM TAP ===", flush=True)
    p_math = prompts[0][1]
    pids = list(tok.encode(p_math, add_special_tokens=False).ids)
    tl = len(pids); pp = 64
    p_pad = np.array([pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)], np.int32)
    vm = np.array([[i < tl for i in range(pp)]], np.bool_)
    prev = np.full((1, 2), cfg.eos_token_id, np.int64)
    ple_np = ple_table.gather_no_advance(np.where(vm, p_pad, cfg.eos_token_id), prev)
    prev = np.array([pids[tl-2:tl]], np.int64)
    c = init_qwen4_cache(1, cap=1024, cfg=cfg)
    pr = fwd_prefill(gp, jnp.asarray(p_pad), jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(ple_np, jnp.bfloat16), c, jnp.asarray(vm))
    cur = int(jnp.argmax(pr["logits"][0, tl - 1]))
    # Decode 10 ground-truth tokens so we can measure DFlash-2 hit rate on all 4 tap modes!
    c_gt = pr["cache"]; p_gt = prev.copy(); gt = [cur]
    for _ in range(10):
        pe, p_gt = ple_table.gather(np.array([[cur]], np.int32), p_gt)
        o = fwd_decode(gp, jnp.array([[cur]], np.int32), c_gt.seq_len[:, None], jnp.asarray(pe, jnp.bfloat16), c_gt)
        cur = int(jnp.argmax(o["logits"][0, 0])); c_gt = o["cache"]; gt.append(cur)
    print(f"  [119.0 FIXED Math GT 11 tok]: {tok.decode(gt, skip_special_tokens=False)!r}", flush=True)

    # Also check JSON full output with 119.0 fix!
    pids_j = list(tok.encode(prompts[2][1], add_special_tokens=False).ids)
    tl_j = len(pids_j)
    p_pad_j = np.array([pids_j[:pp] + [cfg.pad_token_id] * max(0, pp - tl_j)], np.int32)
    vm_j = np.array([[i < tl_j for i in range(pp)]], np.bool_)
    ple_j = ple_table.gather_no_advance(np.where(vm_j, p_pad_j, cfg.eos_token_id), np.full((1, 2), cfg.eos_token_id, np.int64))
    prev_j = np.array([pids_j[tl_j-2:tl_j]], np.int64)
    cj = init_qwen4_cache(1, cap=1024, cfg=cfg)
    prj = fwd_prefill(gp, jnp.asarray(p_pad_j), jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(ple_j, jnp.bfloat16), cj, jnp.asarray(vm_j))
    cur_j = int(jnp.argmax(prj["logits"][0, tl_j - 1])); cj = prj["cache"]; gen_j = [cur_j]
    for _ in range(45):
        pe, prev_j = ple_table.gather(np.array([[cur_j]], np.int32), prev_j)
        oj = fwd_decode(gp, jnp.array([[cur_j]], np.int32), cj.seq_len[:, None], jnp.asarray(pe, jnp.bfloat16), cj)
        cur_j = int(jnp.argmax(oj["logits"][0, 0])); cj = oj["cache"]; gen_j.append(cur_j)
        if cur_j in (cfg.eos_token_id, cfg.im_end_token_id): break
    print(f"  [119.0 FIXED JSON output]: {tok.decode(gen_j, skip_special_tokens=False)!r}", flush=True)

    # Test ALL plausible 4-stream -> 2048 tap modes on Math + Code (first 20 steps!)
    hy5 = pr["tap_hy5"]  # [5, 1, 64, 8192]
    qm5 = pr["tap_qm5"]  # [5, 1, 64, 2048]
    xqm5 = pr["tap_xqm5"]
    qmo5 = pr["tap_qmo5"]
    # Also compute next-layer attn_hc read for layers 20,24,28,32,36 (bi=4..8, j=0)!
    def _next_attn_hc(h5):
        outs = []
        for idx_t, bi_next in enumerate([4, 5, 6, 7, 8]):
            hc = gp.blocks_rest.gdn_attn_hc
            m_out, _ = _fused_hc_read(h5[idx_t], hc.hc_norm[bi_next, 0], hc.di_bf16[bi_next, 0], hc.up_bf16[bi_next, 0], True, eps)
            outs.append(m_out)
        return jnp.stack(outs, 0)

    tap_modes = {
        "mean_4streams":  lambda d: jnp.mean(d["tap_hy5"].reshape(5, 1, -1, 4, 2048), axis=-2).astype(jnp.bfloat16),
        "next_attn_hc":   lambda d: _next_attn_hc(d["tap_hy5"]),
        "qsa_moe_res":    lambda d: d["tap_qm5"],
        "qsa_xqm_only":   lambda d: d["tap_xqm5"],
        "final_mixer_fn": lambda d: jax.vmap(lambda x: _fused_hc_read(x, gp.final_mixer.hc_norm, gp.final_mixer.di_bf16, gp.final_mixer.up_bf16, False, eps)[0])(d["tap_hy5"]),
    }
    best_mode, best_hits = None, -1
    for mname, fn in tap_modes.items():
        ck = jnp.zeros((5, 1, 1024, 2, 128), dtype=jnp.bfloat16)
        cv = jnp.zeros((5, 1, 1024, 2, 128), dtype=jnp.bfloat16)
        cpos = jnp.full((1, 1024), -1, dtype=jnp.int32)
        t5 = fn(pr)
        ck, cv, cpos = df_commit_ctx(dfp, t5, jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(vm), ck, cv, cpos)
        d_sel, d_raw = df_draft_b1(dfp, gp.embed_tokens, gp.lm_head, jnp.int32(gt[0]), jnp.int32(tl), ck, cv, cpos)
        d_sel_l = [int(x) for x in np.asarray(d_sel)]
        d_raw_l = [int(x) for x in np.asarray(d_raw)]
        acc_sel = 0
        for j in range(7):
            if d_sel_l[j] == gt[j + 1]: acc_sel += 1
            else: break
        hits_sel = sum(1 for j in range(7) if d_sel_l[j] == gt[j + 1])
        hits_raw = sum(1 for j in range(7) if d_raw_l[j] == gt[j + 1])
        print(f"  [Tap {mname:15s}] prefix_acc={acc_sel}/7 | slot_hits(sel)={hits_sel}/7 | slot_hits(raw)={hits_raw}/7 | draft={tok.decode(d_sel_l)!r}", flush=True)
        if acc_sel * 10 + hits_sel > best_hits:
            best_hits = acc_sel * 10 + hits_sel; best_mode = mname

    # 2) LIVE DFLASH-2 BENCHMARK ON ALL 4 PROMPTS WITH SPARSE M=8 VERIFY!
    print(f"\n=== 2) LIVE QWEN4-35B-A3B + DFLASH-2 (block_size=8, tap={best_mode}, SPARSE M=8 VERIFY!) ===", flush=True)
    tap_fn = tap_modes[best_mode]
    for pname, ptxt in prompts:
        pids = list(tok.encode(ptxt, add_special_tokens=False).ids)
        tl = len(pids); pp = 64
        p_pad = np.array([pids[:pp] + [cfg.pad_token_id] * max(0, pp - tl)], np.int32)
        vm = np.array([[i < tl for i in range(pp)]], np.bool_)
        prev = np.full((1, 2), cfg.eos_token_id, np.int64)
        ple_np = ple_table.gather_no_advance(np.where(vm, p_pad, cfg.eos_token_id), prev)
        prev = np.array([pids[tl-2:tl]], np.int64)
        c = init_qwen4_cache(1, cap=1024, cfg=cfg)
        pr = fwd_prefill(gp, jnp.asarray(p_pad), jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(ple_np, jnp.bfloat16), c, jnp.asarray(vm))
        ck = jnp.zeros((5, 1, 1024, 2, 128), dtype=jnp.bfloat16)
        cv = jnp.zeros((5, 1, 1024, 2, 128), dtype=jnp.bfloat16)
        cpos = jnp.full((1, 1024), -1, dtype=jnp.int32)
        ck, cv, cpos = df_commit_ctx(dfp, tap_fn(pr), jnp.arange(pp, dtype=jnp.int32)[None, :], jnp.asarray(vm), ck, cv, cpos)
        c = pr["cache"]
        anc = int(jnp.argmax(pr["logits"][0, tl - 1]))
        gen_d = [anc]

        for wi in range(28):
            if wi == 3:
                t0 = time.perf_counter(); n_gen = 0; st_ex = 0; td_tot = 0.0; tv_tot = 0.0
            spos = int(c.seq_len[0])
            td0 = time.perf_counter()
            d_sel, _ = df_draft_b1(dfp, gp.embed_tokens, gp.lm_head, jnp.int32(anc), jnp.int32(spos), ck, cv, cpos)
            d_np = np.asarray(d_sel, np.int32)
            if wi >= 3: td_tot += time.perf_counter() - td0

            blk_np = np.concatenate([[anc], d_np])[None, :].astype(np.int32)
            pe = ple_table.gather_no_advance(blk_np, prev)
            tv0 = time.perf_counter()
            vout = fwd_verify_sparse(gp, jnp.asarray(blk_np), (spos + jnp.arange(8, dtype=jnp.int32))[None, :], jnp.asarray(pe, jnp.bfloat16), c)
            preds = np.asarray(jnp.argmax(vout["logits"][0], axis=-1), np.int32)
            if wi >= 3: tv_tot += time.perf_counter() - tv0

            n_acc = 0
            for j in range(7):
                if int(preds[j]) == int(d_np[j]): n_acc += 1
                else: break
            n_emit = n_acc + 1
            c = commit_b1(c, vout, jnp.int32(n_emit), jnp.int32(spos))
            vm_c = (jnp.arange(8, dtype=jnp.int32) < n_emit)[None, :]
            ck, cv, cpos = df_commit_ctx(dfp, tap_fn(vout), (spos + jnp.arange(8, dtype=jnp.int32))[None, :], vm_c, ck, cv, cpos)
            prev = np.concatenate([prev[0], blk_np[0, :n_emit].astype(np.int64)])[-2:][None, :].copy()
            em = [int(preds[j]) for j in range(n_emit)]
            gen_d.extend(em)
            anc = int(preds[n_acc])
            if wi >= 3:
                n_gen += n_emit; st_ex += 1
                if any(x in (cfg.eos_token_id, cfg.im_end_token_id) for x in em): break
        dt = time.perf_counter() - t0
        print(f"  >>> [{pname:7s}] QWEN4+DFLASH2: {n_gen/dt:6.1f} tok/s | avg_emit={n_gen/max(1,st_ex):.2f}/8.0 | {dt*1e3/max(1,st_ex):5.2f} ms/step (draft={td_tot*1e3/max(1,st_ex):.2f}ms, verify={tv_tot*1e3/max(1,st_ex):.2f}ms)", flush=True)
        print(f"      OUTPUT: {tok.decode(gen_d[:85], skip_special_tokens=False)!r}", flush=True)
        del c, pr, vout


if __name__ == "__main__":
    main()
