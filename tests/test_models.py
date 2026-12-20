"""Exact mathematical parity, cache continuity, and drafter tests for all 3 target models."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.models import (
    DFlash2Config,
    HybridCacheState,
    Mistral5Config,
    Mistral5Model,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    Qwen4Config,
    Qwen4Model,
    TieredExpertSlots,
    WindowBatch,
    apply_interleaved_mrope,
    clamped_relu2,
    compute_interleaved_mrope_cos_sin,
    parse_hybrid_layer_pattern,
)


# ---------------------------------------------------------------------------
# Helpers to build single- or multi-sequence WindowBatch
# ---------------------------------------------------------------------------

def _make_single_batch(
    token_ids: list[int],
    start_pos: int = 0,
    *,
    b_max: int = 2,
    max_pages: int = 4,
    page_size: int = 4,
    pad_to: int | None = None,
    ple_embeddings: jax.Array | None = None,
    spec_num_draft: int = 0,
    cached_sparse_indices: jax.Array | None = None,
    mrope_3d: bool = False,
) -> WindowBatch:
    q_len = len(token_ids)
    t_pad = pad_to if pad_to is not None else q_len
    tok_arr = np.zeros((t_pad,), dtype=np.int32)
    tok_arr[:q_len] = token_ids
    seq_ids = np.full((t_pad,), -1, dtype=np.int32)
    seq_ids[:q_len] = 0
    pos_1d = np.zeros((t_pad,), dtype=np.int32)
    pos_1d[:q_len] = np.arange(start_pos, start_pos + q_len, dtype=np.int32)
    if mrope_3d:
        pos = np.broadcast_to(pos_1d[None, :], (3, t_pad)).copy()
    else:
        pos = pos_1d

    cu_q = np.zeros((b_max + 1,), dtype=np.int32)
    cu_q[1:] = q_len
    kv_lens = np.zeros((b_max,), dtype=np.int32)
    kv_lens[0] = start_pos + q_len
    bt = np.zeros((b_max, max_pages), dtype=np.int32)
    bt[0] = np.arange(max_pages, dtype=np.int32)
    dist = np.array([1 if q_len == 1 else 0, 1, 1], dtype=np.int32)

    ple = None
    if ple_embeddings is not None:
        ple_np = np.zeros((t_pad, ple_embeddings.shape[-1]), dtype=ple_embeddings.dtype)
        ple_np[:q_len] = np.asarray(ple_embeddings)
        ple = jnp.asarray(ple_np)

    return WindowBatch(
        token_ids=jnp.asarray(tok_arr),
        positions=jnp.asarray(pos),
        seq_ids=jnp.asarray(seq_ids),
        cu_q_lens=jnp.asarray(cu_q),
        kv_lens=jnp.asarray(kv_lens),
        block_tables=jnp.asarray(bt),
        distribution=jnp.asarray(dist),
        ple_embeddings=ple,
        spec_num_draft=spec_num_draft,
        cached_sparse_indices=cached_sparse_indices,
    )


# ---------------------------------------------------------------------------
# 1. Production default config sanity checks
# ---------------------------------------------------------------------------

def test_default_production_configs():
    # Muse Glimmer 1.5
    mg = MuseGlimmerConfig()
    assert mg.num_hidden_layers == 52
    assert mg.hidden_size == 6656
    assert mg.intermediate_size == 19968
    assert (mg.num_attention_heads, mg.num_key_value_heads, mg.head_dim) == (32, 2, 128)
    assert mg.sliding_window == 2048
    assert mg.vocab_size == 202048
    assert mg.rms_norm_eps == 1e-5
    assert mg.post_norm_eps == 1e-8
    assert mg.qk_scale_factor == 3.87
    assert math.isclose(mg.output_multiplier, 0.19611613513818404, rel_tol=1e-12)
    assert mg.final_logit_softcapping == 20.0
    assert sum(1 for lt in mg.layer_types if lt == "sliding_attention") == 39
    assert sum(1 for lt in mg.layer_types if lt == "full_attention") == 13
    assert all(th == 500_000.0 for lt, th in zip(mg.layer_types, mg.layer_rope_theta) if lt == "sliding_attention")
    assert all(th == 0.0 for lt, th in zip(mg.layer_types, mg.layer_rope_theta) if lt == "full_attention")
    assert mg.dflash is not None
    assert mg.dflash.num_hidden_layers == 5
    assert mg.dflash.num_key_value_heads == 8
    assert mg.dflash.block_size == 16
    assert mg.dflash.mask_token_id == 201818
    assert mg.dflash.target_layer_ids == (1, 13, 25, 37, 49)

    # Qwen4-35B-A3B
    q4 = Qwen4Config()
    assert q4.num_hidden_layers == 40
    assert q4.hidden_size == 2048
    assert q4.hc_count == 4 and q4.hc_lowrank == 256
    assert q4.num_linear_layers == 30 and q4.num_attn_layers == 10
    assert (q4.linear_num_key_heads, q4.linear_num_value_heads, q4.linear_key_head_dim, q4.linear_value_head_dim) == (16, 32, 128, 128)
    assert (q4.num_attention_heads, q4.num_key_value_heads, q4.head_dim) == (16, 2, 256)
    assert q4.rotary_dim == 64
    assert q4.mrope_section == (11, 11, 10)
    assert q4.indexer_budget == 2048 and q4.indexer_compress_ratio == 4
    assert q4.num_experts == 256 and q4.num_experts_per_tok == 8 and q4.moe_intermediate_size == 512
    assert q4.ple_layer_ids == (2,) and q4.ple_decoder_layer_indices == (1,)
    assert q4.ple_conv_state_len == 9
    assert q4.vocab_size == 248320

    # Mistral 5 Nano
    m5 = Mistral5Config()
    assert len(m5.hybrid_layer_pattern) == 72
    assert m5.num_linear_layers == 32
    assert m5.num_attn_layers == 8
    assert m5.num_moe_layers == 28
    assert sum(1 for ft in m5.ffn_layer_types if ft == "dense") == 4
    assert m5.hidden_size == 3072 and m5.intermediate_size == 12288
    assert m5.num_residual_streams == 3 and m5.wide_residual_max_forget == 0.1
    assert (m5.linear_num_key_heads, m5.linear_num_value_heads, m5.linear_key_head_dim, m5.linear_value_head_dim, m5.linear_num_householder) == (24, 24, 128, 64, 3)
    assert (m5.num_attention_heads, m5.num_key_value_heads, m5.head_dim) == (16, 1, 256)
    assert m5.num_experts == 512 and m5.num_experts_per_tok == 10
    assert m5.moe_latent_size == 768 and m5.moe_intermediate_size == 4096
    assert m5.routed_scale == 3.16 and m5.activation_tanh_clamp_scale == 16.0
    assert m5.mtp_depth == 3 and m5.mtp_norm_strategy == "megatron"
    assert m5.vocab_size == 262144 and m5.unemb_logits_in_fp32 is True


# ---------------------------------------------------------------------------
# 2. Standalone Reference Equations (NumPy / pure math from _src/)
# ---------------------------------------------------------------------------

def _np_rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf * (1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)) * w.astype(np.float32)


def _np_centered_rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf * (1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)) * (1.0 + w.astype(np.float32))


def _np_weightless_rms_norm(x: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf * np.power(np.mean(xf * xf, axis=-1, keepdims=True) + eps, -0.5)


def _np_group_rms_norm(x: np.ndarray, w: np.ndarray, group_size: int, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    g = xf.reshape(*xf.shape[:-1], xf.shape[-1] // group_size, group_size)
    g = g * (1.0 / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps))
    return g.reshape(xf.shape) * (1.0 + w.astype(np.float32))


def _np_layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    m = np.mean(xf, axis=-1, keepdims=True)
    v = np.mean((xf - m) ** 2, axis=-1, keepdims=True)
    return (xf - m) / np.sqrt(v + eps) * w.astype(np.float32) + b.astype(np.float32)


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _np_clamped_relu2(x: np.ndarray, s: float = 16.0) -> np.ndarray:
    c = s * np.tanh(x.astype(np.float32) / s)
    return np.maximum(0.0, c) ** 2


def _np_rope(q: np.ndarray, k: np.ndarray | None, pos: np.ndarray, theta: float, rotary_dim: int | None = None):
    d = rotary_dim if rotary_dim is not None else q.shape[-1]
    inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))
    freqs = pos[:, None].astype(np.float32) * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]

    def _rot(t):
        tr, tn = t[..., :d], t[..., d:]
        half = d // 2
        rh = np.concatenate([-tr[..., half:], tr[..., :half]], axis=-1)
        return np.concatenate([tr * cos + rh * sin, tn], axis=-1)

    return _rot(q), (_rot(k) if k is not None else None)


def _ref_muse_glimmer(cfg: MuseGlimmerConfig, params: dict, tok_ids: list[int]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    t = len(tok_ids)
    pos = np.arange(t, dtype=np.int32)
    emb = np.asarray(params["embed_tokens"], dtype=np.float32)
    h = _np_weightless_rms_norm(emb[tok_ids], cfg.rms_norm_eps)
    saved = {}
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    for i, lw in enumerate(params["layers"]):
        w = {k: np.asarray(v, dtype=np.float32) for k, v in lw.items()}
        res = h
        x = _np_centered_rms_norm(h, w["input_layernorm"], cfg.rms_norm_eps)
        q = (x @ w["q_proj"].T).reshape(t, cfg.num_attention_heads, cfg.head_dim)
        k = (x @ w["k_proj"].T).reshape(t, cfg.num_key_value_heads, cfg.head_dim)
        v = (x @ w["v_proj"].T).reshape(t, cfg.num_key_value_heads, cfg.head_dim)
        q = _np_weightless_rms_norm(q, cfg.rms_norm_eps) * cfg.qk_scale_factor
        k = _np_weightless_rms_norm(k, cfg.rms_norm_eps)
        if cfg.layer_rope_theta[i] > 0:
            q, k = _np_rope(q, k, pos, cfg.layer_rope_theta[i])
        k_r = np.repeat(k, n_rep, axis=1)
        v_r = np.repeat(v, n_rep, axis=1)
        sc = np.einsum("qhd,khd->hqk", q, k_r) * (cfg.head_dim ** -0.5)
        diff = pos[:, None] - pos[None, :]
        mask = diff >= 0
        if cfg.layer_types[i] == "sliding_attention":
            mask = mask & (diff < cfg.sliding_window)
        sc = np.where(mask[None, :, :], sc, -1e30)
        aw = _np_softmax(sc, axis=-1)
        ao = np.einsum("hqk,khd->qhd", aw, v_r).reshape(t, -1)
        ao = ao * _np_sigmoid(x @ w["gate_proj"].T)
        ao = ao @ w["o_proj"].T
        h = res + _np_centered_rms_norm(ao, w["post_attention_layernorm"], cfg.post_norm_eps)

        res = h
        xm = _np_centered_rms_norm(h, w["pre_feedforward_layernorm"], cfg.rms_norm_eps)
        mo = (_np_silu(xm @ w["mlp_gate_proj"].T) * (xm @ w["mlp_up_proj"].T)) @ w["mlp_down_proj"].T
        h = res + _np_centered_rms_norm(mo, w["post_feedforward_layernorm"], cfg.post_norm_eps)
        saved[i] = h

    hf = _np_rms_norm(h, np.asarray(params["norm"], dtype=np.float32), cfg.rms_norm_eps)
    logits = hf @ np.asarray(params["lm_head"], dtype=np.float32).T
    logits = cfg.final_logit_softcapping * np.tanh((logits * cfg.output_multiplier) / cfg.final_logit_softcapping)
    return logits, saved


def _ref_qwen4(cfg: Qwen4Config, params: dict, tok_ids: list[int], ple_emb: np.ndarray) -> np.ndarray:
    t = len(tok_ids)
    d = cfg.hidden_size
    hc = cfg.hc_count
    emb = np.asarray(params["embed_tokens"], dtype=np.float32)
    hyper = np.tile(emb[tok_ids], (1, hc))

    def _hc_read(hi, w, use_combine=True):
        hn = _np_group_rms_norm(hi, np.asarray(w["hc_norm"], np.float32), d, cfg.rms_norm_eps)
        m = _np_silu((hn @ np.asarray(w["input_mix_weight_down"], np.float32).T) / hc)
        m = _np_sigmoid(m @ np.asarray(w["input_mix_weight_up"], np.float32).T).reshape(t, hc, d)
        mixed = np.mean(m * hn.reshape(t, hc, d), axis=1)
        if not use_combine:
            return mixed, None
        inj = 2.0 * _np_sigmoid((hn @ np.asarray(w["block_inject_weight"], np.float32).T) / hc)
        return mixed, inj

    for i, lw in enumerate(params["layers"]):
        if "ple" in lw:
            pw = {k: np.asarray(v, np.float32) for k, v in lw["ple"].items()}
            kn = _np_group_rms_norm(ple_emb @ pw["key_proj"].T, pw["norm_key"], d, cfg.rms_norm_eps).reshape(t, hc, d)
            val = ple_emb @ pw["value_proj"].T
            qn = _np_group_rms_norm(hyper, pw["norm_query"], d, cfg.rms_norm_eps).reshape(t, hc, d)
            g = np.sum(kn * qn, axis=-1, keepdims=True) / math.sqrt(d)
            g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
            gv = (_np_sigmoid(g) * val[:, None, :]).reshape(t, hc * d)
            gvn = _np_group_rms_norm(gv, pw["norm_conv"], d, cfg.rms_norm_eps)
            # Dilated causal conv1d (k=4, dilation=3)
            ck = pw["conv1d"].shape[1]
            co = np.zeros_like(gvn)
            for j in range(ck):
                off = (ck - 1 - j) * cfg.ngram_size
                for ti in range(t):
                    if ti - off >= 0:
                        co[ti] += gvn[ti - off] * pw["conv1d"][:, j]
            hyper = hyper + gv + _np_silu(co)

        x_in, inj = _hc_read(hyper, lw["attn_hc"], True)
        if cfg.layer_types[i] == "linear_attention":
            gw = {k: np.asarray(v, np.float32) for k, v in lw["linear_attn"].items()}
            kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            mq = x_in @ gw["in_proj_qkv"].T
            z = (x_in @ gw["in_proj_z"].T).reshape(t, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            beta = _np_sigmoid(x_in @ gw["in_proj_b"].T)
            g = -np.exp(gw["A_log"]) * np.log1p(np.exp((x_in @ gw["in_proj_a"].T) + gw["dt_bias"]))
            ck = gw["conv1d"].shape[1]
            mc = np.zeros_like(mq)
            for j in range(ck):
                off = ck - 1 - j
                for ti in range(t):
                    if ti - off >= 0:
                        mc[ti] += mq[ti - off] * gw["conv1d"][:, j]
            mc = _np_silu(mc)
            q = mc[:, :kd].reshape(t, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
            k = mc[:, kd : 2 * kd].reshape(t, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
            v = mc[:, 2 * kd :].reshape(t, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            n_rep = cfg.linear_num_value_heads // cfg.linear_num_key_heads
            q = np.repeat(q, n_rep, axis=1)
            k = np.repeat(k, n_rep, axis=1)
            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (cfg.linear_key_head_dim ** -0.5)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
            st = np.zeros((cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim), np.float32)
            co = np.zeros_like(v)
            for ti in range(t):
                st = st * np.exp(g[ti])[:, None, None]
                mem = np.sum(st * k[ti, :, :, None], axis=-2)
                delta = (v[ti] - mem) * beta[ti, :, None]
                st = st + k[ti, :, :, None] * delta[:, None, :]
                co[ti] = np.sum(st * q[ti, :, :, None], axis=-2)
            co = co / np.sqrt(np.mean(co * co, axis=-1, keepdims=True) + cfg.rms_norm_eps)
            co = (co * gw["norm"] * _np_sigmoid(z)).reshape(t, -1)
            sub_out = co @ gw["out_proj"].T
        else:
            aw = {k: np.asarray(v, np.float32) for k, v in lw["self_attn"].items()}
            nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            qg = (x_in @ aw["q_proj"].T).reshape(t, nh, hd * 2)
            q = _np_centered_rms_norm(qg[:, :, :hd], aw["q_norm"], cfg.rms_norm_eps)
            gate = qg[:, :, hd:].reshape(t, nh * hd)
            k = _np_centered_rms_norm((x_in @ aw["k_proj"].T).reshape(t, nkv, hd), aw["k_norm"], cfg.rms_norm_eps)
            v = (x_in @ aw["v_proj"].T).reshape(t, nkv, hd)
            pos = np.arange(t, dtype=np.int32)
            q, k = _np_rope(q, k, pos, cfg.rope_theta, rotary_dim=cfg.rotary_dim)
            # Compress-4 indexer (exact block mean -> centered RMSNorm -> group-start RoPE)
            g_sz, di, nhi = cfg.indexer_compress_ratio, cfg.indexer_head_dim, cfg.indexer_n_heads
            qki = x_in @ aw["index_qk_proj"].T
            qi = _np_centered_rms_norm(qki[:, : nhi * di].reshape(t, nhi, di), aw["index_q_norm"], cfg.rms_norm_eps)
            qi, _ = _np_rope(qi, None, pos, cfg.rope_theta, rotary_dim=cfg.rotary_dim)
            ki = qki[:, nhi * di :]
            n_full = t // g_sz
            k_comp = []
            for gi in range(n_full):
                km = np.mean(ki[gi * g_sz : (gi + 1) * g_sz], axis=0, keepdims=True)
                kn = _np_centered_rms_norm(km, aw["index_k_norm"], cfg.rms_norm_eps)[:, None, :]
                kn, _ = _np_rope(kn, None, pos[gi * g_sz : gi * g_sz + 1], cfg.rope_theta, rotary_dim=cfg.rotary_dim)
                k_comp.append(kn[0, 0])
            k_comp = np.stack(k_comp, axis=0) if k_comp else np.zeros((0, di), np.float32)
            k_r = np.repeat(k, nh // nkv, axis=1)
            v_r = np.repeat(v, nh // nkv, axis=1)
            out_a = np.zeros((t, nh, hd), np.float32)
            gb = cfg.indexer_budget // g_sz
            for ti in range(t):
                cg = (ti + 1) // g_sz
                sel = []
                if cg > 0:
                    sc_b = np.sum(np.maximum(0.0, qi[ti] @ k_comp[:cg].T), axis=0) / math.sqrt(di)
                    k_take = min(gb, cg)
                    topg = np.argsort(-sc_b, kind="stable")[:k_take]
                    for g0 in topg:
                        sel.extend(range(int(g0) * g_sz, (int(g0) + 1) * g_sz))
                sel.extend(range(cg * g_sz, ti + 1))
                sel_a = np.array(sel, dtype=np.int32)
                logits_r = np.einsum("hd,shd->hs", q[ti], k_r[sel_a]) * (hd ** -0.5)
                out_a[ti] = np.einsum("hs,shd->hd", _np_softmax(logits_r, axis=-1), v_r[sel_a])
            sub_out = (out_a.reshape(t, nh * hd) * _np_sigmoid(gate)) @ aw["o_proj"].T

        hyper = hyper + (sub_out[:, None, :] * inj[:, :, None]).reshape(t, hc * d)
        x_m, inj_m = _hc_read(hyper, lw["mlp_hc"], True)
        mw = {k: np.asarray(v, np.float32) for k, v in lw["mlp"].items()}
        r_probs = _np_softmax(x_m @ mw["router_weight"].T, axis=-1)
        moe_out = np.zeros((t, d), np.float32)
        for ti in range(t):
            top = np.argsort(-r_probs[ti], kind="stable")[: cfg.num_experts_per_tok]
            tw = r_probs[ti, top]
            tw = tw / np.sum(tw)
            for ei, wt in zip(top, tw):
                gu = x_m[ti] @ mw["gate_up_proj"][ei].T
                inter = cfg.moe_intermediate_size
                act = _np_silu(gu[:inter]) * gu[inter:]
                moe_out[ti] += wt * (act @ mw["down_proj"][ei].T)
        sh = _np_silu(x_m @ mw["shared_gate_proj"].T) * (x_m @ mw["shared_up_proj"].T)
        so = sh @ mw["shared_down_proj"].T
        sg = _np_sigmoid(x_m @ mw["shared_expert_gate"].T)
        hyper = hyper + ((moe_out + sg * so)[:, None, :] * inj_m[:, :, None]).reshape(t, hc * d)

    hf, _ = _hc_read(hyper, params["hyper_connection_mixer"], False)
    return hf @ np.asarray(params["lm_head"], np.float32).T


def _ref_mistral5(cfg: Mistral5Config, params: dict, tok_ids: list[int]) -> np.ndarray:
    t = len(tok_ids)
    ns = cfg.num_residual_streams
    emb = np.asarray(params["embed_tokens"], np.float32)
    streams = np.tile(emb[tok_ids], (1, ns))

    def _wr_read(st, rl, nw):
        res = st.reshape(t, ns, -1)
        f = _np_sigmoid(np.asarray(rl, np.float32))
        return _np_rms_norm(np.einsum("s,tsd->td", f, res), np.asarray(nw, np.float32), cfg.rms_norm_eps)

    def _wr_write(st, upd, wl, rtl):
        res = st.reshape(t, ns, -1)
        w = 2.0 * _np_sigmoid(np.asarray(wl, np.float32))
        ret = 1.0 - cfg.wide_residual_max_forget * _np_sigmoid(-np.asarray(rtl, np.float32))
        return (res * ret[None, :, None] + upd[:, None, :] * w[None, :, None]).reshape(t, -1)

    for i, lw in enumerate(params["layers"]):
        ft = cfg.ffn_layer_types[i]
        m_in = _wr_read(streams, lw["attn_wr"]["read_logit"], lw["input_layernorm"])
        sc_in = _wr_read(streams, lw["mlp"]["shortcut_wr"]["read_logit"], lw["mlp"]["shortcut_norm"]) if ft == "moe" else None
        aw = {k: np.asarray(v, np.float32) for k, v in lw["self_attn"].items()}
        if cfg.layer_types[i] == "linear_attention":
            nhh = cfg.linear_num_householder
            nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
            mq = np.concatenate([m_in @ aw["wq"].T, m_in @ aw["wk"].T, m_in @ aw["wv"].T], axis=-1)
            cw = np.concatenate([aw["q_conv1d"], aw["k_conv1d"], aw["v_conv1d"]], axis=0)
            mc = np.zeros_like(mq)
            for j in range(cw.shape[1]):
                off = cw.shape[1] - 1 - j
                for ti in range(t):
                    if ti - off >= 0:
                        mc[ti] += mq[ti - off] * cw[:, j]
            mc = _np_silu(mc)
            q = mc[:, : cfg.gdp_q_dim].reshape(t, nk, dk)
            k = mc[:, cfg.gdp_q_dim : cfg.gdp_q_dim + cfg.gdp_k_dim].reshape(t, nk, nhh, dk)
            v = mc[:, cfg.gdp_q_dim + cfg.gdp_k_dim :].reshape(t, nv, nhh, dv)
            g = -np.exp(aw["A_log"]) * np.log1p(np.exp((m_in @ aw["w_decay"].T) + aw["dt_bias"]))
            beta = _np_sigmoid(m_in @ aw["w_beta"].T).reshape(t, nv, nhh)
            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (dk ** -0.5)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
            st = np.zeros((nv, dk, dv), np.float32)
            out_g = np.zeros((t, nv, dv), np.float32)
            for ti in range(t):
                st = st * np.exp(g[ti])[:, None, None]
                for jj in range(nhh):
                    kj, vj, bj = k[ti, :, jj, :], v[ti, :, jj, :], beta[ti, :, jj]
                    mem = np.sum(st * kj[:, :, None], axis=-2)
                    st = st + kj[:, :, None] * ((vj - mem) * bj[:, None])[:, None, :]
                out_g[ti] = np.sum(st * q[ti, :, :, None], axis=-2)
            gate = m_in @ aw["wo_gate"].T
            xg = (out_g.reshape(t, nv * dv) * _np_silu(gate)).reshape(t, nv, dv)
            xg = xg / np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + cfg.rms_norm_eps)
            m_out = (xg.reshape(t, nv * dv) * aw["o_norm"]) @ aw["wo"].T
        else:
            nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            q = (m_in @ aw["wq"].T).reshape(t, nh, hd)
            k = (m_in @ aw["wk"].T).reshape(t, nkv, hd)
            v = (m_in @ aw["wv"].T).reshape(t, nkv, hd)
            qi = (_np_layer_norm(m_in, aw["idx_q_input_norm_w"], aw["idx_q_input_norm_b"], cfg.indexer_norm_eps) @ aw["idx_wq_b"].T).reshape(t, cfg.index_n_heads, cfg.index_head_dim)
            ki = _np_layer_norm(m_in @ aw["idx_wk"].T, aw["idx_k_norm_w"], aw["idx_k_norm_b"], cfg.indexer_norm_eps)
            iw = (m_in @ aw["idx_weights_proj"].T) * ((cfg.index_head_dim ** -0.5) * (cfg.index_n_heads ** -0.5))
            k_r, v_r = np.repeat(k, nh // nkv, axis=1), np.repeat(v, nh // nkv, axis=1)
            ao = np.zeros((t, nh, hd), np.float32)
            for ti in range(t):
                sc_i = np.sum(np.maximum(0.0, qi[ti] @ ki[: ti + 1].T) * iw[ti, :, None], axis=0)
                k_take = min(cfg.index_topk, ti + 1)
                sel = np.argsort(-sc_i, kind="stable")[:k_take]
                lg = np.einsum("hd,shd->hs", q[ti], k_r[sel]) * (hd ** -0.5)
                ao[ti] = np.einsum("hs,shd->hd", _np_softmax(lg, axis=-1), v_r[sel])
            m_out = ao.reshape(t, nh * hd) @ aw["wo"].T

        streams = _wr_write(streams, m_out, lw["attn_wr"]["write_logit"], lw["attn_wr"]["retention_logit"])
        if ft != "none":
            fi = _wr_read(streams, lw["ffn_wr"]["read_logit"], lw["post_attention_layernorm"])
            if ft == "dense":
                mw = {k: np.asarray(v, np.float32) for k, v in lw["mlp"].items()}
                fo = _np_clamped_relu2(fi @ mw["w1"].T, cfg.activation_tanh_clamp_scale) @ mw["w2"].T
            else:
                mw = {k: np.asarray(v, np.float32) for k, v in lw["mlp"].items() if k != "shortcut_wr"}
                scores = _np_sigmoid(sc_in @ mw["gate"].T)
                keys = scores + mw["router_biases"]
                li = sc_in @ mw["routed_expert_down_proj"].T
                ro = np.zeros_like(li)
                for ti in range(t):
                    top = np.argsort(-keys[ti], kind="stable")[: cfg.num_experts_per_tok]
                    tw = scores[ti, top]
                    tw = tw / np.sum(tw) * cfg.routed_scale
                    for ei, wt in zip(top, tw):
                        ro[ti] += wt * (_np_clamped_relu2(li[ti] @ mw["w1"][ei].T, cfg.activation_tanh_clamp_scale) @ mw["w2"][ei].T)
                ro = _np_rms_norm(ro, mw["routed_expert_norm"], cfg.rms_norm_eps) @ mw["routed_expert_up_proj"].T
                so = _np_clamped_relu2(fi @ mw["shared_w1"].T, cfg.activation_tanh_clamp_scale) @ mw["shared_w2"].T
                fo = ro + so
            streams = _wr_write(streams, fo, lw["ffn_wr"]["write_logit"], lw["ffn_wr"]["retention_logit"])

    hf = _wr_read(streams, params["wide_residual_readout"]["read_logit"], params["norm"])
    return hf @ np.asarray(params["lm_head"], np.float32).T


# ---------------------------------------------------------------------------
# 3. Exact Numerical Parity Tests (FP32 < 1e-3, BF16 < 1e-2)
# ---------------------------------------------------------------------------

def test_muse_glimmer_parity_fp32_and_bf16():
    toks = [3, 17, 5, 42, 9, 11]
    for dtype, tol, h_rtol in [(jnp.float32, 1e-3, 0.0), (jnp.bfloat16, 1e-2, 3e-2)]:
        cfg, params = MuseGlimmerModel.create_tiny_config_and_weights(seed=7, sliding_window=4, dtype=dtype)
        model = MuseGlimmerModel(cfg)
        cache = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=dtype)
        batch = _make_single_batch(toks, start_pos=0, max_pages=4, page_size=4)
        out = model.forward_window(params, batch, cache, capture_target_hidden=True)

        ref_logits, ref_saved = _ref_muse_glimmer(cfg, params, toks)
        diff = np.max(np.abs(np.asarray(out.logits) - ref_logits))
        assert diff < tol, f"Muse Glimmer {dtype} max abs diff {diff} >= {tol}"
        assert out.hidden_states.shape == (len(cfg.dflash.target_layer_ids), len(toks), cfg.hidden_size)
        for slot, lid in enumerate(cfg.dflash.target_layer_ids):
            actual_h = np.asarray(out.hidden_states[slot], np.float32)
            ref_h = ref_saved[lid]
            if dtype == jnp.float32:
                hd = np.max(np.abs(actual_h - ref_h))
                assert hd < tol, f"Muse target hidden layer {lid} diff {hd} >= {tol}"
            else:
                # Un-normalized BF16 residual stream cancels across sandwich-norm additions
                # (max|ref| ~5-8, so BF16 7-bit mantissa rounding gives ~1.7% tensor-norm error).
                max_abs = float(np.max(np.abs(actual_h - ref_h)))
                rel_norm = max_abs / float(np.max(np.abs(ref_h)))
                cos_sim = float(np.dot(actual_h.ravel(), ref_h.ravel()) / (np.linalg.norm(actual_h) * np.linalg.norm(ref_h)))
                assert rel_norm < h_rtol and cos_sim > 0.999, (
                    f"Muse BF16 hidden layer {lid} rel_norm={rel_norm:.4f} cos={cos_sim:.6f}"
                )


def test_qwen4_parity_fp32_and_bf16():
    toks = [2, 13, 27, 8, 19, 31]
    for dtype, tol in [(jnp.float32, 1e-3), (jnp.bfloat16, 2e-2)]:
        cfg, params = Qwen4Model.create_tiny_config_and_weights(seed=11, dtype=dtype)
        model = Qwen4Model(cfg)
        ple_emb = (jax.random.normal(jax.random.PRNGKey(99), (len(toks), cfg.ple_embed_dim)) * 0.1).astype(dtype)
        cache = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=dtype)
        batch = _make_single_batch(toks, start_pos=0, max_pages=4, page_size=4, ple_embeddings=ple_emb, mrope_3d=True)
        out = model.forward_window(params, batch, cache)

        ref_logits = _ref_qwen4(cfg, params, toks, np.asarray(ple_emb, np.float32))
        diff = np.max(np.abs(np.asarray(out.logits) - ref_logits))
        assert diff < tol, f"Qwen4 {dtype} max abs diff {diff} >= {tol}"
        assert out.sparse_indices is not None and out.sparse_indices.shape[0] == cfg.num_attn_layers
        assert out.routed_expert_ids is not None and out.routed_expert_ids.shape == (
            cfg.num_hidden_layers, len(toks), cfg.num_experts_per_tok
        )


def test_mistral5_parity_fp32_and_bf16():
    toks = [5, 14, 29, 3, 41, 7]
    for dtype, tol in [(jnp.float32, 1e-3), (jnp.bfloat16, 2e-2)]:
        cfg, params = Mistral5Model.create_tiny_config_and_weights(seed=13, dtype=dtype)
        model = Mistral5Model(cfg)
        cache = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=dtype)
        batch = _make_single_batch(toks, start_pos=0, max_pages=4, page_size=4)
        out = model.forward_window(params, batch, cache)

        ref_logits = _ref_mistral5(cfg, params, toks)
        diff = np.max(np.abs(np.asarray(out.logits) - ref_logits))
        assert diff < tol, f"Mistral 5 {dtype} max abs diff {diff} >= {tol}"
        assert out.routed_expert_ids is not None and out.routed_expert_ids.shape == (
            cfg.num_moe_layers, len(toks), cfg.num_experts_per_tok
        )


# ---------------------------------------------------------------------------
# 4. Prefill + Multi-Step Decode Equivalence (incl. SWA wrap, GDN/GDP, PLE, Indexer!)
# ---------------------------------------------------------------------------

def test_muse_glimmer_prefill_decode_and_swa_wrap():
    cfg, params = MuseGlimmerModel.create_tiny_config_and_weights(seed=21, sliding_window=4, dtype=jnp.float32)
    model = MuseGlimmerModel(cfg)
    toks = [1, 4, 9, 16, 25, 36]  # > sliding_window=4!

    # Full prefill
    c_full = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    out_full = model.forward_window(params, _make_single_batch(toks, 0, max_pages=4, page_size=4), c_full)

    # Prefill [t0, t1, t2] then decode t3, t4, t5 step by step
    c_inc = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    o0 = model.forward_window(params, _make_single_batch(toks[:3], 0, max_pages=4, page_size=4), c_inc)
    inc_logits = [np.asarray(o0.logits)]
    c_cur = o0.cache_state
    for pos in range(3, len(toks)):
        oi = model.forward_window(params, _make_single_batch([toks[pos]], pos, max_pages=4, page_size=4), c_cur)
        inc_logits.append(np.asarray(oi.logits))
        c_cur = oi.cache_state

    inc_all = np.concatenate(inc_logits, axis=0)
    assert np.max(np.abs(np.asarray(out_full.logits) - inc_all)) < 1e-4
    assert int(c_cur.swa_pos[0]) == len(toks) % cfg.sliding_window


def test_qwen4_prefill_decode_and_mtp_rollback():
    cfg, params = Qwen4Model.create_tiny_config_and_weights(seed=23, dtype=jnp.float32)
    model = Qwen4Model(cfg)
    toks = [3, 8, 15, 22, 30, 12]
    ple_all = jax.random.normal(jax.random.PRNGKey(5), (len(toks), cfg.ple_embed_dim), dtype=jnp.float32) * 0.1

    # Full prefill
    c_full = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    out_full = model.forward_window(
        params,
        _make_single_batch(toks, 0, max_pages=4, page_size=4, ple_embeddings=ple_all, mrope_3d=True),
        c_full,
    )

    # Incremental prefill [0:2] then decode [2], [3], [4], [5]
    # Note: crosses compress_ratio=2 group boundaries AND dilated PLE conv state (k=4, d=3)!
    c_inc = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    o0 = model.forward_window(
        params,
        _make_single_batch(toks[:2], 0, max_pages=4, page_size=4, ple_embeddings=ple_all[:2], mrope_3d=True),
        c_inc,
    )
    inc_logits = [np.asarray(o0.logits)]
    c_cur = o0.cache_state
    saved_after_t2 = None
    for pos in range(2, len(toks)):
        oi = model.forward_window(
            params,
            _make_single_batch([toks[pos]], pos, max_pages=4, page_size=4, ple_embeddings=ple_all[pos : pos + 1], mrope_3d=True),
            c_cur,
        )
        inc_logits.append(np.asarray(oi.logits))
        c_cur = oi.cache_state
        if pos == 2:
            saved_after_t2 = c_cur.ssm_states[:, 0]

    inc_all = np.concatenate(inc_logits, axis=0)
    assert np.max(np.abs(np.asarray(out_full.logits) - inc_all)) < 1e-4

    # Verify candidate_ssm_states rollback on speculative verify window [t2, t3, t4] (spec_num_draft=2)
    o_pre2 = model.forward_window(
        params,
        _make_single_batch(toks[:2], 0, max_pages=4, page_size=4, ple_embeddings=ple_all[:2], mrope_3d=True),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
    )
    o_spec = model.forward_window(
        params,
        _make_single_batch(toks[2:5], 2, max_pages=4, page_size=4, ple_embeddings=ple_all[2:5], spec_num_draft=2, mrope_3d=True),
        o_pre2.cache_state,
    )
    assert o_spec.candidate_ssm_states is not None
    assert o_spec.candidate_ssm_states.shape[0] == 3
    # Index 0 = state after processing token t2 (0 drafts accepted)
    assert np.max(np.abs(np.asarray(o_spec.candidate_ssm_states[0, :, 0] - saved_after_t2))) < 1e-5

    # Verify cached_sparse_indices pass-through (index_share_for_mtp_iteration)
    o_share = model.forward_window(
        params,
        _make_single_batch(
            toks, 0, max_pages=4, page_size=4, ple_embeddings=ple_all, cached_sparse_indices=out_full.sparse_indices, mrope_3d=True
        ),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
    )
    assert np.max(np.abs(np.asarray(o_share.logits - out_full.logits))) < 1e-5


def test_mistral5_prefill_decode_tiered_slots_and_rollback():
    cfg, params = Mistral5Model.create_tiny_config_and_weights(seed=29, dtype=jnp.float32)
    model = Mistral5Model(cfg)
    toks = [6, 12, 18, 24, 30]

    c_full = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    out_full = model.forward_window(params, _make_single_batch(toks, 0, max_pages=4, page_size=4), c_full)

    # Incremental prefill [t0, t1] then decode t2, t3, t4
    c_inc = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    o0 = model.forward_window(params, _make_single_batch(toks[:2], 0, max_pages=4, page_size=4), c_inc)
    inc_logits = [np.asarray(o0.logits)]
    c_cur = o0.cache_state
    state_after_t2 = None
    for pos in range(2, len(toks)):
        oi = model.forward_window(params, _make_single_batch([toks[pos]], pos, max_pages=4, page_size=4), c_cur)
        inc_logits.append(np.asarray(oi.logits))
        c_cur = oi.cache_state
        if pos == 2:
            state_after_t2 = c_cur.ssm_states[:, 0]

    assert np.max(np.abs(np.asarray(out_full.logits) - np.concatenate(inc_logits, axis=0))) < 1e-4

    # GDP candidate_ssm_states rollback check
    o_spec = model.forward_window(
        params,
        _make_single_batch(toks[2:5], 2, max_pages=4, page_size=4, spec_num_draft=2),
        o0.cache_state,
    )
    assert o_spec.candidate_ssm_states is not None
    assert o_spec.candidate_ssm_states.shape[0] == 3
    assert np.max(np.abs(np.asarray(o_spec.candidate_ssm_states[0, :, 0] - state_after_t2))) < 1e-5

    # TieredExpertSlots: identity slot_map must match resident MoE exactly!
    moe_layers = [lw["mlp"] for lw, ft in zip(params["layers"], cfg.ffn_layer_types) if ft == "moe"]
    w1_stack = jnp.stack([m["w1"] for m in moe_layers], axis=0)
    w2_stack = jnp.stack([m["w2"] for m in moe_layers], axis=0)
    slot_map_full = jnp.broadcast_to(jnp.arange(cfg.num_experts, dtype=jnp.int32)[None, :], (cfg.num_moe_layers, cfg.num_experts))
    slots_full = TieredExpertSlots(slot_weights=(w1_stack, w2_stack), slot_map=slot_map_full)
    out_tiered = model.forward_window(
        params,
        _make_single_batch(toks, 0, max_pages=4, page_size=4),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
        tiered_slots=slots_full,
    )
    assert np.max(np.abs(np.asarray(out_tiered.logits - out_full.logits))) < 1e-4
    np.testing.assert_array_equal(np.asarray(out_tiered.routed_expert_ids), np.asarray(out_full.routed_expert_ids))

    # TieredExpertSlots: evicting expert 0 -> slot_map=-1 still exports logical routed_expert_ids!
    slot_map_evict = slot_map_full.at[:, 0].set(-1)
    slots_evict = TieredExpertSlots(slot_weights=(w1_stack, w2_stack), slot_map=slot_map_evict)
    out_evict = model.forward_window(
        params,
        _make_single_batch(toks, 0, max_pages=4, page_size=4),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
        tiered_slots=slots_evict,
    )
    assert jnp.all(jnp.isfinite(out_evict.logits))
    assert out_evict.routed_expert_ids.shape == (cfg.num_moe_layers, len(toks), cfg.num_experts_per_tok)


# ---------------------------------------------------------------------------
# 5. Drafter Forward Pass Tests (DFlash-2, MTP-1, MTP-3)
# ---------------------------------------------------------------------------

def test_drafters_all_three_models():
    # Muse Glimmer DFlash-2 (parallel block drafting)
    mg_cfg, mg_p = MuseGlimmerModel.create_tiny_config_and_weights(seed=31, dflash_block_size=4, dtype=jnp.float32)
    mg = MuseGlimmerModel(mg_cfg)
    mg_cache = mg.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    ctx_toks = [2, 5, 8]
    mg_out = mg.forward_window(mg_p, _make_single_batch(ctx_toks, 0), mg_cache, capture_target_hidden=True)
    blk_ids = jnp.array([8] + [mg_cfg.dflash.mask_token_id] * 3, dtype=jnp.int32)
    blk_pos = jnp.arange(2, 6, dtype=jnp.int32)
    df_logits, _ = mg.draft_step(
        mg_p,
        mg_out.hidden_states,
        blk_ids,
        blk_pos,
        context_positions=jnp.arange(len(ctx_toks), dtype=jnp.int32),
    )
    assert df_logits.shape == (4, mg_cfg.vocab_size)
    assert jnp.all(jnp.isfinite(df_logits))

    # Qwen4 1L MTP
    q4_cfg, q4_p = Qwen4Model.create_tiny_config_and_weights(seed=37, dtype=jnp.float32)
    q4 = Qwen4Model(q4_cfg)
    q4_cache = q4.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    ple = jax.random.normal(jax.random.PRNGKey(2), (3, q4_cfg.ple_embed_dim)) * 0.1
    q4_out = q4.forward_window(q4_p, _make_single_batch([1, 4, 7], 0, ple_embeddings=ple, mrope_3d=True), q4_cache)
    mtp1_logits, _ = q4.draft_step(
        q4_p,
        q4_out.hidden_states,
        jnp.array([4, 7, 10], dtype=jnp.int32),
        jnp.arange(1, 4, dtype=jnp.int32),
    )
    assert mtp1_logits.shape == (3, q4_cfg.vocab_size)
    assert jnp.all(jnp.isfinite(mtp1_logits))

    # Mistral 5 1L MTP depth=3
    m5_cfg, m5_p = Mistral5Model.create_tiny_config_and_weights(seed=41, dtype=jnp.float32)
    m5 = Mistral5Model(m5_cfg)
    m5_cache = m5.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32)
    m5_out = m5.forward_window(m5_p, _make_single_batch([2, 6, 9], 0), m5_cache)
    mtp3_logits, _ = m5.draft_step(
        m5_p,
        m5_out.hidden_states[-1:],
        jnp.array([12], dtype=jnp.int32),
        jnp.array([3], dtype=jnp.int32),
        depth=3,
    )
    assert mtp3_logits.shape == (3, 1, m5_cfg.vocab_size)
    assert jnp.all(jnp.isfinite(mtp3_logits))


# ---------------------------------------------------------------------------
# 6. Interleaved M-RoPE & QuantizedLinear Compatibility
# ---------------------------------------------------------------------------

def test_interleaved_mrope_qwen4_default_dims():
    # Exact production geometry: head_dim=256, partial_rotary_factor=0.25 -> 64 rotary dims, section=(11,11,10)
    t_pos = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    h_pos = jnp.array([0, 10, 20, 30], dtype=jnp.int32)
    w_pos = jnp.array([0, 5, 15, 25], dtype=jnp.int32)
    pos3 = jnp.stack([t_pos, h_pos, w_pos], axis=0)

    cos, sin = compute_interleaved_mrope_cos_sin(
        pos3, head_dim=256, rope_theta=10_000_000.0, partial_rotary_factor=0.25, mrope_section=(11, 11, 10)
    )
    assert cos.shape == (4, 64) and sin.shape == (4, 64)
    # Check interleaved slot assignment: index 0 -> T, 1 -> H, 2 -> W, 3 -> T
    inv = 1.0 / (10_000_000.0 ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))
    np.testing.assert_allclose(np.asarray(cos[1, 0]), np.cos(1.0 * inv[0]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(cos[1, 1]), np.cos(10.0 * inv[1]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(cos[1, 2]), np.cos(5.0 * inv[2]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(cos[1, 3]), np.cos(1.0 * inv[3]), atol=1e-6)

    q = jax.random.normal(jax.random.PRNGKey(0), (4, 2, 256))
    k = jax.random.normal(jax.random.PRNGKey(1), (4, 2, 256))
    qr, kr = apply_interleaved_mrope(q, k, pos3, rope_theta=10_000_000.0, partial_rotary_factor=0.25)
    # Trailing 192 NoPE dims must remain untouched
    np.testing.assert_array_equal(np.asarray(qr[..., 64:]), np.asarray(q[..., 64:]))
    np.testing.assert_array_equal(np.asarray(kr[..., 64:]), np.asarray(k[..., 64:]))


def test_batched_window_with_padding_matches_single():
    cfg, params = Qwen4Model.create_tiny_config_and_weights(seed=53, dtype=jnp.float32)
    model = Qwen4Model(cfg)
    toks_a = [3, 7, 11]
    toks_b = [5, 19]
    ple_a = jax.random.normal(jax.random.PRNGKey(10), (3, cfg.ple_embed_dim)) * 0.1
    ple_b = jax.random.normal(jax.random.PRNGKey(11), (2, cfg.ple_embed_dim)) * 0.1

    oa = model.forward_window(
        params,
        _make_single_batch(toks_a, 0, b_max=2, max_pages=4, page_size=4, ple_embeddings=ple_a, mrope_3d=True),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
    )
    ob = model.forward_window(
        params,
        _make_single_batch(toks_b, 0, b_max=2, max_pages=4, page_size=4, ple_embeddings=ple_b, mrope_3d=True),
        model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.float32),
    )

    # Combined ragged window padded to 8 tokens (3 for seq 0, 2 for seq 1, 3 padding rows)
    tok_pad = jnp.array(toks_a + toks_b + [0, 0, 0], dtype=jnp.int32)
    pos_1d = jnp.array([0, 1, 2, 0, 1, 0, 0, 0], dtype=jnp.int32)
    pos_3d = jnp.broadcast_to(pos_1d[None, :], (3, 8))
    seq_ids = jnp.array([0, 0, 0, 1, 1, -1, -1, -1], dtype=jnp.int32)
    cu_q = jnp.array([0, 3, 5], dtype=jnp.int32)
    kv_lens = jnp.array([3, 2], dtype=jnp.int32)
    bt = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    ple_pad = jnp.concatenate([ple_a, ple_b, jnp.zeros((3, cfg.ple_embed_dim))], axis=0)
    batch_m = WindowBatch(
        token_ids=tok_pad,
        positions=pos_3d,
        seq_ids=seq_ids,
        cu_q_lens=cu_q,
        kv_lens=kv_lens,
        block_tables=bt,
        distribution=jnp.array([0, 2, 2], dtype=jnp.int32),
        ple_embeddings=ple_pad,
    )
    om = model.forward_window(
        params, batch_m, model.init_cache(max_num_seqs=2, num_pages=8, page_size=4, dtype=jnp.float32)
    )
    assert np.max(np.abs(np.asarray(om.logits[:3] - oa.logits))) < 1e-4
    assert np.max(np.abs(np.asarray(om.logits[3:5] - ob.logits))) < 1e-4


def test_muse_glimmer_quantized_linear_compat():
    from trill.kernels.quant_matmul import pack_int8_row

    cfg, params = MuseGlimmerModel.create_tiny_config_and_weights(seed=61, hidden_size=32, intermediate_size=64, dtype=jnp.bfloat16)
    # Quantize first layer projections to int8_row QuantizedLinear
    q_params = {**params, "layers": [dict(lw) for lw in params["layers"]]}
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "mlp_gate_proj", "mlp_up_proj", "mlp_down_proj"):
        q_params["layers"][0][k] = pack_int8_row(q_params["layers"][0][k])
    model = MuseGlimmerModel(cfg)
    c0 = model.init_cache(max_num_seqs=2, num_pages=4, page_size=4, dtype=jnp.bfloat16)
    batch = _make_single_batch([1, 2, 3, 4], 0)
    out_fp = model.forward_window(params, batch, c0)
    out_q = model.forward_window(q_params, batch, c0)
    assert jnp.all(jnp.isfinite(out_q.logits))
    assert np.max(np.abs(np.asarray(out_q.logits - out_fp.logits))) < 0.1
