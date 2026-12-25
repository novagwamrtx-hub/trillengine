"""Frontier optimizers & outlier-free quantization-aware training (QAT) for TrillEngine.

Implements two core breakthroughs for TPUs (v6e-1 Trillium, v5e-1), GPUs, and CPU:
  1. **GaLore-Muon (`GaLoreMuon`, `make_galore_muon`)**:
     Combines low-rank gradient subspace projection (periodic exact truncated SVD or
     randomized subspace iteration with QR, projecting ``G`` symmetrically along its
     smaller dimension into ``R`` of shape ``(r, n)`` or ``(m, r)``) with **Muon quintic
     Newton-Schulz-5 orthogonalization** executed directly inside the compressed
     subspace. Momentum is stored strictly in the compact projected state (4x-16x+
     optimizer memory savings on 2D weights) while isometric lifting preserves exact
     spectral-norm conditioning inside the active subspace!
     - Re-aligns momentum via tiny ``(r, r)`` subspace overlap ``P_new^T P_old`` on
       projector refresh to avoid jarring momentum resets.
     - Cleanly routes 1D parameters, biases, norms, embeddings, lm_head, and routers
       to AdamW fallback.
     - Pure ``jax.Array`` PyTree leaves for TPU v6e-1 XLA compatibility.

  2. **Walsh-Hadamard INT4/W4A8 & FP8 E4M3 QAT**:
     - Fast ``O(K log K)`` normalized Walsh-Hadamard transform (``fast_walsh_hadamard``)
       to spread channel outliers prior to quantization.
     - Straight-Through Estimator (STE) layers:
       * ``hadamard_int4_qat_linear``: TPU v6e-1 ``[-119, +119]`` overflow-safe W4A8
         (plus W4A4 and W4A16) QAT linear layer with exact decomposed ``x_hi`` in
         ``[-7, +7]`` and ``x_lo`` in ``[-8, +7]`` (NEVER 120!).
       * ``fp8_e4m3_qat_linear``: Exact IEEE/OCP E4M3FN simulated quantization
         (max=448.0, normal 3-bit mantissa, subnormal 2^-9 step) with per-tensor,
         per-channel, or blockwise scaling and optional Walsh-Hadamard pre-rotation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from trill.training.config import INT4_ACT_MAX, OptimizerConfig, SchedulerConfig
from trill.training.optimizers import (
    _default_decay_mask,
    _is_muon_param,
    _match_lr_mult,
    build_schedule,
    clip_by_global_norm,
    newton_schulz_5,
    tree_is_finite,
)

# Exact OCP / IEEE FP8 E4M3FN constants
FP8_E4M3_MAX: float = 448.0
FP8_E4M3_MIN_NORMAL: float = 2.0**-6      # 1/64 = 0.015625
FP8_E4M3_SUBNORMAL_STEP: float = 2.0**-9  # 1/512 = 0.001953125


# ---------------------------------------------------------------------------
# 1. GaLore-Muon: Low-Rank Projected Subspace + Newton-Schulz-5 Optimizer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GaLoreMuonConfig:
    """Configuration for ``GaLoreMuon`` low-rank orthogonalized optimizer."""

    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    rank: int = 128
    update_proj_gap: int = 50
    proj_method: Literal["svd", "rsvd"] = "svd"
    rsvd_oversample: int = 8
    rsvd_power_iters: int = 2
    proj_seed: int = 0
    galore_scale: float = 1.0
    align_momentum_on_refresh: bool = True
    # Muon parameters executed inside the compressed (r, n) / (m, r) subspace
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    adjust_lr_fn: Literal["match_rms", "muon_rms", "spectral", "none"] = "match_rms"
    # AdamW fallback for 1D / norm / bias / embed / lm_head / router params
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    adamw_lr_scale: float = 1.0
    # Safety & precision
    max_grad_norm: float = 1.0
    skip_nonfinite_grads: bool = True
    master_weights_fp32: bool = True
    state_dtype: Literal["float32", "bfloat16"] = "float32"

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.update_proj_gap < 1:
            raise ValueError(f"update_proj_gap must be >= 1, got {self.update_proj_gap}")
        if self.muon_ns_steps < 1:
            raise ValueError(f"muon_ns_steps must be >= 1, got {self.muon_ns_steps}")
        if self.max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0, got {self.max_grad_norm}")
        if self.proj_method not in ("svd", "rsvd"):
            raise ValueError(f"proj_method must be 'svd' or 'rsvd', got {self.proj_method!r}")
        if self.state_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"state_dtype must be 'float32' or 'bfloat16', got {self.state_dtype!r}")


class GaLoreMuonState(NamedTuple):
    """Pure ``jax.Array`` PyTree state for ``GaLoreMuon`` (TPU v6e-1 XLA safe)."""

    step: jax.Array
    skipped_steps: jax.Array
    momentum: Any     # Compact (r, n) or (m, r) for GaLore params; (m, n) for full-Muon; (1,) for AdamW
    proj: Any         # Orthonormal (m, r) or (n, r) for GaLore params; (1,) for non-GaLore
    adam_m: Any       # Full AdamW first moment only for fallback params; (1,) elsewhere
    adam_v: Any       # Full AdamW second moment only for fallback params; (1,) elsewhere
    master: Optional[Any]


def _param_route(path: Any, x: jax.Array, rank: int) -> str:
    """Classify each parameter leaf into ``'galore_left'``, ``'galore_right'``, ``'muon_full'``, or ``'adamw'``."""
    if not _is_muon_param(path, x):
        return "adamw"
    m, n = x.shape
    if min(m, n) <= rank:
        return "muon_full"
    # Always project the smaller dimension so momentum has shape (r, max(m, n)) << (m, n).
    return "galore_left" if m <= n else "galore_right"


def _effective_rank(shape: Tuple[int, int], rank: int) -> int:
    return max(1, min(int(rank), min(int(shape[0]), int(shape[1]))))


def _canonical_identity_proj(dim: int, r: int, dtype: jnp.dtype = jnp.float32) -> jax.Array:
    """Orthonormal fallback projector ``I_{dim, :r}`` used if ``||G||_F == 0``."""
    return jnp.eye(dim, r, dtype=dtype)


def galore_project_svd(
    g: jax.Array,
    rank: int,
    *,
    side: Literal["left", "right"] = "left",
    method: Literal["svd", "rsvd"] = "svd",
    key: Optional[jax.Array] = None,
    oversample: int = 8,
    power_iters: int = 2,
) -> jax.Array:
    """Compute orthonormal top-``r`` gradient subspace projector ``P`` (``P.T @ P == I_r``).

    Args:
        g: 2D gradient tensor ``[m, n]``.
        rank: Target subspace rank ``r <= min(m, n)``.
        side: ``"left"`` returns ``[m, r]`` (for ``m <= n``); ``"right"`` returns ``[n, r]``.
        method: ``"svd"`` (exact truncated SVD) or ``"rsvd"`` (randomized QR subspace iteration).
        key: Optional JAX PRNGKey for ``"rsvd"``.
        oversample: Extra columns for ``"rsvd"`` sketch accuracy.
        power_iters: Power iteration count for ``"rsvd"``.
    """
    gf = g.astype(jnp.float32)
    m, n = gf.shape
    r = _effective_rank((m, n), rank)
    min_dim = min(m, n)
    p_dim = m if side == "left" else n
    fallback = _canonical_identity_proj(p_dim, r, jnp.float32)
    g_norm = jnp.linalg.norm(gf)

    def _compute_proj(_: Any) -> jax.Array:
        if method == "svd":
            u, _s, vt = jnp.linalg.svd(gf, full_matrices=False)
            proj = u[:, :r] if side == "left" else vt[:r, :].T
        else:
            # Halko-Martinsson-Tropp randomized subspace iteration (TPU MXU friendly!)
            a = gf if side == "left" else gf.T  # [p_dim, other_dim]
            k = min(min_dim, r + max(0, int(oversample)))
            rng_key = key if key is not None else jax.random.PRNGKey(0)
            omega = jax.random.normal(rng_key, (a.shape[1], k), dtype=jnp.float32)
            y = a @ omega
            q, _ = jnp.linalg.qr(y, mode="reduced")
            for _ in range(max(0, int(power_iters))):
                z, _ = jnp.linalg.qr(a.T @ q, mode="reduced")
                q, _ = jnp.linalg.qr(a @ z, mode="reduced")
            b = q.T @ a  # [k, other_dim]
            ub, _sb, _vtb = jnp.linalg.svd(b, full_matrices=False)
            proj = (q @ ub)[:, :r]
        # Guarantee strict unit-norm columns via QR cleanup for numerical polish.
        q_clean, _ = jnp.linalg.qr(proj, mode="reduced")
        return q_clean[:, :r]

    return jax.lax.cond(g_norm > jnp.float32(1e-12), _compute_proj, lambda _: fallback, operand=None)


def _ns_scale_factor(m: int, n: int, r: int, adjust_lr_fn: str, galore_scale: float) -> float:
    if adjust_lr_fn == "match_rms":
        # Exact ambient RMS ~ 0.2: for semi-orthogonal U in R^{r x n}, ||P U||_F ~= sqrt(r),
        # so RMS(P U) = sqrt(r / (m * n)). Scaling by 0.2 * sqrt(m * n / r) yields RMS ~= 0.2.
        return float(galore_scale) * 0.2 * math.sqrt(float(m * n) / max(1.0, float(r)))
    if adjust_lr_fn == "muon_rms":
        return float(galore_scale) * 0.2 * math.sqrt(float(max(m, n)))
    if adjust_lr_fn == "spectral":
        return float(galore_scale) * math.sqrt(max(1.0, float(m) / float(n)))
    return float(galore_scale)


def galore_subspace_step(
    g: jax.Array,
    mom_prev: jax.Array,
    proj_prev: jax.Array,
    *,
    side: Literal["left", "right"],
    rank: int,
    refresh_proj: jax.Array | bool,
    cfg: GaLoreMuonConfig,
    proj_key: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Execute one GaLore-Muon step inside the compressed subspace.

    Returns ``(ambient_update [m, n], mom_new [r, n] | [m, r], proj_new [m, r] | [n, r])``.
    """
    gf = g.astype(jnp.float32)
    m, n = gf.shape
    r = _effective_rank((m, n), rank)
    st_dtype = jnp.bfloat16 if cfg.state_dtype == "bfloat16" else jnp.float32
    do_refresh = jnp.asarray(refresh_proj, dtype=jnp.bool_)

    def _new_proj(_: Any) -> Tuple[jax.Array, jax.Array]:
        p_new = galore_project_svd(
            gf,
            r,
            side=side,
            method=cfg.proj_method,
            key=proj_key,
            oversample=cfg.rsvd_oversample,
            power_iters=cfg.rsvd_power_iters,
        )
        m_prev_f = mom_prev.astype(jnp.float32)
        if cfg.align_momentum_on_refresh:
            # Tiny (r x r) overlap O = P_new^T P_old keeps ambient momentum aligned!
            overlap = p_new.T @ proj_prev.astype(jnp.float32)
            m_aligned = (overlap @ m_prev_f) if side == "left" else (m_prev_f @ overlap.T)
        else:
            m_aligned = jnp.zeros_like(m_prev_f)
        return p_new, m_aligned

    def _keep_proj(_: Any) -> Tuple[jax.Array, jax.Array]:
        return proj_prev.astype(jnp.float32), mom_prev.astype(jnp.float32)

    proj_f, mom_aligned = jax.lax.cond(do_refresh, _new_proj, _keep_proj, operand=None)

    # Project gradient into compact subspace: (r, n) or (m, r)
    g_sub = (proj_f.T @ gf) if side == "left" else (gf @ proj_f)
    mom_coef = jnp.float32(cfg.muon_momentum)
    mom_new = mom_coef * mom_aligned + g_sub
    upd_in = (g_sub + mom_coef * mom_new) if cfg.muon_nesterov else mom_new

    # Execute Muon Newton-Schulz-5 orthogonalization directly in compressed subspace!
    ortho_sub = newton_schulz_5(upd_in, steps=cfg.muon_ns_steps)

    # Lift back to ambient matrix space (isometric because proj_f.T @ proj_f == I_r)
    update_ambient = (proj_f @ ortho_sub) if side == "left" else (ortho_sub @ proj_f.T)
    scale_f = _ns_scale_factor(m, n, r, cfg.adjust_lr_fn, cfg.galore_scale)
    return update_ambient * jnp.float32(scale_f), mom_new.astype(st_dtype), proj_f.astype(st_dtype)


def galore_muon_memory_bytes(params: Any, cfg: GaLoreMuonConfig) -> Dict[str, int]:
    """Compute exact optimizer-state byte footprint vs AdamW and full Muon."""
    itemsize = 2 if cfg.state_dtype == "bfloat16" else 4
    galore_bytes = 0
    adamw_bytes = 0
    full_muon_bytes = 0
    total_params = 0
    projected_params = 0
    fallback_params = 0

    def _visit(path: Any, p: jax.Array) -> None:
        nonlocal galore_bytes, adamw_bytes, full_muon_bytes
        nonlocal total_params, projected_params, fallback_params
        if not hasattr(p, "shape"):
            return
        numel = int(math.prod(p.shape)) if p.shape else 1
        total_params += numel
        adamw_bytes += 2 * numel * 4       # m + v in FP32
        full_muon_bytes += numel * 4       # momentum buffer in FP32
        route = _param_route(path, p, cfg.rank)
        if route in ("galore_left", "galore_right"):
            m, n = int(p.shape[0]), int(p.shape[1])
            r = _effective_rank((m, n), cfg.rank)
            mom_numel = r * n if route == "galore_left" else m * r
            proj_numel = m * r if route == "galore_left" else n * r
            galore_bytes += (mom_numel + proj_numel) * itemsize
            projected_params += numel
        elif route == "muon_full":
            galore_bytes += numel * itemsize
            full_muon_bytes += 0
            projected_params += numel
        else:
            galore_bytes += 2 * numel * 4  # FP32 AdamW fallback moments
            fallback_params += numel

    jax.tree_util.tree_map_with_path(_visit, params)
    return {
        "total_params": total_params,
        "projected_params": projected_params,
        "fallback_params": fallback_params,
        "galore_muon_bytes": galore_bytes,
        "full_muon_bytes": full_muon_bytes,
        "adamw_fp32_bytes": adamw_bytes,
        "savings_vs_adamw_x": adamw_bytes / max(1, galore_bytes),
        "savings_vs_full_muon_x": full_muon_bytes / max(1, galore_bytes),
    }


class GaLoreMuon:
    """Pure-JAX GaLore-Muon optimizer with optional LR schedule & AdamW 1D fallback."""

    def __init__(
        self,
        cfg: GaLoreMuonConfig,
        sched_cfg: Optional[SchedulerConfig] = None,
        lr_multipliers: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg
        self.sched_cfg = sched_cfg
        self.lr_multipliers = lr_multipliers
        if sched_cfg is not None:
            opt_proxy = OptimizerConfig(name="muon", learning_rate=cfg.learning_rate)
            self.lr_fn = build_schedule(opt_proxy, sched_cfg)
        else:
            const_lr = jnp.float32(cfg.learning_rate)
            self.lr_fn = lambda _step: const_lr

    def init(self, params: Any) -> GaLoreMuonState:
        cfg = self.cfg
        st_dtype = jnp.bfloat16 if cfg.state_dtype == "bfloat16" else jnp.float32
        tdef = jax.tree_util.tree_structure(params)
        flat_p = jax.tree_util.tree_leaves(params)
        flat_routes = jax.tree_util.tree_leaves(
            jax.tree_util.tree_map_with_path(lambda path, p: _param_route(path, p, cfg.rank), params)
        )

        mom_list, proj_list, am_list, av_list = [], [], [], []
        for p, route in zip(flat_p, flat_routes):
            if route == "galore_left":
                m, n = p.shape
                r = _effective_rank((m, n), cfg.rank)
                mom_list.append(jnp.zeros((r, n), dtype=st_dtype))
                proj_list.append(_canonical_identity_proj(m, r, st_dtype))
                am_list.append(jnp.zeros((1,), dtype=jnp.float32))
                av_list.append(jnp.zeros((1,), dtype=jnp.float32))
            elif route == "galore_right":
                m, n = p.shape
                r = _effective_rank((m, n), cfg.rank)
                mom_list.append(jnp.zeros((m, r), dtype=st_dtype))
                proj_list.append(_canonical_identity_proj(n, r, st_dtype))
                am_list.append(jnp.zeros((1,), dtype=jnp.float32))
                av_list.append(jnp.zeros((1,), dtype=jnp.float32))
            elif route == "muon_full":
                mom_list.append(jnp.zeros_like(p, dtype=st_dtype))
                proj_list.append(jnp.zeros((1,), dtype=st_dtype))
                am_list.append(jnp.zeros((1,), dtype=jnp.float32))
                av_list.append(jnp.zeros((1,), dtype=jnp.float32))
            else:
                mom_list.append(jnp.zeros((1,), dtype=st_dtype))
                proj_list.append(jnp.zeros((1,), dtype=st_dtype))
                am_list.append(jnp.zeros_like(p, dtype=jnp.float32))
                av_list.append(jnp.zeros_like(p, dtype=jnp.float32))

        needs_master = cfg.master_weights_fp32 and any(
            hasattr(p, "dtype") and p.dtype != jnp.float32 for p in flat_p
        )
        master = (
            jax.tree_util.tree_map(lambda p: jnp.array(p, dtype=jnp.float32, copy=True), params)
            if needs_master
            else None
        )
        return GaLoreMuonState(
            step=jnp.int32(0),
            skipped_steps=jnp.int32(0),
            momentum=jax.tree_util.tree_unflatten(tdef, mom_list),
            proj=jax.tree_util.tree_unflatten(tdef, proj_list),
            adam_m=jax.tree_util.tree_unflatten(tdef, am_list),
            adam_v=jax.tree_util.tree_unflatten(tdef, av_list),
            master=master,
        )

    def _raw_update(
        self,
        params: Any,
        grads: Any,
        state: GaLoreMuonState,
        lr: jax.Array,
    ) -> Tuple[Any, GaLoreMuonState]:
        cfg = self.cfg
        st_dtype = jnp.bfloat16 if cfg.state_dtype == "bfloat16" else jnp.float32
        tdef = jax.tree_util.tree_structure(params)
        decay_mask = _default_decay_mask(params)
        mult_tree = _match_lr_mult(params, self.lr_multipliers)
        routes_tree = jax.tree_util.tree_map_with_path(lambda path, p: _param_route(path, p, cfg.rank), params)

        flat_p = jax.tree_util.tree_leaves(params)
        flat_g = jax.tree_util.tree_leaves(grads)
        flat_mom = jax.tree_util.tree_leaves(state.momentum)
        flat_proj = jax.tree_util.tree_leaves(state.proj)
        flat_am = jax.tree_util.tree_leaves(state.adam_m)
        flat_av = jax.tree_util.tree_leaves(state.adam_v)
        flat_master = jax.tree_util.tree_leaves(state.master) if state.master is not None else [None] * len(flat_p)
        flat_routes = jax.tree_util.tree_leaves(routes_tree)
        flat_wd = jax.tree_util.tree_leaves(decay_mask)
        flat_mult = jax.tree_util.tree_leaves(mult_tree)

        step_idx = state.step
        step_next = step_idx + jnp.int32(1)
        refresh_proj = (step_idx % jnp.int32(cfg.update_proj_gap)) == jnp.int32(0)

        b1 = jnp.float32(cfg.beta1)
        b2 = jnp.float32(cfg.beta2)
        eps = jnp.float32(cfg.eps)
        wd = jnp.float32(cfg.weight_decay)
        mom_coef = jnp.float32(cfg.muon_momentum)
        bc1 = jnp.float32(1.0) - b1 ** step_next.astype(jnp.float32)
        bc2 = jnp.float32(1.0) - b2 ** step_next.astype(jnp.float32)

        out_p, out_mom, out_proj, out_am, out_av, out_master = [], [], [], [], [], []
        for idx, (p, g, mom_s, proj_s, am_s, av_s, mp, route, do_wd, mult) in enumerate(
            zip(
                flat_p, flat_g, flat_mom, flat_proj, flat_am, flat_av,
                flat_master, flat_routes, flat_wd, flat_mult,
            )
        ):
            w = mp.astype(jnp.float32) if mp is not None else p.astype(jnp.float32)
            gf = g.astype(jnp.float32)
            eff_lr = lr.astype(jnp.float32) * jnp.float32(mult)

            if route in ("galore_left", "galore_right"):
                side: Literal["left", "right"] = "left" if route == "galore_left" else "right"
                proj_key = jax.random.fold_in(
                    jax.random.PRNGKey(cfg.proj_seed + idx * 1009), step_idx
                )
                upd, mom_new, proj_new = galore_subspace_step(
                    gf,
                    mom_s,
                    proj_s,
                    side=side,
                    rank=cfg.rank,
                    refresh_proj=refresh_proj,
                    cfg=cfg,
                    proj_key=proj_key,
                )
                if do_wd and cfg.weight_decay > 0.0:
                    w = w * (1.0 - eff_lr * wd)
                w_new = w - eff_lr * upd
                out_mom.append(mom_new)
                out_proj.append(proj_new)
                out_am.append(am_s)
                out_av.append(av_s)
            elif route == "muon_full":
                mom_f = mom_s.astype(jnp.float32)
                mom_new_f = mom_coef * mom_f + gf
                upd_in = (gf + mom_coef * mom_new_f) if cfg.muon_nesterov else mom_new_f
                ortho = newton_schulz_5(upd_in, steps=cfg.muon_ns_steps)
                m, n = p.shape
                scale_f = _ns_scale_factor(m, n, min(m, n), cfg.adjust_lr_fn, cfg.galore_scale)
                if do_wd and cfg.weight_decay > 0.0:
                    w = w * (1.0 - eff_lr * wd)
                w_new = w - eff_lr * jnp.float32(scale_f) * ortho
                out_mom.append(mom_new_f.astype(st_dtype))
                out_proj.append(proj_s)
                out_am.append(am_s)
                out_av.append(av_s)
            else:
                adam_lr = eff_lr * jnp.float32(cfg.adamw_lr_scale)
                m_new = b1 * am_s + (1.0 - b1) * gf
                v_new = b2 * av_s + (1.0 - b2) * (gf * gf)
                m_hat = m_new / bc1
                v_hat = v_new / bc2
                if do_wd and cfg.weight_decay > 0.0:
                    w = w * (1.0 - adam_lr * wd)
                w_new = w - adam_lr * m_hat / (jnp.sqrt(v_hat) + eps)
                out_mom.append(mom_s)
                out_proj.append(proj_s)
                out_am.append(m_new)
                out_av.append(jnp.maximum(v_new, jnp.float32(0.0)))

            out_p.append(w_new.astype(p.dtype))
            if mp is not None:
                out_master.append(w_new.astype(jnp.float32))

        return (
            jax.tree_util.tree_unflatten(tdef, out_p),
            GaLoreMuonState(
                step=step_next,
                skipped_steps=state.skipped_steps,
                momentum=jax.tree_util.tree_unflatten(tdef, out_mom),
                proj=jax.tree_util.tree_unflatten(tdef, out_proj),
                adam_m=jax.tree_util.tree_unflatten(tdef, out_am),
                adam_v=jax.tree_util.tree_unflatten(tdef, out_av),
                master=jax.tree_util.tree_unflatten(tdef, out_master) if state.master is not None else None,
            ),
        )

    def update(
        self,
        params: Any,
        grads: Any,
        state: GaLoreMuonState,
        *,
        lr_override: Optional[jax.Array] = None,
    ) -> Tuple[Any, GaLoreMuonState, Dict[str, jax.Array]]:
        """Clip gradients, guard against NaN/Inf, and apply one GaLore-Muon step."""
        is_finite = tree_is_finite(grads)
        lr = lr_override if lr_override is not None else self.lr_fn(state.step)
        clipped, raw_norm = clip_by_global_norm(grads, self.cfg.max_grad_norm)

        if not self.cfg.skip_nonfinite_grads:
            new_p, new_s = self._raw_update(params, clipped, state, lr)
            return new_p, new_s, {"grad_norm": raw_norm, "lr": lr, "skipped": jnp.bool_(False)}

        def _do_step(_: Any) -> Tuple[Any, GaLoreMuonState]:
            return self._raw_update(params, clipped, state, lr)

        def _skip_step(_: Any) -> Tuple[Any, GaLoreMuonState]:
            skipped_state = state._replace(skipped_steps=state.skipped_steps + jnp.int32(1))
            return params, skipped_state

        new_p, new_s = jax.lax.cond(is_finite, _do_step, _skip_step, operand=None)
        return new_p, new_s, {
            "grad_norm": jnp.where(is_finite, raw_norm, jnp.float32(0.0)),
            "lr": lr,
            "skipped": ~is_finite,
        }

    def memory_report(self, params: Any) -> Dict[str, int]:
        return galore_muon_memory_bytes(params, self.cfg)


def make_galore_muon(
    learning_rate: float = 1e-3,
    *,
    rank: int = 128,
    update_proj_gap: int = 50,
    weight_decay: float = 0.01,
    proj_method: Literal["svd", "rsvd"] = "svd",
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    galore_scale: float = 1.0,
    adjust_lr_fn: Literal["match_rms", "muon_rms", "spectral", "none"] = "match_rms",
    max_grad_norm: float = 1.0,
    state_dtype: Literal["float32", "bfloat16"] = "float32",
    sched_cfg: Optional[SchedulerConfig] = None,
    lr_multipliers: Optional[Any] = None,
    **kwargs: Any,
) -> GaLoreMuon:
    """Convenience factory returning a ready-to-use ``GaLoreMuon`` optimizer."""
    cfg = GaLoreMuonConfig(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        rank=rank,
        update_proj_gap=update_proj_gap,
        proj_method=proj_method,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_ns_steps=muon_ns_steps,
        galore_scale=galore_scale,
        adjust_lr_fn=adjust_lr_fn,
        max_grad_norm=max_grad_norm,
        state_dtype=state_dtype,
        **kwargs,
    )
    return GaLoreMuon(cfg, sched_cfg=sched_cfg, lr_multipliers=lr_multipliers)


# ---------------------------------------------------------------------------
# 2. Fast Walsh-Hadamard Transform & Outlier-Free INT4 / FP8 E4M3 QAT
# ---------------------------------------------------------------------------

def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def fast_walsh_hadamard(
    x: jax.Array,
    *,
    block_size: Optional[int] = None,
    normalize: bool = True,
) -> jax.Array:
    """Normalized ``O(K log K)`` Fast Walsh-Hadamard Transform along the last axis.

    Strictly orthogonal and involutory (``FWHT(FWHT(x)) == x``) when ``normalize=True``.
    - If ``block_size`` is set (power of 2 dividing ``K``), applies block-diagonal FWHT.
    - If ``K`` is not a power of 2 and ``block_size`` is ``None``, zero-pads to the next
      power of 2 (preserving exact inner products ``<FWHT(x), FWHT(w)> == <x, w>``) and
      returns the padded tensor of shape ``[..., K_pad]``.
    """
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    k = xf.shape[-1]
    if k <= 1:
        return x

    if block_size is not None:
        bs = int(block_size)
        if not _is_power_of_two(bs):
            raise ValueError(f"block_size must be a power of 2, got {bs}")
        if k % bs != 0:
            raise ValueError(f"Last dimension {k} must be divisible by block_size {bs}")
        y = xf.reshape(*xf.shape[:-1], k // bs, bs)
        dim = bs
    else:
        if _is_power_of_two(k):
            y = xf
            dim = k
        else:
            dim = _next_power_of_two(k)
            pad_spec = [(0, 0)] * (xf.ndim - 1) + [(0, dim - k)]
            y = jnp.pad(xf, pad_spec)

    stages = int(round(math.log2(dim)))
    lead_shape = y.shape[:-1]
    for s in range(stages):
        half = 1 << s
        grp = half << 1
        y_r = y.reshape(*lead_shape, dim // grp, 2, half)
        a = y_r[..., 0, :]
        b = y_r[..., 1, :]
        y = jnp.stack([a + b, a - b], axis=-2).reshape(*lead_shape, dim)

    if normalize:
        y = y * jnp.float32(1.0 / math.sqrt(float(dim)))

    if block_size is not None:
        y = y.reshape(*xf.shape[:-1], k)
    return y.astype(orig_dtype)


def compute_fwht_outlier_reduction(x: jax.Array, *, block_size: Optional[int] = None) -> Dict[str, float]:
    """Measure crest-factor (``max|x| / rms(x)``) reduction from Walsh-Hadamard rotation."""
    xf = x.astype(jnp.float32)
    xr = fast_walsh_hadamard(xf, block_size=block_size, normalize=True)
    rms_before = float(jnp.sqrt(jnp.mean(jnp.square(xf)) + jnp.float32(1e-12)))
    rms_after = float(jnp.sqrt(jnp.mean(jnp.square(xr)) + jnp.float32(1e-12)))
    cf_before = float(jnp.max(jnp.abs(xf))) / max(rms_before, 1e-12)
    cf_after = float(jnp.max(jnp.abs(xr))) / max(rms_after, 1e-12)
    return {
        "crest_before": cf_before,
        "crest_after": cf_after,
        "reduction_ratio": cf_before / max(cf_after, 1e-12),
    }


@dataclass(frozen=True)
class QATConfig:
    """Configuration for Walsh-Hadamard INT4/W4A8 and FP8 E4M3 QAT layers."""

    use_hadamard: bool = True
    hadamard_block_size: Optional[int] = None
    # INT4 QAT mode:
    #   "w4a8"  -> signed INT4 weights [-7,+7], TPU v6e-1 safe [-119,+119] decomposed W4A8 acts
    #   "w4a4"  -> signed INT4 weights [-7,+7], signed INT4 activations [-7,+7]
    #   "w4a16" -> signed INT4 weights [-7,+7], unquantized BF16/FP32 activations
    int4_mode: Literal["w4a8", "w4a4", "w4a16"] = "w4a8"
    weight_group_size: Optional[int] = 128  # None => 1-group (ideal after FWHT!)
    act_max_int8: int = INT4_ACT_MAX        # STRICTLY 119 on TPU v6e-1 (NEVER 120!)
    # FP8 E4M3FN options
    fp8_granularity: Literal["tensor", "channel", "block"] = "channel"
    fp8_block_size: int = 128
    # STE gradient clipping
    clip_ste: bool = True
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.act_max_int8 < 1 or self.act_max_int8 > 119:
            raise ValueError(
                f"act_max_int8 must be in [1, 119] to avoid TPU v6e int4 wraparound, got {self.act_max_int8}"
            )
        if self.int4_mode not in ("w4a8", "w4a4", "w4a16"):
            raise ValueError(f"Unknown int4_mode: {self.int4_mode!r}")
        if self.fp8_granularity not in ("tensor", "channel", "block"):
            raise ValueError(f"Unknown fp8_granularity: {self.fp8_granularity!r}")


def _ste_quantize(x: jax.Array, q: jax.Array, amax_bound: Optional[jax.Array], clip_ste: bool) -> jax.Array:
    """Straight-through estimator: exact ``q`` forward, identity (or clipped) grad backward."""
    if clip_ste and amax_bound is not None:
        x_pass = jnp.clip(x, -amax_bound, amax_bound)
    else:
        x_pass = x
    return x_pass + jax.lax.stop_gradient(q - x_pass)


def quantize_int4_ste(
    x: jax.Array,
    *,
    qmax: int = 7,
    group_size: Optional[int] = None,
    clip_ste: bool = True,
    eps: float = 1e-8,
) -> Tuple[jax.Array, jax.Array]:
    """Symmetric signed INT4 quantization (default ``[-7, +7]``) with STE.

    Returns ``(x_qat, scale)``.
    """
    xf = x.astype(jnp.float32)
    last = xf.shape[-1]
    qmax_f = jnp.float32(qmax)

    if group_size is not None and 0 < int(group_size) < last:
        g = int(group_size)
        pad = (g - (last % g)) % g
        if pad:
            xf_p = jnp.pad(xf, [(0, 0)] * (xf.ndim - 1) + [(0, pad)])
        else:
            xf_p = xf
        k_pad = xf_p.shape[-1]
        blocks = xf_p.reshape(*xf.shape[:-1], k_pad // g, g)
        amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
        scale = jnp.maximum(amax / qmax_f, jnp.float32(eps))
        qi = jnp.clip(jnp.rint(blocks / scale), -qmax_f, qmax_f)
        q_deq = (qi * scale).reshape(*xf.shape[:-1], k_pad)[..., :last]
        bound = jnp.broadcast_to(amax, blocks.shape).reshape(*xf.shape[:-1], k_pad)[..., :last]
        scale_out = scale
    else:
        amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        scale = jnp.maximum(amax / qmax_f, jnp.float32(eps))
        qi = jnp.clip(jnp.rint(xf / scale), -qmax_f, qmax_f)
        q_deq = qi * scale
        bound = amax
        scale_out = scale

    # Ensure strictly non-zero bound so zero tensors don't kill all gradients on init.
    safe_bound = jnp.maximum(bound, jnp.float32(eps))
    return _ste_quantize(xf, q_deq, safe_bound, clip_ste), scale_out


def quantize_w4a8_act_ste(
    x: jax.Array,
    *,
    act_max: int = INT4_ACT_MAX,
    clip_ste: bool = True,
    eps: float = 1e-8,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """TPU v6e-1 overflow-safe ``[-119, +119]`` decomposed W4A8 activation STE.

    Decomposes signed ``xi`` into ``x_hi = floor_divide(xi + 8, 16)`` in ``[-7, +7]``
    and ``x_lo = xi - 16 * x_hi`` in ``[-8, +7]``, guaranteeing zero INT4 wraparound!
    Returns ``(x_qat, x_hi, x_lo, scale)``.
    """
    if act_max < 1 or act_max > 119:
        raise ValueError(f"act_max must be in [1, 119], got {act_max}")
    xf = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    max_f = jnp.float32(act_max)
    scale = jnp.maximum(amax / max_f, jnp.float32(eps))
    xi = jnp.clip(jnp.rint(xf / scale), -max_f, max_f).astype(jnp.int32)
    x_hi = jnp.floor_divide(xi + jnp.int32(8), jnp.int32(16))  # strictly [-7, +7]
    x_lo = xi - jnp.int32(16) * x_hi                           # strictly [-8, +7]
    xi_recon = (jnp.int32(16) * x_hi + x_lo).astype(jnp.float32)
    x_deq = xi_recon * scale
    safe_bound = jnp.maximum(amax, jnp.float32(eps))
    x_qat = _ste_quantize(xf, x_deq, safe_bound, clip_ste)
    return x_qat, x_hi.astype(jnp.int8), x_lo.astype(jnp.int8), scale


def hadamard_int4_quantize_ste(
    x: jax.Array,
    cfg: Optional[QATConfig] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Walsh-Hadamard rotate + symmetric INT4 STE quantization returning ``(x_rot_qat, scale)``."""
    qcfg = cfg or QATConfig()
    x_in = fast_walsh_hadamard(x, block_size=qcfg.hadamard_block_size) if qcfg.use_hadamard else x
    return quantize_int4_ste(
        x_in,
        qmax=7,
        group_size=qcfg.weight_group_size,
        clip_ste=qcfg.clip_ste,
        eps=qcfg.eps,
    )


def hadamard_int4_qat_linear(
    x: jax.Array,
    weight: jax.Array,
    *,
    bias: Optional[jax.Array] = None,
    cfg: Optional[QATConfig] = None,
) -> jax.Array:
    """Walsh-Hadamard INT4 / W4A8 QAT linear layer: ``x @ weight.T (+ bias)``.

    Args:
        x: Activations of shape ``[..., K]``.
        weight: Weight matrix of shape ``[N, K]``.
        bias: Optional bias of shape ``[N]``.
        cfg: ``QATConfig`` controlling FWHT, group size, and ``w4a8``/``w4a4``/``w4a16``.
    """
    qcfg = cfg or QATConfig()
    orig_dtype = x.dtype

    # Rotate along reduction dim K (orthogonal FWHT preserves exact dot product!)
    if qcfg.use_hadamard:
        x_r = fast_walsh_hadamard(x.astype(jnp.float32), block_size=qcfg.hadamard_block_size)
        w_r = fast_walsh_hadamard(weight.astype(jnp.float32), block_size=qcfg.hadamard_block_size)
    else:
        x_r = x.astype(jnp.float32)
        w_r = weight.astype(jnp.float32)

    w_q, _w_scale = quantize_int4_ste(
        w_r,
        qmax=7,
        group_size=qcfg.weight_group_size,
        clip_ste=qcfg.clip_ste,
        eps=qcfg.eps,
    )

    if qcfg.int4_mode == "w4a8":
        x_q, _x_hi, _x_lo, _x_scale = quantize_w4a8_act_ste(
            x_r,
            act_max=qcfg.act_max_int8,
            clip_ste=qcfg.clip_ste,
            eps=qcfg.eps,
        )
    elif qcfg.int4_mode == "w4a4":
        x_q, _x_scale = quantize_int4_ste(
            x_r,
            qmax=7,
            group_size=None,
            clip_ste=qcfg.clip_ste,
            eps=qcfg.eps,
        )
    else:  # w4a16
        x_q = x_r

    y = jnp.matmul(x_q, w_q.T)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(orig_dtype)


def _round_to_fp8_e4m3fn_f32(x: jax.Array) -> jax.Array:
    """Exact pure-JAX simulation of IEEE/OCP FP8 E4M3FN value grid (max=448.0).

    Grid properties:
      - Finite max: ``448.0`` (``0x7E``; ``0x7F`` is NaN in E4M3FN).
      - Normal range: ``|x| >= 2^-6`` with 3 mantissa bits (step ``2^(floor(log2|x|) - 3)``).
      - Subnormal range: ``|x| < 2^-6`` with uniform step ``2^-9``.
    """
    xf = x.astype(jnp.float32)
    sign = jnp.sign(xf)
    mag = jnp.clip(jnp.abs(xf), jnp.float32(0.0), jnp.float32(FP8_E4M3_MAX))

    # Normal branch
    safe_mag = jnp.maximum(mag, jnp.float32(FP8_E4M3_MIN_NORMAL))
    exp = jnp.floor(jnp.log2(safe_mag))
    exp = jnp.clip(exp, jnp.float32(-6.0), jnp.float32(8.0))
    normal_step = jnp.exp2(exp - jnp.float32(3.0))
    q_normal = jnp.rint(mag / normal_step) * normal_step

    # Subnormal branch
    sub_step = jnp.float32(FP8_E4M3_SUBNORMAL_STEP)
    q_sub = jnp.rint(mag / sub_step) * sub_step

    q_mag = jnp.where(mag >= jnp.float32(FP8_E4M3_MIN_NORMAL), q_normal, q_sub)
    q_mag = jnp.minimum(q_mag, jnp.float32(FP8_E4M3_MAX))
    return sign * q_mag


def fp8_e4m3_quantize_ste(
    x: jax.Array,
    *,
    granularity: Literal["tensor", "channel", "block"] = "channel",
    block_size: int = 128,
    clip_ste: bool = True,
    eps: float = 1e-8,
) -> Tuple[jax.Array, jax.Array]:
    """Simulate FP8 E4M3FN dynamic quantization with Straight-Through Estimator.

    Returns ``(x_qat, scale)``.
    """
    xf = x.astype(jnp.float32)
    max_f = jnp.float32(FP8_E4M3_MAX)

    if granularity == "tensor":
        amax = jnp.max(jnp.abs(xf))
        scale = jnp.maximum(amax / max_f, jnp.float32(eps))
        q_deq = _round_to_fp8_e4m3fn_f32(xf / scale) * scale
        bound = jnp.maximum(amax, jnp.float32(eps))
        return _ste_quantize(xf, q_deq, bound, clip_ste), scale

    if granularity == "channel":
        amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
        scale = jnp.maximum(amax / max_f, jnp.float32(eps))
        q_deq = _round_to_fp8_e4m3fn_f32(xf / scale) * scale
        bound = jnp.maximum(amax, jnp.float32(eps))
        return _ste_quantize(xf, q_deq, bound, clip_ste), scale

    if granularity == "block":
        last = xf.shape[-1]
        bs = max(1, min(int(block_size), last))
        pad = (bs - (last % bs)) % bs
        xf_p = jnp.pad(xf, [(0, 0)] * (xf.ndim - 1) + [(0, pad)]) if pad else xf
        k_pad = xf_p.shape[-1]
        blocks = xf_p.reshape(*xf.shape[:-1], k_pad // bs, bs)
        amax = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
        scale = jnp.maximum(amax / max_f, jnp.float32(eps))
        q_deq = (_round_to_fp8_e4m3fn_f32(blocks / scale) * scale).reshape(*xf.shape[:-1], k_pad)[..., :last]
        bound = jnp.broadcast_to(jnp.maximum(amax, jnp.float32(eps)), blocks.shape).reshape(
            *xf.shape[:-1], k_pad
        )[..., :last]
        return _ste_quantize(xf, q_deq, bound, clip_ste), scale

    raise ValueError(f"Unknown FP8 granularity: {granularity!r}")


def fp8_e4m3_qat_linear(
    x: jax.Array,
    weight: jax.Array,
    *,
    bias: Optional[jax.Array] = None,
    cfg: Optional[QATConfig] = None,
) -> jax.Array:
    """FP8 E4M3FN QAT linear layer ``x @ weight.T (+ bias)`` with optional FWHT pre-rotation."""
    qcfg = cfg or QATConfig(use_hadamard=False)
    orig_dtype = x.dtype

    if qcfg.use_hadamard:
        x_r = fast_walsh_hadamard(x.astype(jnp.float32), block_size=qcfg.hadamard_block_size)
        w_r = fast_walsh_hadamard(weight.astype(jnp.float32), block_size=qcfg.hadamard_block_size)
    else:
        x_r = x.astype(jnp.float32)
        w_r = weight.astype(jnp.float32)

    x_q, _xs = fp8_e4m3_quantize_ste(
        x_r,
        granularity=qcfg.fp8_granularity,
        block_size=qcfg.fp8_block_size,
        clip_ste=qcfg.clip_ste,
        eps=qcfg.eps,
    )
    w_q, _ws = fp8_e4m3_quantize_ste(
        w_r,
        granularity=qcfg.fp8_granularity,
        block_size=qcfg.fp8_block_size,
        clip_ste=qcfg.clip_ste,
        eps=qcfg.eps,
    )
    y = jnp.matmul(x_q, w_q.T)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(orig_dtype)


__all__ = [
    "FP8_E4M3_MAX",
    "FP8_E4M3_MIN_NORMAL",
    "FP8_E4M3_SUBNORMAL_STEP",
    "GaLoreMuonConfig",
    "GaLoreMuonState",
    "GaLoreMuon",
    "make_galore_muon",
    "galore_project_svd",
    "galore_subspace_step",
    "galore_muon_memory_bytes",
    "fast_walsh_hadamard",
    "compute_fwht_outlier_reduction",
    "QATConfig",
    "quantize_int4_ste",
    "quantize_w4a8_act_ste",
    "hadamard_int4_quantize_ste",
    "hadamard_int4_qat_linear",
    "fp8_e4m3_quantize_ste",
    "fp8_e4m3_qat_linear",
]
