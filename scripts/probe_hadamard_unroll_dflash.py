"""25-second mega-probe on tpu-v6e1:
1. Measure EXACT cosine & max error of Hadamard-rotated 1-group INT4 vs unrotated g=128/g=512 on real Qwen4 FP8 experts!
2. Measure EXACT 40L latency of unrolled tuple ragged_dot(i4,i4) (1-group Hadamard -> ONLY 2 ragged_dots/layer!)
   vs lax.scan dynamic_slice (proving the 31ms dead copy bug!).
3. Measure sparse M=4, 6, 8 active-expert verify latency (for 400+ tok/s MTP/DFlash-2!).
4. Download `RadixArk/Qwen4-35B-A3B-Dflash2` (~0.8 GiB, ~3s!) and inspect its config + safetensors keys!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from trill.models.qwen4_turbo import _PreadSafetensors


def make_hadamard(n: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix H [n, n] (H @ H.T = I)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def main() -> None:
    print("=== 1) REAL QWEN4 LAYER-10 EXPERT QUANTIZATION ACCURACY: UNROTATED vs HADAMARD-ROTATED ===", flush=True)
    p = Path("/content/models/qwen4-35b")
    idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    # Grab 16 experts from layer 10 (typical deep MoE layer)
    pref = "model.language_model.layers.10.mlp.experts"
    sf_cache = {}

    def _get(k):
        fn = idx[k]
        if fn not in sf_cache:
            sf_cache[fn] = _PreadSafetensors(str(p / fn))
        raw, dt = sf_cache[fn].get_raw(k)
        if dt == "BF16":
            return (raw.astype(np.uint32) << 16).view(np.float32)
        return raw

    def _deq(w_u8, sc):
        wf = jax.lax.bitcast_convert_type(jnp.asarray(w_u8), jnp.float8_e4m3fn).astype(jnp.float32)
        n, k = wf.shape
        return np.asarray((wf.reshape(n // 128, 128, k // 128, 128) * jnp.asarray(sc)[:, None, :, None]).reshape(n, k))

    gu_list, dn_list = [], []
    for e in range(16):
        g = _deq(_get(f"{pref}.{e}.gate_proj.weight"), _get(f"{pref}.{e}.gate_proj.weight_scale_inv"))
        u = _deq(_get(f"{pref}.{e}.up_proj.weight"), _get(f"{pref}.{e}.up_proj.weight_scale_inv"))
        d = _deq(_get(f"{pref}.{e}.down_proj.weight"), _get(f"{pref}.{e}.down_proj.weight_scale_inv"))
        gu_list.append(np.concatenate([g, u], axis=0).T)  # [2048, 1024]
        dn_list.append(d.T)                               # [512, 2048]
    for sf in sf_cache.values():
        sf.close()

    W_gu = jnp.asarray(np.stack(gu_list, 0))  # [16, 2048, 1024]
    W_dn = jnp.asarray(np.stack(dn_list, 0))  # [16, 512, 2048]
    key = jax.random.PRNGKey(42)
    # Realistic heavy-tailed activation (Gaussian + 1% 10x outliers like real SwiGLU / RMSNorm outputs!)
    x_gu = jax.random.normal(key, (16, 8, 2048))
    x_dn = jax.random.normal(jax.random.PRNGKey(43), (16, 8, 512))
    x_dn = x_dn.at[:, :, 7].mul(12.0).at[:, :, 113].mul(8.0)

    def _cos_snr(y_ref, y_hat):
        cos = float(jnp.sum(y_ref * y_hat) / (jnp.linalg.norm(y_ref) * jnp.linalg.norm(y_hat) + 1e-12))
        rel = float(jnp.linalg.norm(y_ref - y_hat) / (jnp.linalg.norm(y_ref) + 1e-12))
        return cos, rel

    def _eval_quant(x, W, gs: int, H_blk: int = 0):
        # x: [E, M, K], W: [E, K, N]
        y_ref = jnp.einsum("emk,ekn->emn", x, W)
        K = W.shape[1]
        if H_blk > 0:
            H = jnp.asarray(make_hadamard(H_blk))  # [B, B]
            nb = K // H_blk
            x_r = jnp.einsum("embk,kj->embj", x.reshape(x.shape[0], x.shape[1], nb, H_blk), H).reshape(x.shape)
            W_r = jnp.einsum("jk,ebkn->ebjn", H.T, W.reshape(W.shape[0], nb, H_blk, W.shape[2])).reshape(W.shape)
        else:
            x_r, W_r = x, W
        # Quantize W_r in groups of gs along K -> INT4 [-7, 7]
        ng = K // gs
        Wg = W_r.reshape(W.shape[0], ng, gs, W.shape[2])
        sw = jnp.maximum(jnp.max(jnp.abs(Wg), axis=2, keepdims=True) / 7.0, 1e-8)
        Wq = jnp.clip(jnp.rint(Wg / sw), -7.0, 7.0) * sw
        Wq = Wq.reshape(W.shape)
        # Quantize x_r per-token INT8 [-120, 120] (matching bit-exact W4A8!)
        sx = jnp.maximum(jnp.max(jnp.abs(x_r), axis=-1, keepdims=True) / 120.0, 1e-8)
        xq = jnp.clip(jnp.rint(x_r / sx), -120.0, 120.0) * sx
        y_hat = jnp.einsum("emk,ekn->emn", xq, Wq)
        return _cos_snr(y_ref, y_hat)

    print("  [gate_up K=2048, N=1024]:", flush=True)
    for name, gs, hb in [
        ("unrot g=128 (16g - Pass 2 baseline)", 128, 0),
        ("unrot g=512 (4g  - task-1100)",       512, 0),
        ("unrot g=2048 (1g per-col)",          2048, 0),
        ("HADAMARD-512  g=512 (4g)",            512, 512),
        ("HADAMARD-2048 g=2048 (1g SINGLE DOT!)", 2048, 2048),
        ("HADAMARD-256  g=2048 (1g SINGLE DOT!)", 2048, 256),
    ]:
        c, r = _eval_quant(x_gu, W_gu, gs, hb)
        print(f"    {name:40s} -> cos={c:.6f}, rel_err={r*100:.2f}%", flush=True)

    print("  [down_proj K=512, N=2048 (with 12x activation outliers!)]:", flush=True)
    for name, gs, hb in [
        ("unrot g=64  (8g - Pass 2 baseline)",  64, 0),
        ("unrot g=128 (4g)",                   128, 0),
        ("unrot g=512 (1g - task-1100)",       512, 0),
        ("HADAMARD-512 g=512 (1g SINGLE DOT!)", 512, 512),
        ("HADAMARD-128 g=512 (1g SINGLE DOT!)", 512, 128),
        ("HADAMARD-512 g=128 (4g)",            128, 512),
    ]:
        c, r = _eval_quant(x_dn, W_dn, gs, hb)
        print(f"    {name:40s} -> cos={c:.6f}, rel_err={r*100:.2f}%", flush=True)

    # 2) SPEED TEST: 1-GROUP HADAMARD RAGGED_DOT(i4,i4) (ONLY 2 CALLS/L!) vs 4+1 CALLS/L, UNROLLED vs SCAN!
    print("\n=== 2) SPEED CHECK: 1-GROUP HADAMARD (2 ragged_dots/L) ON EXISTING WARM _CACHED_Q4_GOD! ===", flush=True)
    _G = globals()
    if "_CACHED_Q4_GOD" in _G:
        _, gp, _ = _G["_CACHED_Q4_GOD"]
        # Use block0's 1 layer [256, 512, 2048] and reshape [4, 256, 512, 1024] -> [256, 2048, 1024] for 1-layer timing!
        w_dn_1 = gp.block0.qsa_moe.w_dn_i4  # [256, 512, 2048] int4
        w_gu_4 = gp.block0.qsa_moe.w_gu_i4  # [4, 256, 512, 1024] int4
        w_gu_1 = jnp.swapaxes(w_gu_4, 0, 1).reshape(256, 2048, 1024)
        H512 = jnp.asarray(make_hadamard(512), dtype=jnp.bfloat16)
        H256 = jnp.asarray(make_hadamard(256), dtype=jnp.bfloat16)

        def _w4a8_rd(x_bf, w_i4, gs):
            xf = x_bf.astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1, keepdims=True) / 120.0, 1e-8)
            xi = jnp.clip(jnp.rint(xf / xsc), -120.0, 120.0).astype(jnp.int32)
            xh = jnp.floor_divide(xi + 8, 16)
            xl = xi - 16 * xh
            xhilo = jnp.stack([xh.astype(jnp.int4), xl.astype(jnp.int4)], axis=1).reshape(-1, x_bf.shape[1])
            yh = jax.lax.ragged_dot(xhilo, w_i4, gs * 2, preferred_element_type=jnp.int32)
            y2 = yh.reshape(x_bf.shape[0], 2, w_i4.shape[2])
            return (16.0 * y2[:, 0].astype(jnp.float32) + y2[:, 1].astype(jnp.float32)) * xsc

        for M in (4, 6, 8, 32, 64, 128):
            x = jnp.ones((M * 8, 2048), dtype=jnp.bfloat16)
            # realistic random routing across 256 experts
            eids = jax.random.randint(jax.random.PRNGKey(M), (M * 8,), 0, 256)
            gs = jnp.bincount(eids, length=256)

            @jax.jit
            def _1g_layer(x, wgu, wdn, gs, h512):
                # Rotate K=2048 in 4 blocks of 512 (or H2048) + ONE ragged_dot!
                xr = jnp.einsum("mbk,kj->mbj", x.reshape(-1, 4, 512), h512).reshape(-1, 2048)
                gu = _w4a8_rd(xr, wgu, gs)
                act = (jax.nn.silu(gu[:, :512]) * gu[:, 512:]).astype(jnp.bfloat16)
                ar = jnp.dot(act, h512)
                return _w4a8_rd(ar, wdn, gs)

            y = _1g_layer(x, w_gu_1, w_dn_1, gs, H512); jax.block_until_ready(y)
            t0 = time.perf_counter()
            for _ in range(40):
                y = _1g_layer(x, w_gu_1, w_dn_1, gs, H512)
            jax.block_until_ready(y)
            dt_40 = (time.perf_counter() - t0) * 1e3
            print(f"  M={M:3d} (M*8={M*8:4d} active hits): 40L 1-group Hadamard ragged_dot = {dt_40:5.2f} ms ({dt_40/40:.3f} ms/L!)", flush=True)

        # ALSO test if dynamic_slice on stacked [9, 3, 256, 512, 2048] inside lax.scan caused the 31ms penalty!
        w_stack = gp.blocks_rest.gdn_moe.w_dn_i4  # [9, 3, 256, 512, 2048]
        x32 = jnp.ones((32 * 8, 512), dtype=jnp.bfloat16)
        gs32 = jnp.bincount(jax.random.randint(jax.random.PRNGKey(99), (256,), 0, 256), length=256)

        @jax.jit
        def _scan_ds(x, ws, gs):
            def _body(acc, bi):
                for j in range(3):
                    wl = jax.lax.dynamic_slice(ws, (bi, j, 0, 0, 0), (1, 1, 256, 512, 2048)).reshape(256, 512, 2048)
                    acc = acc + _w4a8_rd(x, wl, gs).sum()
                return acc, None
            o, _ = jax.lax.scan(_body, jnp.float32(0.0), jnp.arange(9, dtype=jnp.int32))
            return o

        @jax.jit
        def _unroll_idx(x, ws, gs):
            acc = jnp.float32(0.0)
            for bi in range(9):
                for j in range(3):
                    acc = acc + _w4a8_rd(x, ws[bi, j], gs).sum()
            return acc

        r1 = _scan_ds(x32, w_stack, gs32); jax.block_until_ready(r1)
        t0 = time.perf_counter()
        for _ in range(10): r1 = _scan_ds(x32, w_stack, gs32)
        jax.block_until_ready(r1)
        t_scan = (time.perf_counter() - t0) * 100.0

        r2 = _unroll_idx(x32, w_stack, gs32); jax.block_until_ready(r2)
        t0 = time.perf_counter()
        for _ in range(10): r2 = _unroll_idx(x32, w_stack, gs32)
        jax.block_until_ready(r2)
        t_unroll = (time.perf_counter() - t0) * 100.0
        print(f"  >>> 27L down_proj (B=32): lax.scan dynamic_slice = {t_scan:.2f} ms vs UNROLLED static slice = {t_unroll:.2f} ms!", flush=True)

    # 3) DOWNLOAD & INSPECT RadixArk/Qwen4-35B-A3B-Dflash2 (~0.8 GiB, ~3s!)
    print("\n=== 3) DOWNLOAD & INSPECT RadixArk/Qwen4-35B-A3B-Dflash2 ===", flush=True)
    from huggingface_hub import snapshot_download
    td0 = time.perf_counter()
    df_dir = snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/content/models/qwen4-dflash2")
    print(f"  Downloaded to {df_dir} in {time.perf_counter()-td0:.1f}s!", flush=True)
    cfg_p = Path(df_dir) / "config.json"
    if cfg_p.exists():
        print("  config.json:", cfg_p.read_text(), flush=True)
    for sf_p in sorted(Path(df_dir).glob("*.safetensors")):
        st = _PreadSafetensors(str(sf_p))
        print(f"  {sf_p.name}: {len(st.header)} tensors", flush=True)
        for k in sorted(st.header.keys())[:25]:
            print(f"    {k}: {st.header[k]['dtype']} {st.header[k]['shape']}", flush=True)
        st.close()


if __name__ == "__main__":
    main()
