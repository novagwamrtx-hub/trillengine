"""Pallas/Mosaic TPU v6e-1 interpret-mode and static lowering-contract tests.

Executes every Pallas kernel path in `src/trill/kernels/` under JAX 0.12.1
`pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise",
uninitialized_memory="nan", dma_execution_mode="on_wait")` AND validates every
`pl.BlockSpec` directly against Mosaic TPU's `_check_block_mappings` rule
(last two dims divisible by (8, 128) or equal to overall array dims, HBM trivial
window, SMEM trivial window, index_map arity, and input_output_aliases bounds).
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic import core as tpu_core
from jax._src.pallas.mosaic import lowering as tpu_lowering
from jax._src.pallas.mosaic import tpu_info
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

qm = importlib.import_module("trill.kernels.quant_matmul")
pa = importlib.import_module("trill.kernels.paged_attention")
gdn = importlib.import_module("trill.kernels.gdn")
moe = importlib.import_module("trill.kernels.moe")
si = importlib.import_module("trill.kernels.sparse_indexer")


KERNELS_DIR = Path(__file__).resolve().parents[1] / "src" / "trill" / "kernels"
KERNEL_FILES = [
    KERNELS_DIR / "quant_matmul.py",
    KERNELS_DIR / "paged_attention.py",
    KERNELS_DIR / "gdn.py",
    KERNELS_DIR / "moe.py",
    KERNELS_DIR / "sparse_indexer.py",
]


class _CaptureMosaicValidator:
    """Temporarily wraps `pl.pallas_call` to validate Mosaic TPU lowering rules."""

    def __init__(self) -> None:
        self.calls = 0
        self.errors: list[str] = []
        self._orig = pl.pallas_call

    def __enter__(self):
        orig = self._orig
        outer = self

        def _wrapped(kernel, out_shape, *args, **kwargs):
            grid_spec = kwargs.get("grid_spec")
            compiler_params = kwargs.get("compiler_params")
            aliases = kwargs.get("input_output_aliases", {})
            interpret = kwargs.get("interpret", False)

            if interpret is False:
                outer.errors.append(f"{kernel.__name__}: expected interpret=InterpretParams on CPU")
            if compiler_params is not None and compiler_params.vmem_limit_bytes is not None:
                if compiler_params.vmem_limit_bytes > 96 * 1024 * 1024:
                    outer.errors.append(
                        f"{kernel.__name__}: vmem_limit_bytes={compiler_params.vmem_limit_bytes} > 96 MiB"
                    )

            fn = orig(kernel, out_shape, *args, **kwargs)

            def _caller(*call_args):
                outer.calls += 1
                if grid_spec is not None:
                    # Validate alias indices against flattened inputs (including scalar prefetch)
                    flat_in, _ = jax.tree_util.tree_flatten(call_args)
                    flat_out, _ = jax.tree_util.tree_flatten(out_shape)
                    nsp = getattr(grid_spec, "num_scalar_prefetch", 0)
                    for in_i, out_i in aliases.items():
                        if in_i < nsp:
                            outer.errors.append(
                                f"{kernel.__name__}: alias input {in_i} aliases scalar prefetch (nsp={nsp})"
                            )
                        if not (0 <= in_i < len(flat_in)) or not (0 <= out_i < len(flat_out)):
                            outer.errors.append(
                                f"{kernel.__name__}: alias ({in_i}->{out_i}) out of range "
                                f"(n_in={len(flat_in)}, n_out={len(flat_out)})"
                            )

                    # Validate BlockSpecs with Mosaic TPU's real `_check_block_mappings`
                    flat_in_arrs, in_tree = jax.tree_util.tree_flatten(call_args)
                    flat_out_specs, out_tree = jax.tree_util.tree_flatten(out_shape)
                    in_avals = tuple(
                        jax.core.ShapedArray(jnp.asarray(a).shape, jnp.asarray(a).dtype) for a in flat_in_arrs
                    )
                    out_avals = tuple(
                        jax.core.ShapedArray(s.shape, s.dtype) for s in flat_out_specs
                    )
                    in_origins = tuple(f"in[{i}]" for i in range(len(in_avals)))
                    out_origins = tuple(f"out[{i}]" for i in range(len(out_avals)))
                    try:
                        _, gm = pallas_core.get_grid_mapping(
                            grid_spec,
                            in_avals,
                            in_tree,
                            in_origins,
                            out_avals,
                            out_tree,
                            out_origins,
                        )
                        debug_info = SimpleNamespace(func_src_info=kernel.__name__)
                        # Inject TPU v6e info while running `_check_block_mappings`
                        v6e = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion.TPU_V6E, 1)
                        orig_get = tpu_lowering.tpu_info.get_tpu_info
                        tpu_lowering.tpu_info.get_tpu_info = lambda: v6e
                        try:
                            tpu_lowering._check_block_mappings(
                                gm.block_mappings, None, debug_info, tpu_core.CoreType.TC
                            )
                        finally:
                            tpu_lowering.tpu_info.get_tpu_info = orig_get
                    except Exception as exc:
                        outer.errors.append(f"{kernel.__name__}: Mosaic _check_block_mappings failed: {exc}")

                return fn(*call_args)

            return _caller

        pl.pallas_call = _wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        pl.pallas_call = self._orig


def _assert_close(got: jax.Array, ref: jax.Array, *, atol: float = 1e-2, rtol: float = 1e-2) -> None:
    g = got.astype(jnp.float32)
    r = ref.astype(jnp.float32)
    assert jnp.all(jnp.isfinite(g)), f"Non-finite values in Pallas output (min={jnp.min(g)}, max={jnp.max(g)})"
    assert jnp.allclose(g, r, atol=atol, rtol=rtol), (
        f"Mismatch: max_abs={float(jnp.max(jnp.abs(g - r))):.6f}, "
        f"max_rel={float(jnp.max(jnp.abs(g - r) / (jnp.abs(r) + 1e-6))):.6f}"
    )


def test_static_no_bare_if_on_program_id_and_vmem_limit():
    """Ensure no kernel branches with bare Python `if` on `pl.program_id(...)`."""
    for path in KERNEL_FILES:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                assert "program_id" not in test_src, (
                    f"{path.name}:{node.lineno}: bare `if` on program_id ({test_src}); use @pl.when(...)"
                )
        assert "DEFAULT_VMEM_LIMIT_BYTES" in src
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "DEFAULT_VMEM_LIMIT_BYTES":
                        val = eval(compile(ast.Expression(node.value), str(path), "eval"))
                        assert val <= 96 * 1024 * 1024, f"{path.name}: VMEM limit {val} > 96 MiB"


class TestQuantMatmulPallasInterpret:
    @pytest.mark.parametrize("m", [1, 4, 8, 17])
    @pytest.mark.parametrize("symmetric", [True, False])
    def test_w4_a16_interpret_and_mosaic_specs(self, m: int, symmetric: bool):
        key = jax.random.PRNGKey(10 + m + int(symmetric))
        kx, kw = jax.random.split(key)
        # Use realistic LLM weight scale (~0.05) so BF16 dot matches FP32 ref < 1e-2
        x = jax.random.normal(kx, (m, 256), jnp.bfloat16) * jnp.bfloat16(0.25)
        w_raw = jax.random.normal(kw, (256, 256), jnp.bfloat16) * jnp.bfloat16(0.05)
        w = qm.pack_w4_uint32(w_raw, group_size=128, symmetric=symmetric, scale_dtype=jnp.float16)

        with _CaptureMosaicValidator() as val:
            got = qm.quant_matmul(x, w, mode="pallas", prefer_int8_mxu=False)
        assert val.calls == 1 and not val.errors, val.errors
        ref = qm.quant_matmul(x, w, mode="jax", prefer_int8_mxu=False)
        _assert_close(got, ref, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_w2_a16_and_a8_int8_interpret_and_mosaic_specs(self, symmetric: bool):
        key = jax.random.PRNGKey(30 + int(symmetric))
        kx, kw = jax.random.split(key)
        x_dec = jax.random.normal(kx, (4, 256), jnp.bfloat16) * jnp.bfloat16(0.25)
        x_pre = jax.random.normal(kx, (256, 256), jnp.bfloat16) * jnp.bfloat16(0.25)
        w_raw = jax.random.normal(kw, (256, 256), jnp.bfloat16) * jnp.bfloat16(0.05)
        w2 = qm.pack_w2_uint32(w_raw, group_size=128, symmetric=symmetric, scale_dtype=jnp.float32)

        with _CaptureMosaicValidator() as val:
            got_a16 = qm.quant_matmul(x_dec, w2, mode="pallas", prefer_int8_mxu=False)
            got_a8 = qm.quant_matmul(x_pre, w2, mode="pallas", prefer_int8_mxu=True)
        assert val.calls == 2 and not val.errors, val.errors
        _assert_close(got_a16, qm.quant_matmul(x_dec, w2, mode="jax", prefer_int8_mxu=False))
        _assert_close(got_a8, qm.quant_matmul(x_pre, w2, mode="jax", prefer_int8_mxu=True))

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_w4_a8_int8_interpret_and_mosaic_specs(self, symmetric: bool):
        key = jax.random.PRNGKey(40 + int(symmetric))
        kx, kw = jax.random.split(key)
        x = jax.random.normal(kx, (256, 384), jnp.bfloat16) * jnp.bfloat16(0.25)
        w_raw = jax.random.normal(kw, (256, 384), jnp.bfloat16) * jnp.bfloat16(0.05)
        w4 = qm.pack_w4_uint32(w_raw, group_size=128, symmetric=symmetric, scale_dtype=jnp.float32)

        with _CaptureMosaicValidator() as val:
            got = qm.quant_matmul(x, w4, mode="pallas", prefer_int8_mxu=True)
        assert val.calls == 1 and not val.errors, val.errors
        ref = qm.quant_matmul(x, w4, mode="jax", prefer_int8_mxu=True)
        _assert_close(got, ref, atol=1e-2, rtol=1e-2)

    def test_int8_row_a8_interpret_and_mosaic_specs(self):
        key = jax.random.PRNGKey(50)
        kx, kw = jax.random.split(key)
        x = jax.random.normal(kx, (256, 256), jnp.bfloat16) * jnp.bfloat16(0.25)
        w_raw = jax.random.normal(kw, (256, 256), jnp.bfloat16) * jnp.bfloat16(0.05)
        w = qm.pack_int8_row(w_raw)

        with _CaptureMosaicValidator() as val:
            got = qm.quant_matmul(x, w, mode="pallas", prefer_int8_mxu=True)
        assert val.calls == 1 and not val.errors, val.errors
        ref = qm.quant_matmul(x, w, mode="jax", prefer_int8_mxu=True)
        _assert_close(got, ref, atol=1e-2, rtol=1e-2)

    def test_muse_int4_nvfp4_mxfp4_fp8_interpret_and_mosaic_specs(self):
        key = jax.random.PRNGKey(60)
        kx, kw, ks = jax.random.split(key, 3)
        x = jax.random.normal(kx, (4, 512), jnp.bfloat16) * jnp.bfloat16(0.25)
        w_raw = jax.random.normal(kw, (256, 512), jnp.bfloat16) * jnp.bfloat16(0.05)

        q_u8 = jax.random.randint(kw, (256, 256), 0, 256, jnp.uint8)
        m_scale = (jax.random.uniform(ks, (256, 2), minval=0.005, maxval=0.02)).astype(jnp.float16)
        m_off = (jax.random.uniform(ks, (256, 2), minval=-8.5, maxval=-6.5)).astype(jnp.float16)

        cases = [
            ("muse_int4_g256", qm.from_muse_int4(q_u8, m_scale, m_off, group_size=256)),
            ("nvfp4_g16", qm.pack_nvfp4(w_raw, group_size=16)),
            ("mxfp4_g32", qm.pack_mxfp4(w_raw, group_size=32)),
            ("fp8_b128", qm.pack_fp8_b128(w_raw, block_size=128)),
        ]
        for name, w in cases:
            with _CaptureMosaicValidator() as val:
                got = qm.quant_matmul(x, w, mode="pallas")
            assert val.calls == 1 and not val.errors, f"{name}: {val.errors}"
            ref = qm.quant_matmul(x, w, mode="jax")
            _assert_close(got, ref, atol=1e-2, rtol=1e-2)

    def test_muse_repack_preserves_f16_precision_in_pallas(self):
        key = jax.random.PRNGKey(65)
        kx, kq, ks = jax.random.split(key, 3)
        x = jax.random.normal(kx, (8, 512), jnp.bfloat16) * jnp.bfloat16(0.25)
        q_u8 = jax.random.randint(kq, (256, 256), 0, 256, jnp.uint8)
        scale = jax.random.uniform(ks, (256, 2), minval=0.005, maxval=0.02).astype(jnp.float16)
        # Offset near -7.992 where BF16 loses 3 mantissa bits
        offset = jnp.full((256, 2), -7.992, dtype=jnp.float16)
        w_orig = qm.from_muse_int4(q_u8, scale, offset, group_size=256, repack_to_w4=False)
        w_rep = qm.from_muse_int4(q_u8, scale, offset, group_size=256, repack_to_w4=True)

        with _CaptureMosaicValidator() as val:
            got = qm.quant_matmul(x, w_rep, mode="pallas")
        assert val.calls == 1 and not val.errors, val.errors
        ref = qm.quant_matmul(x, w_orig, mode="jax")
        _assert_close(got, ref, atol=1e-2, rtol=1e-2)


class TestPagedAttentionPallasInterpret:
    @pytest.mark.parametrize("cache_dtype", [jnp.bfloat16, jnp.int8, jnp.float8_e4m3fn])
    def test_kv_cache_update_and_rpa_v3_interpret(self, cache_dtype):
        key = jax.random.PRNGKey(100)
        kq, kk, kv = jax.random.split(key, 3)
        num_pages, page_size, num_kv_heads, num_q_heads, head_dim = 8, 16, 2, 16, 128
        kv_cache, kv_scales = pa.allocate_kv_cache(num_pages, page_size, num_kv_heads, head_dim, dtype=cache_dtype)

        # Mixed batch: seq0 has 20 tokens across 2 pages, seq1 has 3 tokens in 1 page
        # Multiple tokens share the same physical page to stress sequential RMW safety!
        cu_q_lens = jnp.array([0, 20, 23], dtype=jnp.int32)
        kv_lens = jnp.array([20, 3], dtype=jnp.int32)
        block_tables = jnp.array([[3, 1, 0], [5, 0, 0]], dtype=jnp.int32)
        distribution = jnp.array([0, 2, 2], dtype=jnp.int32)

        q = jax.random.normal(kq, (23, num_q_heads, head_dim), jnp.bfloat16) * jnp.bfloat16(0.2)
        k = jax.random.normal(kk, (23, num_kv_heads, head_dim), jnp.bfloat16) * jnp.bfloat16(0.2)
        v = jax.random.normal(kv, (23, num_kv_heads, head_dim), jnp.bfloat16) * jnp.bfloat16(0.2)

        with _CaptureMosaicValidator() as val:
            out_p, cache_p, scales_p = pa.ragged_paged_attention(
                q,
                kv_cache,
                kv_lens,
                block_tables,
                cu_q_lens,
                distribution,
                k=k,
                v=v,
                kv_scales=kv_scales,
                softcap=20.0,
                mode="pallas",
            )
        assert val.calls == 2 and not val.errors, val.errors

        out_j, cache_j, scales_j = pa.ragged_paged_attention(
            q,
            kv_cache,
            kv_lens,
            block_tables,
            cu_q_lens,
            distribution,
            k=k,
            v=v,
            kv_scales=kv_scales,
            softcap=20.0,
            mode="jax",
        )
        assert jnp.array_equal(cache_p, cache_j)
        if scales_j is not None:
            _assert_close(scales_p, scales_j, atol=1e-5, rtol=1e-5)
        _assert_close(out_p, out_j, atol=1e-2, rtol=1e-2)

    def test_rpa_v3_sliding_window_interpret(self):
        key = jax.random.PRNGKey(110)
        kq, kk, kv = jax.random.split(key, 3)
        kv_cache, kv_scales = pa.allocate_kv_cache(8, 16, 2, 128, dtype=jnp.bfloat16)
        cu_q_lens = jnp.array([0, 36], dtype=jnp.int32)
        kv_lens = jnp.array([36], dtype=jnp.int32)
        block_tables = jnp.array([[2, 4, 6]], dtype=jnp.int32)
        distribution = jnp.array([0, 1, 1], dtype=jnp.int32)
        q = jax.random.normal(kq, (36, 16, 128), jnp.bfloat16) * jnp.bfloat16(0.2)
        k = jax.random.normal(kk, (36, 2, 128), jnp.bfloat16) * jnp.bfloat16(0.2)
        v = jax.random.normal(kv, (36, 2, 128), jnp.bfloat16) * jnp.bfloat16(0.2)

        with _CaptureMosaicValidator() as val:
            out_p, _, _ = pa.ragged_paged_attention(
                q, kv_cache, kv_lens, block_tables, cu_q_lens, distribution,
                k=k, v=v, kv_scales=kv_scales, sliding_window=18, mode="pallas",
            )
        assert val.calls == 2 and not val.errors, val.errors
        out_j, _, _ = pa.ragged_paged_attention(
            q, kv_cache, kv_lens, block_tables, cu_q_lens, distribution,
            k=k, v=v, kv_scales=kv_scales, sliding_window=18, mode="jax",
        )
        _assert_close(out_p, out_j, atol=1e-2, rtol=1e-2)


class TestGDNPallasInterpret:
    @pytest.mark.parametrize("k_tokens", [1, 4])
    def test_gdn_decode_mtp_verify_interpret(self, k_tokens: int):
        key = jax.random.PRNGKey(200 + k_tokens)
        kq, kk, kv, kg, kb, ks = jax.random.split(key, 6)
        bsz, h_k, h_v, d_k, d_v = 2, 2, 4, 32, 32
        q = jax.random.normal(kq, (bsz, k_tokens, h_k, d_k), jnp.bfloat16)
        k = jax.random.normal(kk, (bsz, k_tokens, h_k, d_k), jnp.bfloat16)
        v = jax.random.normal(kv, (bsz, k_tokens, h_v, d_v), jnp.bfloat16)
        g = -jax.nn.softplus(jax.random.normal(kg, (bsz, k_tokens, h_v), jnp.float32))
        beta = jax.nn.sigmoid(jax.random.normal(kb, (bsz, k_tokens, h_v), jnp.float32))
        s0 = jax.random.normal(ks, (bsz, h_v, d_k, d_v), jnp.float32) * 0.1

        with _CaptureMosaicValidator() as val:
            out_p, sf_p, cand_p = gdn.gdn_decode_mtp_verify(q, k, v, g, beta, s0, mode="pallas")
        assert val.calls == 1 and not val.errors, val.errors

        out_j, sf_j, cand_j = gdn.gdn_decode_mtp_verify(q, k, v, g, beta, s0, mode="jax")
        _assert_close(out_p, out_j, atol=1e-2, rtol=1e-2)
        _assert_close(sf_p, sf_j, atol=1e-4, rtol=1e-4)
        _assert_close(cand_p, cand_j, atol=1e-4, rtol=1e-4)

    def test_gdp_h3_decode_interpret(self):
        key = jax.random.PRNGKey(210)
        kq, kk, kv, kg, kb = jax.random.split(key, 5)
        bsz, k_tokens, h_k, h_v, h_hh, d = 1, 3, 2, 2, 3, 16
        q = jax.random.normal(kq, (bsz, k_tokens, h_k, d), jnp.float32)
        k = jax.random.normal(kk, (bsz, k_tokens, h_k, h_hh, d), jnp.float32)
        v = jax.random.normal(kv, (bsz, k_tokens, h_v, h_hh, d), jnp.float32)
        g = -jax.nn.softplus(jax.random.normal(kg, (bsz, k_tokens, h_v), jnp.float32))
        beta = jax.nn.sigmoid(jax.random.normal(kb, (bsz, k_tokens, h_v, h_hh), jnp.float32))

        with _CaptureMosaicValidator() as val:
            out_p, sf_p, cand_p = gdn.gdp_decode_mtp_verify(q, k, v, g, beta, mode="pallas")
        assert val.calls == 1 and not val.errors, val.errors
        out_j, sf_j, cand_j = gdn.gdp_decode_mtp_verify(q, k, v, g, beta, mode="jax")
        _assert_close(out_p, out_j, atol=1e-4, rtol=1e-4)
        _assert_close(sf_p, sf_j, atol=1e-4, rtol=1e-4)
        _assert_close(cand_p, cand_j, atol=1e-4, rtol=1e-4)


class TestMoEPallasInterpret:
    @pytest.mark.parametrize("activation", ["swiglu", "clamped_relu2"])
    def test_tiered_moe_indirect_interpret(self, activation: str):
        key = jax.random.PRNGKey(300 + (0 if activation == "swiglu" else 1))
        kx, kw1, kw2, kh = jax.random.split(key, 4)
        t, hidden, inter, top_k, s_hot, e_total = 3, 128, 64, 4, 4, 8
        w1_out = 2 * inter if activation == "swiglu" else inter
        x = jax.random.normal(kx, (t, hidden), jnp.bfloat16)
        slot_w1 = jax.random.normal(kw1, (s_hot, hidden, w1_out), jnp.bfloat16) * jnp.bfloat16(0.05)
        slot_w2 = jax.random.normal(kw2, (s_hot, inter, hidden), jnp.bfloat16) * jnp.bfloat16(0.05)
        slot_map = jnp.array([2, -1, 0, -1, 3, 1, -1, -1], dtype=jnp.int32)
        topk_ids = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7], [2, 0, 1, 5]], dtype=jnp.int32)
        topk_weights = jnp.array(
            [[0.5, 0.02, 0.3, 0.18], [0.4, 0.35, 0.2, 0.05], [0.25, 0.25, 0.25, 0.25]],
            dtype=jnp.float32,
        )
        host_out = jax.random.normal(kh, (t, top_k, hidden), jnp.bfloat16) * jnp.bfloat16(0.1)

        with _CaptureMosaicValidator() as val:
            res_p = moe.tiered_moe_indirect(
                x, topk_ids, topk_weights, slot_w1, slot_w2, slot_map,
                activation=activation, miss_skip_w=0.06, host_miss_outputs=host_out, mode="pallas",
            )
        assert val.calls == 1 and not val.errors, val.errors
        res_j = moe.tiered_moe_indirect(
            x, topk_ids, topk_weights, slot_w1, slot_w2, slot_map,
            activation=activation, miss_skip_w=0.06, host_miss_outputs=host_out, mode="jax",
        )
        assert jnp.array_equal(res_p.miss_mask, res_j.miss_mask)
        assert jnp.array_equal(res_p.skipped_mask, res_j.skipped_mask)
        _assert_close(res_p.output, res_j.output, atol=1e-2, rtol=1e-2)


class TestSparseIndexerPallasInterpret:
    @pytest.mark.parametrize("sk_total", [128, 160])
    def test_mistral5_dsa_indexer_interpret(self, sk_total: int):
        key = jax.random.PRNGKey(400 + sk_total)
        kq, kk, kw = jax.random.split(key, 3)
        bsz, sq, n_heads, d_idx, topk = 2, 3, 4, 32, 16
        q = jax.random.normal(kq, (bsz, sq, n_heads, d_idx), jnp.float32)
        k = jax.random.normal(kk, (bsz, sk_total, d_idx), jnp.float32)
        w = jax.random.uniform(kw, (bsz, sq, n_heads), minval=0.1, maxval=1.0)
        past_len = jnp.array([sk_total - sq, sk_total - sq - 10], dtype=jnp.int32)

        with _CaptureMosaicValidator() as val:
            idx_p, cache_p = si.mistral5_dsa_indexer(
                q, k, w, past_len=past_len, topk=topk, apply_k_norm=True, mode="pallas"
            )
        assert val.calls == 1 and not val.errors, val.errors
        idx_j, cache_j = si.mistral5_dsa_indexer(
            q, k, w, past_len=past_len, topk=topk, apply_k_norm=True, mode="jax"
        )
        _assert_close(cache_p, cache_j, atol=1e-5, rtol=1e-5)
        # Compare selected sets (tie-breaking order may vary negligibly)
        for b in range(bsz):
            for s in range(sq):
                assert set(map(int, idx_p[b, s])) == set(map(int, idx_j[b, s])), (
                    f"b={b}, s={s}: {idx_p[b, s]} vs {idx_j[b, s]}"
                )

    def test_qwen4_qsa_indexer_interpret_non_128_blocks(self):
        key = jax.random.PRNGKey(450)
        kq, kk = jax.random.split(key)
        bsz, sq, n_heads, d_idx, compress_ratio = 2, 4, 4, 32, 4
        # Provide 160-block compressed cache so max_blocks == 160 (stresses bkv=32 dividing 160!)
        sk_new = 160 * compress_ratio
        q = jax.random.normal(kq, (bsz, sq, n_heads, d_idx), jnp.float32)
        k = jax.random.normal(kk, (bsz, sk_new, d_idx), jnp.float32)
        comp_cache = jnp.zeros((bsz, 160, d_idx), jnp.float32)
        past_len = jnp.array([sk_new - sq, sk_new - sq - 16], dtype=jnp.int32)

        with _CaptureMosaicValidator() as val:
            idx_p, cache_p, *_ = si.qwen4_qsa_indexer(
                q, k, compressed_k_cache=comp_cache, past_len=past_len,
                compress_ratio=compress_ratio, budget=32, mode="pallas"
            )
        assert val.calls == 1 and not val.errors, val.errors
        idx_j, cache_j, *_ = si.qwen4_qsa_indexer(
            q, k, compressed_k_cache=comp_cache, past_len=past_len,
            compress_ratio=compress_ratio, budget=32, mode="jax"
        )
        _assert_close(cache_p, cache_j, atol=1e-5, rtol=1e-5)
        for b in range(bsz):
            for s in range(sq):
                assert set(map(int, idx_p[b, s])) == set(map(int, idx_j[b, s])), (
                    f"b={b}, s={s}: {idx_p[b, s]} vs {idx_j[b, s]}"
                )
