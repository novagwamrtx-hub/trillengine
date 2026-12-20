"""Unit tests for TrillEngine's Qwen4 Hadamard-1Group & bit-exact W4A8 decomposition."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.models.qwen4_hadamard import decompose_int8_to_int4_pair, make_hadamard


def test_make_hadamard_orthogonal_and_symmetric() -> None:
    for n in (16, 64, 512):
        h = make_hadamard(n)
        assert h.shape == (n, n)
        np.testing.assert_allclose(h, h.T, atol=1e-6)
        np.testing.assert_allclose(h @ h.T, np.eye(n, dtype=np.float32), atol=1e-5)


def test_make_hadamard_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError):
        make_hadamard(12)


def test_decompose_int8_to_int4_pair_exact_no_overflow() -> None:
    """Every integer in [-119, +119] must reconstruct bit-identically with ZERO int4 wraparound."""
    # Exact grid [-119..+119] scaled by 1.0 -> amax = 119 -> xsc = 1.0
    vals = jnp.arange(-119, 120, dtype=jnp.float32)[None, :]
    x_hi, x_lo, xsc = decompose_int8_to_int4_pair(vals)

    assert x_hi.dtype == jnp.int4
    assert x_lo.dtype == jnp.int4
    # Reconstruct in int32/float32 and verify exact identity!
    recon = (16.0 * x_hi.astype(jnp.float32) + x_lo.astype(jnp.float32)) * xsc
    np.testing.assert_allclose(np.asarray(recon), np.asarray(vals), atol=1e-5)

    # Specifically verify the +119 boundary (which +120 used to wrap from +8 to -8!)
    hi_max = int(np.asarray(x_hi)[0, -1])
    lo_max = int(np.asarray(x_lo)[0, -1])
    assert hi_max == 7
    assert lo_max == 7
    assert 16 * hi_max + lo_max == 119


def test_hadamard_rotated_w4a8_invariance() -> None:
    """Verify `(x @ H) @ (H^T @ W) == x @ W` and high cosine similarity under 1-group W4A8."""
    rng = np.random.default_rng(7)
    k, n = 512, 128
    h = make_hadamard(k)
    x = rng.standard_normal((8, k)).astype(np.float32)
    x[:, 5] *= 15.0  # heavy activation outlier!
    w = rng.standard_normal((k, n)).astype(np.float32)
    y_ref = x @ w

    # Exact float rotation invariance
    xr = x @ h
    wr = h.T @ w
    np.testing.assert_allclose(xr @ wr, y_ref, atol=1e-3, rtol=1e-3)

    # Quantize rotated W to 1-group INT4 and rotated X via bit-exact [-119, 119] int4 pair
    sw = np.maximum(np.max(np.abs(wr), axis=0, keepdims=True) / 7.0, 1e-8)
    wq = np.clip(np.rint(wr / sw), -7.0, 7.0).astype(np.int32)
    x_hi, x_lo, xsc = decompose_int8_to_int4_pair(jnp.asarray(xr))
    y_hat = (
        (16.0 * (x_hi.astype(jnp.float32) @ jnp.asarray(wq, jnp.float32))
         + (x_lo.astype(jnp.float32) @ jnp.asarray(wq, jnp.float32)))
        * xsc
        * jnp.asarray(sw, jnp.float32)
    )
    y_hat_np = np.asarray(y_hat)
    cos = float(np.sum(y_ref * y_hat_np) / (np.linalg.norm(y_ref) * np.linalg.norm(y_hat_np)))
    assert cos > 0.985, f"Expected Hadamard 1-group W4A8 cosine > 0.985, got {cos:.5f}"
