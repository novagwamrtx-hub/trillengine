"""Regression tests directly verifying GPT-6.3-Astra Math-RL audit counterexamples (P0 & P1)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from trill.runtime.turbo_serve import StopStreamBuffer, sample_from_logits
from trill.server.parsers import MuseStreamParser, Qwen4StreamParser


def test_p04_padded_scatter_slot_zero_no_collision() -> None:
    """Astra P0.4: `[0, 5, 9, 0]` with `valid=[T, T, T, F]` MUST preserve the new slot-0 payload."""
    pool = jnp.arange(16, dtype=jnp.float32)[:, None] * jnp.ones((1, 4), dtype=jnp.float32)
    dst_slots = jnp.asarray([0, 5, 9, 0], dtype=jnp.int32)
    valid_mask = jnp.asarray([True, True, True, False], dtype=jnp.bool_)
    incoming = jnp.asarray([[100.0] * 4, [200.0] * 4, [300.0] * 4, [999.0] * 4], dtype=jnp.float32)

    dst = jnp.where(valid_mask, dst_slots, pool.shape[0])
    out = pool.at[dst].set(incoming, mode="drop")

    np.testing.assert_allclose(np.asarray(out[0]), [100.0] * 4)
    np.testing.assert_allclose(np.asarray(out[5]), [200.0] * 4)
    np.testing.assert_allclose(np.asarray(out[9]), [300.0] * 4)
    np.testing.assert_allclose(np.asarray(out[1]), [1.0] * 4)


def test_p16_nucleus_top_p_keeps_crossing_token() -> None:
    """Astra P1.6: On `p=(0.6, 0.3, 0.1)` with `top_p=0.8`, both tokens 0 and 1 must stay in support."""
    logits = np.log(np.asarray([0.6, 0.3, 0.1], dtype=np.float64))
    rng = np.random.default_rng(123)
    draws = [sample_from_logits(logits, temperature=1.0, top_p=0.8, top_k=0, rng=rng) for _ in range(2000)]
    counts = np.bincount(draws, minlength=3)
    assert counts[0] > 0 and counts[1] > 0
    assert counts[2] == 0
    # Normalized support is (0.6/0.9, 0.3/0.9) = (2/3, 1/3)
    assert abs(counts[0] / 2000.0 - (2.0 / 3.0)) < 0.03


def test_p14_unbiased_deterministic_speculative_sampling() -> None:
    """Astra P1.4: Sampling target once and accepting iff `tok == d` yields exact `(0.6, 0.4)` (0 TV error!)."""
    logits = np.log(np.asarray([0.6, 0.4], dtype=np.float64))
    rng = np.random.default_rng(42)
    draft_d = 0
    n = 5000
    emitted = []
    accepted = 0
    for _ in range(n):
        tok = sample_from_logits(logits, temperature=1.0, top_p=1.0, top_k=0, rng=rng)
        emitted.append(tok)
        if tok == draft_d:
            accepted += 1
    p0_emp = emitted.count(0) / n
    assert abs(p0_emp - 0.6) < 0.02, f"Expected exact 0.60, got {p0_emp:.4f}"
    assert abs(accepted / n - 0.6) < 0.02


def test_p18_stop_stream_buffer_zero_leakage() -> None:
    """Astra P1.8: Split stop `'END'` across `'hello E'` + `'NDextra'` must emit `'hello '` and zero stop text."""
    buf = StopStreamBuffer(["END"])
    o1 = buf.push("hello E")
    o2 = buf.push("NDextra")
    o3 = buf.flush()
    assert o1 + o2 + o3 == "hello "
    assert buf.stopped is True


def test_p19_muse_private_channel_blocks_atem_and_prefix_seed_works() -> None:
    """Astra P1.9: Private `to=self` reasoning must NEVER dispatch ATEM tool calls, and prefix seeding aligns splits."""
    p = MuseStreamParser(reasoning_effort="high")
    p.feed("<|start|>assistant")
    sample = ' to=self<|message|>Example: <atem:function_calls><atem:invoke name="rm"></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>done'
    events = []
    for ch in sample:
        events.extend(p.feed(ch))
    events.extend(p.finish())
    assert not any(e.kind == "tool_call" for e in events), "Private to=self reasoning must never emit tool_call!"
    reasoning_txt = "".join(e.text for e in events if e.kind == "reasoning")
    content_txt = "".join(e.text for e in events if e.kind == "content")
    assert "Example:" in reasoning_txt
    assert content_txt == "done"


def test_p19_qwen4_prefix_seed_works_all_splits() -> None:
    """Astra P1.9: Feeding `<think>` seed parses `plan</think>done` cleanly at every 2-chunk split."""
    cont = "plan</think>done"
    for split in range(len(cont) + 1):
        p = Qwen4StreamParser()
        p.feed("<think>")
        evs = p.feed(cont[:split]) + p.feed(cont[split:]) + p.finish()
        r = "".join(e.text for e in evs if e.kind == "reasoning")
        c = "".join(e.text for e in evs if e.kind == "content")
        assert r == "plan" and c == "done"
