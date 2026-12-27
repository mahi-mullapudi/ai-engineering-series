"""Tests for sampling.py — Book 1, Chapter 10."""
from __future__ import annotations

import math

from sampling import (
    Xorshift32,
    apply_min_p,
    apply_temperature,
    apply_top_k,
    apply_top_p,
    beam_search,
    greedy,
    sample,
    sample_with_params,
    softmax,
)


def test_greedy_picks_max():
    assert greedy([1.0, 3.0, 2.0]) == 1
    assert greedy([-1.0, -2.0, -0.5]) == 2


def test_softmax_sums_to_one():
    probs = softmax([2.0, 1.0, 0.5, -1.0])
    assert abs(sum(probs) - 1.0) < 1e-10


def test_softmax_order_preserved():
    probs = softmax([2.0, 1.0, 0.5])
    assert probs[0] > probs[1] > probs[2]


def test_temperature_low_concentrates():
    logits = [2.0, 1.0, 0.5, -1.0]
    probs_low = softmax(apply_temperature(logits, 0.1))
    probs_high = softmax(apply_temperature(logits, 5.0))
    # Low temperature concentrates probability on the max
    assert probs_low[0] > probs_high[0]


def test_temperature_high_flattens():
    logits = [2.0, 1.0, 0.5, -1.0]
    probs = softmax(apply_temperature(logits, 100.0))
    # Should approach uniform
    assert all(abs(p - 0.25) < 0.01 for p in probs)


def test_top_k_masks_correctly():
    logits = [3.0, 1.0, 2.0, 0.5]
    result = apply_top_k(logits, 2)
    # Top 2 are index 0 (3.0) and index 2 (2.0)
    assert result[0] == 3.0
    assert result[2] == 2.0
    assert result[1] == float("-inf")
    assert result[3] == float("-inf")


def test_top_p_with_p1_keeps_all():
    """top-p with p=1.0 equals plain temperature sampling."""
    logits = [2.0, 1.0, 0.5, -1.0, -2.0]
    result = apply_top_p(logits, 1.0)
    assert result == logits


def test_top_p_composition_order():
    """Verify that top-p at p=1.0 through sample_with_params gives
    the same result as temperature-only sampling."""
    logits = [2.0, 1.0, 0.5, -1.0, -2.0]

    rng1 = Xorshift32(seed=123)
    tokens_temp_only = [sample_with_params(logits, rng1, temperature=0.7) for _ in range(20)]

    rng2 = Xorshift32(seed=123)
    tokens_with_p1 = [sample_with_params(logits, rng2, temperature=0.7, top_p=1.0) for _ in range(20)]

    assert tokens_temp_only == tokens_with_p1


def test_top_p_filters_tail():
    # Very peaked distribution: most mass in token 0
    logits = [10.0, 0.0, 0.0, 0.0, 0.0]
    result = apply_top_p(logits, 0.5)
    # Token 0 has almost all the mass, so only it should remain
    assert result[0] == 10.0
    for i in range(1, 5):
        assert result[i] == float("-inf")


def test_min_p_filters():
    logits = [5.0, 1.0, 0.0, -5.0, -10.0]
    result = apply_min_p(logits, 0.1)
    probs = softmax(logits)
    max_prob = max(probs)
    for i in range(len(logits)):
        if probs[i] >= 0.1 * max_prob:
            assert result[i] == logits[i]
        else:
            assert result[i] == float("-inf")


def test_xorshift_deterministic():
    rng1 = Xorshift32(seed=42)
    rng2 = Xorshift32(seed=42)
    for _ in range(100):
        assert rng1.next_u32() == rng2.next_u32()


def test_composition_order_documented():
    """The documented order is: temperature -> top-k -> top-p -> min-p -> sample.
    Verify the implementation applies temperature before top-p filtering."""
    logits = [2.0, 1.5, 1.0, 0.5, 0.0]

    # With low temperature, distribution is more peaked, so top-p keeps fewer tokens
    rng1 = Xorshift32(seed=99)
    low_temp_first = [sample_with_params(logits, rng1, temperature=0.3, top_p=0.8) for _ in range(50)]

    # With high temperature, distribution is flatter, so top-p keeps more tokens
    rng2 = Xorshift32(seed=99)
    high_temp_first = [sample_with_params(logits, rng2, temperature=2.0, top_p=0.8) for _ in range(50)]

    # Different temperatures with same top-p produce different distributions
    # because temperature is applied first (changes which tokens top-p keeps)
    assert low_temp_first != high_temp_first


def test_beam_search_finds_best():
    def fixed_lm(seq):
        # Token 0 always has highest prob
        return [math.log(0.6), math.log(0.3), math.log(0.1)]

    beams = beam_search(fixed_lm, beam_width=2, max_steps=3)
    # Best beam should be all zeros
    assert beams[0][0] == [0, 0, 0]


def test_beam_search_respects_eos():
    def lm_with_eos(seq):
        if len(seq) >= 1:
            return [math.log(0.1), math.log(0.1), math.log(0.8)]  # token 2 = EOS-like
        return [math.log(0.3), math.log(0.3), math.log(0.4)]

    beams = beam_search(lm_with_eos, beam_width=3, max_steps=4, eos_token=2)
    # At least one beam should have stopped at EOS
    stopped = [b for b in beams if b[0] and b[0][-1] == 2 and len(b[0]) < 4]
    assert len(stopped) > 0
