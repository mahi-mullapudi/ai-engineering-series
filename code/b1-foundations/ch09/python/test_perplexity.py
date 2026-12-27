"""Tests for perplexity.py — Book 1, Chapter 9."""
from __future__ import annotations

import math

from perplexity import (
    bits_per_byte,
    bits_to_nats,
    cross_entropy_nats,
    fit_power_law,
    nats_to_bits,
    perplexity,
    predict_loss,
)


def test_cross_entropy_single_token():
    # log(0.5) = -0.693... so CE should be 0.693
    lp = [math.log(0.5)]
    assert abs(cross_entropy_nats(lp) - 0.6931471805599453) < 1e-10


def test_cross_entropy_multiple():
    lps = [math.log(0.5), math.log(0.25), math.log(0.1)]
    expected = -(math.log(0.5) + math.log(0.25) + math.log(0.1)) / 3
    assert abs(cross_entropy_nats(lps) - expected) < 1e-10


def test_perplexity_of_uniform():
    # If the model assigns uniform 1/100 to 100 tokens, PPL = 100
    lps = [math.log(1 / 100)] * 50
    assert abs(perplexity(lps) - 100.0) < 1e-8


def test_perplexity_perfect():
    # Perfect prediction: log(1.0) = 0, PPL = 1
    lps = [0.0, 0.0, 0.0]
    assert abs(perplexity(lps) - 1.0) < 1e-10


def test_nats_bits_roundtrip():
    for val in [0.5, 1.0, 2.3, 7.0]:
        assert abs(bits_to_nats(nats_to_bits(val)) - val) < 1e-10


def test_nats_to_bits_known():
    # 1 nat = 1/ln(2) bits ≈ 1.4427
    assert abs(nats_to_bits(1.0) - 1.4426950408889634) < 1e-10


def test_bits_per_byte_tokeniser_comparison():
    """The case that shows raw perplexity is misleading.

    Model A: BPE tokeniser, avg 4.2 bytes/token, loss 2.3 nats.
    Model B: character tokeniser, 1.0 bytes/token, loss 0.7 nats.

    Raw perplexity: A = exp(2.3) ≈ 9.97, B = exp(0.7) ≈ 2.01.
    Perplexity says B is far better.

    BPB: A = (2.3/ln2)/4.2 ≈ 0.790, B = (0.7/ln2)/1.0 ≈ 1.010.
    BPB says A is actually better — it encodes each byte of text in fewer bits.
    """
    bpb_a = bits_per_byte(2.3, 4.2)
    bpb_b = bits_per_byte(0.7, 1.0)

    ppl_a = math.exp(2.3)
    ppl_b = math.exp(0.7)

    # Raw perplexity says B wins (lower is better)
    assert ppl_b < ppl_a

    # BPB says A wins (lower is better)
    assert bpb_a < bpb_b

    # Verify the numbers
    assert abs(bpb_a - (2.3 / math.log(2)) / 4.2) < 1e-10
    assert abs(bpb_b - (0.7 / math.log(2)) / 1.0) < 1e-10


def test_scaling_law_fit():
    compute = [1e17, 1e18, 1e19, 1e20, 1e21]
    loss = [3.4, 2.9, 2.5, 2.2, 2.0]
    a, b, c = fit_power_law(compute, loss)

    # The fit should reproduce the data reasonably (10% tolerance for a
    # simple log-linear fit without iterative refinement)
    for ci, li in zip(compute, loss):
        pred = predict_loss(ci, a, b, c)
        assert abs(pred - li) / li < 0.10, f"At C={ci}: pred={pred}, actual={li}"


def test_scaling_law_monotone():
    """More compute should always predict lower loss."""
    compute = [1e17, 1e18, 1e19, 1e20, 1e21]
    loss = [3.4, 2.9, 2.5, 2.2, 2.0]
    a, b, c = fit_power_law(compute, loss)

    predictions = [predict_loss(ci, a, b, c) for ci in compute]
    for i in range(len(predictions) - 1):
        assert predictions[i] > predictions[i + 1]
