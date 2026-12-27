"""Tests for numeric_stability module, including the overflow case that naive softmax fails."""
from __future__ import annotations

import math

from numeric_stability import (
    ShapeMismatchError,
    checked_matmul,
    cross_entropy_from_logits,
    kl_divergence,
    log_softmax,
    softmax,
)


def test_softmax_sums_to_one():
    result = softmax([1.0, 2.0, 3.0])
    assert abs(sum(result) - 1.0) < 1e-9


def test_softmax_overflow_case():
    """The key test: naive exp(1000) overflows to inf. Stable softmax handles it."""
    result = softmax([1000.0, 1001.0, 1002.0])
    assert all(math.isfinite(p) for p in result), f"got {result}"
    assert abs(sum(result) - 1.0) < 1e-9
    # The ratios should be the same as softmax([0, 1, 2])
    baseline = softmax([0.0, 1.0, 2.0])
    for a, b in zip(result, baseline):
        assert abs(a - b) < 1e-9


def test_naive_softmax_would_overflow():
    """Demonstrates that without the max trick, we get inf or OverflowError."""
    logits = [1000.0, 1001.0, 1002.0]
    try:
        naive_exps = [math.exp(x) for x in logits]
        # Some platforms return inf instead of raising
        assert any(math.isinf(e) for e in naive_exps)
    except OverflowError:
        pass  # Python raises OverflowError for math.exp(1000)


def test_log_softmax_consistency():
    logits = [2.0, 1.0, 0.1]
    log_probs = log_softmax(logits)
    probs = softmax(logits)
    for lp, p in zip(log_probs, probs):
        assert abs(lp - math.log(p)) < 1e-9


def test_cross_entropy_positive():
    loss = cross_entropy_from_logits([2.0, 1.0, 0.1], target_index=0)
    assert loss > 0.0


def test_cross_entropy_perfect_prediction():
    """When one logit dominates, loss approaches zero."""
    loss = cross_entropy_from_logits([100.0, 0.0, 0.0], target_index=0)
    assert loss < 1e-6


def test_kl_divergence_zero_for_identical():
    p = [0.25, 0.25, 0.25, 0.25]
    assert abs(kl_divergence(p, p)) < 1e-12


def test_kl_divergence_positive():
    p = [0.5, 0.3, 0.2]
    q = [0.33, 0.33, 0.34]
    assert kl_divergence(p, q) > 0


def test_matmul_correct():
    a = [[1.0, 2.0], [3.0, 4.0]]
    b = [[5.0, 6.0], [7.0, 8.0]]
    result = checked_matmul(a, b)
    assert result == [[19.0, 22.0], [43.0, 50.0]]


def test_matmul_shape_error():
    try:
        checked_matmul([[1.0, 2.0]], [[3.0], [4.0], [5.0]])
    except ShapeMismatchError as e:
        msg = str(e)
        assert "1x2" in msg and "3x1" in msg
    else:
        raise AssertionError("expected ShapeMismatchError")


def test_matmul_error_names_dimensions():
    try:
        checked_matmul([[1.0, 2.0, 3.0]], [[1.0, 2.0]])
    except ShapeMismatchError as e:
        assert "3 columns" in str(e) and "1 rows" in str(e)
    else:
        raise AssertionError("expected ShapeMismatchError")
