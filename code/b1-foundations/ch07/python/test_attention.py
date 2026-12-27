"""Tests for the attention implementation — Book 1, Chapter 7."""
from __future__ import annotations

import math

from attention import (
    scaled_dot_product_attention,
    multi_head_attention,
    softmax,
    split_heads,
    merge_heads,
    render_attention,
)


def test_softmax_sums_to_one() -> None:
    result = softmax([1.0, 2.0, 3.0, 4.0])
    assert abs(sum(result) - 1.0) < 1e-12


def test_softmax_largest_gets_most_weight() -> None:
    result = softmax([0.0, 0.0, 10.0])
    assert result[2] > 0.99


def test_attention_rows_sum_to_one() -> None:
    """Each row of the attention weight matrix must sum to 1."""
    Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    K = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
    V = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

    _, weights = scaled_dot_product_attention(Q, K, V, causal=False)
    for i, row in enumerate(weights):
        assert abs(sum(row) - 1.0) < 1e-9, f"row {i} sums to {sum(row)}"


def test_causal_mask_zeros_upper_triangle() -> None:
    """Causal mask makes the upper triangle of the weight matrix exactly 0."""
    seq = 4
    d_k = 3
    Q = [[(i * d_k + j) * 0.1 for j in range(d_k)] for i in range(seq)]
    K = [[(i * d_k + j) * 0.1 + 0.5 for j in range(d_k)] for i in range(seq)]
    V = [[1.0] * d_k for _ in range(seq)]

    _, weights = scaled_dot_product_attention(Q, K, V, causal=True)
    for i in range(seq):
        for j in range(i + 1, seq):
            assert weights[i][j] == 0.0, (
                f"upper triangle not zero at ({i},{j}): {weights[i][j]}"
            )


def test_causal_rows_still_sum_to_one() -> None:
    """Even with the causal mask, rows still sum to 1."""
    seq = 5
    d_k = 2
    Q = [[(i + 1.0) / seq, (j + 1.0) / d_k] for i in range(seq) for j in range(1)]
    Q = [[(i + 1.0) * 0.1, (i + 1.0) * 0.2] for i in range(seq)]
    K = Q[:]
    V = [[1.0, 0.0] for _ in range(seq)]

    _, weights = scaled_dot_product_attention(Q, K, V, causal=True)
    for i, row in enumerate(weights):
        assert abs(sum(row) - 1.0) < 1e-9, f"row {i} sums to {sum(row)}"


def test_multi_head_splits_correctly() -> None:
    """Multi-head attention splits d_model evenly across heads."""
    seq, d_model, n_heads = 3, 4, 2
    X = [[(i * d_model + j) * 0.1 for j in range(d_model)] for i in range(seq)]

    output, all_weights = multi_head_attention(X, X, X, n_heads, causal=False)
    assert len(output) == seq
    assert len(output[0]) == d_model
    assert len(all_weights) == n_heads


def test_multi_head_causal_mask() -> None:
    """Multi-head + causal: every head has zero in the upper triangle."""
    seq, d_model, n_heads = 4, 4, 2
    X = [[(i + j + 1.0) * 0.1 for j in range(d_model)] for i in range(seq)]

    _, all_weights = multi_head_attention(X, X, X, n_heads, causal=True)
    for h, w in enumerate(all_weights):
        for i in range(seq):
            for j in range(i + 1, seq):
                assert w[i][j] == 0.0, f"head {h} upper triangle at ({i},{j})"


def test_render_attention_output() -> None:
    """render_attention returns a non-empty string with the right line count."""
    weights = [[0.9, 0.1], [0.3, 0.7]]
    text = render_attention(weights, row_labels=["a", "b"], col_labels=["x", "y"])
    lines = text.strip().split("\n")
    assert len(lines) == 3  # 1 header + 2 data rows


def test_without_scaling_softmax_saturates() -> None:
    """Show that without 1/sqrt(d_k), large d_k makes softmax saturate."""
    d_k = 64
    # Two vectors with components drawn from a fixed pattern
    q = [(1.0 if i % 2 == 0 else -1.0) * 0.5 for i in range(d_k)]
    k_same = q[:]
    k_diff = [-x for x in q]

    # Raw dot products (no scaling): magnitude is d_k * 0.25 = 16
    raw_same = sum(a * b for a, b in zip(q, k_same))  # = 16
    raw_diff = sum(a * b for a, b in zip(q, k_diff))  # = -16

    # softmax of [16, -16] — saturated to nearly 1
    probs = softmax([raw_same, raw_diff])
    assert probs[0] > 0.99999  # saturated

    # With scaling: [16/sqrt(64), -16/sqrt(64)] = [2, -2]
    scale = math.sqrt(d_k)
    probs_scaled = softmax([raw_same / scale, raw_diff / scale])
    # Now the distribution has meaningful entropy
    assert probs_scaled[0] < 0.99  # not saturated


if __name__ == "__main__":
    import sys
    # Minimal test runner for non-pytest environments
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            sys.exit(1)
    print(f"\n{len(tests)} tests passed.")
