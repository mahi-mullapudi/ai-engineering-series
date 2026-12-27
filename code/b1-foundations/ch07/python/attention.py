"""Scaled dot-product attention from scratch, with causal masking and multi-head.

Book 1, Chapter 7 — Project P3: Attention Visualizer.
Pure Python, no numpy.  Every operation uses plain lists and arithmetic so the
reader can trace every number.  The text renderer prints attention matrices as
ASCII heatmaps for inspection without a plotting library.

    python attention.py
    pytest test_attention.py
"""
from __future__ import annotations

import math
from typing import Sequence

# region: softmax
def softmax(xs: list[float]) -> list[float]:
    """Numerically stable softmax over a 1-D list."""
    mx = max(xs)
    exps = [math.exp(x - mx) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]
# endregion: softmax


# region: dot
def dot(a: list[float], b: list[float]) -> float:
    """Dot product of two equal-length vectors."""
    return sum(ai * bi for ai, bi in zip(a, b))
# endregion: dot


# region: matmul
def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix multiply a (m x k) by b (k x n), returning (m x n)."""
    n_cols = len(b[0])
    bt = list(zip(*b))  # transpose for column access
    return [[dot(row, list(col)) for col in bt] for row in a]
# endregion: matmul


# region: transpose
def transpose(m: list[list[float]]) -> list[list[float]]:
    """Transpose a 2-D list."""
    return [list(col) for col in zip(*m)]
# endregion: transpose


NEG_INF = float("-inf")


# region: scaled-dot-product-attention
def scaled_dot_product_attention(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    causal: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute attention(Q, K, V) and return (output, weights).

    Q: (seq_q, d_k)  — queries
    K: (seq_k, d_k)  — keys
    V: (seq_k, d_v)  — values
    causal: if True, mask future positions with -inf before softmax.

    Returns:
        output: (seq_q, d_v)
        weights: (seq_q, seq_k) — the attention matrix after softmax
    """
    d_k = len(Q[0])
    scale = math.sqrt(d_k)

    # scores = Q @ K^T / sqrt(d_k)
    KT = transpose(K)
    scores = matmul(Q, KT)
    scores = [[s / scale for s in row] for row in scores]

    # causal mask: set upper-triangle entries to -inf
    if causal:
        seq_q = len(scores)
        seq_k = len(scores[0])
        for i in range(seq_q):
            for j in range(seq_k):
                if j > i:
                    scores[i][j] = NEG_INF

    # softmax per row
    weights = [softmax(row) for row in scores]

    # output = weights @ V
    output = matmul(weights, V)
    return output, weights
# endregion: scaled-dot-product-attention


# region: split-heads
def split_heads(
    X: list[list[float]], n_heads: int
) -> list[list[list[float]]]:
    """Reshape (seq, d_model) into n_heads tensors of (seq, d_k).

    d_k = d_model // n_heads.  Returns a list of n_heads matrices.
    """
    d_model = len(X[0])
    d_k = d_model // n_heads
    heads: list[list[list[float]]] = []
    for h in range(n_heads):
        start = h * d_k
        heads.append([row[start : start + d_k] for row in X])
    return heads
# endregion: split-heads


# region: merge-heads
def merge_heads(heads: list[list[list[float]]]) -> list[list[float]]:
    """Concatenate head outputs back into (seq, d_model)."""
    seq_len = len(heads[0])
    return [
        [v for h in heads for v in h[t]]
        for t in range(seq_len)
    ]
# endregion: merge-heads


# region: multi-head-attention
def multi_head_attention(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    n_heads: int,
    causal: bool = False,
) -> tuple[list[list[float]], list[list[list[float]]]]:
    """Multi-head attention without learned projections.

    Splits Q, K, V into n_heads, runs attention on each head independently,
    and concatenates the results.  Projection matrices are omitted so the
    reader sees the splitting logic in isolation.

    Returns:
        output: (seq, d_model)
        all_weights: list of n_heads attention matrices, each (seq_q, seq_k)
    """
    q_heads = split_heads(Q, n_heads)
    k_heads = split_heads(K, n_heads)
    v_heads = split_heads(V, n_heads)

    outputs = []
    all_weights = []
    for qh, kh, vh in zip(q_heads, k_heads, v_heads):
        out, w = scaled_dot_product_attention(qh, kh, vh, causal=causal)
        outputs.append(out)
        all_weights.append(w)

    merged = merge_heads(outputs)
    return merged, all_weights
# endregion: multi-head-attention


# region: render-attention
def render_attention(
    weights: list[list[float]],
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
) -> str:
    """Render an attention matrix as a text heatmap.

    Each cell maps to one of five characters based on the weight magnitude:
      ' ' < 0.05, '.' < 0.20, 'o' < 0.50, 'O' < 0.80, '#' >= 0.80

    Returns a multi-line string ready to print.
    """
    seq_q = len(weights)
    seq_k = len(weights[0]) if weights else 0

    if row_labels is None:
        row_labels = [str(i) for i in range(seq_q)]
    if col_labels is None:
        col_labels = [str(j) for j in range(seq_k)]

    max_row_w = max(len(r) for r in row_labels) if row_labels else 0
    col_w = max(len(c) for c in col_labels) if col_labels else 1
    col_w = max(col_w, 1)

    def pick_char(v: float) -> str:
        if v < 0.05:
            return " "
        if v < 0.20:
            return "."
        if v < 0.50:
            return "o"
        if v < 0.80:
            return "O"
        return "#"

    lines: list[str] = []

    # header row
    header = " " * (max_row_w + 1) + "".join(c.center(col_w + 1) for c in col_labels)
    lines.append(header)

    for i, row in enumerate(weights):
        label = row_labels[i].rjust(max_row_w)
        cells = "".join(pick_char(w).center(col_w + 1) for w in row)
        lines.append(f"{label} {cells}")

    return "\n".join(lines)
# endregion: render-attention


# region: demo
def demo() -> None:
    """Run a small causal attention and print the matrix."""
    seq_len = 5
    d_model = 4
    n_heads = 2

    # deterministic input: position encoding-like pattern
    X = [
        [(i + 1.0) * (j + 1.0) / (d_model * seq_len) for j in range(d_model)]
        for i in range(seq_len)
    ]

    tokens = ["The", "cat", "sat", "on", "mat"]

    output, all_weights = multi_head_attention(X, X, X, n_heads, causal=True)

    for h, w in enumerate(all_weights):
        print(f"Head {h}:")
        print(render_attention(w, row_labels=tokens, col_labels=tokens))
        print()

    # verify rows sum to 1
    for w in all_weights:
        for row in w:
            assert abs(sum(row) - 1.0) < 1e-9, f"row sum {sum(row)}"

    # verify causal mask: upper triangle is 0
    for w in all_weights:
        for i, row in enumerate(w):
            for j in range(i + 1, len(row)):
                assert row[j] == 0.0, f"causal mask broken at ({i},{j})"

    print("All assertions passed.")
# endregion: demo


if __name__ == "__main__":
    demo()
