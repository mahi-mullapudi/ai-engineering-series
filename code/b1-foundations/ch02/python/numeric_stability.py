"""Numerically stable softmax, log-softmax, cross-entropy, and shape-checking matmul.

No dependencies. Every function works on plain Python lists representing
vectors or 2D matrices (list of lists). Demonstrates the numerical tricks
that keep real implementations from overflowing or underflowing.
"""
from __future__ import annotations

import math

# region: softmax
def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax using the max-subtraction trick.

    Without subtracting the max, exp(710) overflows float64 (Python raises
    OverflowError) and exp(-746) underflows to 0. Subtracting the max
    guarantees the largest exponential is exp(0) = 1.
    """
    max_val = max(logits)
    exps = [math.exp(x - max_val) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def log_softmax(logits: list[float]) -> list[float]:
    """Log-softmax: log(softmax(x)), computed without forming softmax first.

    log(softmax(x_i)) = x_i - max - log(sum(exp(x_j - max)))
    This avoids the intermediate softmax values that underflow to zero
    for non-max entries when the logits span a wide range.
    """
    max_val = max(logits)
    log_sum_exp = math.log(sum(math.exp(x - max_val) for x in logits))
    return [x - max_val - log_sum_exp for x in logits]
# endregion: softmax


# region: cross_entropy
def cross_entropy_from_logits(logits: list[float], target_index: int) -> float:
    """Cross-entropy loss from raw logits and a target class index.

    -log(softmax(logits)[target]) computed stably via log_softmax.
    """
    log_probs = log_softmax(logits)
    return -log_probs[target_index]


def kl_divergence(p: list[float], q: list[float]) -> float:
    """KL(P || Q) = sum(p_i * log(p_i / q_i)) for p_i > 0.

    Returns bits (log base 2). Skips entries where p_i == 0.
    """
    result = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            result += pi * math.log2(pi / qi)
    return result
# endregion: cross_entropy


# region: matmul
class ShapeMismatchError(Exception):
    """Raised when matrix dimensions do not align for multiplication."""
    pass


def checked_matmul(
    a: list[list[float]], b: list[list[float]]
) -> list[list[float]]:
    """Matrix multiply with a clear error naming the mismatched dimensions.

    A is (m x k), B is (k x n). If A's columns != B's rows, raises
    ShapeMismatchError naming both shapes and the mismatch.
    """
    m = len(a)
    if m == 0:
        raise ShapeMismatchError("matrix A has 0 rows")
    k_a = len(a[0])
    if len(b) == 0:
        raise ShapeMismatchError("matrix B has 0 rows")
    k_b = len(b)
    n = len(b[0])

    if k_a != k_b:
        raise ShapeMismatchError(
            f"cannot multiply ({m}x{k_a}) @ ({k_b}x{n}): "
            f"A has {k_a} columns but B has {k_b} rows"
        )

    result = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for p in range(k_a):
                s += a[i][p] * b[p][j]
            result[i][j] = s
    return result
# endregion: matmul


def main() -> None:
    print("=== Numerical stability demonstrations ===")
    print()

    # Overflow case: naive exp would produce inf
    large_logits = [1000.0, 1001.0, 1002.0]
    probs = softmax(large_logits)
    formatted = ", ".join(f"{p:.4f}" for p in probs)
    print(f"softmax([1000, 1001, 1002]) = [{formatted}]")
    print(f"  sum = {sum(probs):.6f}")
    print()

    # Cross-entropy
    logits = [2.0, 1.0, 0.1]
    loss = cross_entropy_from_logits(logits, target_index=0)
    print(f"cross_entropy([2.0, 1.0, 0.1], target=0) = {loss:.4f}")
    print()

    # Shape-checking matmul
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
    c = checked_matmul(a, b)
    rows = ", ".join("[" + ", ".join(str(int(v)) for v in row) + "]" for row in c)
    print(f"(2x3) @ (3x2) = [{rows}]")
    print()

    # Shape mismatch
    try:
        checked_matmul([[1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    except ShapeMismatchError as e:
        print(f"Shape error: {e}")


if __name__ == "__main__":
    main()
