"""Cross-entropy, perplexity, and scaling-law utilities.

Book 1, Chapter 9. Dependency-free — uses only the standard library.

    python perplexity.py
    pytest test_perplexity.py -q
"""
from __future__ import annotations

import math
from typing import Sequence

# region: cross-entropy
def cross_entropy_nats(log_probs: Sequence[float]) -> float:
    """Average cross-entropy in nats from per-token log-probabilities.

    Each entry is the natural log of the probability the model assigned to the
    correct next token.  Cross-entropy is the negative mean:

        H = -(1/N) * sum(log p_i)
    """
    if not log_probs:
        raise ValueError("log_probs must not be empty")
    return -sum(log_probs) / len(log_probs)
# endregion: cross-entropy


# region: perplexity
def perplexity(log_probs: Sequence[float]) -> float:
    """Perplexity: exp(cross-entropy).  The effective branching factor."""
    return math.exp(cross_entropy_nats(log_probs))
# endregion: perplexity


# region: nats-bits
def nats_to_bits(nats: float) -> float:
    """Convert nats to bits.  1 nat = 1/ln(2) bits."""
    return nats / math.log(2)


def bits_to_nats(bits: float) -> float:
    """Convert bits to nats."""
    return bits * math.log(2)
# endregion: nats-bits


# region: bits-per-byte
def bits_per_byte(
    cross_entropy_nats_val: float, avg_bytes_per_token: float
) -> float:
    """Bits-per-byte: the tokeniser-independent metric.

    BPB = (cross-entropy in bits) / (average bytes per token)

    Two models with different tokenisers can be compared fairly on BPB because
    it normalises to the same unit (raw bytes) regardless of vocabulary size.
    Raw perplexity cannot do this — a model with a larger vocabulary assigns
    probability mass over more choices, which inflates perplexity without
    meaning the model is worse.
    """
    if avg_bytes_per_token <= 0:
        raise ValueError("avg_bytes_per_token must be positive")
    bits = nats_to_bits(cross_entropy_nats_val)
    return bits / avg_bytes_per_token
# endregion: bits-per-byte


# region: scaling-law
def fit_power_law(
    compute: Sequence[float], loss: Sequence[float]
) -> tuple[float, float, float]:
    """Fit L = a * C^(-b) + c to (compute, loss) points.

    Uses a simple two-step approach:
    1. Estimate c as the minimum observed loss minus a small margin.
    2. Fit log(L - c) = log(a) + (-b) * log(C) via least-squares.

    Returns (a, b, c) so the caller can plot L(C) = a * C^(-b) + c.
    This reproduces the shape of Kaplan and Chinchilla scaling curves.
    """
    if len(compute) < 3 or len(compute) != len(loss):
        raise ValueError("need at least 3 matched (compute, loss) points")

    c_est = min(loss) * 0.95  # irreducible loss estimate

    log_c = [math.log(ci) for ci in compute]
    log_l = [math.log(li - c_est) for li in loss]

    n = len(log_c)
    sum_x = sum(log_c)
    sum_y = sum(log_l)
    sum_xx = sum(x * x for x in log_c)
    sum_xy = sum(x * y for x, y in zip(log_c, log_l))

    denom = n * sum_xx - sum_x * sum_x
    if abs(denom) < 1e-15:
        raise ValueError("degenerate data: all compute values are equal")

    neg_b = (n * sum_xy - sum_x * sum_y) / denom
    log_a = (sum_y - neg_b * sum_x) / n

    a = math.exp(log_a)
    b = -neg_b
    return (a, b, c_est)


def predict_loss(compute: float, a: float, b: float, c: float) -> float:
    """Predict loss at a given compute using the fitted power law."""
    return a * (compute ** (-b)) + c
# endregion: scaling-law


# region: demo
def main() -> None:
    print("=== Cross-entropy and perplexity ===")
    # Worked example: loss of 2.3 nats on a BPE tokeniser
    loss_nats = 2.3
    ppl = math.exp(loss_nats)
    print(f"Loss: {loss_nats} nats")
    print(f"Loss in bits: {nats_to_bits(loss_nats):.4f}")
    print(f"Perplexity: {ppl:.2f}")
    print(f"Interpretation: the model is as uncertain as choosing")
    print(f"  uniformly among ~{ppl:.0f} tokens at each position.")

    print()
    print("=== Tokeniser comparison (BPB) ===")
    # Model A: BPE with avg 4.2 bytes/token, loss 2.3 nats
    # Model B: character-level (1.0 bytes/token), loss 0.7 nats
    bpb_a = bits_per_byte(2.3, 4.2)
    bpb_b = bits_per_byte(0.7, 1.0)
    print(f"Model A (BPE, 4.2 bytes/tok): PPL={math.exp(2.3):.1f}, BPB={bpb_a:.4f}")
    print(f"Model B (char, 1.0 bytes/tok): PPL={math.exp(0.7):.1f}, BPB={bpb_b:.4f}")
    print(f"Raw perplexity says A is far worse ({math.exp(2.3):.0f} vs {math.exp(0.7):.0f})")
    print(f"BPB says A is actually better ({bpb_a:.3f} vs {bpb_b:.3f})")

    print()
    print("=== Scaling law fit ===")
    # Synthetic points that follow a power law
    compute_pts = [1e17, 1e18, 1e19, 1e20, 1e21]
    loss_pts = [3.4, 2.9, 2.5, 2.2, 2.0]
    a, b, c = fit_power_law(compute_pts, loss_pts)
    print(f"Fitted: L = {a:.4f} * C^(-{b:.4f}) + {c:.4f}")
    for ci, li in zip(compute_pts, loss_pts):
        pred = predict_loss(ci, a, b, c)
        print(f"  C={ci:.0e}: actual={li:.2f}, predicted={pred:.2f}")


if __name__ == "__main__":
    main()
# endregion: demo
