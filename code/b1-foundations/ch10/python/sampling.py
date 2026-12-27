"""Sampling strategies over logit vectors: greedy, temperature, top-k, top-p, min-p, beam search.

Book 1, Chapter 10. Dependency-free — uses only the standard library.
Uses a custom deterministic PRNG (xorshift32) so all three language ports
produce identical output given the same seed.

    python sampling.py
    pytest test_sampling.py -q
"""
from __future__ import annotations

import math
from typing import Sequence

# region: prng
class Xorshift32:
    """Minimal 32-bit xorshift PRNG. Identical across Python, TS, and C#."""

    def __init__(self, seed: int = 42):
        self.state = seed & 0xFFFFFFFF
        if self.state == 0:
            self.state = 1

    def next_u32(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        self.state = x & 0xFFFFFFFF
        return self.state

    def next_float(self) -> float:
        """Uniform float in [0, 1)."""
        return self.next_u32() / 4294967296.0
# endregion: prng


# region: softmax
def softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax."""
    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    total = sum(exps)
    return [e / total for e in exps]
# endregion: softmax


# region: greedy
def greedy(logits: Sequence[float]) -> int:
    """Return the index of the highest logit."""
    return max(range(len(logits)), key=lambda i: logits[i])
# endregion: greedy


# region: temperature
def apply_temperature(logits: Sequence[float], temperature: float) -> list[float]:
    """Divide logits by temperature before softmax.

    temperature -> 0: concentrates on the argmax (greedy in the limit).
    temperature = 1: unchanged distribution.
    temperature -> inf: uniform distribution.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy for deterministic output")
    return [l / temperature for l in logits]
# endregion: temperature


# region: top-k
def apply_top_k(logits: list[float], k: int) -> list[float]:
    """Keep only the top-k logits; set the rest to -inf."""
    if k <= 0 or k >= len(logits):
        return logits[:]
    indexed = sorted(enumerate(logits), key=lambda x: x[1], reverse=True)
    threshold = indexed[k - 1][1]
    return [l if l >= threshold else float("-inf") for l in logits]
# endregion: top-k


# region: top-p
def apply_top_p(logits: list[float], p: float) -> list[float]:
    """Nucleus sampling: keep the smallest set of tokens whose cumulative
    probability exceeds p. Set the rest to -inf.

    When p = 1.0, all tokens pass — equivalent to plain temperature sampling.
    """
    if p >= 1.0:
        return logits[:]
    if p <= 0.0:
        raise ValueError("p must be in (0, 1]")

    probs = softmax(logits)
    indexed = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)

    cumsum = 0.0
    keep_indices: set[int] = set()
    for idx, prob in indexed:
        cumsum += prob
        keep_indices.add(idx)
        if cumsum >= p:
            break

    return [logits[i] if i in keep_indices else float("-inf") for i in range(len(logits))]
# endregion: top-p


# region: min-p
def apply_min_p(logits: list[float], min_p_val: float) -> list[float]:
    """Min-p: keep tokens with probability >= min_p_val * max_probability.

    More recent alternative to top-p. Adapts to the shape of the distribution
    by using a relative threshold rather than a cumulative one.
    """
    if min_p_val <= 0.0:
        return logits[:]
    probs = softmax(logits)
    max_prob = max(probs)
    threshold = min_p_val * max_prob
    return [logits[i] if probs[i] >= threshold else float("-inf")
            for i in range(len(logits))]
# endregion: min-p


# region: sample
def sample(logits: list[float], rng: Xorshift32) -> int:
    """Sample from a probability distribution derived from logits."""
    probs = softmax(logits)
    r = rng.next_float()
    cumsum = 0.0
    for i, p in enumerate(probs):
        cumsum += p
        if r < cumsum:
            return i
    return len(probs) - 1
# endregion: sample


# region: compose
def sample_with_params(
    logits: Sequence[float],
    rng: Xorshift32,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p_val: float = 0.0,
) -> int:
    """Apply sampling parameters in this book's composition order:

    1. Temperature (divide logits)
    2. Top-k (mask unlikely tokens)
    3. Top-p / nucleus (mask tail by cumulative probability)
    4. Min-p (mask by relative threshold)
    5. Sample from the remaining distribution

    Temperature reshapes the distribution before any filtering, so top-k and
    top-p select from the reshaped probabilities. Applying temperature after
    the filters would pick the candidate set from the unscaled distribution
    and produce a different output. Some runtimes do exactly that, so check
    the order yours uses.
    """
    working = list(logits)
    working = apply_temperature(working, temperature)
    if top_k > 0:
        working = apply_top_k(working, top_k)
    if top_p < 1.0:
        working = apply_top_p(working, top_p)
    if min_p_val > 0.0:
        working = apply_min_p(working, min_p_val)
    return sample(working, rng)
# endregion: compose


# region: beam-search
def beam_search(
    log_probs_fn,
    beam_width: int = 3,
    max_steps: int = 4,
    eos_token: int = -1,
) -> list[tuple[list[int], float]]:
    """Beam search over a small toy distribution.

    log_probs_fn(sequence) -> list of log-probabilities for each next token.
    Returns the top beams sorted by total log-probability.
    """
    beams: list[tuple[list[int], float]] = [([], 0.0)]

    for _ in range(max_steps):
        candidates: list[tuple[list[int], float]] = []
        for seq, score in beams:
            if seq and seq[-1] == eos_token:
                candidates.append((seq, score))
                continue
            next_log_probs = log_probs_fn(seq)
            for token_id, lp in enumerate(next_log_probs):
                new_seq = seq + [token_id]
                candidates.append((new_seq, score + lp))
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]

    return beams
# endregion: beam-search


# region: demo
def main() -> None:
    # Fixed logit vector: 5 tokens with varying confidence
    logits = [2.0, 1.0, 0.5, -1.0, -2.0]
    rng = Xorshift32(seed=42)

    print("=== Greedy ===")
    print(f"Token: {greedy(logits)}")

    print("")
    print("=== Temperature effects ===")
    for temp in [0.5, 1.0, 2.0]:
        probs = softmax(apply_temperature(logits, temp))
        formatted = [f"{p:.4f}" for p in probs]
        print(f"  T={temp}: {formatted}")

    print("")
    print("=== Sampling with params (seed=42) ===")
    rng = Xorshift32(seed=42)
    tokens = [sample_with_params(logits, rng, temperature=0.8, top_p=0.9) for _ in range(10)]
    print(f"  T=0.8, top_p=0.9: {tokens}")

    rng = Xorshift32(seed=42)
    tokens = [sample_with_params(logits, rng, temperature=0.8, top_k=3) for _ in range(10)]
    print(f"  T=0.8, top_k=3:   {tokens}")

    print("")
    print("=== Beam search (toy) ===")
    vocab_size = 3

    def toy_lm(seq: list[int]) -> list[float]:
        # Simple distribution that shifts based on last token
        base = [-1.0, -1.5, -2.0]
        if seq:
            shift = seq[-1]
            base = [base[(i - shift) % vocab_size] for i in range(vocab_size)]
        return base

    beams = beam_search(toy_lm, beam_width=3, max_steps=3)
    for seq, score in beams:
        print(f"  {seq} score={score:.3f}")


if __name__ == "__main__":
    main()
# endregion: demo
