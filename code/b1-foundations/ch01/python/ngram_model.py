"""Character-level bigram and trigram language model.

No dependencies beyond the standard library. Trains on a short string, reports
perplexity, and samples from the learned distribution. Demonstrates that
prediction alone produces language-shaped output.
"""
from __future__ import annotations

import math
from collections import Counter


# Portable PRNG (mulberry32) — same sequence in Python, TypeScript, C#.
def _mulberry32(state: list[int]) -> float:
    """Return a float in [0, 1) and advance state[0]."""
    state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
    t = state[0]
    t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
    t = (t ^ ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
    t = (t ^ (t >> 14)) & 0xFFFFFFFF
    return t / 0x100000000

# region: train
CORPUS = (
    "the cat sat on the mat and the dog sat on the log "
    "the cat and the dog ran to the end of the road"
)


def build_ngram_counts(text: str, n: int) -> dict[str, Counter[str]]:
    """Count transitions: context of length n-1 -> next character."""
    counts: dict[str, Counter[str]] = {}
    for i in range(len(text) - n + 1):
        context = text[i : i + n - 1]
        char = text[i + n - 1]
        if context not in counts:
            counts[context] = Counter()
        counts[context][char] += 1
    return counts


def counts_to_probs(counts: dict[str, Counter[str]]) -> dict[str, dict[str, float]]:
    """Normalise counts into probability distributions."""
    probs: dict[str, dict[str, float]] = {}
    for context, counter in counts.items():
        total = sum(counter.values())
        probs[context] = {ch: c / total for ch, c in counter.items()}
    return probs
# endregion: train


# region: perplexity
def perplexity(text: str, probs: dict[str, dict[str, float]], n: int) -> float:
    """Score unsmoothed transitions; return infinity if unseen or unscorable."""
    log_prob_sum = 0.0
    count = 0
    for i in range(len(text) - n + 1):
        context = text[i : i + n - 1]
        char = text[i + n - 1]
        p = probs.get(context, {}).get(char, 0.0)
        if p == 0.0:
            return math.inf
        log_prob_sum += math.log2(p)
        count += 1
    if count == 0:
        return math.inf
    return 2.0 ** (-log_prob_sum / count)
# endregion: perplexity


# region: sample
def sample(
    probs: dict[str, dict[str, float]], n: int, length: int, seed: int = 42
) -> str:
    """Sample up to length new characters, stopping at an unseen context."""
    state = [seed & 0xFFFFFFFF]
    contexts = sorted(probs.keys())
    if not contexts:
        return ""
    context = contexts[int(_mulberry32(state) * len(contexts))]
    output = list(context)
    for _ in range(length):
        if context not in probs:
            break
        dist = probs[context]
        chars = sorted(dist.keys())
        weights = [dist[c] for c in chars]
        r = _mulberry32(state)
        cumulative = 0.0
        char = chars[-1]
        for i, w in enumerate(weights):
            cumulative += w
            if r < cumulative:
                char = chars[i]
                break
        output.append(char)
        context = context[1:] + char if n > 2 else char
    return "".join(output)
# endregion: sample


def main() -> None:
    print("=== Character-level n-gram language model ===")
    print(f"Corpus: {len(CORPUS)} characters, {len(set(CORPUS))} unique")
    print()

    for n, name in [(2, "bigram"), (3, "trigram")]:
        counts = build_ngram_counts(CORPUS, n)
        probs = counts_to_probs(counts)
        ppl = perplexity(CORPUS, probs, n)
        generated = sample(probs, n, 60, seed=42)
        print(f"{name} (n={n}):")
        print(f"  contexts: {len(probs)}")
        print(f"  perplexity on training data: {ppl:.2f}")
        print(f"  sample: {generated!r}")
        print()


if __name__ == "__main__":
    main()
