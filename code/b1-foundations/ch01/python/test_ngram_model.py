"""Tests for the character-level n-gram language model."""
from __future__ import annotations

import math

from ngram_model import (
    CORPUS,
    build_ngram_counts,
    counts_to_probs,
    perplexity,
    sample,
)


def test_bigram_counts_sum_to_corpus_length():
    counts = build_ngram_counts(CORPUS, 2)
    total = sum(sum(c.values()) for c in counts.values())
    assert total == len(CORPUS) - 1


def test_trigram_counts_sum():
    counts = build_ngram_counts(CORPUS, 3)
    total = sum(sum(c.values()) for c in counts.values())
    assert total == len(CORPUS) - 2


def test_probs_sum_to_one():
    counts = build_ngram_counts(CORPUS, 2)
    probs = counts_to_probs(counts)
    for context, dist in probs.items():
        assert abs(sum(dist.values()) - 1.0) < 1e-9, f"context {context!r}"


def test_perplexity_is_finite_and_above_one():
    for n in (2, 3):
        counts = build_ngram_counts(CORPUS, n)
        probs = counts_to_probs(counts)
        ppl = perplexity(CORPUS, probs, n)
        assert 1.0 < ppl < 1000.0, f"n={n}, ppl={ppl}"


def test_trigram_perplexity_lower_than_bigram():
    bi_probs = counts_to_probs(build_ngram_counts(CORPUS, 2))
    tri_probs = counts_to_probs(build_ngram_counts(CORPUS, 3))
    ppl_bi = perplexity(CORPUS, bi_probs, 2)
    ppl_tri = perplexity(CORPUS, tri_probs, 3)
    assert ppl_tri < ppl_bi


def test_perplexity_is_infinite_for_unseen_or_unscorable_text() -> None:
    probs = counts_to_probs(build_ngram_counts("ab", 2))
    assert perplexity("ab", probs, 2) == 1.0
    for text in ("aa", "ba", "aba", "", "a"):
        assert perplexity(text, probs, 2) == math.inf


def test_sample_stops_without_a_context_row() -> None:
    probs = counts_to_probs(build_ngram_counts("ab", 2))
    assert sample(probs, 2, 5, seed=42) == "ab"
    assert sample({}, 2, 5, seed=42) == ""


def test_sample_length():
    probs = counts_to_probs(build_ngram_counts(CORPUS, 2))
    result = sample(probs, 2, 50, seed=0)
    assert len(result) == 51  # 1 context char + 50 generated


def test_sample_deterministic():
    probs = counts_to_probs(build_ngram_counts(CORPUS, 2))
    a = sample(probs, 2, 30, seed=99)
    b = sample(probs, 2, 30, seed=99)
    assert a == b
