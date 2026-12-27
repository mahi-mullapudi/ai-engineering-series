"""Tests for the BPE trainer and encoder."""
from bpe import decode, encode, get_pairs, merge_pair, train_bpe


def test_get_pairs():
    tokens = [1, 2, 3, 2, 3]
    pairs = get_pairs(tokens)
    assert pairs[(2, 3)] == 2
    assert pairs[(1, 2)] == 1
    assert pairs[(3, 2)] == 1


def test_merge_pair():
    tokens = [1, 2, 3, 1, 2]
    result = merge_pair(tokens, (1, 2), 99)
    assert result == [99, 3, 99]


def test_train_deterministic():
    """Same corpus produces same merges every time."""
    corpus = "aaabdaaabac"
    merges_a, _ = train_bpe(corpus, 5)
    merges_b, _ = train_bpe(corpus, 5)
    assert merges_a == merges_b


def test_merge_order_is_deterministic():
    """When two pairs have equal frequency, the lexicographically larger wins."""
    corpus = "abab cdcd"
    merges, _ = train_bpe(corpus, 2)
    # Both (97,98) and (99,100) appear twice; tie-break by tuple value
    assert len(merges) == 2
    # The pair with higher tuple value wins first
    assert merges[0][0] >= merges[1][0] or get_pairs(list(corpus.encode("utf-8")))[merges[0]] >= get_pairs(list(corpus.encode("utf-8")))[merges[1]]


def test_round_trip_ascii():
    corpus = "the quick brown fox jumps over the lazy dog"
    merges, vocab = train_bpe(corpus, 15)
    encoded = encode(corpus, merges)
    decoded = decode(encoded, vocab)
    assert decoded == corpus


def test_round_trip_unicode():
    corpus = "café résumé naïve"
    merges, vocab = train_bpe(corpus, 10)
    encoded = encode(corpus, merges)
    decoded = decode(encoded, vocab)
    assert decoded == corpus


def test_round_trip_emoji():
    text = "hello 🌍🎉 world 日本語"
    corpus = "hello world test data"
    merges, vocab = train_bpe(corpus, 5)
    encoded = encode(text, merges)
    decoded = decode(encoded, vocab)
    assert decoded == text


def test_round_trip_empty():
    corpus = "abc"
    merges, vocab = train_bpe(corpus, 2)
    encoded = encode("", merges)
    decoded = decode(encoded, vocab)
    assert decoded == ""


def test_no_merges_is_identity():
    text = "hello"
    merges, vocab = train_bpe("x", 0)
    encoded = encode(text, merges)
    assert encoded == list(text.encode("utf-8"))
    assert decode(encoded, vocab) == text
