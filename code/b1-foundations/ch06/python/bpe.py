"""Dependency-free BPE trainer and encoder.

Book 1, Chapter 6. Learns merges from a corpus, encodes, decodes, round-trips.
No external libraries required.

    python bpe.py
    pytest test_bpe.py -q
"""
from __future__ import annotations

import sys
import io
from collections import Counter
from typing import Sequence


# region: train
def get_pairs(tokens: list[int]) -> Counter:
    """Count adjacent pairs in a token sequence."""
    pairs: Counter = Counter()
    for i in range(len(tokens) - 1):
        pairs[(tokens[i], tokens[i + 1])] += 1
    return pairs


def merge_pair(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of pair with new_id."""
    out: list[int] = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def train_bpe(
    corpus: str, num_merges: int
) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    """Train BPE on a corpus. Returns (merges, vocab).

    The vocab maps token ids to byte sequences. Ids 0-255 are the raw
    bytes; ids 256+ are the merged pairs in merge order.
    """
    tokens = list(corpus.encode("utf-8"))
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []

    for i in range(num_merges):
        pairs = get_pairs(tokens)
        if not pairs:
            break
        # Deterministic tie-breaking: most frequent, then lexicographic
        best = max(pairs.keys(), key=lambda p: (pairs[p], p))
        new_id = 256 + i
        tokens = merge_pair(tokens, best, new_id)
        merges.append(best)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]

    return merges, vocab
# endregion: train


# region: encode
def encode(text: str, merges: Sequence[tuple[int, int]]) -> list[int]:
    """Encode text to token ids using learned merges."""
    tokens = list(text.encode("utf-8"))
    for i, pair in enumerate(merges):
        new_id = 256 + i
        tokens = merge_pair(tokens, pair, new_id)
    return tokens
# endregion: encode


# region: decode
def decode(token_ids: list[int], vocab: dict[int, bytes]) -> str:
    """Decode token ids back to text."""
    raw = b"".join(vocab[tid] for tid in token_ids)
    return raw.decode("utf-8")
# endregion: decode


# region: demo
def _fmt_list(lst: list[int]) -> str:
    return "[" + ", ".join(str(x) for x in lst) + "]"


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    corpus = "the cat sat on the mat the cat ate the fat rat"
    num_merges = 10
    merges, vocab = train_bpe(corpus, num_merges)

    print(f'Corpus: "{corpus}"')
    print(f"Merges learned: {num_merges}")
    print()

    for i, (a, b) in enumerate(merges):
        merged = vocab[256 + i].decode("utf-8", errors="replace")
        print(f'  Merge {i}: ({a}, {b}) -> {256 + i} = "{merged}"')
    print()

    test_str = "the cat"
    encoded = encode(test_str, merges)
    decoded = decode(encoded, vocab)
    print(f'Encode "{test_str}": {_fmt_list(encoded)}')
    print(f'Decode back: "{decoded}"')
    print(f"Round-trip OK: {decoded == test_str}")

    # Unicode with emoji
    emoji_str = "hello \U0001f30d world"
    encoded_e = encode(emoji_str, merges)
    decoded_e = decode(encoded_e, vocab)
    print(f'\nEncode "{emoji_str}": {_fmt_list(encoded_e)}')
    print(f'Decode back: "{decoded_e}"')
    print(f"Round-trip OK: {decoded_e == emoji_str}")
# endregion: demo


if __name__ == "__main__":
    main()
