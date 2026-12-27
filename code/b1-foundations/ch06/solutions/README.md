# Book 1, Chapter 6 — worked solutions

Attempt the exercise before you read the answer. The code runs from the
`python/` directory, next to `bpe.py`. Exercises 4 to 10 share the sample text
below. Save it there as `corpora.py`.

```python
"""Sample text shared by the chapter 6 solutions. Save next to bpe.py."""

ENGLISH = (
    "A tokeniser turns text into numbers before a model ever sees it. The "
    "model reads those numbers, predicts the next one, and the tokeniser "
    "turns the answer back into text. Common words get a number of their "
    "own, while rare words are split into smaller pieces. The pieces are "
    "learned from a large sample of text, so the sample decides which words "
    "are cheap. If the sample is mostly English, English words are short in "
    "tokens and words from other languages are long. That matters for money "
    "and for memory, because a provider charges for every token and the "
    "model can only hold so many of them at once. When you build a product, "
    "count the tokens in real requests from your users before you set a "
    "price. A request that looks small on the screen may be large for the "
    "model. The same is true for numbers, dates and web addresses, which "
    "often break into many short pieces. Check them early, keep the results, "
    "and check again when you change the model, since every model family "
    "ships its own tokeniser with its own habits."
)

JAPANESE = (
    "日本語の文章は単語の間に空白を入れません。"
    "今日は天気がいいので、公園まで歩いて行きました。"
    "公園では子供たちがボールで遊んでいました。"
    "帰り道にパン屋に寄って、焼きたてのパンを買いました。"
    "明日は雨が降るそうなので、傘を持って出かけます。"
    "夜は本を読んでから早く寝るつもりです。"
    "週末には友達と一緒に映画を見に行く予定です。"
    "新しい言葉を覚えるのは時間がかかりますが、楽しいです。"
    "駅の近くに小さな図書館があります。"
    "図書館の窓からは山がよく見えます。"
    "朝ご飯にはご飯とみそ汁をよく食べます。"
    "電車が遅れたので、会議に少し遅刻しました。"
    "この店のコーヒーはとてもおいしいと思います。"
    "夏になると、庭の花がたくさん咲きます。"
    "父は毎朝新聞を読みながらお茶を飲みます。"
    "来年は海の近くに住んでみたいです。"
)

# Held-out text, not part of either training corpus.
ENGLISH_TEST = (
    "The model reads your question as a list of numbers. Each number stands "
    "for a piece of a word, and common pieces get a number of their own."
)
JAPANESE_TEST = (
    "昨日は友達と公園を歩いてから、駅の近くの店でコーヒーを飲みました。"
    "天気がよかったので、帰りは歩いて帰りました。"
)
PYTHON_TEST = """def mean(values):
    total = 0.0
    for value in values:
        total += value
    return total / len(values)
"""
```

---

## Exercise 1

**State the distributional hypothesis in one sentence. Name one thing it cannot
capture.**

Words that appear in similar contexts tend to have similar meanings. It cannot
tell apart words that share contexts but mean opposite things, such as "hot"
and "cold", which can end up close together.

## Exercise 2

**Explain why byte-level BPE needs no `<UNK>` token.**

The base vocabulary holds all 256 byte values, and any string is a sequence of
UTF-8 bytes, so every input has an encoding before a single merge is applied.
Merges only join bytes that were already representable, so they shorten the
output and never remove coverage.

## Exercise 3

**What is the memory cost (in MB) of an embedding table with $V = 32{,}000$ and
$d_{\text{model}} = 4096$ in float32?**

$32{,}000 \times 4096 \times 4 = 524{,}288{,}000$ bytes, or 524 MB (500 MiB).
An untied output projection costs the same again.

## Exercise 4

**Run the BPE trainer in `code/b1-foundations/ch06/python/bpe.py` on a 1 KB
corpus with 50 merges. Encode the string "123 + 456" and show how the digits
are split.**

```python
from bpe import encode, train_bpe
from corpora import ENGLISH

merges, vocab = train_bpe(ENGLISH, 50)
ids = encode("123 + 456", merges)
print(len(ENGLISH.encode()), "bytes of training text")
print(ids)
print([vocab[i].decode("utf-8", errors="replace") for i in ids])
```

```text
1012 bytes of training text
[49, 50, 51, 32, 43, 32, 52, 53, 54]
['1', '2', '3', ' ', '+', ' ', '4', '5', '6']
```

Every digit stays a single byte token. This corpus contains no digits, so no
merge can involve them. Train on text full of numbers and some digit pairs will
merge, chosen by frequency, with no regard for place value.

## Exercise 5

**Train two BPE vocabularies, one on English text, one on a mix of English and
Japanese. Compare the token count for the same Japanese paragraph under both.**

```python
from bpe import encode, train_bpe
from corpora import ENGLISH, JAPANESE, JAPANESE_TEST

for name, corpus in (("English only", ENGLISH),
                     ("English + Japanese", ENGLISH + JAPANESE)):
    merges, _ = train_bpe(corpus, 200)
    print(f"{name}: {len(encode(JAPANESE_TEST, merges))} tokens for "
          f"{len(JAPANESE_TEST.encode())} bytes")
```

```text
English only: 165 tokens for 165 bytes
English + Japanese: 71 tokens for 165 bytes
```

With English-only training not one merge applies, so every byte is a token,
three per Japanese character. The mixed vocabulary learns common kana and
kanji byte sequences and cuts the count by more than half.

## Exercise 6

**Use the companion code to verify the round-trip property: `decode(encode(s))
== s` for a string containing emoji, accented characters, and a zero-width
joiner.**

```python
from bpe import decode, encode, train_bpe


def is_partial(token: bytes) -> bool:
    try:
        token.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


merges, vocab = train_bpe("é è ê à ç " * 5, 4)
s = "Zoë ate crème brûlée 🍮 à côté du café 👩\u200d💻"
ids = encode(s, merges)
assert decode(ids, vocab) == s
print(f"round trip OK: {len(s.encode())} bytes -> {len(ids)} tokens")
print("merged tokens holding half a character:",
      [vocab[i] for i in ids if len(vocab[i]) > 1 and is_partial(vocab[i])])
```

```text
round trip OK: 60 bytes -> 59 tokens
merged tokens holding half a character: [b' \xc3']
```

The one merge that applies glues a space to the first byte of `à`. That token
is not valid UTF-8 on its own, yet the round trip holds because `decode` joins
all the bytes before decoding them. Decoding token by token would fail.

## Exercise 7

**Compute the compression ratio (bytes per token) for your BPE vocabulary on 3
inputs: an English paragraph, a Python function, and a paragraph of non-Latin
text. Explain the differences.**

```python
from bpe import encode, train_bpe
from corpora import ENGLISH, ENGLISH_TEST, JAPANESE_TEST, PYTHON_TEST

merges, _ = train_bpe(ENGLISH, 200)
for name, text in (("English", ENGLISH_TEST), ("Python", PYTHON_TEST),
                   ("Japanese", JAPANESE_TEST)):
    n_bytes, n_tokens = len(text.encode()), len(encode(text, merges))
    print(f"{name:9s} {n_bytes} bytes, {n_tokens} tokens, "
          f"{n_bytes / n_tokens:.2f} bytes per token")
```

```text
English   138 bytes, 66 tokens, 2.09 bytes per token
Python    113 bytes, 97 tokens, 1.16 bytes per token
Japanese  165 bytes, 165 tokens, 1.00 bytes per token
```

The vocabulary learned English prose, so held-out English compresses about two
to one. The Python function shares only a few fragments with that prose. The
Japanese shares none, so it pays one token per byte.

## Exercise 8

**Implement a Unigram tokeniser that starts with a large vocabulary and prunes
by likelihood loss. Compare its compression ratio to BPE on the same corpus.**

The seed vocabulary is every byte substring up to 16 bytes that occurs more
than once, plus all 256 single bytes. EM estimates the probabilities, each
round drops the multi-byte pieces whose removal costs the least likelihood, and
Viterbi segments the text:

```python
import math
from collections import Counter

from bpe import encode, train_bpe
from corpora import ENGLISH, ENGLISH_TEST

MAX_LEN = 16  # longest candidate piece, in bytes


def log_add(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    return hi if lo == -math.inf else hi + math.log1p(math.exp(lo - hi))


def forward(data: bytes, logp: dict, reverse: bool = False) -> list[float]:
    """alpha[i]: log-probability of every segmentation of data[:i]."""
    n = len(data)
    alpha = [0.0] + [-math.inf] * n
    for end in range(1, n + 1):
        for start in range(max(0, end - MAX_LEN), end):
            piece = (data[n - end:n - start] if reverse
                     else data[start:end])
            if piece in logp:
                alpha[end] = log_add(alpha[end], alpha[start] + logp[piece])
    return alpha


def em_step(data: bytes, logp: dict) -> tuple[dict, Counter]:
    """One EM iteration with forward-backward expected counts."""
    fwd, bwd = forward(data, logp), forward(data, logp, reverse=True)[::-1]
    counts: Counter = Counter()
    for end in range(1, len(data) + 1):
        for start in range(max(0, end - MAX_LEN), end):
            piece = data[start:end]
            if piece in logp:
                counts[piece] += math.exp(
                    fwd[start] + logp[piece] + bwd[end] - fwd[-1])
    total = sum(counts.values())
    new = {p: math.log(max(counts[p], 1e-10) / total) for p in logp}
    return new, counts


def removal_loss(piece: bytes, logp: dict, counts: Counter) -> float:
    """Log-likelihood lost if this piece had to be spelled another way."""
    others = {k: v for k, v in logp.items() if k != piece}
    return counts[piece] * (logp[piece] - forward(piece, others)[-1])


def train_unigram(corpus: str, pieces: int) -> dict:
    data = corpus.encode("utf-8")
    seen = Counter(data[i:j] for i in range(len(data))
                   for j in range(i + 1, min(i + MAX_LEN, len(data)) + 1))
    seed = {p: c for p, c in seen.items() if len(p) == 1 or c > 1}
    for b in range(256):
        seed.setdefault(bytes([b]), 1)
    total = sum(seed.values())
    logp = {p: math.log(c / total) for p, c in seed.items()}
    while True:
        for _ in range(3):
            logp, counts = em_step(data, logp)
        multi = [p for p in logp if len(p) > 1]
        if len(multi) <= pieces:
            return logp
        losses = {p: removal_loss(p, logp, counts) for p in multi}
        cut = max(1, min(len(multi) - pieces, len(multi) // 5))
        for p in sorted(multi, key=losses.get)[:cut]:
            del logp[p]


def segment(text: str, logp: dict) -> list[bytes]:
    """Viterbi: the single most probable segmentation."""
    data = text.encode("utf-8")
    best = [0.0] + [-math.inf] * len(data)
    back = [0] * (len(data) + 1)
    for end in range(1, len(data) + 1):
        for start in range(max(0, end - MAX_LEN), end):
            piece = data[start:end]
            if piece in logp and best[start] + logp[piece] > best[end]:
                best[end], back[end] = best[start] + logp[piece], start
    out, end = [], len(data)
    while end:
        out.append(data[back[end]:end])
        end = back[end]
    return out[::-1]


logp = train_unigram(ENGLISH, 100)
merges, _ = train_bpe(ENGLISH, 100)
print("multi-byte pieces:", sum(len(p) > 1 for p in logp),
      "BPE merges:", len(merges))
for name, text in (("training", ENGLISH), ("held out", ENGLISH_TEST)):
    n = len(text.encode())
    print(f"{name}: unigram {n / len(segment(text, logp)):.2f}, "
          f"BPE {n / len(encode(text, merges)):.2f} bytes per token")
```

```text
multi-byte pieces: 100 BPE merges: 100
training: unigram 3.05, BPE 2.20 bytes per token
held out: unigram 2.03, BPE 1.97 bytes per token
```

Both get the same budget of 100 multi-byte tokens. Unigram compresses the
training text better because it can keep long repeated phrases, such as
`tokeniser turns`, without building them pair by pair. On held-out text the two
are almost level, so most of that lead was memorised phrasing from a 1 KB
sample.

## Exercise 9

**Modify the BPE encoder to produce token-to-byte alignments (which original
bytes map to which output token). Use this to highlight which parts of a prompt
are single-token and which are split.**

```python
from bpe import encode, train_bpe
from corpora import ENGLISH


def encode_with_offsets(text: str, merges) -> list[tuple[int, int, int]]:
    """BPE encode, returning (token_id, start_byte, end_byte) triples."""
    spans = [(b, i, i + 1) for i, b in enumerate(text.encode("utf-8"))]
    for rank, pair in enumerate(merges):
        out, i = [], 0
        while i < len(spans):
            if i + 1 < len(spans) and (spans[i][0], spans[i + 1][0]) == pair:
                out.append((256 + rank, spans[i][1], spans[i + 1][2]))
                i += 2
            else:
                out.append(spans[i])
                i += 1
        spans = out
    return spans


merges, _ = train_bpe(ENGLISH, 200)
prompt = "Count the tokens in 2026 requests from Zoë."
spans = encode_with_offsets(prompt, merges)
assert [t for t, _, _ in spans] == encode(prompt, merges)
data = prompt.encode("utf-8")
print("|".join(data[a:b].decode("utf-8", errors="replace")
               for _, a, b in spans))
print(sum(t >= 256 for t, _, _ in spans), "merged tokens,",
      sum(t < 256 for t, _, _ in spans), "single bytes")
```

```text
C|ou|n|t| the token|s |in |2|0|2|6| request|s |from |Z|o|�|�|.
7 merged tokens, 12 single bytes
```

The bars mark token boundaries. Phrases common in the training text, such as
` the token` and ` request`, are single tokens. The year splits digit by digit,
and `ë` splits into its two bytes, each shown as a replacement character.

## Exercise 10

**Train a BPE vocabulary on a multilingual corpus (50% English, 50% another
language). Measure the token count per language before and after adding the
second language to training. Report the compression ratio change for each.**

The corpus pairs 1,012 bytes of English with a similar amount of Japanese, both
with 200 merges:

```python
from bpe import encode, train_bpe
from corpora import (ENGLISH, ENGLISH_TEST, JAPANESE, JAPANESE_TEST)

before, _ = train_bpe(ENGLISH, 200)
after, _ = train_bpe(ENGLISH + JAPANESE, 200)
for name, text in (("English", ENGLISH_TEST), ("Japanese", JAPANESE_TEST)):
    n = len(text.encode())
    a, b = len(encode(text, before)), len(encode(text, after))
    print(f"{name:8s} {a} -> {b} tokens, "
          f"{n / a:.2f} -> {n / b:.2f} bytes per token")
```

```text
English  66 -> 68 tokens, 2.09 -> 2.03 bytes per token
Japanese 165 -> 71 tokens, 1.00 -> 2.32 bytes per token
```

Japanese gains a lot because it had no merges at all before. English loses a
little because the same 200 merges are now shared between two languages.

## Exercise 11

**A product manager asks why the API costs 3x more for Korean users than English
users. Write the one-page explanation, including a worked token count, that
would change a pricing decision.**

```python
import tiktoken

english = "Your order has shipped and will arrive on Friday."
korean = "주문하신 상품이 발송되었으며 금요일에 도착할 예정입니다."

for name in ("cl100k_base", "o200k_base"):
    enc = tiktoken.get_encoding(name)
    e, k = len(enc.encode(english)), len(enc.encode(korean))
    print(f"{name}: English {e}, Korean {k}, ratio {k / e:.1f}x")
```

```text
cl100k_base: English 10, Korean 32, ratio 3.2x
o200k_base: English 10, Korean 20, ratio 2.0x
```

A model answer, written for the product manager:

> **Why Korean requests cost about three times more.** We pay per token. The
> tokeniser cuts text into pieces it learned from its training data, and
> cl100k_base, GPT-4's tokeniser, learned far fewer pieces of Korean than of
> English. One delivery notice, "Your order has shipped and will arrive on
> Friday", is 10 tokens in English and 32 in Korean, because many Korean
> syllables break into raw bytes. Across the 997 FLORES-200 development
> sentences (NLLB Team, 2022), counted with `tiktoken`, Korean averages 2.4
> times the English count under cl100k_base.
>
> **What changes.** Route Korean traffic to a model that uses o200k_base, such
> as GPT-4o. The same notice takes 20 tokens, and FLORES-200 averages 1.5
> times. Compare per-token prices before claiming the saving. Measure the
> ratio on our own request logs, and if we bill customers by token, price per
> request or per character so Korean users stop paying for our tokeniser
> choice.
