# Book 1, Chapter 7 — worked solutions

Attempt the exercise before you read the answer. The code blocks import from
`attention.py`, so run them from the `python/` directory. The plot in exercise
9 needs matplotlib.

---

## Exercise 1

**Write the formula for scaled dot-product attention and name what each
component does. Why is the denominator $\sqrt{d_k}$ rather than $d_k$?**

$$
\text{Attention}(Q, K, V) =
\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

- $Q$ holds one query per position, what that position is looking for.
- $K$ holds one key per position, what that position advertises.
- $QK^\top$ scores every query against every key.
- $\sqrt{d_k}$ keeps those scores at unit variance.
- Softmax turns each row of scores into weights that sum to one.
- $V$ holds the payloads, and each output row is a weighted average of them.

With independent components of mean 0 and variance 1, $q \cdot k$ is a sum of
$d_k$ terms of variance 1. Its variance is $d_k$ and its standard deviation is
$\sqrt{d_k}$, so dividing by $\sqrt{d_k}$ restores variance 1. Dividing by
$d_k$ would leave variance $1/d_k$. At $d_k = 64$ the scores would have a
standard deviation of 0.125 and softmax would be close to uniform.

## Exercise 2

**Explain why the causal mask must be applied before softmax. What goes wrong
with normalisation if you mask after?**

Before softmax, a score of $-\infty$ contributes $e^{-\infty} = 0$ to both the
numerator and the denominator, so the visible positions renormalise among
themselves. Masking after softmax zeroes weights that were already counted in
the denominator, and nothing redistributes them. With equal scores on four
tokens:

```python
from attention import softmax

scores = [[1.0] * 4 for _ in range(4)]

before = [softmax([s if j <= i else float("-inf") for j, s in enumerate(row)])
          for i, row in enumerate(scores)]
after = [[w if j <= i else 0.0 for j, w in enumerate(softmax(row))]
         for i, row in enumerate(scores)]

print([sum(row) for row in before])
print([sum(row) for row in after])
```

```text
[1.0, 1.0, 1.0, 1.0]
[0.25, 0.5, 0.75, 1.0]
```

The second line is the row sums after masking late. The early positions are
scaled down by a factor that depends on where they sit. The future scores also
stay in every denominator, so information about later tokens leaks into the
weights a position keeps.

## Exercise 3

**State the permutation equivariance of unmasked self-attention and explain why
it necessitates positional encoding.**

For any permutation matrix $P$,
$\text{Attention}(PQ, PK, PV) = P\,\text{Attention}(Q, K, V)$, and $Q = XW^Q$
permutes with $X$. Reordering the tokens reorders the outputs the same way and
changes nothing else. "Dog bites man" and "man bites dog" give each word the
same output vector, so position has to be added to the input or the scores.

The causal mask breaks that symmetry, yet one layer still cannot see the order
of a prefix. Swapping two earlier tokens leaves a later token's output alone:

```python
from attention import scaled_dot_product_attention as attend

X = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
perm = [2, 0, 1]
PX = [X[p] for p in perm]

for causal in (False, True):
    out, _ = attend(X, X, X, causal)
    out_px, _ = attend(PX, PX, PX, causal)
    same = all(abs(a - b) < 1e-12
               for p, row in zip(perm, out_px)
               for a, b in zip(out[p], row))
    print(f"causal={causal}: attention(PX) == P attention(X) is {same}")

# Swap the first two tokens and read the last position under the causal mask.
a, _ = attend(X, X, X, causal=True)
swapped = [X[1], X[0], X[2]]
b, _ = attend(swapped, swapped, swapped, causal=True)
print([round(v, 6) for v in a[-1]], [round(v, 6) for v in b[-1]])
```

```text
causal=False: attention(PX) == P attention(X) is True
causal=True: attention(PX) == P attention(X) is False
[0.598888, 1.203336] [0.598888, 1.203336]
```

## Exercise 4

**Compute the attention weights by hand for $Q = K = [[1,0],[0,1]]$ with
$d_k = 2$ and no mask. Which position does each query attend to most?**

The scores are $QK^\top / \sqrt{2} = [[0.707, 0], [0, 0.707]]$. In row 1,
$e^{0.707} = 2.028$ and $e^0 = 1$, so the weights are
$[2.028, 1] / 3.028 = [0.670, 0.330]$. Row 2 is the mirror image,
$[0.330, 0.670]$. Each query attends most to the key at its own position, by
about two to one. `scaled_dot_product_attention` returns the same numbers.

## Exercise 5

**Modify the companion code to implement additive (Bahdanau) attention instead
of dot-product. With random, untrained weights, how does the attention pattern
compare on the same input, and what happens with a different seed?**

The score becomes $v^\top \tanh(W_1 q + W_2 k)$, with $W_2 k$ computed once per
key. Head 0 of the demo's input goes through both scoring functions:

```python
import math
import random

from attention import (matmul, render_attention, scaled_dot_product_attention,
                       softmax, split_heads)


def additive_attention(Q, K, V, W1, W2, v, causal=False):
    keys = [[sum(w * x for w, x in zip(r, k)) for r in W2] for k in K]
    weights = []
    for i, q in enumerate(Q):
        wq = [sum(w * x for w, x in zip(r, q)) for r in W1]
        scores = [sum(a * math.tanh(b + c) for a, b, c in zip(v, wq, wk))
                  for wk in keys]
        if causal:
            scores = [s if j <= i else float("-inf")
                      for j, s in enumerate(scores)]
        weights.append(softmax(scores))
    return matmul(weights, V), weights


X = [[(i + 1.0) * (j + 1.0) / 20 for j in range(4)] for i in range(5)]
tokens = ["The", "cat", "sat", "on", "mat"]
x0 = split_heads(X, 2)[0]  # head 0 of the demo, d_k = 2

_, dot_w = scaled_dot_product_attention(x0, x0, x0, causal=True)
print("dot product, head 0")
print(render_attention(dot_w, tokens, tokens))
print("last row", [round(w, 3) for w in dot_w[-1]])

for seed in (0, 1):
    rng = random.Random(seed)
    W1 = [[rng.gauss(0, 1) for _ in range(2)] for _ in range(4)]
    W2 = [[rng.gauss(0, 1) for _ in range(2)] for _ in range(4)]
    v = [rng.gauss(0, 1) for _ in range(4)]
    _, add_w = additive_attention(x0, x0, x0, W1, W2, v, causal=True)
    print(f"additive, seed {seed}")
    print(render_attention(add_w, tokens, tokens))
    print("last row", [round(w, 3) for w in add_w[-1]])
```

```text
dot product, head 0
    The cat sat  on mat
The  #
cat  o   O
sat  o   o   o
 on  o   o   o   o
mat  .   .   .   o   o
last row [0.183, 0.191, 0.2, 0.209, 0.218]
additive, seed 0
    The cat sat  on mat
The  #
cat  o   O
sat  o   o   o
 on  .   o   o   o
mat  .   .   .   o   o
last row [0.137, 0.165, 0.197, 0.232, 0.269]
additive, seed 1
    The cat sat  on mat
The  #
cat  O   o
sat  o   o   o
 on  o   o   o   o
mat  o   o   .   .   .
last row [0.248, 0.22, 0.196, 0.176, 0.159]
```

The first row can only see itself, so all three agree there. Seed 0 leans
toward recent tokens a little more than the dot product does (0.269 against
0.218 on the newest). Seed 1 reverses the order and favours "The". With
untrained weights the pattern is an accident of initialisation, and only
training gives either scoring function a reason to prefer one key.

## Exercise 6

**Implement grouped-query attention: give K and V $h_{kv}$ heads of width
$d_{\text{head}}$, reuse each for its group of query heads, and verify the
output shape is unchanged.**

With $g = h / h_{kv}$, query head $i$ reads K/V head $i // g$. This code has no
projections, so the first $h_{kv} d_{\text{head}}$ columns stand in for the
narrower $W^K$ and $W^V$.

```python
from attention import merge_heads, scaled_dot_product_attention, split_heads


def grouped_query_attention(X, n_heads, n_kv_heads, causal=True):
    d_head = len(X[0]) // n_heads
    group = n_heads // n_kv_heads
    # The first h_kv * d_head columns stand in for the narrower W_K and W_V.
    kv = [row[: n_kv_heads * d_head] for row in X]
    q_heads = split_heads(X, n_heads)
    kv_heads = split_heads(kv, n_kv_heads)
    outputs = []
    for h, q in enumerate(q_heads):
        shared = kv_heads[h // group]
        out, _ = scaled_dot_product_attention(q, shared, shared, causal)
        outputs.append(out)
    return merge_heads(outputs)


X = [[(i + 1.0) * (j + 1.0) / 40 for j in range(8)] for i in range(5)]
out = grouped_query_attention(X, n_heads=4, n_kv_heads=2)
print(len(out), len(out[0]))

# The shortcut that fails: only giving split_heads fewer K and V heads.
Y = [row[:4] for row in X]
q_heads, wide = split_heads(Y, 2), split_heads(Y, 1)
bad = [scaled_dot_product_attention(q, wide[0], wide[0])[0] for q in q_heads]
print(len(merge_heads(bad)), len(merge_heads(bad)[0]))
```

```text
5 8
5 8
```

The first line is the output shape for an 8-wide input, unchanged. The second
is the trap on a 4-wide input. Passing a smaller head count for K and V makes
their heads 4 wide, `dot()` silently drops the extra components through `zip`,
and the output comes out 8 wide instead of 4.

## Exercise 7

**Compute the KV cache size in bytes (FP16) for a 32-layer model with
$d_{\text{model}} = 4096$, 32 heads, batch size 8, sequence length 2048.
Compare MHA vs GQA with 8 KV heads.**

Per layer the cache is
$2 \times B \times T \times d_{\text{head}} \times h_{kv} \times 2$ bytes, with
$d_{\text{head}} = 128$. Multiply by 32 layers:

| Attention | KV heads | Bytes | GiB |
|-----------|---------:|------:|----:|
| MHA | 32 | 8,589,934,592 | 8 |
| GQA | 8 | 2,147,483,648 | 2 |

GQA divides the cache by $g = 4$.

## Exercise 8

**Implement RoPE by rotating pairs of elements in Q and K before the dot
product. Show that the attention score between $q_i$ and $k_j$ depends on
positions only through $(i - j)$.**

Rotate pair $r$ of a vector at position $p$ by $p\,\theta_r$, where
$\theta_r = 10000^{-2r/d_k}$. Since $R(a)^\top R(b) = R(b - a)$, pair $r$
contributes $q^\top R((j - i)\theta_r)\, k$ to the score, which expands to

$$
\cos((i-j)\theta_r)(q_0 k_0 + q_1 k_1) + \sin((i-j)\theta_r)(q_0 k_1 - q_1 k_0)
$$

The coefficients carry the content of $q$ and $k$, and position enters only as
$i - j$.

```python
import math

from attention import dot


def rope(x, pos, base=10000.0):
    d = len(x)
    out = []
    for r in range(d // 2):
        angle = pos * base ** (-2 * r / d)
        c, s = math.cos(angle), math.sin(angle)
        a, b = x[2 * r], x[2 * r + 1]
        out += [c * a - s * b, s * a + c * b]
    return out


q, k = [0.3, -1.2, 0.8, 0.5], [1.0, 0.4, -0.7, 0.9]
for i, j in [(3, 1), (10, 8), (1000, 998), (1, 3)]:
    print(f"i={i:4d} j={j:4d} score={dot(rope(q, i), rope(k, j)):.6f}")

# The closed form for one pair of dimensions, at offset i - j.
i, j = 7, 2
pair_q, pair_k = q[:2], k[:2]
theta = 1.0  # theta_0
direct = dot(rope(pair_q, i), rope(pair_k, j))
closed = (math.cos((i - j) * theta) * (q[0] * k[0] + q[1] * k[1])
          + math.sin((i - j) * theta) * (q[0] * k[1] - q[1] * k[0]))
print(f"{direct:.12f} {closed:.12f}")
```

```text
i=   3 j=   1 score=1.186600
i=  10 j=   8 score=1.186600
i=1000 j= 998 score=1.186600
i=   1 j=   3 score=-1.256743
-1.316839235939 -1.316839235939
```

The offset $+2$ gives one score wherever the pair sits, $-2$ gives another, and
the last line checks the closed form against the code.

## Exercise 9

**Measure the wall-clock time of your attention implementation as a function of
sequence length from 128 to 4096. Plot the results and confirm quadratic
growth.**

```python
import math
import random
import time

from attention import scaled_dot_product_attention

rng = random.Random(0)
sizes, times = [128, 256, 512, 1024, 2048, 4096], []
for T in sizes:
    X = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(T)]
    start = time.perf_counter()
    scaled_dot_product_attention(X, X, X, causal=True)
    times.append(time.perf_counter() - start)
    ratio = f"  x{times[-1] / times[-2]:.1f}" if len(times) > 1 else ""
    print(f"T={T:5d}  {times[-1]:8.3f} s{ratio}")

slope = math.log(times[-1] / times[2]) / math.log(sizes[-1] / sizes[2])
print(f"log-log slope from 512 to 4096: {slope:.2f}")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.loglog(sizes, times, marker="o")
plt.xlabel("sequence length T")
plt.ylabel("seconds")
plt.savefig("attention_timing.png", dpi=150)
```

On an AMD EPYC 7763 virtual machine with Python 3.12:

```text
T=  128     0.038 s
T=  256     0.151 s  x4.0
T=  512     0.631 s  x4.2
T= 1024     2.869 s  x4.5
T= 2048    12.740 s  x4.4
T= 4096    52.922 s  x4.2
log-log slope from 512 to 4096: 2.13
```

Each doubling costs about four times as much, and on log-log axes the points
fall on a line with a slope near 2. Your times will differ. The slope should
stay close.

## Exercise 10

**Implement the causal mask with the wrong approach (zero weights after
softmax) and show that the output magnitude differs from the correct
implementation for the same input.**

```python
import math

from attention import (matmul, scaled_dot_product_attention, softmax,
                       transpose)


def masked_after_softmax(Q, K, V):
    scale = math.sqrt(len(Q[0]))
    scores = [[s / scale for s in row] for row in matmul(Q, transpose(K))]
    weights = [[w if j <= i else 0.0 for j, w in enumerate(softmax(row))]
               for i, row in enumerate(scores)]
    return matmul(weights, V), weights


# the demo's input
X = [[(i + 1.0) * (j + 1.0) / 20 for j in range(4)] for i in range(5)]
good, _ = scaled_dot_product_attention(X, X, X, causal=True)
bad, bad_weights = masked_after_softmax(X, X, X)

print("pos  row sum  |correct|  |wrong|")
for i in range(5):
    print(f"{i:3d}  {sum(bad_weights[i]):7.3f}  "
          f"{math.hypot(*good[i]):9.3f}  {math.hypot(*bad[i]):7.3f}")
```

```text
pos  row sum  |correct|  |wrong|
  0    0.185      0.274    0.051
  1    0.356      0.416    0.148
  2    0.532      0.568    0.302
  3    0.736      0.736    0.541
  4    1.000      0.923    0.923
```

Zeroing late leaves each row equal to the correct weights times its row sum, so
every output is the right vector shrunk by that factor. The first position
keeps under a fifth of its magnitude. Only the last row, which has nothing to
mask, agrees.

## Exercise 11

**You are building a chatbot whose users paste 50-page documents. Attention is
the bottleneck. What are your options, what does each cost in quality and
compute, and what would you recommend for a team with a single RTX 4070?**

Assume about 500 words a page and 1.3 tokens a word, so 50 pages is roughly
32,000 tokens. With 32 K/V heads (Llama 2 7B's shape, FP16) the cache costs
512 KiB a token, which is 16 GiB at 32,768 tokens. The 12 GB card cannot hold
that even with no weights loaded. A model with 8 KV heads, such as Llama 3.1 8B,
needs 4 GiB for the same length, and its weights at 4 bits take about 4 GB.

Compute matters too. The score and weighted-sum products cost $4T^2d$ per
layer, about 560 TFLOP over 32 layers at 32,768 tokens. At the card's 58 TFLOPS
dense BF16 peak that alone is about 10 seconds before the first output token.

| Option | What it buys | What it costs |
|--------|--------------|---------------|
| FlashAttention (PyTorch SDPA) | No $T \times T$ score tensor (64 GiB per layer at 32 heads) | Nothing in quality, and the FLOPs stay |
| A model with GQA or MQA | A 4x smaller cache at 8 KV heads | You have to pick that model |
| 4-bit weights, 8-bit cache | Far less memory | Quality loss you must measure |
| Retrieve or summarise first | Attention compute falls with $T^2$ | Misses what retrieval skips |
| Sliding-window or sparse attention | Cost linear in $T$ | Needs a model trained for it |
| Spill the cache to CPU memory | Longer inputs on the same card | Transfers on every token, much slower |

For one RTX 4070 I would run an 8-KV-head model of about 8B with 4-bit weights
and FlashAttention. Weights and a 32K cache come to roughly 8 GB, which leaves
room for activations. Cache the prefill so a follow-up question about the same
document does not pay it again, and add retrieval for anything longer. Test
questions whose answers sit mid-document, because a long window does not
guarantee the model uses all of it (Liu et al., 2023).
