# Book 1, Chapter 11 — worked solutions

Attempt the exercise before you read the answer.

---

## Exercise 1

**What does "memory-bound" mean for attention, and why does FlashAttention not
reduce FLOPs?**

Memory-bound means the kernel's arithmetic intensity, FLOPs per byte of HBM
traffic, sits below the hardware's ridge point, so the compute units wait for
data. At $T = 512$ and $d_h = 128$ in FP16, naive attention does 85.3 FLOPs per
byte against an A100 ridge of 156, about 1.8x below it. Counting the
probability matrix's round trip as well gives 51.

FlashAttention computes the same dot products and the same softmax, so the
FLOPs stay at $4T^2d_h$ per head. It tiles the work so the score and
probability matrices never leave SRAM, which removes their HBM traffic.

## Exercise 2

**Name the three points on the MHA-GQA-MQA spectrum and state the KV cache
formula for each.**

With $L$ layers, $T$ cached tokens, head width $d_h$, $b$ bytes per element,
batch $B$ and $h$ query heads:

- MHA, one K/V pair per query head: $2 L T h d_h b B$
- GQA, $g$ KV heads, each shared by $h/g$ query heads: $2 L T g d_h b B$
- MQA, one KV head: $2 L T d_h b B$

The leading 2 counts K and V. GQA with $g = 1$ is MQA, and GQA with $g = h$ is
MHA.

## Exercise 3

**State the fundamental trade-off that SSMs make relative to attention. What
task class do they fail on?**

An SSM replaces attention's lookup over every cached key with a recurrence that
updates a state of fixed size. Work grows linearly with sequence length and the
state does not grow at all, but the model can no longer look back at any
earlier token it likes. Anything needed later has to survive in the state. Pure
SSMs struggle on recall-heavy tasks: a fact at position 200 asked about at
position 4000, an exact definition far up a codebase, or multi-hop retrieval.

## Exercise 4

**Compute the KV cache size for Llama 3.1 70B serving batch 32 at sequence
length 4096 in FP16. Show your working. Verify against @tbl-b1c11-cache.**

Llama 3.1 70B has 80 layers, 64 query heads, 8 KV heads and $d_h = 128$. FP16 is
2 bytes.

```text
2 x 80 layers x 4096 tokens x 8 KV heads x 128 x 2 bytes x 32 sequences
= 42,949,672,960 bytes = 40 GiB
```

That matches the GQA-8 row of @tbl-b1c11-cache.

## Exercise 5

**Using the arithmetic-intensity formula from @tbl-b1c11-intensity, show that
naive attention asymptotes at $2d_h/b = 128$ FLOPs/byte and therefore never
reaches the A100 ridge of 156. Explain why it stays memory-bound at every
sequence length.**

$$
\text{AI}(T) = \frac{4T^2d_h}{(4Td_h + 2T^2)\,b}
= \frac{2d_h}{(1 + 2d_h/T)\,b}
$$

As $T$ grows, $2d_h/T$ goes to zero and the intensity tends to
$2d_h/b = 2 \times 128 / 2 = 128$. For every finite $T$ the denominator is
larger than $b$, so the intensity stays below 128: 42.7 at $T = 128$, 113.8 at
2048 and 124.1 at 8192.

The score matrix's traffic, $2T^2b$ bytes, grows as $T^2$, the same rate as the
$4T^2d_h$ FLOPs. Their ratio settles at a constant set by $d_h$ and $b$, and
that constant is under the ridge. The conclusion belongs to $d_h = 128$ at 2
bytes. At $d_h = 256$ the asymptote is 256, above the ridge.

## Exercise 6

**Modify the companion calculator to add a PagedAttention mode that wastes up to
one block (16 tokens) per sequence. For the GQA-8 model of @tbl-b1c11-cache, how
much overhead does that add at batch size 256, sequence length 2048?**

PagedAttention hands each sequence whole blocks, so the only waste is the unused
tail of its last block. Add this below `kv_cache_bytes` in
`python/kv_cache_calc.py`:

```python
def paged_kv_cache_bytes(config, seq_len, batch_size=1, block_tokens=16):
    blocks = -(-seq_len // block_tokens)  # ceiling division
    return kv_cache_bytes(config, blocks * block_tokens, batch_size)
```

With `ModelConfig("gqa", 8192, 64, 8, 80, 2)` the cache for 2,048 tokens and 256
sequences is 160 GiB. The bound of one whole block per sequence is 16 tokens
times 256 sequences, 1.25 GiB, or 0.78% (16/2048). At exactly 2,048 tokens the
last block is full and nothing is wasted. At 2,049 tokens every sequence holds a
new block with 15 empty slots: 1.17 GiB, or 0.73%.

## Exercise 7

**A team proposes serving a Mixtral 8x7B model (32 layers, 8 KV heads of
width 128) on two A100 80 GB GPUs. Compute the memory budget: model weights
(FP16) plus KV cache at batch 16, seq 4096. Does it fit?**

- Weights: 47B parameters x 2 bytes = 94 GB
- KV cache: 2 x 32 x 4096 x 8 x 128 x 2 x 16 = 8,589,934,592 bytes, 8.6 GB
- Total: about 103 GB against 160 GB on the two cards

It fits, with about 57 GB left for activations and the serving framework.
Neither card can hold the 94 GB of weights alone, so they have to be split
across both.

## Exercise 8

**Extend the calculator to model multi-head latent attention as used in
DeepSeek-V2. Use $d_c = 512$ as the latent dimension, plus the 64-wide rotary
key. Compare the cache size against GQA-8 for the model of @tbl-b1c11-cache.**

MLA caches one latent and one rotary key per token per layer, with no separate K
and V, so both the factor of 2 and the KV head count drop out:

```python
def mla_cache_bytes(n_layers, latent, rope, seq_len, batch_size=1,
                    dtype_bytes=2):
    return n_layers * (latent + rope) * seq_len * batch_size * dtype_bytes
```

`mla_cache_bytes(80, 512, 64, 4096, 32)` returns 12,079,595,520 bytes, 11.25
GiB. GQA-8 needs 40 GiB, so MLA is about 3.6x smaller. Counting only the
512-wide latent gives 10 GiB and 4x, but DeepSeek-V2 caches the rotary key too.

## Exercise 9

**A Mixture-of-Experts model has 8 experts per layer but routes each token to 2.
Derive the ratio of total parameters to active FLOPs per token, expressing both
in terms of $d_{\text{model}}$ and $d_\text{ff}$.**

With the chapter's gated expert of three matrices, one expert holds
$3 d_\text{model} d_\text{ff}$ weights.

- Total parameters:
  $8 \times 3 d_\text{model} d_\text{ff} = 24 d_\text{model} d_\text{ff}$
- Active weights per token:
  $2 \times 3 d_\text{model} d_\text{ff} = 6 d_\text{model} d_\text{ff}$
- Each active weight costs a multiply and an add, so about
  $12 d_\text{model} d_\text{ff}$ FLOPs per token

The ratio is $24/12 = 2$ parameters per FLOP. A dense layer of the same width
holds $3 d_\text{model} d_\text{ff}$ and spends $6 d_\text{model} d_\text{ff}$
FLOPs, 0.5 per FLOP, so the MoE layer stores 4x more parameters for each unit of
compute. The router adds $8 d_\text{model}$ weights, small next to the experts.

## Exercise 10

**Implement the online softmax algorithm for two tiles in Python. Verify that
combining the partial outputs gives the same result as computing softmax over
the concatenation.**

This is Algorithm 11.1 for one query row, using only the standard library:

```python
import math
import random


def online_softmax(tiles):
    """tiles: list of (scores, values), values being equal-length vectors."""
    width = len(tiles[0][1][0])
    m, l, a = -math.inf, 0.0, [0.0] * width
    for scores, values in tiles:
        m_new = max(scores)
        p = [math.exp(s - m_new) for s in scores]
        a_new = [sum(pi * v[d] for pi, v in zip(p, values))
                 for d in range(width)]
        m_hat = max(m, m_new)
        old, new = math.exp(m - m_hat), math.exp(m_new - m_hat)
        l = l * old + sum(p) * new
        a = [x * old + y * new for x, y in zip(a, a_new)]
        m = m_hat
    return [x / l for x in a]


def full_softmax(scores, values):
    m = max(scores)
    p = [math.exp(s - m) for s in scores]
    return [sum(pi * v[d] for pi, v in zip(p, values)) / sum(p)
            for d in range(len(values[0]))]


random.seed(0)
for _ in range(1000):
    s = [random.uniform(-30, 30) for _ in range(8)]
    v = [[random.gauss(0, 1) for _ in range(4)] for _ in range(8)]
    k = random.randint(1, 7)
    got = online_softmax([(s[:k], v[:k]), (s[k:], v[k:])])
    want = full_softmax(s, v)
    assert all(math.isclose(g, w, rel_tol=1e-9, abs_tol=1e-12)
               for g, w in zip(got, want))

trace = [([1, 2], [[10], [20]]), ([4], [[30]]), ([3, 0], [[40], [50]])]
print(online_softmax(trace))  # about 31.0794, the chapter's trace
```

Starting from $m = -\infty$ makes the first tile's rescaling factor
$e^{-\infty} = 0$, so no special case is needed.

## Exercise 11

**A colleague proposes replacing attention with a state-space model to
"eliminate the KV cache." Write the counter-argument: what does the SSM give up,
when is that trade-off wrong, and what hybrid architecture would you suggest
instead?**

A strong answer makes these points:

1. The SSM folds the whole history into a fixed-size state, so it gives up
   content-based lookup. Attention finds an earlier token by what it contains,
   at any distance. A recurrence has only what it kept.
2. The trade is wrong where the answer depends on exactly which earlier tokens
   said what: multi-hop question answering, code completion against a distant
   definition, or retrieval from a long prompt.
3. Use a hybrid, with recurrence in most layers and attention about every fourth
   one, then sweep that ratio against a retrieval test on your own data.
4. The cache does not disappear in a hybrid. It shrinks with the fraction of
   attention layers, so one layer in four keeps about a quarter of it.
