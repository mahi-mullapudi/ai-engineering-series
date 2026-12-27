# Book 1, Chapter 8 — worked solutions

Attempt the exercise before you read the answer. The code blocks that import
`transformer_block` run from the `python/` directory. Exercises 7, 9 and 11
need PyTorch.

---

## Exercise 1

**Draw the pre-LN transformer block from memory. Label every normalisation,
every residual connection, and both sub-layers. State the tensor shape at
every arrow.**

With $d = d_{\text{model}}$:

```text
input x                        (seq, d)
  |-------------------------+
  v                         |
RMSNorm          (seq, d)   |
  v                         |  residual connection 1
masked multi-head           |
attention        (seq, d)   |
  v                         |
 add <----------------------+
  |              (seq, d)
  |-------------------------+
  v                         |
RMSNorm          (seq, d)   |
  v                         |  residual connection 2
feed-forward     (seq, d)   |
  v                         |
 add <----------------------+
  v
output           (seq, d)
```

Inside attention the heads work on `(h, seq, d/h)`, and inside the FFN the
width is $d_{ff}$ before it returns to $d$. The final RMSNorm follows the last
block and is not part of the block.

## Exercise 2

**Why is batch normalisation a poor fit for language models? Give one reason
that bites during training and one that bites at generation.**

During training, its statistics pool across the batch and the positions, so
padding from short sequences gets mixed in. In a causal model, position $t$
also sees statistics computed from later tokens, which leaks the future.

At generation, a cached decoder processes one new token at a time, often for a
single user, so it has to use running averages collected in training. Those
pooled every position and need not match any particular one. LayerNorm and
RMSNorm normalise each token over its own features, so they behave the same in
training and generation.

## Exercise 3

**Using the parameter-count formulas, compute the total parameters for a model
with $d = 2048$, 24 layers, $d_{ff} = 5461$ (SwiGLU), a 32,000-token
vocabulary, RMSNorm and tied embeddings. Show each term.**

| Term | Formula | Parameters |
|------|---------|-----------:|
| Token embedding | $32000 \times 2048$ | 65,536,000 |
| Attention, per layer | $4 \times 2048^2$ | 16,777,216 |
| Attention, 24 layers | | 402,653,184 |
| FFN, per layer | $3 \times 2048 \times 5461$ | 33,552,384 |
| FFN, 24 layers | | 805,257,216 |
| RMSNorm | $(2 \times 24 + 1) \times 2048$ | 100,352 |
| LM head | tied | 0 |
| **Total** | | **1,273,546,752** |

About 1.27B. `count_parameters` with these settings (and `glu=True`) returns the
same value on every line.

## Exercise 4

**Modify the parameter counter to account for GQA with 8 KV heads out of 64,
and apply it to a Llama 2 70B-shaped model ($d = 8192$, 80 layers). How many
parameters does GQA save compared to standard MHA, per layer and in total?**

$W^Q$ and $W^O$ stay $d \times d$. $W^K$ and $W^V$ shrink to
$d \times 8 \cdot 128 = d \times 1024$.

```python
from transformer_block import ModelConfig, count_parameters


def count_gqa(cfg, n_kv_heads):
    counts = count_parameters(cfg)
    d_head = cfg.d_model // cfg.n_heads
    # W_Q and W_O stay d x d, W_K and W_V shrink to d x (n_kv_heads * d_head)
    attn = (2 * cfg.d_model * cfg.d_model
            + 2 * cfg.d_model * n_kv_heads * d_head)
    saved = counts["attention_per_layer"] - attn
    counts["attention_per_layer"] = attn
    counts["attention_total"] = attn * cfg.n_layers
    counts["total"] -= saved * cfg.n_layers
    return counts


llama2_70b = ModelConfig(d_model=8192, n_layers=80, n_heads=64, d_ff=28672,
                         vocab_size=32000, tied_embeddings=False, glu=True)
mha = count_parameters(llama2_70b)
gqa = count_gqa(llama2_70b, n_kv_heads=8)
per_layer = mha["attention_per_layer"] - gqa["attention_per_layer"]
print(f"saved per layer: {per_layer:,}")
print(f"saved in total:  {mha['total'] - gqa['total']:,}")
print(f"model size:      {mha['total']:,} (MHA), {gqa['total']:,} (GQA)")
```

```text
saved per layer: 117,440,512
saved in total:  9,395,240,960
model size:      78,371,889,152 (MHA), 68,976,648,192 (GQA)
```

GQA saves about 9.4B parameters. The 69.0B result matches the released Llama 2
70B weights, which use 8 KV heads.

## Exercise 5

**Replace the standard FFN in the pre-LN block with SwiGLU. Verify that with
$d_{ff} = \frac{2}{3} \times 4d$, the parameter count matches the standard FFN
within rounding.**

```python
import random

from transformer_block import (ModelConfig, count_parameters, rmsnorm,
                               swiglu_forward)


def pre_ln_swiglu_block(x, norm1_w, norm2_w, attn_fn, w_gate, w_up, w_down):
    x = [a + b for a, b in zip(x, attn_fn(rmsnorm(x, norm1_w)))]
    ffn = swiglu_forward(rmsnorm(x, norm2_w), w_gate, w_up, w_down)
    return [a + b for a, b in zip(x, ffn)]


rng = random.Random(0)


def matrix(rows, cols):
    return [[rng.gauss(0, 0.1) for _ in range(cols)] for _ in range(rows)]


d = 8
d_ff = int(2 / 3 * 4 * d)
out = pre_ln_swiglu_block(
    [1.0] * d, [1.0] * d, [1.0] * d, lambda h: [0.1 * v for v in h],
    matrix(d_ff, d), matrix(d_ff, d), matrix(d, d_ff))
print(f"block output width {len(out)}, d_ff {d_ff}")

for d in (768, 2048, 4096):
    standard = ModelConfig(d, 1, 1, 4 * d, 1, glu=False)
    swiglu = ModelConfig(d, 1, 1, int(2 / 3 * 4 * d), 1, glu=True)
    a = count_parameters(standard)["ffn_per_layer"]
    b = count_parameters(swiglu)["ffn_per_layer"]
    print(f"d={d}: standard {a:,}  SwiGLU {b:,}  difference {a - b:,}")
```

```text
block output width 8, d_ff 21
d=768: standard 4,718,592  SwiGLU 4,718,592  difference 0
d=2048: standard 33,554,432  SwiGLU 33,552,384  difference 2,048
d=4096: standard 134,217,728  SwiGLU 134,209,536  difference 8,192
```

Algebraically $3d \cdot \frac{8}{3}d = 8d^2 = 2d \cdot 4d$. The differences are
`int()` rounding $\frac{8}{3}d$ down.

## Exercise 6

**Compute the VRAM required to store Llama 2 7B weights in FP16, FP32, and INT4
quantisation. Which fits on the 12 GB RTX 4070?**

The model has 6,738,415,616 parameters.

| Format | Bytes per weight | GB ($10^9$) | GiB |
|--------|-----------------:|------------:|----:|
| FP32 | 4 | 26.95 | 25.10 |
| FP16 | 2 | 13.48 | 12.55 |
| INT4 | 0.5 | 3.37 | 3.14 |

Only INT4 fits. The card holds about 12 GiB, which FP16 alone exceeds. Real
4-bit formats also store per-group scales, and inference needs room for the KV
cache and activations on top of the weights.

## Exercise 7

**Implement post-LN and plot per-layer gradient norms at initialisation, then
compare with pre-LN.**

`nn.TransformerEncoderLayer` is post-LN with `norm_first=False` and pre-LN with
`True`. The weights are drawn from $N(0, 1/d)$, the setting Xiong et al.
analyse, and each profile is averaged over five seeds.

```python
import torch
import torch.nn as nn


def layer_grad_norms(norm_first, depth, seed, d=128, heads=4, vocab=1000):
    torch.manual_seed(seed)
    embed = nn.Embedding(vocab, d)
    layers = nn.ModuleList(
        nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                   batch_first=True, norm_first=norm_first)
        for _ in range(depth))
    for name, p in layers.named_parameters():
        if p.dim() > 1:
            nn.init.normal_(p, std=d ** -0.5)  # Xiong et al.'s setting
        elif "bias" in name:
            nn.init.zeros_(p)
    final = nn.LayerNorm(d) if norm_first else nn.Identity()
    head = nn.Linear(d, vocab, bias=False)
    mask = nn.Transformer.generate_square_subsequent_mask(32)
    x = embed(torch.randint(vocab, (16, 32)))
    for layer in layers:
        x = layer(x, src_mask=mask, is_causal=True)
    target = torch.randint(vocab, (16 * 32,))
    logits = head(final(x)).flatten(0, 1)
    nn.functional.cross_entropy(logits, target).backward()
    return torch.stack([
        sum(p.grad.pow(2).sum() for p in layer.parameters()).sqrt()
        for layer in layers])


def mean_over_seeds(norm_first, depth):
    runs = [layer_grad_norms(norm_first, depth, s) for s in range(5)]
    return torch.stack(runs).mean(0)


for name, norm_first in (("post-LN", False), ("pre-LN", True)):
    print(f"{name}, 12 layers, gradient norm per layer, bottom to top")
    for i, g in enumerate(mean_over_seeds(norm_first, 12), 1):
        print(f"  {i:2d} {g:.3f} {'#' * int(g * 60)}")

print("top layer's gradient norm as depth grows")
for depth in (6, 12, 24, 48):
    post = mean_over_seeds(False, depth)[-1]
    pre = mean_over_seeds(True, depth)[-1]
    print(f"  L={depth:2d}  post-LN {post:.3f}  pre-LN {pre:.3f}")
```

```text
post-LN, 12 layers, gradient norm per layer, bottom to top
   1 0.346 ####################
   2 0.351 #####################
   3 0.356 #####################
   4 0.358 #####################
   5 0.367 ######################
   6 0.393 #######################
   7 0.408 ########################
   8 0.413 ########################
   9 0.423 #########################
  10 0.442 ##########################
  11 0.448 ##########################
  12 0.459 ###########################
pre-LN, 12 layers, gradient norm per layer, bottom to top
   1 0.389 #######################
   2 0.290 #################
   3 0.244 ##############
   4 0.213 ############
   5 0.188 ###########
   6 0.171 ##########
   7 0.162 #########
   8 0.149 ########
   9 0.139 ########
  10 0.133 ########
  11 0.127 #######
  12 0.123 #######
top layer's gradient norm as depth grows
  L= 6  post-LN 0.474  pre-LN 0.176
  L=12  post-LN 0.459  pre-LN 0.123
  L=24  post-LN 0.475  pre-LN 0.082
  L=48  post-LN 0.477  pre-LN 0.061
```

Post-LN gradients are larger near the output, and the top layer's stays near
0.47 however deep the stack. Pre-LN gradients are smallest at the top, and the
top layer's falls roughly like $1/\sqrt{L}$, because the final norm divides by a
stream that keeps growing. The pattern depends on initialisation. With
PyTorch's default init the post-LN profile is close to flat.

## Exercise 8

**Build a parameter-count table for GPT-3 175B from its published config
($d = 12288$, $L = 96$, $h = 96$, $d_{ff} = 49152$, $V = 50257$, no tying).
Account for any discrepancy with the official 175B number.**

```python
from transformer_block import ModelConfig, count_parameters

d, layers, d_ff, vocab = 12288, 96, 49152, 50257
counts = count_parameters(ModelConfig(
    d, layers, 96, d_ff, vocab, tied_embeddings=False,
    norm_type="layernorm"))
biases = layers * (4 * d + d_ff + d)  # attention, FFN up, FFN down
positions = 2048 * d                   # learned positions, 2048 context

for name in ("token_embedding", "attention_total", "ffn_total",
             "norms_total", "lm_head", "total"):
    print(f"{name:16s} {counts[name]:>16,}")
print(f"{'biases':16s} {biases:>16,}")
print(f"{'positions':16s} {positions:>16,}")
untied = counts["total"] + biases + positions
print(f"untied, all terms {untied:,}")
print(f"tied, all terms   {untied - counts['lm_head']:,}")
```

```text
token_embedding       617,558,016
attention_total    57,982,058,496
ffn_total         115,964,116,992
norms_total             4,743,168
lm_head               617,558,016
total             175,186,034,688
biases                 10,616,832
positions              25,165,824
untied, all terms 175,221,817,344
tied, all terms   174,604,259,328
```

The paper lists 175.0B and doesn't say how it counted. Untied, you get 175.2B,
0.2B above it. Tying the head as GPT-2 does gives 174.6B, 0.4B below. Biases
and positions come to only 36M, too little to close either gap.

## Exercise 9

**Implement RMSNorm and LayerNorm side by side. For random input of shape
$(128, 4096)$, measure the wall-clock difference over 1000 iterations. Report
the ratio.**

```python
import statistics
import time

import torch


def layernorm(x, w, b, eps=1e-5):
    centred = x - x.mean(-1, keepdim=True)
    var = centred.pow(2).mean(-1, keepdim=True)
    return w * centred / torch.sqrt(var + eps) + b


def rmsnorm(x, w, eps=1e-5):
    return w * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)


torch.manual_seed(0)
torch.set_num_threads(1)  # steadier timings
x = torch.randn(128, 4096)
w, b = torch.ones(4096), torch.zeros(4096)


def seconds(fn):
    start = time.perf_counter()
    for _ in range(1000):
        fn()
    return time.perf_counter() - start


ln_times, rms_times = [], []
for _ in range(7):
    ln_times.append(seconds(lambda: layernorm(x, w, b)))
    rms_times.append(seconds(lambda: rmsnorm(x, w)))
ln, rms = statistics.median(ln_times), statistics.median(rms_times)
print(f"LayerNorm {ln:.2f} s  RMSNorm {rms:.2f} s  ratio {rms / ln:.2f}")
```

On an AMD EPYC 7763 virtual machine, one thread, PyTorch 2.15 on CPU:

```text
LayerNorm 0.73 s  RMSNorm 0.42 s  ratio 0.57
```

Three runs gave ratios from 0.56 to 0.59. These are separate tensor operations.
A fused kernel avoids the centred temporary, so measure on the hardware you care
about.

## Exercise 10

**A team is choosing between encoder-decoder and decoder-only for a translation
system. Write the argument for each, state your recommendation, and name the
conditions under which you would change your mind.**

For encoder-decoder: the encoder reads the whole source with no causal mask, so
every source representation sees the full sentence. The source is encoded once
and reused at every decoding step through cross-attention. Dedicated
translation models such as Marian and NLLB use this shape, and NLLB ships a
600M distilled model that is cheap to run.

For decoder-only: one stack to train and serve, and the same model does other
jobs. You steer terminology, tone and document context by writing them into the
prompt. With a KV cache the source is processed once, at prefill. A large
pretrained model also brings knowledge from far more text than any parallel
corpus.

My recommendation: decoder-only if translation is one of several jobs, or if you
need glossaries, style guides or surrounding context. Encoder-decoder if the
product is translation only, for a fixed set of language pairs with good
parallel data, where a small dedicated model is cheap to train and serve.

I would change my mind if, on the team's own test set, the other option reached
the same quality at a much lower cost per character, or if a low-resource pair
that matters failed under the first choice.

## Exercise 11

**The "residual stream" metaphor from interpretability implies that layers
should write small updates relative to the stream's norm. Stack pre-LN blocks
with random weights and measure $\|f(x)\| / \|x\|$ for each sub-layer. Does the
ratio stay small? What happens if you scale every sub-layer output by 10x?**

```python
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))

    def forward(self, x, mask, scale, ratios):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        a = scale * a
        ratios.append((a.norm(dim=-1) / x.norm(dim=-1)).mean().item())
        x = x + a
        f = scale * self.ffn(self.n2(x))
        ratios.append((f.norm(dim=-1) / x.norm(dim=-1)).mean().item())
        return x + f


def measure(scale, L=32, d=128, heads=4, T=32, seed=0):
    torch.manual_seed(seed)
    blocks = nn.ModuleList(Block(d, heads) for _ in range(L))
    mask = nn.Transformer.generate_square_subsequent_mask(T)
    x = torch.randn(16, T, d)
    ratios = []
    start = x.std().item()
    with torch.no_grad():
        for block in blocks:
            x = block(x, mask, scale, ratios)
    return ratios, start, x.std().item()


for scale in (1.0, 10.0):
    ratios, start, end = measure(scale)
    attn, ffn = ratios[0::2], ratios[1::2]
    print(f"scale {scale:>4}: stream std {start:.2f} -> {end:.2f}")
    for name, r in (("attn", attn), ("ffn ", ffn)):
        print(f"  {name} ratio at layers 1, 2, 8, 16, 32: "
              + ", ".join(f"{r[i]:.2f}" for i in (0, 1, 7, 15, 31)))
```

```text
scale  1.0: stream std 1.00 -> 2.17
  attn ratio at layers 1, 2, 8, 16, 32: 0.14, 0.15, 0.17, 0.17, 0.16
  ffn  ratio at layers 1, 2, 8, 16, 32: 0.20, 0.19, 0.16, 0.13, 0.09
scale 10.0: stream std 1.00 -> 25.10
  attn ratio at layers 1, 2, 8, 16, 32: 1.37, 1.07, 0.36, 0.24, 0.17
  ffn  ratio at layers 1, 2, 8, 16, 32: 1.25, 0.51, 0.18, 0.12, 0.08
```

At PyTorch's default init the updates stay small, 9% to 20% of the stream. With
10x outputs the first writes are bigger than the stream itself. Deeper in, the
ratios fall back close to the unscaled ones, because each sub-layer sees a
normalised input, so its output does not grow with the stream. The stream just
ends up more than ten times larger. Exact numbers depend on the initialisation.
