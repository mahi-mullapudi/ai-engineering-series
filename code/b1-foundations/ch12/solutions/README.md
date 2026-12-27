# Book 1, Chapter 12 — worked solutions

Attempt the exercise before you read the answer.

---

## Exercise 1

**What initial loss do you expect from a randomly initialised model with
vocab_size=256, and why? Derive it from the cross-entropy formula.**

Cross-entropy is the mean of $-\ln p$ over positions, where $p$ is the
probability given to the correct byte. Before training, the logits are small, so
softmax spreads probability almost evenly and $p \approx 1/256$:

$$
L = -\frac{1}{N}\sum_{i=1}^{N} \ln p_i \approx -\ln\frac{1}{256}
= \ln 256 = 5.545
$$

Seeds 42, 123 and 7 start at 5.51, 5.57 and 5.53. A first loss far from 5.55
means the loss function or the initialisation is wrong. The converse does not
hold, because a missing target shift still starts near 5.1.

## Exercise 2

**Name the seven stages of the TinyGPT build and state what each one produces
that you can verify.**

1. Tokenise: byte ids whose count equals the UTF-8 byte length of the text.
2. Batch: `x` and `y`, each $(B,T)$, with `y` one byte ahead of `x`.
3. Embed: a $(B,T,d)$ tensor of token plus position embeddings.
4. Block: the same shape after both residual additions.
5. Stack: the same shape again after all $N$ blocks.
6. Train: a first loss within 0.1 of $\ln 256 = 5.55$ that then falls.
7. Sample: exactly `max_new_tokens` new bytes.

## Exercise 3

**Explain why weight tying between the token embedding and the output head
reduces parameter count. How many parameters does it save in TinyGPT?**

The output head needs a $(V, d) = (256, 128)$ weight, the same shape as the
token embedding table. Tying makes both modules use one parameter, so the model
holds 828,544 parameters instead of 861,312 and saves 32,768. Each byte's vector
then serves as its input representation and as its output score direction, and
it receives gradients from both uses.

## Exercise 4

**Compute the total parameter count for a TinyGPT variant with
$d_{\text{model}} = 256$, 8 heads, 8 layers, and $V = 256$. Break it down by
component as in @tbl-b1c12-params.**

One block holds $3 \times 256^2 = 196{,}608$ for Q, K and V, $256^2 = 65{,}536$
for the attention output, $2 \times 256 \times 1024 = 524{,}288$ for the MLP and
$2 \times 256 = 512$ for the two RMSNorm scales: 786,944.

| Component | Parameters |
|:--|--:|
| Token embedding ($256 \times 256$, tied) | 65,536 |
| Position embedding ($64 \times 256$) | 16,384 |
| Blocks ($8 \times 786{,}944$) | 6,295,552 |
| Final RMSNorm | 256 |
| Output head (tied) | 0 |
| **Total** | **6,377,728** |

The head count does not change the total. `param_count()` on
`TinyGPTConfig(d_model=256, n_heads=8, n_layers=8)` prints the same number.

## Exercise 5

**Add learning rate warmup (linear over the first 10% of steps) and cosine
decay. Report the final loss at step 2000 with and without.**

Set the rate before each `optimizer.step()` in `train`:

```python
import math


def lr_at(step, base_lr, max_steps):
    warmup = max_steps // 10
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / (max_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
```

Then, inside the loop:

```python
for group in optimizer.param_groups:
    group["lr"] = lr_at(step, cfg.lr, cfg.max_steps)
```

A single batch is too noisy to compare, so score the whole corpus with dropout
off:

```python
import torch


def corpus_loss(model, data, block=64):
    model.eval()
    starts = range(0, len(data) - block - 1, block)
    x = torch.stack([data[i:i + block] for i in starts])
    y = torch.stack([data[i + 1:i + block + 1] for i in starts])
    with torch.no_grad():
        _, loss = model(x, y)
    model.train()
    return loss.item()
```

| Seed | Constant $3 \times 10^{-4}$ | Warmup and cosine |
|--:|--:|--:|
| 42 | 0.127 | 0.146 |
| 123 | 0.131 | 0.151 |
| 7 | 0.135 | 0.152 |

At 2,000 steps the schedule loses slightly. Its average rate is about half the
constant rate, so it makes less progress in the same number of steps. Cosine
decay earns its place on long runs.

## Exercise 6

**Replace the learned positional embedding with RoPE. What changes in the model,
and what does the parameter count become?**

Delete `self.pos_emb` and the line that adds it, so `x = tok`. Then rotate the
queries and keys inside `CausalSelfAttention.forward`, right after the
transposes, with `q, k = apply_rope(q), apply_rope(k)`:

```python
import torch


def apply_rope(t: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotate each (even, odd) pair of the last axis by its position."""
    T, d = t.shape[-2], t.shape[-1]
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2, device=t.device) / d)
    angle = torch.arange(T, device=t.device)[:, None] * inv_freq
    cos, sin = angle.cos(), angle.sin()
    even, odd = t[..., 0::2], t[..., 1::2]
    rotated = (even * cos - odd * sin, even * sin + odd * cos)
    return torch.stack(rotated, dim=-1).flatten(-2)
```

RoPE has no weights, so the count drops by the 8,192 position parameters to
820,352. After 2,000 steps the whole-corpus loss was 0.096, 0.098 and 0.102 for
seeds 42, 123 and 7, against 0.127, 0.131 and 0.135 with learned positions. RoPE
also accepts sequences longer than 64 bytes, but that does not mean it handles
them well. In these runs the loss past position 64 was several times the loss
before it.

## Exercise 7

**Implement gradient accumulation over 4 micro-batches. Verify that the
effective batch size matches training with 4x batch_size by comparing loss
curves.**

In `train`, replace everything from `get_batch` to `optimizer.step()` with:

```python
optimizer.zero_grad(set_to_none=True)
for _ in range(4):
    x, y = get_batch(train_data, cfg)
    _, loss = model(x, y)
    (loss / 4).backward()
optimizer.step()
```

Divide by 4 so the summed gradient is a mean. Compare `batch_size=4` with
accumulation against `batch_size=16` without it, both with `dropout=0.0`. Torch
then draws the same 16 start offsets either way, and over 300 steps the two
curves (logging the mean of the four micro-batch losses) agreed to within
$10^{-6}$. With dropout on, the masks differ, so the curves match in shape only.
Accumulation shrinks the activations held at once to a quarter. Weights,
gradients and AdamW state stay the same size, so total memory falls by less.

## Exercise 8

**The built-in corpus is one passage repeated ten times, so a held-out tail is
also in the training data. Replace `CORPUS` with unrepeated text, hold out the
last 20% and log validation loss every 200 steps. When does the train/val gap
start growing?**

The first 10,000 bytes of Tiny Shakespeare (`input.txt` in `karpathy/char-rnn`)
open with the same speech and keep going without repeating. In `train`, load
them in place of `CORPUS` and split them 80/20:

```python
data = torch.tensor(list(open("input.txt", "rb").read()[:10_000]))
n = int(0.8 * len(data))
train_data, val_data = data[:n], data[n:]
```

Every 200 steps, record `corpus_loss` from exercise 5 on each split.

| Step | Train | Validation |
|--:|--:|--:|
| 200 | 2.54 | 2.68 |
| 600 | 2.22 | 2.47 |
| 1200 | 1.87 | 2.29 |
| 1999 | 1.43 | 2.36 |

The gap is already 0.13 at step 200 and widens at every later checkpoint.
Validation loss stops improving around step 1200 and rises near the end while
training loss keeps falling. 828,544 parameters against 8,000 training bytes is
about 100 parameters per byte, so memorising is the easy path.

## Exercise 9

**Profile the training loop with `torch.profiler`. Which operation takes the
most wall-clock on CPU? Is it the same on GPU? Explain the difference in terms
of arithmetic intensity.**

Wrap a hundred steps in
`torch.profiler.profile(activities=[ProfilerActivity.CPU])` and print
`key_averages().table(sort_by="self_cpu_time_total")`. On an AMD EPYC 7763 the
largest single operation is `aten::mm`, the linear layers' matrix multiply, at
about a fifth of CPU time. With `aten::bmm` the matrix multiplies reach a
quarter to 30%. The AdamW step and drawing dropout masks (`aten::bernoulli_`)
take much of the rest.

On a GPU these matrices are far too small to fill the device. The MLP
up-projection does about 34 million FLOPs on under 1 MB of data, which a modern
GPU finishes in microseconds, so kernel launch and Python dispatch overhead are
likely to dominate whatever the arithmetic intensity. Profile with
`ProfilerActivity.CUDA` to check.

## Exercise 10

**Increase the model to 8 layers and 256 dimensions (~6.4M parameters). Train
for 5000 steps. Does the final loss improve? Does generation quality change? At
what point do diminishing returns set in for this corpus size?**

With seed 42 and 4 heads, the 6,377,728-parameter model ends at a whole-corpus
loss of 0.093, against 0.127 for the 828,544-parameter baseline after 2,000
steps. It costs about 3.3x per step and about 8x the wall time. Its mean batch
loss over successive 500-step windows was 1.71, 0.32, 0.20, 0.16, 0.15, 0.13,
0.12, 0.12, 0.11 and 0.11. It matches the baseline's last window by step 1,500,
and after step 3,000 each window gains 0.01 or less. Samples recite the passage
with fewer slips, and it is still recitation. The corpus holds only 1,000 bytes
of unique text, so more parameters buy little beyond memorising it again. The
limit is data.

## Exercise 11

**You hand someone your trained TinyGPT and ask it "What is the capital of
France?" It produces Shakespeare. Explain why in terms this book has taught you.
Name the missing step (covered in @sec-b1c13) that would make it answer
questions.**

TinyGPT learned one distribution, the next byte given the previous 64, on a
passage of *Coriolanus*. Your question is just more bytes, so the model
continues them in the only way it knows. The seed-42 model answers with "All:
We know't, we know't." The missing step is post-training: instruction tuning
(SFT) teaches a model that a question calls for an answer, and preference
optimisation steers it towards better ones. Post-training alone would not be
enough here, because nothing in the training data mentions Paris. The model
would also need far more pretraining text, or the fact in its context.
