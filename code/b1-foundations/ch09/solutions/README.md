# Book 1, Chapter 9 — Worked Solutions

Attempt the exercise before you read the answer.

---

## Exercise 1

**State the next-token prediction objective in one equation. What does each term
mean?**

$$\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T}
\log P_\theta(x_t \mid x_1, \ldots, x_{t-1})$$

- `L`: the training loss, in nats when the log is natural.
- `T`: the number of predicted positions.
- `x_t`: the true token at position `t`.
- `x_1, ..., x_{t-1}`: the true prefix, supplied by teacher forcing.
- `P_θ`: the model's next-token distribution, with parameters `θ`.

Minimising it is the same as maximising the likelihood of the training data.

## Exercise 2

**Why is teacher forcing a problem at inference time? Name the specific failure
mode it creates.**

The failure mode is exposure bias. In training the model always conditions on
the true prefix. At inference it conditions on its own outputs, so one mistake
puts it in a context it never practised recovering from, and later predictions
build on the error. Long generations can drift or fall into loops.

## Exercise 3

**Given a loss of 1.8 nats, compute the perplexity, the loss in bits, and the
BPB assuming 3.8 bytes per token. Show each step.**

1. Perplexity: exp(1.8) = 6.05.
2. Bits per token: 1.8 / ln 2 = 1.8 / 0.693147 = 2.597.
3. Bits per byte: 2.597 / 3.8 = 0.683.

The model is as uncertain as a uniform choice among about six tokens, and it
spends about 0.68 bits per byte of text.

## Exercise 4

**Two models: Model A has loss 2.0 nats with a BPE tokeniser averaging 4.0 bytes
per token. Model B has loss 0.8 nats with a character tokeniser (1.0 bytes per
token). Which is better? Show your work.**

- BPB_A = (2.0 / ln 2) / 4.0 = 0.721 bits per byte.
- BPB_B = (0.8 / ln 2) / 1.0 = 1.154 bits per byte.

Model A is better, provided both were scored on the same text. Its raw
perplexity (7.39 against 2.23) looks worse only because each of its tokens
covers about four bytes.

## Exercise 5

**A 7B model trains on 2T tokens. Compute the total training FLOPs using the
C = 6ND approximation. How long would this take on a single RTX 4070 at ~29
TFLOPS FP32?**

- C = 6 × 7×10^9 × 2×10^12 = 8.4×10^22 FLOPs.
- t = 8.4×10^22 / 29×10^12 = 2.9×10^9 s, about 92 years.

That assumes the card sustains its peak, which it will not, and that the model
fits, which it does not: training 7B in FP32 with AdamW needs about 112 GB
before activations.

## Exercise 6

**Run the scaling-law code with five (compute, loss) points from published
training runs, such as the 20-tokens-per-parameter rows of
`trainingresults.csv` in the arXiv ancillary files of Sardana et al. Does the
power-law fit hold? Report the residuals.**

These are the five smallest models at 20 tokens per parameter in that file
([arXiv 2401.00448](https://arxiv.org/abs/2401.00448), ancillary files), with
compute taken as C = 6ND. Run from `code/b1-foundations/ch09/python`:

```python
from perplexity import fit_power_law, predict_loss

runs = [(151e6, 3.02e9, 3.498), (367e6, 7.34e9, 3.191),
        (749e6, 14.98e9, 2.965), (1.26e9, 25.2e9, 2.872),
        (2.46e9, 49.2e9, 2.670)]
compute = [6 * n * d for n, d, _ in runs]
loss = [v for *_, v in runs]
a, b, c = fit_power_law(compute, loss)
print(f"a={a:.3g} b={b:.3f} c={c:.3f}")
for x, y in zip(compute, loss):
    print(f"C={x:.2e} residual={y - predict_loss(x, a, b, c):+.3f}")
x = 6 * 6.05e9 * 121e9
print(f"6B: C={x:.2e} predicted={predict_loss(x, a, b, c):.3f}")
```

```text
a=1.62e+06 b=0.334 c=2.536
C=2.74e+18 residual=-0.151
C=1.62e+19 residual=+0.040
C=6.73e+19 residual=+0.047
C=1.91e+20 residual=+0.066
C=7.26e+20 residual=-0.039
6B: C=4.39e+21 predicted=2.631
```

It does not hold well. The residuals are negative at both ends and positive in
the middle, and the extrapolation to the 6B run misses: the measured loss is
2.454, 0.18 below the prediction. The cause is the floor. `fit_power_law` sets
`c` to 95% of the lowest loss instead of fitting it. Any fixed `c` from 0 to 2.0
nats brings all five residuals within 0.04 and the 6B prediction within 0.09.
Five points pin the curve's shape but not its floor.

## Exercise 7

**Implement a function that takes a compute budget and returns the
Chinchilla-optimal model size and token count. What assumptions does it make?**

With C ≈ 6ND and D ≈ 20N, C = 120N², so N = sqrt(C / 120).

```python
import math

FLOPS_PER_PARAM_TOKEN = 6
TOKENS_PER_PARAM = 20

def chinchilla_optimal(compute_flops):
    n = math.sqrt(compute_flops / (FLOPS_PER_PARAM_TOKEN * TOKENS_PER_PARAM))
    return n, TOKENS_PER_PARAM * n

for c in (1e21, 1e23):
    n, d = chinchilla_optimal(c)
    print(f"C={c:.0e}: N={n / 1e9:.1f}B D={d / 1e9:.0f}B")
```

```text
C=1e+21: N=2.9B D=58B
C=1e+23: N=28.9B D=577B
```

The assumptions:

- 6ND is all the compute. It drops the attention term, which matters at long
  context.
- 20 tokens per parameter comes from Chinchilla's data, tokeniser and
  architecture. The paper's parametric fit gave exponents of 0.46 and 0.54,
  but Besiroglu et al. (2024, arXiv:2404.10102) showed its optimiser had
  stopped early. Refit, it agrees with 0.5.
- Only training compute counts, as if inference were free (see exercise 8).
- There is enough fresh data. Repeating data changes the answer.
- Each size is tuned, with the learning-rate schedule matched to D.

## Exercise 8

**Sardana argues compute-optimal is wrong for served models. Write the
total-cost equation (training + inference) and find the model size that
minimises it for a given inference volume and target loss. Use the fitted
constants from Hoffmann et al., then rerun with the refit by Besiroglu et al.
and compare.**

Count in FLOPs, with I tokens of lifetime inference:

    cost(N, D) = 6ND + 2NI,   subject to   L(N, D) = L*

Without the loss target the cheapest model is no model. Use Chinchilla's
parametric fit, L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28. For each N large enough
to reach L*, solve the fit for D, then keep the cheapest N:

```python
E, A, ALPHA, B, BETA = 1.69, 406.4, 0.34, 410.7, 0.28

def tokens_needed(n, target):
    return (B / (target - E - A / n**ALPHA)) ** (1 / BETA)

def lifetime_flops(n, target, inference_tokens):
    return 6 * n * tokens_needed(n, target) + 2 * n * inference_tokens

def best_size(target, inference_tokens):
    smallest = (A / (target - E)) ** (1 / ALPHA)
    grid = (smallest * 1.001 * 10 ** (i / 2000) for i in range(6000))
    return min(grid, key=lambda n: lifetime_flops(n, target, inference_tokens))

target = E + A / 70e9**ALPHA + B / 1.4e12**BETA  # Chinchilla's own loss
print(f"target={target:.3f}")
for demand in (0, 1e12, 1e13, 1e14):
    n = best_size(target, demand)
    d = tokens_needed(n, target)
    print(f"I={demand:.0e}: N={n / 1e9:.1f}B D={d / 1e12:.1f}T D/N={d / n:.0f}")
```

```text
target=1.937
I=0e+00: N=30.0B D=2.7T D/N=91
I=1e+12: N=25.7B D=3.2T D/N=125
I=1e+13: N=15.8B D=6.1T D/N=382
I=1e+14: N=8.8B D=20.1T D/N=2295
```

The I = 0 row should land near Chinchilla's own 70B and 20 tokens per
parameter, and it does not. Besiroglu et al. (2024) showed that the published
constants come from a fit that stopped early. Swap in their refit,

```text
E=1.8172  A=482.01  ALPHA=0.3478  B=2085.43  BETA=0.3658
```

and the same code gives:

```text
target=1.974
I=0e+00: N=73.0B D=1.3T D/N=18
I=1e+12: N=57.7B D=1.7T D/N=30
I=1e+13: N=34.5B D=3.7T D/N=109
I=1e+14: N=21.2B D=13.1T D/N=620
```

The direction holds with either fit. As inference demand grows, the cheapest
model that reaches the same loss gets smaller and trains on more data. The last
row wants far more tokens than the 500B the fit was built on, so read it as a
direction rather than a number. Serving also runs at lower hardware
utilisation than training, which makes real inference FLOPs dearer and pushes
N down further.

## Exercise 9

**A model achieves loss 2.5 nats on one test set and 2.8 nats on another. Both
use the same tokeniser. What could explain the gap? List at least two causes and
one diagnostic.**

Possible causes:

- **Domain mismatch:** the second set contains material that was rare in
  training, such as code, legal text or maths.
- **Difficulty:** the second set is more varied. Even a perfect model would
  score a higher loss on it, because the text itself is less predictable.
- **Contamination:** the first set overlaps the training data, so its loss is
  too low.

Diagnostic: compute the loss per document type in each set. A gap concentrated
in particular types points to domain mismatch. Then search for near-duplicates
of each test set in the training data to rule out contamination.

## Exercise 10

**A colleague reports perplexity 3.2 on their test set. What questions must you
ask before this number means anything?**

A perplexity of 3.2 is very low: a loss of ln 3.2 = 1.16 nats, or 1.68 bits per
token. At about four bytes per token that is 0.4 bits per byte, below the 0.6 to
1.3 bits per character estimated for English. So ask:

- Is it perplexity, or a loss in nats with the wrong label? A loss of 3.2 is a
  perplexity of 24.5.
- Which tokeniser, and how many bytes per token on this test set?
- What is in the test set, and was it deduplicated against the training data?
- Was the loss averaged over all tokens, or is this a mean of per-document
  perplexities?
- What context length and windowing were used? Were padding and special tokens
  masked out?
- What does a baseline score on the same test set with the same tokeniser?
