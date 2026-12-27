# Solutions — Chapter 4: Training That Converges

Run the snippets from `code/b1-foundations/ch04/python/` so that `optimizers`
imports.

## exercise-1

**Write the Adam update equations from memory. Identify which term provides
per-parameter adaptation and which prevents division by zero.**

```text
m_t  = β1·m_{t-1} + (1 - β1)·g_t
v_t  = β2·v_{t-1} + (1 - β2)·g_t²
m̂_t = m_t / (1 - β1^t)
v̂_t = v_t / (1 - β2^t)
θ_t  = θ_{t-1} - η·m̂_t / (√v̂_t + ε)
```

Both moments start at zero. Each parameter gets its own scale from `√v̂_t`,
which is the per-parameter adaptation. `ε` keeps the denominator away from zero
when a parameter's gradients have all been zero, or vanishingly small.

## exercise-2

**Why is warmup necessary for Adam on transformers? What quantity is biased at
initialisation and how does bias correction help?**

Both moment estimates, `m` and `v`, start at zero, so early on they are biased
towards zero by the factors `1 - β1^t` and `1 - β2^t`. Bias correction divides
those factors out. It cannot remove sampling noise. At the first step
`η·m̂/√v̂` is already `±η` for every parameter with a non-zero gradient, on the
evidence of a single sample. Warmup keeps `η` small until the second moment has
seen more data. Large runs use it as standard practice. It is not a law, and
the capstone in Chapter 12 trains a small model without it.

## exercise-3

**Run Adam and AdamW with weight\_decay=0.1 on the chapter code for 200 steps.
Record the final parameter values and verify they differ. Compute the absolute
difference.**

```python
from optimizers import Adam, AdamW, Param, quadratic_with_noise

for cls in (Adam, AdamW):
    params = [Param(5.0), Param(5.0)]
    opt = cls(params, lr=0.1, weight_decay=0.1)
    for step in range(200):
        opt.zero_grad()
        quadratic_with_noise(params, step)
        opt.step()
    print(cls.__name__, f"x={params[0].data:.3e} y={params[1].data:.3e}")
```

```text
Adam x=-1.095e-04 y=-1.095e-04
AdamW x=-2.482e-06 y=-2.482e-06
```

The two differ by 1.07e-4 in each coordinate. `x` matches `y` because both
start at 5 and Adam divides out the 10:1 gradient scale. `lr=0.1` is the rate
`main()` uses. At the class default of `0.001` neither run gets near zero (Adam
ends at 4.802, AdamW at 4.705) and the gap is 0.096.

## exercise-4

**Implement linear warmup + cosine decay. Compute the learning rate multiplier
at steps 0, 50, 100, 500, and 1000 for a 1000-step run with 100 warmup steps.
Verify your answers match the formula.**

`cosine_with_warmup(step, 1000, 100)` in the chapter code is the schedule. It
returns `step / 100` during warmup and `0.5·(1 + cos(π·p))` after it, where
`p = (step - 100) / 900`.

| Step | Formula | Multiplier |
|------|---------|------------|
| 0 | 0 / 100 | 0.0 |
| 50 | 50 / 100 | 0.5 |
| 100 | 0.5·(1 + cos 0) | 1.0 |
| 500 | 0.5·(1 + cos(π·400/900)) | 0.5868 |
| 1000 | 0.5·(1 + cos π) | 0.0 |

## exercise-5

**Add gradient-norm logging to the training loop. Multiply the gradient by 100
at step 50 under each of the four optimisers, with and without clipping that
step to max\_norm = 1.0. Which losses spike, and why do the others hold?**

```python
import math

from optimizers import (
    SGD,
    Adam,
    AdamW,
    Param,
    SGDMomentum,
    clip_grad_global_norm,
    quadratic_with_noise,
)

RUNS = [(SGD, 0.01), (SGDMomentum, 0.01), (Adam, 0.1), (AdamW, 0.1)]

for clip in (False, True):
    for cls, lr in RUNS:
        params = [Param(5.0), Param(5.0)]
        opt = cls(params, lr=lr)
        losses, norms = [], []
        for step in range(100):
            opt.zero_grad()
            losses.append(quadratic_with_noise(params, step))
            if step == 50:
                for p in params:
                    p.grad *= 100
            norms.append(math.hypot(params[0].grad, params[1].grad))  # log it
            if clip and step == 50:
                clip_grad_global_norm(params, max_norm=1.0)
            opt.step()
        print(
            f"{cls.__name__:11s} clip={clip!s:5s} norm@50={norms[50]:6.0f} "
            f"loss@51={losses[51]:5.2f} peak={max(losses[51:]):6.2f}"
        )
```

```text
SGD         clip=False norm@50=   364 loss@51= 3.31 peak=  3.31
SGDMomentum clip=False norm@50=   314 loss@51=91.82 peak=394.46
Adam        clip=False norm@50=  1811 loss@51= 7.42 peak=  7.42
AdamW       clip=False norm@50=  1631 loss@51= 5.87 peak=  5.87
SGD         clip=True  norm@50=   364 loss@51= 3.27 peak=  3.27
SGDMomentum clip=True  norm@50=   314 loss@51= 0.11 peak=  0.68
Adam        clip=True  norm@50=  1811 loss@51= 8.04 peak=  8.04
AdamW       clip=True  norm@50=  1631 loss@51= 6.46 peak=  6.46
```

Only momentum spikes. The spiked gradient sits in its velocity and is reapplied
at 0.9, 0.81 and so on, so the loss climbs to 394. Plain SGD holds by a quirk
of the numbers. Its step on `y` is `0.01·2y·100 = 2y`, so `y` flips from 1.82
to -1.82 and the loss stays at 3.31. At 1000x the same trick fails and the loss
jumps to about 1,200. Adam and AdamW inflate `v̂` along with `m̂`, so `m̂/√v̂`
stays bounded. Clipping the spiked step keeps every run on its normal path. The
logged norm, taken before clipping, shows the spike in all four.

## exercise-6

**Implement a OneCycleLR schedule that ramps up to 10x the base rate and back
down. Compare its convergence to cosine decay on the quadratic objective over
200 steps.**

Take the chapter's rate for each optimiser as the base, ramp linearly from 1x
to 10x over the first 30% of steps, then follow a cosine down to zero.

```python
from optimizers import (
    SGD,
    Adam,
    Param,
    cosine_with_warmup,
    quadratic_with_noise,
)


def cosine(step: int, total: int = 200) -> float:
    return cosine_with_warmup(step, total, 0)


def one_cycle(step: int, total: int = 200, peak: float = 10.0) -> float:
    up = int(0.3 * total)
    if step < up:
        return 1.0 + (peak - 1.0) * step / up
    return peak * cosine_with_warmup(step - up, total - up, 0)


for cls, lr in ((SGD, 0.01), (Adam, 0.1)):
    for schedule in (cosine, one_cycle):
        params = [Param(5.0), Param(5.0)]
        opt = cls(params, lr=lr)
        for step in range(200):
            opt.lr = lr * schedule(step)
            opt.zero_grad()
            quadratic_with_noise(params, step)
            opt.step()
        x, y = params[0].data, params[1].data
        loss = 10 * x * x + y * y  # without the reporting noise
        print(f"{cls.__name__:4s} {schedule.__name__:9s} {loss:.1e}")
```

```text
SGD  cosine    4.4e-01
SGD  one_cycle 1.1e-18
Adam cosine    6.7e-03
Adam one_cycle 5.1e-07
```

OneCycle wins by a wide margin. Cosine only ever lowers the rate, so SGD's flat
`y` direction, which shrinks by a factor of `1 - 2η` a step, is still far from
zero when the rate runs out. OneCycle spends the middle of the run near
`η = 0.1`, where `y` shrinks by 20% a step. At that peak the steep `x`
direction sits on its stability limit (multiplier -1) and marks time until the
rate falls. Even a constant 0.01 beats cosine here (7.7e-3), so read this as a
lesson about a flat direction rather than a verdict on schedules.

## exercise-7

**Compute the total optimiser memory (in GB) for a 1.3B parameter model stored
in BF16 with AdamW state in fp32. Break down: parameters, gradients, first
moments, second moments.**

| Tensor | Bytes per parameter | Size |
|--------|---------------------|------|
| Parameters (BF16) | 2 | 2.6 GB |
| Gradients (BF16) | 2 | 2.6 GB |
| First moments (FP32) | 4 | 5.2 GB |
| Second moments (FP32) | 4 | 5.2 GB |
| Total | 12 | 15.6 GB |

The two moment tensors alone come to 10.4 GB. The mixed-precision setup in
Chapter 2 also keeps an FP32 master copy of the weights, another 5.2 GB, for a
total of 20.8 GB, or 16 bytes per parameter. Neither figure fits on a 12 GB
card, and activations come on top.

## exercise-8

**Implement gradient accumulation: sum $K=4$ gradient evaluations in a buffer,
divide by $K$, then call `.step()`. Check that the run matches the
unaccumulated one, then drop the division and compare `SGD` with `Adam`.**

```python
from optimizers import SGD, Adam, Param, quadratic_with_noise

K = 4


def train(cls, lr: float, k: int = 1, divide: bool = True) -> list[float]:
    params = [Param(5.0), Param(5.0)]
    opt = cls(params, lr=lr)
    for step in range(100):
        buffer = [0.0, 0.0]
        for _ in range(k):  # each call overwrites .grad, so sum it here
            quadratic_with_noise(params, step)
            buffer = [b + p.grad for b, p in zip(buffer, params)]
        for p, b in zip(params, buffer):
            p.grad = b / k if divide else b
        opt.step()
    return [p.data for p in params]


def gap(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


for cls, lr in ((SGD, 0.01), (Adam, 0.1)):
    plain = train(cls, lr)
    divided = gap(plain, train(cls, lr, K))
    undivided = gap(plain, train(cls, lr, K, divide=False))
    print(f"{cls.__name__:4s} divided={divided:.1e} undivided={undivided:.1e}")

print(f"{gap(train(SGD, 0.04), train(SGD, 0.01, K, divide=False)):.1e}")
```

```text
SGD  divided=0.0e+00 undivided=6.6e-01
Adam divided=0.0e+00 undivided=4.2e-10
0.0e+00
```

With the division, both runs match exactly. Without it, SGD ends 0.66 away,
because four summed gradients at `lr=0.01` act as one gradient at `lr=0.04`,
which the last line confirms. On this bowl the faster rate happens to help. On
a network, a silent 4x is how a run diverges. Adam barely notices, since it
divides out a constant gradient scale. With real data the `K` micro-batches
differ, and the mean of their means equals the large-batch mean only when they
are all the same size.

## exercise-9

**A training run shows a loss spike at step 4000 that recovers by step 4200.
The gradient norm was 2.1 at step 3900, 8.7 at step 3990, and 142.0 at
step 4000. Explain the sequence of events and describe two interventions.**

The norm grew about 4x over 90 steps and then 16x over the last 10, the shape
of a run drifting into a region where its steps overshoot. By step 4000 a step
has overshot and the loss jumps. The run finds its way back by step 4200.
Recovery does not mean it is unharmed. Under Adam or AdamW the spike's
gradients sit in the second moment, which at `β2 = 0.95` halves only every 14
steps, so updates stay distorted for a hundred steps or more.

Two interventions:

1. Roll back to a checkpoint before step 3900 and halve the peak learning rate
   for that stretch.
2. Clip the global norm at 1.0, if clipping was looser or off.

Log which batch produced the 142 as well, since bad data can start a spike.

## exercise-10

**Explain why BF16 is preferred over FP16 for LLM training despite having
fewer mantissa bits. Under what conditions would FP16 be better? (Hint: think
about inference, not training.)**

Training needs range more than precision. BF16 has FP32's 8 exponent bits, so
large activations and tiny gradients both stay representable, and no loss
scaler is needed. FP16 has 5 exponent bits, so values above 65,504 overflow and
gradients below about `6e-8` flush to zero. That is why it needs loss scaling.

FP16 is the better choice when values are known to stay inside its range and
rounding error matters, because its 10 mantissa bits give steps 8x finer than
BF16's 7. Inference is where that can happen. Check first that the model's
activations never exceed 65,504, since a model trained in BF16 was never forced
to keep them there. FP16 is also the only hardware 16-bit float on GPUs older
than Ampere, such as the V100.

## exercise-11

**The LAMB optimiser scales each layer's step by the ratio of its weight norm
to the norm of its Adam update. Explain why this helps for large-batch
training and when it would hurt.**

LAMB computes Adam's update for a layer, with weight decay added, discards its
length, and rescales it so the layer moves by `η` times its weight norm, passed
through a clamp `φ`. Large-batch training pushes the learning rate up, and one
global rate has to suit the most fragile layer. With LAMB each layer moves in
proportion to its own weights, so no layer is overrun by a huge update and none
is starved by a tiny one. You et al. used it to pre-train BERT with batches of
about 32,000.

It hurts where the length of the update carried information. The step no longer
shrinks as gradients shrink near a minimum, so only the schedule slows the run
down. The authors argue the resulting bias is small when large batches keep the
gradient direction stable, an argument that weakens with small, noisy batches.
A layer whose weights start at zero also depends on the clamp's floor to move
at all.

## exercise-12

**Loshchilov and Hutter's AdamW paper was published in 2017 but Adam's original
paper is from 2014. What took three years? Research the timeline and identify
what practical failure motivated the fix.**

Adam appeared on arXiv in December 2014. Loshchilov and Hutter posted their fix
in November 2017 as "Fixing Weight Decay Regularization in Adam", and it was
published at ICLR 2019 as "Decoupled Weight Decay Regularization". The failure
was generalisation. On image classification Adam was typically beaten by SGD
with momentum, and Wilson et al. (2017) had argued that adaptive methods
generalise worse.

The cause hid behind a naming habit. Libraries implemented L2 regularisation
and called it weight decay. For plain SGD the two are the same once `λ` is
rescaled by the learning rate, so the habit carried over to Adam, where the
adaptive denominator shrinks the penalty on parameters with large gradients.
Careful comparisons of test accuracy were needed to show the gap.
