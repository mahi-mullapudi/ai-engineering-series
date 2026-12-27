# Book 1, Chapter 2 — worked solutions

Attempt the exercise before you read the answer. The code blocks that import
`numeric_stability` run from the `python/` directory.

---

## Exercise 1

**State the condition for two matrices to be multipliable, and give the shape of
the result.**

Matrix $A$ of shape $(m \times k)$ and matrix $B$ of shape $(k \times n)$ are
multipliable when the number of columns of $A$ equals the number of rows of $B$
(both are $k$). The result has shape $(m \times n)$, and cell $(i, j)$ is the
dot product of row $i$ of $A$ with column $j$ of $B$.

## Exercise 2

**Explain why subtracting the max from logits before exponentiating does not
change the softmax output.**

Softmax is $e^{x_i} / \sum_j e^{x_j}$. Subtract a constant $c$ from every
element and each exponential picks up the same factor $e^{-c}$:
$e^{x_i - c} / \sum_j e^{x_j - c} = e^{-c} e^{x_i} / (e^{-c} \sum_j e^{x_j})$.
The factor cancels, so the output is identical. With $c = \max_i x_i$, the
largest exponential is $e^0 = 1$ and nothing overflows.

## Exercise 3

**State the relationship between cross-entropy and KL divergence. Why does
minimising one minimise the other?**

$H(P, Q) = H(P) + KL(P \| Q)$. Cross-entropy between the true distribution $P$
and the model $Q$ is the entropy of $P$ plus the divergence from $P$ to $Q$.
$H(P)$ does not depend on the model, so the two differ by a constant. They have
the same gradient with respect to the model's parameters and the same minimum.

## Exercise 4

**Write the shape at every layer boundary for a transformer forward pass with
batch=4, seq=64, d_model=512, n_heads=8, d_ff=2048, vocab=32000.**

Each head has $d_k = 512 / 8 = 64$.

| Boundary | Shape |
|---|---|
| Token IDs | (4, 64) |
| Embeddings | (4, 64, 512) |
| Q, K and V projections, each | (4, 64, 512) |
| Split into heads | (4, 8, 64, 64) |
| Attention scores | (4, 8, 64, 64) |
| Weighted values, per head | (4, 8, 64, 64) |
| Heads concatenated | (4, 64, 512) |
| Output projection | (4, 64, 512) |
| Feed-forward up-projection | (4, 64, 2048) |
| Feed-forward down-projection | (4, 64, 512) |
| Logits | (4, 64, 32000) |

## Exercise 5

**Compute softmax([1000, 1001, 1002]) by hand using the max trick. Verify
against the code.**

The max is 1002, so the shifted logits are $[-2, -1, 0]$. Their exponentials
are $[0.1353, 0.3679, 1.0000]$, which sum to 1.5032. Dividing gives
$[0.0900, 0.2447, 0.6652]$. Running `python numeric_stability.py` prints the
same values:

```text
softmax([1000, 1001, 1002]) = [0.0900, 0.2447, 0.6652]
```

## Exercise 6

**Compute the cross-entropy loss for logits $[3.0, 1.0, -1.0]$ with target index
0. Show each step of the log-softmax computation.**

1. The max is 3.0, so the shifted logits are $[0, -2, -4]$.
2. Exponentials: $[1, 0.1353, 0.0183]$, which sum to 1.1537.
3. $\log(1.1537) = 0.1429$.
4. $\text{log-softmax}[0] = 0 - 0.1429 = -0.1429$.

The loss is 0.1429 nats, or $0.1429 / \ln 2 = 0.206$ bits. The model gives the
target a probability of $e^{-0.1429} = 0.867$.

## Exercise 7

**Implement a broadcasting rule checker: given two shape tuples, determine
whether they broadcast and compute the output shape.**

Align the shapes from the right, treating a missing dimension as 1. Each pair
must be equal or contain a 1, and the output takes the other value.

```python
def broadcast_shape(a, b):
    out = []
    for i in range(1, max(len(a), len(b)) + 1):
        x = a[-i] if i <= len(a) else 1
        y = b[-i] if i <= len(b) else 1
        if x != y and 1 not in (x, y):
            raise ValueError(f"shapes {a} and {b} do not broadcast")
        out.append(y if x == 1 else x)
    return tuple(reversed(out))


print(broadcast_shape((32, 1, 64), (1, 128, 64)))  # (32, 128, 64)
print(broadcast_shape((32, 1), (32,)))             # (32, 32)
try:
    broadcast_shape((32, 128), (64, 128))
except ValueError as error:
    print(error)  # 32 and 64 differ and neither is 1
```

## Exercise 8

**Compute the memory (in GB) required to store the parameters, optimiser states,
and gradients for a 13B parameter model using mixed-precision training with Adam.
State which components are in float32 and which in bfloat16.**

| Component | Format | Memory |
|---|---|---|
| Parameters (working copy) | bfloat16 | $13 \times 10^9 \times 2 = 26$ GB |
| Gradients | bfloat16 | 26 GB |
| Master copy of the parameters | float32 | $13 \times 10^9 \times 4 = 52$ GB |
| Adam first moment | float32 | 52 GB |
| Adam second moment | float32 | 52 GB |

The total is 208 GB, or 16 bytes per parameter, before any activations. That is
more than two 80 GB A100s hold, so you need at least three, with the model and
its optimiser state split across them.

## Exercise 9

**Compute the Jacobian of softmax for a 3-element input. Verify each entry
against a finite-difference approximation.**

With $s = \text{softmax}(x)$, the entries are
$J_{ij} = s_i(\delta_{ij} - s_j)$: $s_i(1 - s_i)$ on the diagonal and
$-s_i s_j$ off it. A central difference checks each one:

```python
from numeric_stability import softmax

x = [2.0, 1.0, 0.1]
s = softmax(x)
eps = 1e-6
for i in range(3):
    for j in range(3):
        exact = s[i] * ((i == j) - s[j])
        up, down = list(x), list(x)
        up[j] += eps
        down[j] -= eps
        numeric = (softmax(up)[i] - softmax(down)[i]) / (2 * eps)
        assert abs(exact - numeric) < 1e-8
        print(f"J[{i}][{j}] = {exact: .6f}  numeric {numeric: .6f}")
```

For $x = [2.0, 1.0, 0.1]$ the matrix is:

| | $j=0$ | $j=1$ | $j=2$ |
|---|---:|---:|---:|
| $i=0$ | 0.224719 | -0.159764 | -0.064955 |
| $i=1$ | -0.159764 | 0.183659 | -0.023896 |
| $i=2$ | -0.064955 | -0.023896 | 0.088851 |

## Exercise 10

**The bfloat16 format has 7 mantissa bits. What is the largest $N$ such that
every integer from 0 to $N$ is exact? What happens to gradient updates smaller
than its precision at weight magnitude 1.0?**

With 7 stored bits plus the implicit leading bit, bfloat16 keeps 8 significant
bits, so $N = 2^8 = 256$. The next integer, 257, needs 9 bits.

At weight magnitude 1.0, neighbouring values are $2^{-7} \approx 0.0078$ apart
just above and $2^{-8}$ just below. Rounding is to nearest, so an update smaller
than half the gap is lost, and one a little larger than half the gap becomes a
full step. That is why training keeps a float32 master copy. A plain Python
model of the rounding shows both effects:

```python
import math


def to_bf16(x):
    """Round to 8 significant bits (ties to even), ignoring range limits."""
    mantissa, exponent = math.frexp(x)
    return math.ldexp(round(mantissa * 256), exponent - 8)


print(all(to_bf16(n) == n for n in range(257)), to_bf16(257))  # True 256.0
print(to_bf16(1.0 + 0.001))  # 1.0
print(to_bf16(1.0 + 0.005))  # 1.0078125
```

## Exercise 11

**Derive the gradient of cross-entropy loss with respect to the logits. Show that
it simplifies to $\text{softmax}(x) - y$ where $y$ is the one-hot target.
Explain why this is computationally convenient.**

Let $t$ be the target and $s = \text{softmax}(x)$. Then

$$L = -\log s_t = -x_t + \log \sum_k e^{x_k}.$$

Differentiate with respect to $x_i$:

$$\frac{\partial L}{\partial x_i}
= -\delta_{it} + \frac{e^{x_i}}{\sum_k e^{x_k}} = s_i - y_i,$$

so the gradient is $s - y$: $s_i$ for $i \ne t$ and $s_t - 1$ for the target.
Once you have $s$, the backward pass is one subtraction. There is no log to
take, no division by a probability that might be zero, and no Jacobian to
build.

## Exercise 12

**Take a position: are "math prerequisites for deep learning" lists helpful or
harmful? Name specific topics that appear on standard lists but never appear in
a transformer, and topics that appear in every transformer but rarely appear on
lists.**

Open, no single key. A strong answer names specific items that appear on
standard lists but never in a transformer implementation, such as
eigendecomposition, measure theory, multivariate integration or Hessians. It
also names things that do matter but rarely make the lists: numerical
stability, broadcasting rules, the log-space convention and shape debugging.
Then it takes a side. One defensible side is that standard lists optimise for
mathematical completeness rather than engineering use, and so delay the reader.
