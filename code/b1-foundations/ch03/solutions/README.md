# Solutions — Chapter 3: Neural Networks from Scratch

## exercise-1

**State the three quantities that backpropagation caches during the forward
pass, and explain why forward-mode AD would need $n$ passes for a network with
$n$ parameters and one scalar loss.**

**Answer:** For every node the forward pass records its value, its parents (the
edges of the graph), and its local backward rule with any values that rule
needs, such as `t = tanh(x)`. Gradients and the topological order come later,
inside `backward()`.

Forward mode pushes one direction $v$ through the graph and returns $Jv$. The
Jacobian of a scalar loss is $1 \times n$, so seeding $v = e_i$ gives only
$\partial L / \partial \theta_i$, and all $n$ entries need $n$ passes. Reverse
mode starts from the single output and computes $u^\top J$ with $u = 1$, which
gives all $n$ entries in one pass.

## exercise-2

**What did Minsky and Papert actually prove in *Perceptrons* (1969), and what
did they not prove? Why does adding one hidden layer fix it?**

**Answer:** They proved limits on perceptrons whose features each see only part
of the input. Parity, whose two-input case is XOR, needs a feature that sees
every input, and connectedness cannot be recognised with features of any fixed
order. They did not prove that multilayer networks share these limits. Their
view that the extension would be "sterile" was a conjecture, and they called
settling it an important research problem.

A hidden layer computes new features before the final linear test. In the
chapter's construction $h_1$ is OR and $h_2$ is AND. Both positive XOR inputs
map to $(h_1, h_2) = (1, 0)$, while $(0,0)$ and $(1,1)$ map to $(0,0)$ and
$(1,1)$, so a single line now separates the classes.

## exercise-3

**Compute the parameter count for an MLP with input size 784, two hidden layers
of 256 neurons each, and output size 10. Express the answer in exact parameters
and in memory (bytes, fp32).**

**Answer:**

| Layer | Weights | Biases | Parameters |
|-------|---------|--------|------------|
| 784 → 256 | 200,704 | 256 | 200,960 |
| 256 → 256 | 65,536 | 256 | 65,792 |
| 256 → 10 | 2,560 | 10 | 2,570 |

The total is 269,322 parameters. At 4 bytes each that is 1,077,288 bytes, about
1.08 MB (1.03 MiB).

## exercise-4

**Use the existing `Value.__truediv__` to divide two `Value` objects. Check
both gradients against finite differences with $h = 10^{-5}$.**

**Answer:** `a / b` runs as `a * b ** -1`, so the multiply and power closures
produce the quotient rule. Run this from the `python/` directory, like the
other scripts here:

```python
from autograd import Value

a, b = Value(6.0), Value(3.0)
q = a / b
q.backward()

h = 1e-5
num_a = ((Value(6 + h) / b).data - (Value(6 - h) / b).data) / (2 * h)
num_b = ((a / Value(3 + h)).data - (a / Value(3 - h)).data) / (2 * h)
print(f"q = {q.data}")
print(f"a.grad {a.grad:.6f}  numeric {num_a:.6f}")
print(f"b.grad {b.grad:.6f}  numeric {num_b:.6f}")
```

```text
q = 2.0
a.grad 0.333333  numeric 0.333333
b.grad -0.666667  numeric -0.666667
```

Both match the analytic values $1/b = 1/3$ and $-a/b^2 = -2/3$.

## exercise-5

**Replace `tanh` with `relu` in the hidden layer only (a ReLU output cannot
reach the $-1$ targets) and retrain with a few seeds. Record the loss at step
50 and step 200 and compare with `tanh`. Which neurons are dead at the end of
training?**

**Answer:** Here "step 50" and "step 200" mean the loss after that many
updates.

```python
from autograd import MLP, Value

XS = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
YS = [1.0, 1.0, -1.0, -1.0]


def forward(model, x, use_relu):
    hidden, output = model.layers
    xv = [Value(v) for v in x]
    h = [sum((w * a for w, a in zip(n.w, xv)), n.b) for n in hidden.neurons]
    h = [v.relu() if use_relu else v.tanh() for v in h]
    return output(h)[0], h  # the output neuron keeps its tanh


def loss_fn(model, use_relu):
    return sum((forward(model, x, use_relu)[0] - y) ** 2
               for x, y in zip(XS, YS))


def train(seed, use_relu):
    model = MLP(2, [4, 1], seed=seed)
    for step in range(200):
        loss = loss_fn(model, use_relu)
        if step == 50:
            at_50 = loss.data
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad
    return model, at_50, loss_fn(model, use_relu).data


for seed in [*range(10), 42]:
    model, r50, r200 = train(seed, use_relu=True)
    _, t50, t200 = train(seed, use_relu=False)
    dead = [i for i in range(4)
            if all(forward(model, x, True)[1][i].data == 0 for x in XS)]
    print(f"seed {seed:2d}  relu {r50:.4f} {r200:.4f}  "
          f"tanh {t50:.4f} {t200:.4f}  dead {dead}")
```

The columns are the losses at steps 50 and 200:

```text
seed  0  relu 0.0220 0.0047  tanh 0.0484 0.0081  dead []
seed  1  relu 0.0236 0.0048  tanh 0.0543 0.0094  dead []
seed  2  relu 0.0258 0.0050  tanh 0.0401 0.0078  dead []
seed  3  relu 0.0252 0.0050  tanh 4.0047 3.9989  dead []
seed  4  relu 0.0239 0.0049  tanh 0.0468 0.0082  dead []
seed  5  relu 0.0177 0.0042  tanh 0.0442 0.0075  dead []
seed  6  relu 3.1898 0.0018  tanh 0.0478 0.0086  dead []
seed  7  relu 0.0192 0.0046  tanh 0.0146 0.0040  dead []
seed  8  relu 4.0028 4.0007  tanh 0.2519 0.0122  dead []
seed  9  relu 0.0234 0.0048  tanh 0.0528 0.0101  dead []
seed 42  relu 2.0015 2.0003  tanh 0.1571 0.0112  dead []
```

ReLU finishes lower than `tanh` on 8 of the 11 seeds. None of these runs ends
with a dead unit (one that outputs zero on all four points), although 12 of the
ReLU runs for seeds 0 to 199 do.

The stuck runs fail another way. On seed 42 the points $(2, 3)$ and
$(-2, 1.5)$ switch off all four hidden units, so the network outputs
$\tanh(b)$ for both. Their targets are opposite, so their gradients on $b$
cancel, neither point sends a gradient to the hidden weights, and the loss
stays at 2.0. On seed 8 the output for $(2, 3)$ saturates at $-1$ against a
target of $+1$, where the `tanh` derivative is about $10^{-5}$, and the loss
stays at 4.0.

## exercise-6

**Add a `sigmoid` activation. Build networks with eight hidden layers of four
units, once with `sigmoid` and once with `tanh`, and compare the largest
first-layer gradient on the first backward pass. Explain the gap.**

**Answer:** Keep the output neuron's `tanh` so both networks can reach the
targets.

```python
import math

from autograd import MLP, Value

XS = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
YS = [1.0, 1.0, -1.0, -1.0]


def sigmoid(self):
    s = 1 / (1 + math.exp(-self.data))
    out = Value(s, (self,))

    def _backward():
        self.grad += s * (1 - s) * out.grad

    out._backward = _backward
    return out


def forward(model, x, act):
    h = [Value(v) for v in x]
    for layer in model.layers[:-1]:
        h = [act(sum((w * a for w, a in zip(n.w, h)), n.b))
             for n in layer.neurons]
    return model.layers[-1](h)[0]  # the output neuron keeps its tanh


for seed in [*range(10), 42]:
    row = []
    for act in (sigmoid, Value.tanh):
        model = MLP(2, [4] * 8 + [1], seed=seed)
        loss = sum((forward(model, x, act) - y) ** 2 for x, y in zip(XS, YS))
        loss.backward()
        row.append(max(abs(p.grad) for p in model.layers[0].parameters()))
    print(f"seed {seed:2d}  sigmoid {row[0]:.1e}  tanh {row[1]:.1e}")
```

```text
seed  0  sigmoid 1.0e-04  tanh 1.8e-01
seed  1  sigmoid 4.9e-05  tanh 4.8e-02
seed  2  sigmoid 1.5e-05  tanh 1.9e+00
seed  3  sigmoid 8.7e-06  tanh 4.5e-01
seed  4  sigmoid 4.9e-06  tanh 2.8e-01
seed  5  sigmoid 4.4e-05  tanh 2.0e+00
seed  6  sigmoid 1.8e-05  tanh 1.2e+00
seed  7  sigmoid 8.6e-06  tanh 5.0e-01
seed  8  sigmoid 2.0e-05  tanh 2.4e+00
seed  9  sigmoid 1.1e-05  tanh 9.4e-01
seed 42  sigmoid 2.3e-05  tanh 1.6e-01
```

The sigmoid gradient is about a thousand to a hundred thousand times smaller.
A gradient reaching layer 1 has passed through eight activation derivatives.
The sigmoid's is at most 0.25, so together they scale it by at most
$0.25^8 \approx 1.5 \times 10^{-5}$ before the weights are counted, while
`tanh` has derivative 1 at zero. Trained for 200 steps at $\eta = 0.1$, all 11
sigmoid networks stay at a loss of 4.0, and 10 of the 11 `tanh` networks get
below 0.01.

## exercise-7

**Extend the Value class to support `exp` and `log`. Implement binary
cross-entropy loss using them and train the MLP as a classifier. Compare
convergence to the sum of squared errors in the original code.**

**Answer:** With labels $y = \pm 1$ and logit $z$ (the output neuron before its
`tanh`), the probability of the correct class is $\sigma(yz)$, so the loss is
$\log(1 + e^{-yz})$. Working from the logit avoids taking $\log 0$ when `tanh`
saturates.

```python
import math
import statistics

from autograd import MLP, Value

XS = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
YS = [1.0, 1.0, -1.0, -1.0]


def exp(self):
    e = math.exp(self.data)
    out = Value(e, (self,))

    def _backward():
        self.grad += e * out.grad

    out._backward = _backward
    return out


def log(self):
    out = Value(math.log(self.data), (self,))

    def _backward():
        self.grad += out.grad / self.data

    out._backward = _backward
    return out


Value.exp, Value.log = exp, log


def logit(model, x):
    h = [Value(v) for v in x]
    for layer in model.layers[:-1]:
        h = layer(h)
    out = model.layers[-1].neurons[0]
    return sum((w * a for w, a in zip(out.w, h)), out.b)  # before tanh


def bce(model):
    # -log(sigmoid(y * z)) = log(1 + exp(-y * z)) for labels of +1 or -1
    return sum((1 + (logit(model, x) * -y).exp()).log()
               for x, y in zip(XS, YS))


def squared(model):
    return sum((model(x)[0] - y) ** 2 for x, y in zip(XS, YS))


def train(loss_fn, seed):
    model = MLP(2, [4, 1], seed=seed)
    first = None  # first step at which all four signs are right
    for step in range(200):
        if first is None and all(
                logit(model, x).data * y > 0 for x, y in zip(XS, YS)):
            first = step
        loss = loss_fn(model)
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad
    return model, first


for loss_fn in (bce, squared):
    model, first = train(loss_fn, 42)
    firsts = [train(loss_fn, s)[1] for s in range(100)]
    solved = [f for f in firsts if f is not None]
    print(f"{loss_fn.__name__:7s} seed 42: step {first}, final loss "
          f"{loss_fn(model).data:.4f} | seeds 0-99: median step "
          f"{statistics.median(solved)}, unsolved {100 - len(solved)}")
    if loss_fn is bce:
        probs = [1 / (1 + math.exp(-y * logit(model, x).data))
                 for x, y in zip(XS, YS)]
        print("p(correct class)", [round(p, 3) for p in probs])
```

```text
bce     seed 42: step 17, final loss 0.1124 | seeds 0-99: median step 16, unsolved 1
p(correct class) [0.957, 0.977, 0.96, 0.995]
squared seed 42: step 35, final loss 0.0112 | seeds 0-99: median step 6.0, unsolved 2
```

The two losses are on different scales, so compare the first step at which all
four signs are right. On seed 42 cross-entropy gets there first (17 against
35). Over seeds 0 to 99 squared error does, with a median of 6 steps against
16. A single seed can't settle which converges faster.

## exercise-8

**Build a numerical gradient checker that compares autograd gradients to finite
differences for every parameter in a three-layer network. Report the maximum
relative error across all parameters.**

**Answer:**

```python
from autograd import MLP

XS = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
YS = [1.0, 1.0, -1.0, -1.0]


def loss_fn(model):
    return sum((model(x)[0] - y) ** 2 for x, y in zip(XS, YS))


def max_relative_error(model, h=1e-5):
    for p in model.parameters():
        p.grad = 0.0
    loss_fn(model).backward()
    worst = 0.0
    for p in model.parameters():
        old = p.data
        p.data = old + h
        up = loss_fn(model).data
        p.data = old - h
        down = loss_fn(model).data
        p.data = old
        numeric = (up - down) / (2 * h)
        scale = max(abs(numeric) + abs(p.grad), 1e-8)  # avoid 0 / 0
        worst = max(worst, abs(numeric - p.grad) / scale)
    return worst


model = MLP(2, [4, 4, 1], seed=42)
print(len(model.parameters()), f"parameters, max relative error "
      f"{max_relative_error(model):.1e}")
```

```text
37 parameters, max relative error 4.8e-09
```

Agreement to about $5 \times 10^{-9}$ says the closures are right. A wrong one
shows up plainly: if `tanh` drops its $1 - t^2$ factor, the same check reports
an error of 1.0.

## exercise-9

**Implement Xavier initialisation and He initialisation as two separate
functions. Train the same network with each over several seeds, using ReLU in
the hidden layers and a `tanh` output. Plot the loss curves and identify which
converges faster.**

**Answer:** `train` returns the loss history, ready to plot. The script also
repeats the comparison on a deeper network.

```python
import math
import random
import statistics

from autograd import MLP, Value

XS = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
YS = [1.0, 1.0, -1.0, -1.0]


def fill(model, rng, variance):
    for layer in model.layers:
        fan_in, fan_out = len(layer.neurons[0].w), len(layer.neurons)
        std = math.sqrt(variance(fan_in, fan_out))
        for neuron in layer.neurons:
            for w in neuron.w:
                w.data = rng.gauss(0.0, std)


def xavier_init(model, rng):
    fill(model, rng, lambda fan_in, fan_out: 2.0 / (fan_in + fan_out))


def he_init(model, rng):
    fill(model, rng, lambda fan_in, fan_out: 2.0 / fan_in)


def forward(model, x):
    h = [Value(v) for v in x]
    for layer in model.layers[:-1]:
        h = [sum((w * a for w, a in zip(n.w, h)), n.b).relu()
             for n in layer.neurons]
    return model.layers[-1](h)[0]  # tanh output


def loss_fn(model):
    return sum((forward(model, x) - y) ** 2 for x, y in zip(XS, YS))


def train(init, seed, sizes, steps=200):
    model = MLP(2, sizes, seed=seed)
    init(model, random.Random(seed))
    history = []  # plot this list to see the loss curve
    for _ in range(steps):
        loss = loss_fn(model)
        history.append(loss.data)
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad
    history.append(loss_fn(model).data)
    return history


for sizes, seeds in (([4, 1], 100), ([8, 8, 8, 1], 20)):
    for name, init in (("xavier", xavier_init), ("he", he_init)):
        finals = [train(init, s, sizes)[-1] for s in range(seeds)]
        stuck = sum(f > 0.5 for f in finals)
        print(f"{sizes} {name:6s} median final loss "
              f"{statistics.median(finals):.4f}, stuck {stuck}/{seeds}")
```

```text
[4, 1] xavier median final loss 0.0048, stuck 28/100
[4, 1] he     median final loss 2.0002, stuck 54/100
[8, 8, 8, 1] xavier median final loss 0.0013, stuck 0/20
[8, 8, 8, 1] he     median final loss 0.0039, stuck 9/20
```

Here Xavier wins. He's larger starting weights leave more runs stuck, and on
the 2→4→1 network they are mostly stuck with a `tanh` output saturated on the
wrong side. The advantage of He initialisation comes with depth: He et al.
(2015, arXiv:1502.01852) report a 30-layer ReLU network that Xavier cannot
train and theirs can. Four points and a few layers can't show it.

## exercise-10

**The Value class stores the full computation graph in memory. For a network
with 1M parameters trained for 1000 steps on minibatches of 32 samples,
estimate the peak memory in GB. Propose a design that reduces it without losing
correctness (hint: gradient checkpointing).**

**Answer:** About 42 GB for one step's graph, and more in practice.

- A dense layer creates one multiply and one add node per weight per sample,
  so 1M parameters add about 2M nodes per sample.
- One loss over 32 samples holds about 64M nodes.
- At about 650 bytes per node (measured with `tracemalloc` on CPython 3.12),
  that is about 42 GB. The 1M parameter nodes add about 0.5 GB.

The 1,000 steps don't add up, because each step's graph is garbage once the
step ends. CPython frees it late, though. Each `_backward` closure refers back
to its own node, and these reference cycles wait for the cycle collector. In a
50-step run of the chapter's 337-parameter example, peak memory reached about
seven forward graphs (`tracemalloc`, CPython 3.12).

Backpropagate one sample at a time, let `+=` sum the gradients, call
`gc.collect()` after each sample, and update once. The gradient is the same and
the graph shrinks to about 1.3 GB. Gradient checkpointing goes further: keep
each layer's outputs as plain floats and rebuild one layer's graph at a time
during the backward pass, seeded with the gradient from the layer above. Tensor
operations, with one node per matrix multiply, remove the per-scalar overhead.

## exercise-11

**Derive the backward pass for softmax composed with cross-entropy loss. Show
that the combined gradient simplifies to $\hat{y}_i - y_i$, the reason
frameworks fuse them into a single operation.**

**Answer:** Let $z$ be the logits, $\hat{y}_j = e^{z_j} / \sum_k e^{z_k}$ and
$L = -\sum_j y_j \log \hat{y}_j$. Then
$\partial L / \partial \hat{y}_j = -y_j / \hat{y}_j$ and
$\partial \hat{y}_j / \partial z_i = \hat{y}_j (\delta_{ij} - \hat{y}_i)$, so

$$
\frac{\partial L}{\partial z_i}
  = -\sum_j y_j (\delta_{ij} - \hat{y}_i)
  = -y_i + \hat{y}_i \sum_j y_j
  = \hat{y}_i - y_i,
$$

because the targets sum to 1. Central differences agree: for
$z = (2, -1, 0.5)$ with the third class as target, both give
$(0.786, 0.039, -0.825)$. Fusing also avoids computing $\hat{y}$ and then
dividing by it. A tiny $\hat{y}$ underflows to zero and breaks that division,
while the fused form computes log-softmax with log-sum-exp.

## exercise-12

**Research the "lottery ticket hypothesis" (Frankle and Carbin, 2019). If a
subnetwork with 10% of the parameters can match the full network's accuracy,
what does this imply about the universal approximation theorem's promise that
"enough neurons" suffice?**

**Answer:** Frankle and Carbin (ICLR 2019, arXiv:1803.03635) train a network,
prune its smallest weights, reset the survivors to their original initial
values, and repeat. On MNIST and CIFAR-10 networks this finds "winning
tickets", under 10–20% of the original size, that train alone to comparable
test accuracy in a similar number of iterations.

For the theorem the implication is narrow. Universal approximation says some
width can represent the function, without saying how small that width can be
or whether training will find the weights. A winning ticket shows that a much
smaller network can learn the task, but only from particular starting weights,
and finding them took training the large one. One reading is that extra width
mainly helps optimisation by offering many candidate subnetworks. Neither the
theorem nor the paper proves that.
