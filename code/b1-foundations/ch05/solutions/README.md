# Book 1, Chapter 5 — worked solutions

Attempt the exercise before you read the answer. Code that imports from
`training_loop.py` runs from the `python/` directory. Printed numbers come from
PyTorch 2.15 on an 8-core CPU.

---

## Exercise 1

**What are the strides of a tensor with shape `(3, 4, 5)` in row-major order?
Compute by hand, then verify with `torch.zeros(3, 4, 5).stride()`.**

`(20, 5, 1)`. Each stride is the product of the sizes to its right. One step
along axis 0 skips $4 \times 5 = 20$ elements, along axis 1 it skips 5, and
along axis 2 it skips 1. `torch.zeros(3, 4, 5).stride()` returns the same
tuple.

## Exercise 2

**Explain in two sentences why `.view()` fails after `.transpose()` but
`.reshape()` does not.**

`.transpose()` swaps shape and stride entries without moving data, so
`.view()`, which may only reinterpret the same storage with new strides, cannot
express a shape that merges the swapped axes. `.reshape()` tries that
reinterpretation first and, when it is impossible, copies the elements into a
new contiguous buffer and views the copy.

## Exercise 3

**A model has 350M parameters in float32. How much VRAM do the parameters alone
require? How much does AdamW add for optimiser states?**

The parameters take $350\text{M} \times 4$ bytes, or 1.4 GB (1.30 GiB). AdamW
adds the moment buffers $m$ and $v$ at 4 bytes per parameter each, so 2.8 GB
more. Gradients take another 1.4 GB, which makes 5.6 GB before any
activations, the 16 bytes per parameter of the chapter's memory figure.

## Exercise 4

**In the evaluation loop, remove `torch.no_grad()` and accumulate `loss`
instead of `loss.item()`. Loop over the eval set 500 times and measure the
memory the graph holds, before and after the fix. Use
`torch.cuda.max_memory_allocated()` on a GPU, or count live saved tensors with
`torch.autograd.graph.saved_tensors_hooks` on a CPU.**

The CPU route works on any machine:

```python
import gc
import weakref

import torch
from torch.utils.data import DataLoader, random_split

from training_loop import SEED, TinyNet, make_data


class Saved:
    """A weak-referenceable box for one tensor autograd saved."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


def held_bytes(leak: bool, passes: int = 500) -> int:
    torch.manual_seed(SEED)
    _, eval_ds = random_split(make_data(), [160, 40])
    loader = DataLoader(eval_ds, batch_size=32)
    model = TinyNet().eval()
    loss_fn = torch.nn.MSELoss()
    live: weakref.WeakSet = weakref.WeakSet()

    def pack(tensor: torch.Tensor) -> Saved:
        box = Saved(tensor)
        live.add(box)
        return box

    total = 0.0
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda b: b.tensor):
        with torch.set_grad_enabled(leak):  # the fix is torch.no_grad()
            for _ in range(passes):
                for xb, yb in loader:
                    loss = loss_fn(model(xb), yb)
                    total += loss * len(xb) if leak else loss.item() * len(xb)
    gc.collect()
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    storages = {b.tensor.untyped_storage().data_ptr():
                b.tensor.untyped_storage().nbytes() for b in live}
    return sum(n for ptr, n in storages.items() if ptr not in weights)


for leak in (True, False):
    print(leak, held_bytes(leak))
```

It prints `True 3040000` for the leaking loop and `False 0` for the fixed one.
Each of the 20,000 evaluated samples leaves 152 bytes behind: 16 for its input,
128 for its 32 hidden activations, and 4 each for the prediction and target.
Without `backward()`, nothing frees them while `total` still points at the
graph. On a GPU, call `torch.cuda.reset_peak_memory_stats()` before each
version and read `torch.cuda.max_memory_allocated()` after it. The leaking
loop's peak climbs with the number of passes.

## Exercise 5

**Create a tensor of shape `(8, 16, 32)`, transpose axes 0 and 2, and attempt
`.view(32, 128)`. Record the error. Then try `.reshape(32, 128)` and confirm it
succeeds. Time `.reshape(32, 128)` on the transposed and original tensors.**

```python
import timeit

import torch

x = torch.arange(8 * 16 * 32, dtype=torch.float32).reshape(8, 16, 32)
t = x.transpose(0, 2)
print(t.shape, t.stride(), t.is_contiguous())
try:
    t.view(32, 128)
except RuntimeError as e:
    print(e)
print(t.reshape(32, 128).shape)

for name, tensor in (("original", x), ("transposed", t)):
    out = tensor.reshape(32, 128)
    shares = out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    best = min(timeit.repeat(lambda: tensor.reshape(32, 128),
                             number=100_000, repeat=5))
    print(f"{name}: shares storage={shares}, {best * 10:.2f} us per call")
```

The transposed tensor has shape `(32, 16, 8)` and strides `(1, 32, 512)`, and
`.view(32, 128)` raises `view size is not compatible with input tensor's size
and stride (at least one dimension spans across two contiguous subspaces). Use
.reshape(...) instead.` `.reshape()` succeeds. On the original tensor it
returns a view that shares storage, a few microseconds per call. On the
transposed one it copies all 4,096 floats and takes about five times as long.
Your timings will differ, but the storage check will not.

## Exercise 6

**Set `num_workers=4` in the DataLoader on Windows and deliberately omit the
`if __name__ == "__main__":` guard. Record the error, then fix it.**

Without the guard, each of the four spawned workers imports your script and
runs it again from the top. When a worker reaches the loop over the loader it
tries to start workers of its own, and Python stops it:

```text
RuntimeError:
        An attempt has been made to start a new process before the
        current process has finished its bootstrapping phase.
```

The parent then raises `RuntimeError: DataLoader worker (pid(s) ...) exited
unexpectedly`. The fix moves the work into a function behind the guard:

```python
import torch
from torch.utils.data import DataLoader, TensorDataset


def main() -> None:
    dataset = TensorDataset(torch.arange(8))
    loader = DataLoader(dataset, batch_size=4, num_workers=4)
    for (batch,) in loader:
        print(batch.tolist())


if __name__ == "__main__":
    main()
```

It prints `[0, 1, 2, 3]` and `[4, 5, 6, 7]`.

## Exercise 7

**Add a cosine learning-rate scheduler to the training loop in
`code/b1-foundations/ch05/python/training_loop.py`. Plot train and eval loss
over 50 epochs with and without the scheduler.**

The scheduler steps once per epoch, after that epoch's optimiser steps:

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split

from training_loop import SEED, TinyNet, make_data


def train(epochs: int, cosine: bool) -> tuple[list[float], list[float]]:
    torch.manual_seed(SEED)
    train_ds, eval_ds = random_split(make_data(), [160, 40])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=32)
    model = TinyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = torch.nn.MSELoss()
    history: tuple[list[float], list[float]] = ([], [])
    for _ in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        history[0].append(total / len(train_ds))
        model.eval()
        with torch.no_grad():
            history[1].append(sum(loss_fn(model(xb), yb).item() * len(xb)
                                  for xb, yb in eval_loader) / len(eval_ds))
        if cosine:
            scheduler.step()  # once per epoch, after the optimiser steps
    return history


fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for cosine, style in ((False, "--"), (True, "-")):
    tr, ev = train(50, cosine)
    label = "cosine" if cosine else "constant"
    print(f"{label:8s} train {tr[-1]:.4f} eval {ev[-1]:.4f}")
    axes[0].semilogy(tr, style, color="black", label=label)
    axes[1].semilogy(ev, style, color="black", label=label)
axes[0].set_title("train")
axes[1].set_title("eval")
axes[0].legend()
fig.savefig("cosine.png", dpi=120)
```

```text
constant train 0.2007 eval 0.3738
cosine   train 0.8703 eval 1.3638
```

Cosine annealing loses here. It shrinks the step size while the loss is still
falling fast, so the model stops short. It pays off when you can start higher:
with `lr=0.1`, cosine finishes at 0.022 train and 0.15 eval, against 0.061 and
0.23 at a constant rate.

## Exercise 8

**Implement gradient accumulation over 4 micro-batches using the arithmetic in
Chapter 4. Confirm that the accumulated gradients match (within float tolerance
of $10^{-5}$) those of a single batch 4x larger.**

```python
import torch

from training_loop import TinyNet, make_data

torch.manual_seed(42)
x, y = make_data()[:32]
model = TinyNet()
loss_fn = torch.nn.MSELoss()


def grads() -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters()])


model.zero_grad()
loss_fn(model(x), y).backward()
full = grads().clone()

for scale in (1 / 4, 1.0):
    model.zero_grad()
    for xb, yb in zip(x.chunk(4), y.chunk(4)):
        (loss_fn(model(xb), yb) * scale).backward()
    print(f"scale={scale}: max |diff| = {(grads() - full).abs().max():.2e}, "
          f"ratio = {(grads().norm() / full.norm()).item():.2f}")
```

```text
scale=0.25: max |diff| = 5.96e-08, ratio = 1.00
scale=1.0: max |diff| = 2.13e+01, ratio = 4.00
```

Divide each micro-batch loss by 4 before `backward()`. `MSELoss` already
averages over its own micro-batch, so four unscaled calls add four means and
every gradient comes out 4x too large. This assumes equal micro-batches. With
unequal ones, weight each loss by its share of the examples.

## Exercise 9

**Wrap the model in `torch.compile` and measure wall-clock time over 100
epochs. Report compilation overhead vs. per-epoch speedup.**

```python
import time

import torch
from torch.utils.data import DataLoader

from training_loop import TinyNet, make_data


def run(compile_model: bool, epochs: int = 100) -> list[float]:
    torch.manual_seed(42)
    loader = DataLoader(make_data(), batch_size=32, shuffle=True, drop_last=True)
    model = TinyNet()
    step_model = torch.compile(model) if compile_model else model
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()
    times = []
    for _ in range(epochs):
        start = time.perf_counter()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(step_model(xb), yb).backward()
            optimizer.step()
        times.append(time.perf_counter() - start)
    return times


if __name__ == "__main__":
    for compile_model in (False, True):
        t = run(compile_model)
        rest = sum(t[1:]) / len(t[1:])
        print(f"compile={compile_model}: total {sum(t):.2f}s, first epoch "
              f"{t[0]:.2f}s, later epochs {rest * 1000:.2f} ms")
```

`drop_last=True` keeps every batch the same shape, so the model compiles once.
On Windows, run it from a Visual Studio developer prompt so the `inductor`
backend can find the C++ compiler, or it fails with `InvalidCxxCompiler:
Compiler: cl is not found`. Over five runs the compiled first epoch took 8 to
47 seconds, while the whole uncompiled run took under 6 seconds. Later epochs
were too noisy to rank. For a model this small the compile never pays back. A
large model on a GPU over many steps can tip the balance, so measure both.

## Exercise 10

**Profile a training step with `torch.profiler` and find the top 3 operations
by self time (CUDA kernels on a GPU, CPU operators otherwise). Report whether
they are compute-bound or memory-bound.**

```python
import torch
from torch.profiler import ProfilerActivity, profile

from training_loop import TinyNet, make_data

torch.manual_seed(42)
x, y = make_data()[:32]
model = TinyNet()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = torch.nn.MSELoss()


def step() -> None:
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()


step()  # warm up, so lazy initialisation stays out of the trace
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(100):
        step()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=3))
```

On the CPU the top three were `aten::mm`, the Adam update
(`Optimizer.step#Adam.step`) and `aten::_to_copy`, with the first two swapping
places between runs. These tensors are a few kilobytes, so neither arithmetic
nor memory bandwidth limits them. Per-call overhead does. On a GPU, add
`ProfilerActivity.CUDA`, sort by `self_device_time_total`, and judge each
kernel by its arithmetic per byte. A large matrix multiply does many FLOPs for
each byte it loads, so it is compute-bound. Adam's element-wise update reads and
writes every parameter and moment for a few FLOPs, so it is memory-bound.

## Exercise 11

**A model trains to low loss on GPU but diverges on the third epoch when moved
to CPU with the same seed. Propose and test a hypothesis for the divergence.**

Open, no single key. A good answer names something the seed does not control,
then isolates it. Candidates:

- A seed does not make CPU and GPU match. Their random generators differ, so
  dropout masks differ, and reductions add in a different order, so rounding
  differs.
- Precision differs. GPU runs often use autocast, so check the dtypes on both.
- The learning rate sits near the stability limit, where those small
  differences decide whether the run diverges.

To test, load one saved `state_dict` on both devices, turn dropout off, feed
the same batches in the same order, and log the loss and gradient norm at every
step. Find the first step where the runs part. Then lower the learning rate. If
both runs now stay together, instability was amplifying the differences.
