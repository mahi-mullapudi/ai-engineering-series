# Book 1, Chapter 5 — PyTorch for Practitioners

Two examples in this chapter:

1. **Strides and views** — pure arithmetic demonstrating how row-major strides
   map multidimensional indices to flat memory, and why `.view()` fails on a
   non-contiguous tensor. Ported to all three languages (`parity: exact`).

2. **Training loop** — a correct PyTorch training loop over synthetic data,
   plus the five bugs beginners hit. Python only (`parity: none`) because it
   requires `torch`, which has no TypeScript or C# equivalent that produces
   the same output.

## Run it

```bash
python python/strides_and_views.py
python python/training_loop.py
node   typescript/strides-and-views.ts
dotnet run csharp/StridesAndViews.cs
```

## Test it

```bash
python ../../run-examples.py --chapter b1-ch05
```

Or one at a time:

```bash
python -m pytest python/ -q
node --test typescript/strides-and-views.test.ts
dotnet run csharp/StridesAndViews.cs -- test
```

## Why training_loop.py is Python-only

The training loop example uses PyTorch tensors, `nn.Module`, `DataLoader`, and
CUDA device placement. There is no idiomatic TypeScript or C# port that would
produce identical output — and a sham port helps nobody.
