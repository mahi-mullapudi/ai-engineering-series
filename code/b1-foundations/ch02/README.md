# Book 1, Chapter 2 — The Math You Actually Need

Numerically stable softmax, log-softmax, cross-entropy from logits, and a
shape-checking matmul helper. No dependencies. Demonstrates the numerical
tricks that prevent real implementations from overflowing.

## Run it

```bash
python     python/numeric_stability.py
node       typescript/numeric-stability.ts
dotnet run csharp/NumericStability.cs
```

## Test it

```bash
python ../../run-examples.py --chapter b1-ch02
```

Or one language at a time:

```bash
python -m pytest python/test_numeric_stability.py -q
node --test typescript/numeric-stability.test.ts
dotnet run csharp/NumericStability.cs -- test
```

## What is here

| Path | |
|---|---|
| `python/numeric_stability.py` | The listing shown in the chapter. Regions `softmax`, `cross_entropy`, and `matmul` map to printed snippets. |
| `python/test_numeric_stability.py` | Eleven tests, including the overflow case that naive softmax fails. |
| `typescript/`, `csharp/` | The same program and the same assertions. |
| `solutions/` | Answers and rubrics for all twelve exercises. |
| `manifest.json` | What the runner, CI, and the manuscript all read. |
