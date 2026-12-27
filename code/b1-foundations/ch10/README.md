# Book 1, Chapter 10 — Generating Text

Dependency-free implementations of greedy decoding, temperature scaling, top-k,
top-p (nucleus), min-p sampling, and beam search.

Uses a custom xorshift32 PRNG seeded identically across all three languages so
the ports produce byte-for-byte identical output.

## What the code demonstrates

1. This book's composition order: temperature → top-k → top-p → min-p → sample.
   Some runtimes apply temperature last.
2. How temperature reshapes the distribution before filtering.
3. Top-p with p=1.0 is equivalent to plain temperature sampling.
4. Beam search over a toy vocabulary so the reader can trace the beams.

## Running

```bash
python python/sampling.py
node typescript/sampling.ts
dotnet run csharp/Sampling.cs
```

## Testing

```bash
pytest python/test_sampling.py -q
node --test typescript/sampling.test.ts
dotnet run csharp/Sampling.cs -- test
```

All three ports produce identical output.
