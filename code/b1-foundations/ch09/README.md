# Book 1, Chapter 9 — Training a Language Model

Dependency-free implementations of cross-entropy, perplexity, bits-per-byte
conversion, and power-law fitting for scaling laws.

## What the code demonstrates

1. Computing cross-entropy from per-token log-probabilities.
2. Converting between nats and bits.
3. The bits-per-byte metric that makes tokeniser-incompatible models comparable.
4. Fitting a power law to (compute, loss) data to reproduce scaling-law plots.

## Running

```bash
python python/perplexity.py
node typescript/perplexity.ts
dotnet run csharp/Perplexity.cs
```

## Testing

```bash
pytest python/test_perplexity.py -q
node --test typescript/perplexity.test.ts
dotnet run csharp/Perplexity.cs -- test
```

All three ports produce identical output.
