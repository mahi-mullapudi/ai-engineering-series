# Chapter 4: Training That Converges

Companion code for Book 1, Chapter 4. Four optimizers (SGD, SGD+momentum,
Adam, AdamW) sharing an identical interface, exercised on a deterministic
elongated quadratic. Includes a cosine-with-warmup schedule and global-norm
gradient clipping.

## Running

```bash
python python/optimizers.py
node typescript/optimizers.ts
dotnet run csharp/Optimizers.cs
```

## Testing

```bash
pytest python/test_optimizers.py -q
node --test typescript/optimizers.test.ts
dotnet run csharp/Optimizers.cs -- test
```

## The key test

The test `test_adam_differs_from_adamw_with_weight_decay` proves that when
weight decay is non-zero, Adam (coupled L2) and AdamW (decoupled) produce
different parameter values. That difference is the whole reason AdamW exists.

All three ports use the same objective and produce identical output.
