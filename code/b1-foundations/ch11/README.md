# Chapter 11 — Modern Architecture Variants

Dependency-free Python that computes KV-cache size in bytes for a given model
config and traffic shape, comparing MHA, MQA, and GQA side by side. Also
reports the arithmetic intensity of attention to make the memory-bound argument
concrete.

## Running

```bash
python python/kv_cache_calc.py
pytest python/test_kv_cache_calc.py -q
node typescript/kv-cache-calc.ts
node --test typescript/kv-cache-calc.test.ts
dotnet run csharp/KvCacheCalc.cs
dotnet run csharp/KvCacheCalc.cs -- test
```

## Parity

All three ports compute identical results (exact parity). The arithmetic is
pure integer and floating-point calculation with no external dependencies.
