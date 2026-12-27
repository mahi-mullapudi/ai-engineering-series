# Book 1, Chapter 6 — Representing Language

One example, ported to all three languages:

**BPE trainer and encoder** — learns merge rules from a small corpus, encodes
text to integer tokens, decodes back. Dependency-free, deterministic, and
round-trip correct on Unicode including emoji.

## Run it

```bash
python python/bpe.py
node   typescript/bpe.ts
dotnet run csharp/Bpe.cs
```

## Test it

```bash
python ../../run-examples.py --chapter b1-ch06
```

Or one at a time:

```bash
python -m pytest python/ -q
node --test typescript/bpe.test.ts
dotnet run csharp/Bpe.cs -- test
```
