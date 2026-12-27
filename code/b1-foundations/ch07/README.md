# Book 1, Chapter 7 — Attention

Project P3: Attention Visualizer.  Implements scaled dot-product attention,
causal masking, and multi-head splitting from scratch in pure Python (no
numpy), with TypeScript and C# ports that produce identical output.

## Running

```bash
python python/attention.py         # demo with text-rendered attention matrix
pytest python/test_attention.py    # tests
node typescript/attention.ts       # TypeScript port
dotnet run csharp/Attention.cs     # C# port
```

## Parity

All three ports use `"parity": "exact"` — the printed attention matrices and
assertion outputs match byte-for-byte after whitespace normalization.
