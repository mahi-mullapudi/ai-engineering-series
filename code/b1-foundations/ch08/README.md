# Book 1, Chapter 8 — The Transformer Block

Parameter counter that reproduces published model sizes, plus a minimal
RMSNorm and pre-LN block forward pass in pure Python.  TypeScript and C#
ports produce identical output.

## Running

```bash
python python/transformer_block.py       # demo: Llama 2 7B and GPT-2 counts
pytest python/test_transformer_block.py  # tests
node typescript/transformer-block.ts     # TypeScript port
dotnet run csharp/TransformerBlock.cs    # C# port
```

## Parity

All three ports use `"parity": "exact"`.  The Llama 2 7B parameter count
matches the published figure to within 1%.
