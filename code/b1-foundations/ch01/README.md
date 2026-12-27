# Book 1, Chapter 1 — Why Language Models Work

A character-level bigram and trigram model. No dependencies. Trains on a
short built-in string, reports perplexity, and samples from the learned
distribution. Demonstrates that prediction alone produces language-shaped output.

## Run it

```bash
python     python/ngram_model.py
node       typescript/ngram-model.ts
dotnet run csharp/NgramModel.cs
```

## Test it

```bash
python ../../run-examples.py --chapter b1-ch01
```

Or one language at a time:

```bash
python -m pytest python/test_ngram_model.py -q
node --test typescript/ngram-model.test.ts
dotnet run csharp/NgramModel.cs -- test
```

## What is here

| Path | |
|---|---|
| `python/ngram_model.py` | The listing shown in the chapter. Regions `train`, `perplexity`, and `sample` map to printed snippets. |
| `python/test_ngram_model.py` | Tests for counts, normalization, perplexity, and sampling, including unseen transitions. |
| `typescript/`, `csharp/` | Ports of the same model with matching behavior. |
| `solutions/` | Answers and rubrics for all twelve exercises. |
| `manifest.json` | What the runner, CI, and the manuscript all read. |
