# Chapter 13 — Where You Go Next

A small dependency-free script that scores a base-model completion against an
instruction-following rubric to make the base-vs-instruct gap concrete and
measurable.

## Running

```bash
python python/instruct_rubric.py
pytest python/test_instruct_rubric.py -q
node typescript/instruct-rubric.ts
node --test typescript/instruct-rubric.test.ts
dotnet run csharp/InstructRubric.cs
dotnet run csharp/InstructRubric.cs -- test
```

## Parity

All three ports use the same heuristic scoring logic and produce identical
aggregate scores (exact parity).
