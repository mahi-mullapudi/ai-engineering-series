# Code for the AI Engineering Series

Every example in the books lives here, and every example runs before it is
printed. Nothing in a chapter is typed into the manuscript by hand: the
chapters include generated snippets from these files, so a listing in the book
and the code the tests run are the same bytes.

Each example exists in **Python, TypeScript and C#**. Python is what the prose
shows. The other two are ports with the same structure and the same asserted
behaviour, so you can read them side by side and see only the idioms change.

## Start here

Run these from this `code/` folder:

```bash
python check-env.py --chapter b1-ch01   # can this machine run chapter 1?
python run-examples.py --book b1-foundations
```

`check-env.py` reports the version it found, the version the book was tested
against, and where to get the right one. If you only want one language, say
so and the rest is not your problem:

```bash
python check-env.py --lang typescript
```

If `python check-env.py` will not start, you do not have Python, and that is
the answer — get it from [python.org](https://python.org/downloads). You do not
need Python for the TypeScript or C# examples; check those with `node --version`
(24 or newer) and `dotnet --version` (10 or newer).

## Running one example

No build step, no project file, no package manager, in any of the three:

```bash
cd b1-foundations/ch01
python     python/ngram_model.py
node       typescript/ngram-model.ts
dotnet run csharp/NgramModel.cs
```

All three print the same output. That is not a coincidence and it is not left to
trust — see *Ports agree* below.

## Running the tests

```bash
python run-examples.py                    # everything, plus the parity check
python run-examples.py --lang python      # one language
python run-examples.py --chapter b1-ch01  # one chapter
python run-examples.py --list             # what would run, and nothing else
```

## Layout

Chapter first, language second, because you arrive here having just read a
chapter:

```
b1-foundations/
  ch01/
    manifest.json          what this chapter contains, and how to run it
    README.md
    python/ngram_model.py              the listing shown in the book
    python/test_ngram_model.py         tests, kept separate so the listing reads clean
    typescript/ngram-model.ts
    typescript/ngram-model.test.ts
    csharp/NgramModel.cs               listing and tests in one file, .NET style
    solutions/
      README.md            answers and rubrics for the exercises
```

## The manifest

Every chapter directory carries a `manifest.json`. It names each example, its
entry point and test file in each language, how strictly the ports must agree,
what the chapter needs installed, and where the answer to each exercise lives.
The schema, with the reasoning, is in
[`manifest.schema.json`](manifest.schema.json).

Everything reads it: the test runner, the environment check, CI, and the
snippet generator that feeds the manuscript. **Nothing is discovered by
globbing.** A glob cannot tell a source file whose test was deleted by accident
from one that never had a test, and it cannot tell a solution from a printed
listing. `run-examples.py` fails if a source file exists that no manifest
claims, and it fails if a manifest promises a solution that is not there.

The `id` fields are a published API. A printed book points at them and cannot
be corrected later, so after an edition ships they change only in the next one.
See [`EDITION.json`](EDITION.json).

## Ports agree

Per-language tests prove each language is self-consistent. They cannot see a
difference *between* languages. `run-examples.py` runs the demo in all three
and compares the output, which is how this was found:

> Python's `json.dumps` pads with `", "` and `": "`. JavaScript and .NET emit
> compact JSON. Those spaces are tokens you pay for on every tool result of
> every turn, and they made the Python port report 50 tokens where the others
> reported 47.

Python examples now route through a compact `dumps` helper. The check is why
the discrepancy was a build failure instead of a reader's confusion.

## Four constraints worth knowing

**Node runs TypeScript by erasing types, not by compiling.** Anything that
needs code generation is rejected. In practice that means no constructor
parameter properties:

```ts
constructor(readonly name: string) {}   // ERR_UNSUPPORTED_TYPESCRIPT_SYNTAX
```

Declare the field and assign it.

**A single-file C# app publishes ahead-of-time by default**, which switches off
the reflection `System.Text.Json` uses for anonymous types. The program compiles
and then throws at runtime. Every `.cs` file here opens with:

```csharp
#:property PublishAot=false
```

A real service would use a `JsonSerializerContext` instead. The directive keeps
the example to one file you can read in one sitting.

**A single-file C# app compiles exactly one file.** `dotnet run Solutions.cs`
cannot see `MinimalAgent.cs` in a sibling directory, and there is no `#include`.
So a C# solutions file restates the parts of the chapter's example that it
needs. That is duplication, and it is the cheaper of two bad options: the
alternative is a project file, which means a reader has to understand a build
system before running an exercise.

**Python's `json.dumps` pads with spaces.** See *Ports agree* above.

## Dependencies

Grouped in `requirements/`, so you only install what your chapters use:

```bash
pip install -r requirements/core.txt                               # tests
pip install -r requirements/core.txt -r requirements/torch.txt     # ch05, ch12
pip install -r requirements/core.txt -r requirements/b1.txt        # all of Book 1
```

Bounds are upper as well as lower. A book is read for years, and `>=` alone
selects an API that did not exist when the examples were tested.

TypeScript and C# have no dependencies at all. That is deliberate: a reader
should be able to run an example without deciding anything first.

## Contributing

Corrections are welcome and the smallest are the most useful. See
[`CONTRIBUTING.md`](https://github.com/mahi-mullapudi/ai-engineering-series/blob/main/CONTRIBUTING.md).
Code here is MIT ([`LICENSE`](LICENSE)); the text of the books is not.
