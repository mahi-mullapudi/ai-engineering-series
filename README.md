# The AI Engineering Series: code, solutions and errata

Companion code for The AI Engineering Series by Mahidhar Mullapudi. Every
example is tested, and the book listings are generated from these files.

| Book | Title | Code | Errata |
|---|---|---|---|
| 1 | Foundations: How Language Models Actually Work | [code/b1-foundations](code/b1-foundations) | [errata](errata/b1-foundations.md) |
| 2 | Applications: Building Products with Foundation Models | in preparation | |
| 3 | Agents: Designing Systems That Act | in preparation | |
| 4 | Post-Training: Making Models Better | in preparation | |
| 5 | Production: Serving, Scaling, and Operating AI Systems | in preparation | |

## Quick start

You need Python 3.12 (3.11 or newer works). The TypeScript and C# ports also
need Node.js 24 and the .NET 10 SDK.

```bash
git clone https://github.com/mahi-mullapudi/ai-engineering-series
cd ai-engineering-series
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS and Linux: source .venv/bin/activate
python -m pip install -r code/requirements/core.txt -r code/requirements/torch.txt
python code/check-env.py
python code/run-examples.py --book b1-foundations
```

On Linux without a GPU, install the smaller CPU build of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Run any example the way the book prints it, from the repository root:

```bash
python code/b1-foundations/ch01/python/ngram_model.py
python code/b1-foundations/ch12/python/tinygpt.py
```

Only chapters 5 and 12 need PyTorch. Some exercise solutions also use
matplotlib and tiktoken, which `pip install -r code/requirements/b1.txt` adds.
The chapter list is in [code/b1-foundations](code/b1-foundations), and the
conventions behind the manifests and tests are in
[code/README.md](code/README.md).

## Editions

A printed book cannot change, so each edition gets a git tag before it goes on
sale. `b1-e1` is the first edition of Book 1, due in January 2027. Check it out
to get exactly the code the pages describe:

```bash
git checkout b1-e1
```

## Found a mistake?

Open an [erratum issue](https://github.com/mahi-mullapudi/ai-engineering-series/issues/new/choose)
for anything in a book, or a code bug issue for an example. Questions belong in
[Discussions](https://github.com/mahi-mullapudi/ai-engineering-series/discussions).
See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

The code is [MIT licensed](LICENSE). The exercise statements and written
answers are copyright Mahidhar Mullapudi. The books themselves are not in this
repository.
