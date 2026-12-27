# Contributing

Corrections are welcome, and the most useful ones are the smallest:
a command that does not work on your machine, a version that has moved on, an
example that is right but confusing.

## Before you open anything

Run the environment check from the `code/` folder. Most reports turn out to be a
version.

```bash
python check-env.py
```

Then run the examples:

```bash
python run-examples.py --chapter b1-ch01
```

## What goes where

| You found | Open |
|---|---|
| Code that does not run, or runs and is wrong | **Code bug** issue |
| A mistake in the printed book | **Erratum** issue |
| "How does X work?" or "why did you do Y?" | **Discussion**, not an issue |
| A security problem | Private report, see `SECURITY.md`. Do not open a public issue. |

Errata need the edition. It is on the copyright page and in
[`code/EDITION.json`](code/EDITION.json), and without it a correction cannot be
checked against what was actually printed.

## Pull requests

Small and focused. One fix per pull request.

The examples are not ordinary library code, and two constraints matter more
here than they would elsewhere.

**Every example runs in three languages and they must agree.** Change the
Python and you have changed the contract for TypeScript and C# too.
`run-examples.py` compares the demo output of all three and fails on any
difference, which is how a `json.dumps` padding difference that made Python
report 50 tokens where the others reported 47 was found. If you cannot write
all three ports, open an issue instead and say so — that is a useful
contribution and someone will pick up the rest.

**Examples are read before they are run.** They are printed in a book, in a
column about sixty characters wide, by a reader who is learning the idea for
the first time. A change that makes an example shorter but harder to follow is
not an improvement here even though it would be in a library.

Then:

- No new dependencies without a reason in the pull request. Three of the four
  languages here have zero.
- No build step. Node runs `.ts` directly and .NET runs a single `.cs` file;
  keep it that way.
- Register anything new in the chapter's `manifest.json`. Nothing is
  discovered by globbing, and `run-examples.py` fails on a file no manifest
  claims.
- Run `python run-examples.py` before pushing.

## Licence of contributions

By opening a pull request you agree that your contribution is licensed under
the [MIT licence](LICENSE) that covers the code, and that it may be
included in future editions of the books and their code. If your employer owns
your output, get their agreement first.

Contributions of substance are credited in the acknowledgements. If you would
rather not be, say so in the pull request.
