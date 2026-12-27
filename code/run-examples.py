#!/usr/bin/env python3
"""Run every example in the books, in every language, and prove the ports agree.

Discovery is by manifest, never by glob. A glob cannot tell a source file whose
test was deleted by accident from one that never had a test, and it cannot tell
a solution file from a printed listing. Every chapter directory carries a
`manifest.json`; this reads them all.

    python run-examples.py                    everything
    python run-examples.py --lang typescript  one language
    python run-examples.py --book b3-agents   one book
    python run-examples.py --chapter b3-ch01  one chapter
    python run-examples.py --list             what would run, and nothing else

Exit code is non-zero if any example fails, if any file under code/ is not
claimed by a manifest, or if the language ports disagree.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# How to run each language, given a directory and a file inside it.
#
# All three are deliberately build-free. Node erases TypeScript types rather
# than compiling, .NET runs a single file as an app, and Python is Python. A
# reader can run any example with one command and no decisions.
RUNNERS = {
    "python": {
        "exe": sys.executable,
        "run": lambda f: [f.name],
        "test": lambda f: ["-m", "pytest", f.name, "-q"],
        "ext": ".py",
    },
    "typescript": {
        "exe": "node",
        "run": lambda f: [f.name],
        # `node --test <dir>` cannot resolve the directory argument on the
        # versions we support. Naming the file is the form that works
        # everywhere.
        "test": lambda f: ["--test", f.name],
        "ext": ".ts",
    },
    "csharp": {
        "exe": "dotnet",
        "run": lambda f: ["run", f.name],
        "test": lambda f: ["run", f.name, "--", "test"],
        "ext": ".cs",
    },
}

SKIP_DIRS = {"bin", "obj", "node_modules", "__pycache__", ".pytest_cache", ".venv"}

# The tooling is not an example, so it is not in a manifest. Everything else
# under code/ must be.
TOOLING = {"run-examples.py", "check-env.py"}


class Fail(Exception):
    pass


def load_manifests() -> list[dict]:
    out = []
    for path in sorted(ROOT.rglob("manifest.json")):
        if SKIP_DIRS & set(path.relative_to(ROOT).parts):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise Fail(f"{path.relative_to(ROOT)}: {exc}") from exc
        data["_dir"] = path.parent
        out.append(data)
    return out


def check_coverage(manifests: list[dict], scoped: bool = False) -> list[str]:
    """Every source file under code/ must be claimed by exactly one manifest.

    This is the migration guard. It catches a file left behind by a rename, a
    port someone forgot to register, and a solution that quietly stopped being
    tested, which a path-pattern check cannot do.

    `scoped` narrows the sweep to the directories the given manifests own. It
    is set when the caller filtered by chapter or by book, because otherwise
    every *other* chapter reports as unclaimed and the reader learns to ignore
    this output, which is the one thing it must never become.
    """
    claimed: set[Path] = set()
    problems: list[str] = []
    for m in manifests:
        for ex in m["examples"]:
            for lang, port in ex["languages"].items():
                for key in ("entry", "test"):
                    rel = port.get(key)
                    if not rel:
                        continue
                    f = m["_dir"] / rel
                    if not f.is_file():
                        problems.append(
                            f"{m['id']}/{ex['id']}/{lang}: {key} not found: {rel}"
                        )
                    claimed.add(f.resolve())
                if "test" not in port:
                    problems.append(f"{m['id']}/{ex['id']}/{lang}: no test declared")

    roots = [m["_dir"] for m in manifests] if scoped else [ROOT]
    exts = {r["ext"] for r in RUNNERS.values()}
    seen: set[Path] = set()
    for root in roots:
        for f in root.rglob("*"):
            if not f.is_file() or f.suffix not in exts:
                continue
            if SKIP_DIRS & set(f.relative_to(ROOT).parts):
                continue
            if f.parent == ROOT and f.name in TOOLING:
                continue
            resolved = f.resolve()
            if resolved in claimed or resolved in seen:
                continue
            seen.add(resolved)
            problems.append(f"not claimed by any manifest: {f.relative_to(ROOT)}")
    return problems


def check_exercises(manifests: list[dict]) -> list[str]:
    """A solution promised in a manifest must exist on disk.

    The chapter says worked solutions are in the companion repository. That
    sentence is printed and cannot be corrected later, so it is checked here.
    """
    problems = []
    for m in manifests:
        for ex in m.get("exercises", []):
            target = ex["solution"].split("#", 1)[0]
            if not (m["_dir"] / target).exists():
                problems.append(
                    f"{m['id']} exercise {ex['n']}: solution missing: {target}"
                )
    return problems


def have(exe: str) -> bool:
    return exe == sys.executable or shutil.which(exe) is not None


def invoke(lang: str, file: Path, mode: str) -> subprocess.CompletedProcess:
    r = RUNNERS[lang]
    args = r[mode](file)
    return subprocess.run(
        [r["exe"], *args],
        cwd=file.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def normalise(text: str) -> str:
    """Whitespace and line endings only.

    Anything else is a real difference between the ports and must fail. This is
    what caught Python's `json.dumps` padding, which made the Python port report
    50 tokens where JavaScript and .NET reported 47.
    """
    lines = [re.sub(r"\s+", " ", ln.strip()) for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    manifests = load_manifests()
    if not manifests:
        raise Fail("no manifest.json found under code/")

    if args.book:
        manifests = [m for m in manifests if m["book"] == args.book]
    if args.chapter:
        manifests = [m for m in manifests if m["id"] == args.chapter]
    if not manifests:
        raise Fail("no chapter matched the filter")

    langs = [args.lang] if args.lang else list(RUNNERS)

    if args.list:
        for m in manifests:
            print(f"{m['id']}  {m['title']}")
            for ex in m["examples"]:
                ports = ", ".join(sorted(ex["languages"]))
                print(f"    {ex['id']:<16} parity={ex['parity']:<10} {ports}")
        return 0

    problems = check_coverage(
        manifests, scoped=bool(args.chapter or args.book)
    ) + check_exercises(manifests)
    if problems:
        print("manifest problems", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1

    missing = [l for l in langs if not have(RUNNERS[l]["exe"])]
    for l in missing:
        print(f"  skip {l}: {RUNNERS[l]['exe']} not on PATH")
    langs = [l for l in langs if l not in missing]
    if not langs:
        raise Fail("no runtime available")

    failed: list[str] = []
    checked = 0

    for m in manifests:
        for ex in m["examples"]:
            outputs: dict[str, str] = {}
            for lang in langs:
                port = ex["languages"].get(lang)
                if not port:
                    continue
                checked += 1
                label = f"{m['id']}/{ex['id']}/{lang}"

                test = invoke(lang, m["_dir"] / port["test"], "test")
                if test.returncode != 0:
                    failed.append(f"{label} tests")
                    print(f"  FAIL {label} tests", file=sys.stderr)
                    print(_tail(test), file=sys.stderr)
                    continue

                demo = invoke(lang, m["_dir"] / port["entry"], "run")
                if demo.returncode != 0:
                    failed.append(f"{label} demo")
                    print(f"  FAIL {label} demo", file=sys.stderr)
                    print(_tail(demo), file=sys.stderr)
                    continue

                outputs[lang] = normalise(demo.stdout)
                print(f"  ok   {label}")

            if ex["parity"] == "none" or len(outputs) < 2:
                continue
            ref = sorted(outputs)[0]
            differ = [l for l in outputs if outputs[l] != outputs[ref]]
            if differ:
                failed.append(f"{m['id']}/{ex['id']} parity")
                print(f"  FAIL {m['id']}/{ex['id']}: "
                      f"{', '.join(differ)} differ from {ref}", file=sys.stderr)
                for l in [ref, *differ]:
                    print(f"--- {l} ---\n{outputs[l]}", file=sys.stderr)
            else:
                print(f"  ok   {m['id']}/{ex['id']} parity "
                      f"({len(outputs)} ports agree)")

    print(f"\n{checked} port run(s), {len(failed)} failure(s)")
    return 1 if failed else 0


def _tail(p: subprocess.CompletedProcess, n: int = 15) -> str:
    text = (p.stdout + p.stderr).splitlines()[-n:]
    return "\n".join(f"       {ln}" for ln in text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", choices=sorted(RUNNERS))
    ap.add_argument("--book")
    ap.add_argument("--chapter")
    ap.add_argument("--list", action="store_true")
    try:
        return run(ap.parse_args())
    except Fail as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
