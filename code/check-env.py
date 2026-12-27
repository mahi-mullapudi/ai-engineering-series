#!/usr/bin/env python3
"""Check that this machine can run the examples, and say exactly what to fix.

The most common complaint about a technical book is that the code does not run.
Usually the cause is a version, not a bug, and the error message says something
about a syntax error on a line the reader did not write.

    python check-env.py                       everything
    python check-env.py --lang typescript     only what a TypeScript reader needs
    python check-env.py --chapter b3-ch01     only what one chapter needs

If `python check-env.py` itself fails to start, you do not have Python, and
that is the answer. Install it from https://python.org/downloads (3.11 or
newer). If you only want the TypeScript or C# examples you can skip Python
entirely: run `node --version` and `dotnet --version` by hand and compare them
with the table below.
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

# The band we test against, not merely a minimum. A minimum tells a reader that
# anything newer is fine, which is a promise no book can keep: the examples were
# run against these versions and no others.
#
# `tested` is what CI runs. `min` is the oldest version the examples are known
# to work on. Above `max` you are ahead of the book, which is usually fine and
# occasionally is not.
RUNTIMES = {
    "python": {
        "lang": "python",
        "cmd": [sys.executable, "--version"],
        "min": (3, 11),
        "tested": (3, 12),
        "max": (3, 13),
        "install": "https://python.org/downloads",
        "why": "Every example in the prose is Python.",
    },
    "node": {
        "lang": "typescript",
        "cmd": ["node", "--version"],
        "min": (22, 6),
        "tested": (24, 0),
        "max": (24, 99),
        "install": "https://nodejs.org (LTS)",
        "why": "Node runs the .ts files directly. Below 22.6 there is no type "
               "stripping, so the TypeScript examples need a compiler we do not ship.",
    },
    "dotnet": {
        "lang": "csharp",
        "cmd": ["dotnet", "--version"],
        "min": (10, 0),
        "tested": (10, 0),
        "max": (10, 99),
        "install": "https://dotnet.microsoft.com/download",
        "why": "The C# examples are single-file apps. `dotnet run Foo.cs` "
               "without a project file needs the .NET 10 SDK or newer.",
    },
}


def version_of(spec: dict) -> tuple[int, ...] | None:
    exe = spec["cmd"][0]
    if exe != sys.executable and shutil.which(exe) is None:
        return None
    try:
        out = subprocess.run(spec["cmd"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out.stdout + out.stderr)
    return tuple(int(g) for g in m.groups() if g is not None) if m else None


def fmt(v: tuple[int, ...]) -> str:
    return ".".join(str(p) for p in v)


def check_runtime(name: str, spec: dict) -> tuple[str, str]:
    got = version_of(spec)
    if got is None:
        return "missing", f"not installed. {spec['install']}"
    if got[:2] < spec["min"]:
        return "old", (f"found {fmt(got)}, need {fmt(spec['min'])} or newer. "
                       f"{spec['install']}")
    if got[:2] > spec["max"]:
        return "ahead", (f"found {fmt(got)}, tested up to {fmt(spec['max'])}. "
                         "Should work. Open an issue if it does not.")
    return "ok", f"{fmt(got)} (tested {fmt(spec['tested'])})"


def python_packages(groups: list[str]) -> list[str]:
    """Report requirement groups whose packages are not importable."""
    missing = []
    for group in groups:
        req = ROOT / "requirements" / f"{group}.txt"
        if not req.is_file():
            missing.append(f"requirements/{group}.txt does not exist")
            continue
        for line in req.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            name = re.split(r"[<>=!\[]", line, 1)[0].strip()
            module = {"pytest-asyncio": "pytest_asyncio"}.get(name, name.replace("-", "_"))
            try:
                __import__(module)
            except ImportError:
                missing.append(name)
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", choices=["python", "typescript", "csharp"],
                    help="only check what a reader of this language needs")
    ap.add_argument("--chapter", help="only check what this chapter needs, e.g. b3-ch01")
    args = ap.parse_args()

    # A virtualenv inside code/ ships its own manifest.json files.
    manifests = [json.loads(p.read_text(encoding="utf-8"))
                 for p in ROOT.rglob("manifest.json")
                 if not {".venv", "node_modules"} & set(p.relative_to(ROOT).parts)]
    if args.chapter:
        manifests = [m for m in manifests if m["id"] == args.chapter]
        if not manifests:
            print(f"no chapter with id {args.chapter}", file=sys.stderr)
            return 2

    wanted = dict(RUNTIMES)
    if args.lang:
        wanted = {k: v for k, v in RUNTIMES.items() if v["lang"] == args.lang}
        # A TypeScript reader still needs Python for the tooling, but not for
        # the examples, so it is reported and never fatal.
        print(f"checking what a {args.lang} reader needs\n")

    problems = 0
    for name, spec in wanted.items():
        status, detail = check_runtime(name, spec)
        mark = {"ok": "ok  ", "ahead": "note", "old": "FAIL", "missing": "FAIL"}[status]
        print(f"  {mark}  {name:<8} {detail}")
        if status in ("old", "missing"):
            print(f"          {spec['why']}")
            problems += 1

    if "python" in wanted:
        groups = sorted({g for m in manifests for g in m.get("requires", {}).get("python", [])})
        if groups and version_of(RUNTIMES["python"]):
            missing = python_packages(groups)
            if missing:
                print(f"\n  FAIL  packages  missing: {', '.join(missing)}")
                print(f"          pip install {' '.join(f'-r requirements/{g}.txt' for g in groups)}")
                problems += 1
            else:
                print(f"\n  ok    packages  {', '.join(groups)} installed")

    needs_net = [m["id"] for m in manifests if m.get("network")]
    needs_gpu = [m["id"] for m in manifests if m.get("gpu")]
    if needs_net:
        print(f"\n  note  {len(needs_net)} chapter(s) call a paid API and are "
              "excluded from the default run")
    if needs_gpu:
        print(f"  note  {len(needs_gpu)} chapter(s) need a GPU")

    if problems:
        print(f"\n{problems} problem(s). Fix those and run this again.")
        return 1
    print("\nready. Run: python run-examples.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
