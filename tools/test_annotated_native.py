#!/usr/bin/env python3
"""Run annotated examples through both the prototype and the native compiler."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from verify_annotated import Parser, Verifier, lex

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "language_release/annotated"


def literal(n):
    return str(n) if n >= 0 else f"(0 - {-n})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    args = parser.parse_args()
    sources = sorted(EXAMPLES.glob("*.ub"))
    for source in sources:
        verifier = Verifier(3000)
        if not verifier.verify(Parser(lex(source.read_text())).program()):
            raise SystemExit(f"{source.name}: {verifier.failures}")
    checks = []
    for x in (-1000, -5, 0, 4, 1000):
        for lo, hi in ((-4, 7), (0, 0), (5, 9)):
            result = min(max(x, lo), hi)
            checks.append(f"if clamp({literal(x)}, {literal(lo)}, {literal(hi)}) != {literal(result)} {{ return 1; }}")
    for n in (0, 1, 2, 99, 1000):
        checks.append(f"if triple({n}) != {3*n} {{ return 2; }}")
        checks.append(f"if difference({n}, 10) != {abs(n-10)} {{ return 3; }}")
        checks.append(f"if advance({n}, {n+1}) != {n+1} {{ return 4; }}")
    source = "\n".join(p.read_text() for p in sources)
    source += "\nfn main() -> i32 {\n" + "\n".join(checks) + "\nreturn 0;\n}\n"
    with tempfile.TemporaryDirectory() as directory:
        src, exe = Path(directory)/"examples.ub", Path(directory)/"examples.elf"
        src.write_text(source)
        subprocess.run([str(args.compiler.resolve()), str(src), str(exe)], check=True, timeout=60)
        exe.chmod(0o700)
        subprocess.run([str(exe)], check=True, timeout=10)
    print(f"ANNOTATED-NATIVE: {len(sources)} proved examples, {len(checks)} native checks passed")


if __name__ == "__main__":
    main()
