#!/usr/bin/env python3
"""Compare compiled advance with its mathematical model on boundary and seeded inputs."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MAX = (1 << 63) - 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--step", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    rng = random.Random(20261219)
    step = a.step
    name = "advance" if step == 1 else "advance_two"
    cases = [(0, step), (0, MAX), (MAX - step, MAX), (MAX - step - 1, MAX),
             (2147483647, 2147483647 + step), (4294967295, 4294967295 + step)]
    for _ in range(250):
        n = rng.randrange(step, MAX + 1)
        cases.append((rng.randrange(n - step + 1), n))
    source = (ROOT / f"language_release/annotated/{name}.ub").read_text()
    source += "\nfn main() -> i32 {\n"
    for i, n in cases:
        source += (f"{{ let i: i64 = {i}; let n: i64 = {n}; "
                   f'println!("{{}}", {name}(i, n)); }}' + "\n")
    source += "return 0;\n}\n"
    with tempfile.TemporaryDirectory(prefix="advance-bridge-", dir=a.scratch) as tmp:
        src, binary = Path(tmp) / "test.ub", Path(tmp) / "test.elf"
        src.write_text(source)
        subprocess.run([str(a.compiler.resolve()), str(src), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], capture_output=True, timeout=30)
        expected = [str(i + step).encode() for i, _ in cases]
        actual = result.stdout.splitlines()
        if result.returncode or actual != expected:
            raise SystemExit(f"Native bridge mismatch: exit={result.returncode}, "
                             f"first difference={next(((j, x, y) for j, (x, y) in enumerate(zip(actual, expected)) if x != y), 'length')}, "
                             f"stderr={result.stderr[:200]!r}")
    print(f"ADVANCE-NATIVE {name}: {len(cases)} model comparisons passed")


if __name__ == "__main__":
    main()
