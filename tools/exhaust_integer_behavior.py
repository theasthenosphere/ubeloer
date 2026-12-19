#!/usr/bin/env python3
"""Exhaust i8/u8 binary operations in both source forms against Python.

Division by zero and signed MIN/-1 division/remainder are excluded. Shifts use
counts 0..7. Every emitted value is compared individually to an independent
integer model. The compiler and host execution remain part of the test setup.
"""
import argparse
import operator
from pathlib import Path
import subprocess
import tempfile

OPS = [
    ("+", "add", operator.add), ("-", "sub", operator.sub), ("*", "mul", operator.mul),
    ("/", "div", None), ("%", "rem", None),
    ("&", "bitand", operator.and_), ("|", "bitor", operator.or_),
    ("^", "bitxor", operator.xor), ("<<", "shl", operator.lshift),
    (">>", "shr", operator.rshift), ("==", "eq", operator.eq),
    ("!=", "ne", operator.ne), ("<", "lt", operator.lt),
    ("<=", "le", operator.le), (">", "gt", operator.gt), (">=", "ge", operator.ge),
]


def wrap(x, signed):
    x &= 255
    return x - 256 if signed and x >= 128 else x


def values(signed, count):
    for x in range(count):
        a = x - 128 if signed else x
        for y in range(count):
            b = y - 128 if signed else y
            for symbol, _, fn in OPS:
                rhs = y % 8 if symbol in ("<<", ">>") else b
                if symbol in ("/", "%"):
                    if b == 0 or (signed and a == -128 and b == -1):
                        yield 999
                        continue
                    q = abs(a) // abs(b)
                    if (a < 0) != (b < 0):
                        q = -q
                    value = q if symbol == "/" else a - q * b
                else:
                    value = fn(a, rhs)
                yield int(value) if isinstance(value, bool) else wrap(value, signed)


def rust(signed, count):
    ty = "i8" if signed else "u8"
    lines = ["fn main() -> i32 {", "let mut x: i32 = 0;",
             f"while x < {count} {{", "let mut y: i32 = 0;",
             f"while y < {count} {{",
             f"let a: {ty} = ({'x - 128' if signed else 'x'}) as {ty};",
             f"let b: {ty} = ({'y - 128' if signed else 'y'}) as {ty};",
             "let shift: i32 = y % 8;"]
    for op, _, _ in OPS:
        expr = f"(a {op} {'shift' if op in ('<<', '>>') else 'b'})"
        if op in ("/", "%"):
            guard = "b == 0" + (" || (a == -128 && b == -1)" if signed else "")
            lines.append(f'if {guard} {{ println!("{{}}", 999); }} else {{ '
                         f'println!("{{}}", {expr} as {ty} as i32); }}')
        elif op in ("==", "!=", "<", "<=", ">", ">="):
            lines.append(f'println!("{{}}", {expr} as i32);')
        else:
            lines.append(f'println!("{{}}", {expr} as {ty} as i32);')
    return "\n".join(lines + ["y = y + 1;", "}", "x = x + 1;", "}", "return 0;", "}", ""])


def sigil(signed, count):
    ty = "i8" if signed else "u8"
    lines = ["{fn: main}", "@ret :: i32 :", "@x :: i32 : 0",
             "{flow: stmt}", "!kind : while", f"!cond : (lt x {count})", "{body}",
             "@y :: i32 : 0", "{flow: stmt}", "!kind : while",
             f"!cond : (lt y {count})", "{body}",
             f"@a :: {ty} : (cast {'(sub x 128)' if signed else 'x'} {ty})",
             f"@b :: {ty} : (cast {'(sub y 128)' if signed else 'y'} {ty})",
             "@shift :: i32 : (rem y 8)"]
    for i, (op, name, _) in enumerate(OPS):
        expr = f"({name} a {'shift' if op in ('<<', '>>') else 'b'})"
        if op in ("/", "%"):
            guard = "(eq b 0)"
            if signed:
                guard = "(or (eq b 0) (and (eq a (sub 0 128)) (eq b (sub 0 1))))"
            # Guarded expression evaluates only the selected branch.
            expr = f"(if {guard} 999 (cast (cast {expr} {ty}) i32))"
        elif op in ("==", "!=", "<", "<=", ">", ">="):
            expr = f"(cast {expr} i32)"
        else:
            expr = f"(cast (cast {expr} {ty}) i32)"
        lines.append(f"@val{i} :: i32 : {expr}")
        lines.append(f'@out{i} :: () : (mac println "{{}}" val{i})')
    lines += ["!set y : (add y 1)", "{/body}", "{/flow: stmt}",
              "!set x : (add x 1)", "{/body}", "{/flow: stmt}",
              "~result :: i32 : 0", "{/fn: main}", ""]
    return "\n".join(lines)


def run_case(compiler, scratch, signed, form, count, timeout):
    source = scratch / f"{form}-{signed}.ub"
    binary = scratch / f"{form}-{signed}.elf"
    output = scratch / f"{form}-{signed}.stdout"
    source.write_text((rust if form == "rust" else sigil)(signed, count))
    compile_result = subprocess.run([str(compiler), str(source), str(binary)],
                                    capture_output=True, timeout=timeout)
    if compile_result.returncode or not binary.exists():
        raise RuntimeError(f"{form} compile failed: {compile_result.stderr.decode(errors='replace')[:2000]}")
    binary.chmod(0o700)
    with output.open("wb") as stream:
        subprocess.run([str(binary)], stdout=stream, stderr=subprocess.PIPE,
                       timeout=timeout, check=True)
    n = 0
    with output.open("rb") as stream:
        for expected in values(signed, count):
            line = stream.readline()
            if line != f"{expected}\n".encode():
                pair, op = divmod(n, len(OPS))
                x, y = divmod(pair, count)
                raise RuntimeError(f"{form} {'i8' if signed else 'u8'} x={x} y={y} "
                                   f"op={OPS[op][0]} expected={expected} got={line[:100]!r}")
            n += 1
        if stream.read(1):
            raise RuntimeError(f"{form}: extra output")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--count", type=int, default=256,
                   help="Operand values per axis, 256 for exhaustive, smaller for smoke tests")
    p.add_argument("--timeout", type=int, default=300)
    a = p.parse_args()
    if not 1 <= a.count <= 256 or a.timeout < 1:
        p.error("count must be 1..256 and timeout positive")
    total = 0
    try:
        with tempfile.TemporaryDirectory(prefix="integer-behavior-", dir=a.scratch) as tmp:
            for signed in (True, False):
                for form in ("rust", "sigil"):
                    n = run_case(a.compiler.resolve(), Path(tmp), signed, form, a.count, a.timeout)
                    total += n
                    print(f"PASS {form} {'i8' if signed else 'u8'}: {n} observations", flush=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        p.exit(1, f"FAIL {exc}\n")
    print(f"INTEGER-BEHAVIOR: {total} observations; "
          + ("exhaustive bounded domain" if a.count == 256 else "partial smoke run"))


if __name__ == "__main__":
    main()
