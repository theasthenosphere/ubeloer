#!/usr/bin/env python3
"""Compare declared aggregate layouts against the host C compiler.

Usage: python3 tools/check_declared_aggregate_layout.py --compiler /path/to/ubeloer --scratch /path/to/scratch
The scratch directory retains sources, diagnostics and binaries for inspection.
"""
import argparse
import json
import pathlib
import subprocess
import sys


def run(argv, **kwargs):
    return subprocess.run(argv, capture_output=True, text=True, timeout=60, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=pathlib.Path)
    parser.add_argument("--scratch", required=True, type=pathlib.Path)
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    compiler = str(args.compiler.resolve())
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    cases = [
        ("array", "uint16_t b[3]", "[u16; 3]", "a.b[0] == 1000 && a.b[2] == 3000 && a.c == 22", "[1000, 2000, 3000]"),
        ("nested", "struct Inner b", "Inner", "a.b.x == 44 && a.b.y == 123456 && a.c == 22", "Inner { x: 44, y: 123456 }"),
        ("array_nested", "struct Inner b[3]", "[Inner; 3]",
         "a.b[0].x == 1 && a.b[1].y == 123456 && a.b[2].x == 3 && a.c == 22",
         "[Inner { x: 1, y: 100 }, Inner { x: 2, y: 123456 }, Inner { x: 3, y: 300 }]"),
    ]
    results = []
    for packed in (False, True):
        for name, cfield, ubfield, values, init in cases:
            label = ("packed_" if packed else "c_") + name
            stem = scratch / label
            attr = "__attribute__((packed)) " if packed else ""
            repr_attr = "packed" if packed else "C"
            c = f"""#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
struct Inner {{ uint8_t x; uint32_t y; }};
struct {attr}Outer {{ uint8_t a; {cfield}; uint8_t c; }};
int main(void) {{
  printf("%zu %zu %zu %zu\\n", sizeof(struct Outer), _Alignof(struct Outer),
         offsetof(struct Outer, b), offsetof(struct Outer, c));
}}
"""
            csrc = stem.with_suffix(".c")
            csrc.write_text(c)
            cc = run([args.cc, "-std=c11", str(csrc), "-o", str(stem.with_suffix(".cbin"))])
            if cc.returncode:
                raise RuntimeError(cc.stderr)
            oracle = run([str(stem.with_suffix(".cbin"))])
            if oracle.returncode:
                raise RuntimeError(oracle.stderr)
            size, align, b, c_off = map(int, oracle.stdout.split())
            ub = f"""#[repr(C)]
struct Inner {{ x: u8, y: u32 }}
#[repr({repr_attr})]
struct Outer {{ a: u8, b: {ubfield}, c: u8 }}
fn main() -> i32 {{
    if size_of::<Outer>() != {size} || align_of::<Outer>() != {align}
       || offset_of::<Outer>("b") != {b} || offset_of::<Outer>("c") != {c_off} {{ return 1; }}
    42
}}
"""
            probes = [("layout", ub)]
            if values is not None:
                probes.append(("values", f"""#[repr(C)]
struct Inner {{ x: u8, y: u32 }}
#[repr({repr_attr})]
struct Outer {{ a: u8, b: {ubfield}, c: u8 }}
fn main() -> i32 {{
    let a = Outer {{ a: 11, b: {init}, c: 22 }};
    if a.a == 11 && {values} {{ 42 }} else {{ 1 }}
}}
"""))
            for kind, source in probes:
                probe = scratch / (label + "_" + kind)
                src, binary = probe.with_suffix(".ub"), probe.with_suffix(".elf")
                src.write_text(source)
                binary.unlink(missing_ok=True)
                build = run([compiler, str(src), str(binary)])
                probe.with_suffix(".log").write_text(build.stdout + build.stderr)
                status = None
                if build.returncode == 0 and binary.exists():
                    binary.chmod(0o755)
                    status = run([str(binary)]).returncode
                result = dict(case=label, probe=kind, c_layout=[size, align, b, c_off],
                              compile_exit=build.returncode, run_exit=status,
                              passed=build.returncode == 0 and status == 42)
                results.append(result)
                print(f"{label:18} {kind:6} {'PASS' if result['passed'] else 'FAIL'} "
                      f"(C {size}/{align}/{b}/{c_off}, compile {build.returncode}, run {status})")
    (scratch / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(not r["passed"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
