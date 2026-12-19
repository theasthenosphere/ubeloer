#!/usr/bin/env python3
"""Compare native execution with bytecode and microop interpreters on bounded expressions."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import hashlib

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

sys.path.insert(0, str(ROOT))
from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind, BytecodeFn, BytecodeModule, BytecodeCrate,
)
from ubeloer_primitives.self_compiler.codegen.interpreter import Interpreter
from ubeloer_primitives.self_compiler.mom.adapter import lower_bytecode_to_microops
from ubeloer_primitives.self_compiler.mom.interpreter import MicroopInterpreter


def interpreted(values):
    a, b, c, divisor, mask = values
    fn = BytecodeFn(name="main", regs_count=12)
    for register in range(1, 6):
        fn.emit(Instruction(Opcode.LOAD, (register, register - 1)))
    for op, dest, left, right in (
        (Opcode.MUL, 6, 1, 2), (Opcode.ADD, 7, 6, 3),
        (Opcode.MOD, 8, 7, 4), (Opcode.XOR, 9, 8, 5),
    ):
        fn.emit(Instruction(op, (dest, left, right)))
    fn.emit(Instruction(Opcode.RETURN, (9,)))
    mod = BytecodeModule(name="test")
    mod.consts = [ConstEntry(ConstKind.INT, x) for x in values]
    mod.functions = [fn]
    crate = BytecodeCrate(name="test", modules=[mod])
    bytecode = Interpreter().run(crate, "main", [])
    microop = MicroopInterpreter().run(lower_bytecode_to_microops(crate), "main", [])
    return bytecode, microop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", required=True, type=Path)
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    compiler = args.compiler.resolve(strict=True)
    rng = random.Random(20261219)
    cases = [(0, 0, 0, 1, 0), (10000, 10000, 10000, 97, 255)]
    cases += [(rng.randrange(10001), rng.randrange(10001), rng.randrange(10001),
               rng.randrange(1, 10001), rng.randrange(65536)) for _ in range(126)]
    expected = []
    source = ["fn main() -> i32 {"]
    for i, values in enumerate(cases):
        a, b, c, divisor, mask = values
        oracle = ((a * b + c) % divisor) ^ mask
        bc, micro = interpreted(values)
        if (bc, micro) != (oracle, oracle):
            raise SystemExit(f"Interpreter mismatch at case {i}: {bc}, {micro}, expected {oracle}")
        expected.append(str(oracle).encode())
        source.append(f'{{ let a: i64 = {a}; let b: i64 = {b}; let c: i64 = {c}; '
                      f'let d: i64 = {divisor}; let m: i64 = {mask}; '
                      'let value: i64 = ((a * b + c) % d) ^ m; println!("{}", value); }')
    source.append("return 0; }")
    with tempfile.TemporaryDirectory(prefix="parity-", dir=args.scratch.resolve(strict=True)) as tmp:
        src, binary = Path(tmp)/"probe.ub", Path(tmp)/"probe.elf"
        src.write_text("\n".join(source))
        subprocess.run([str(compiler), str(src), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], capture_output=True, timeout=30)
        if result.returncode or result.stderr or result.stdout.splitlines() != expected:
            raise SystemExit(f"Native parity failure: exit {result.returncode}")
    files = ["tools/test_native_interpreter_parity.py",
             "ubeloer_primitives/self_compiler/codegen/bytecode.py",
             "ubeloer_primitives/self_compiler/codegen/interpreter.py",
             "ubeloer_primitives/self_compiler/mom/adapter.py",
             "ubeloer_primitives/self_compiler/mom/microop.py",
             "ubeloer_primitives/self_compiler/mom/interpreter.py"]
    report = {"passed": True, "cases": len(cases), "seed": 20261219,
              "scope": "Nonnegative bounded i64 multiply, add, remainder and xor. Bytecode and native source constructed independently from the same inputs. Native compiler lowering is not shared with the interpreters.",
              "compiler_sha256": sha(compiler), "inputs": {f: sha(ROOT/f) for f in files}}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"NATIVE-INTERPRETER: {len(cases)} bounded cases passed")


if __name__ == "__main__":
    main()
