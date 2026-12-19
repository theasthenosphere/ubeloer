"""
UBELoER v4.0.0 Phase 2.17 -- x86-64 Encoder CLI Driver
========================================================
What: Command-line interface for encoding a MicroopFn (serialized as JSON)
      into raw .text binary bytes.
Why:  Enables standalone testing and pipeline integration. The JSON format
      is a simple serialization of the MicroopFn dataclass for debugging
      and interop with other tools.

Usage:
    python3 -m self_compiler.emit.x86_64 <microop_fn.json> --output text_bytes.bin
    python3 -m self_compiler.emit.x86_64 --exit42   # emit hardcoded "exit 42" test

The --exit42 flag emits a minimal "exit 42" program for smoke-testing:
    mov rax, 60   (sys_exit)
    mov rdi, 42   (exit code)
    syscall

Owns: main
Depends on: __future__, argparse, json, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import argparse
import json
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, MicroopFn, Operand,
    PhysReg, RegClass,
    RAX, RDI,
)
from ubeloer_primitives.self_compiler.emit.x86_64.encoder import encode_fn


def _build_exit42_fn() -> MicroopFn:
    """
    What: Build a MicroopFn that performs "exit(42)" via Linux syscall.
    Why:  Smoke test for the encoder. Produces a known-good byte sequence
          that can be verified against objdump.
    """
    fn = MicroopFn(name="_start")
    # What: mov rax, 60 (sys_exit syscall number)
    fn.emit(Microop(MicroopKind.LOAD_IMM,
                     (Operand.reg(RAX), Operand.imm(60))))
    # What: mov rdi, 42 (exit code)
    fn.emit(Microop(MicroopKind.LOAD_IMM,
                     (Operand.reg(RDI), Operand.imm(42))))
    # What: syscall
    fn.emit(Microop(MicroopKind.SYSCALL, ()))
    return fn


def _deserialize_fn(path: str) -> MicroopFn:
    """
    What: Load a MicroopFn from a JSON file.
    Why:  Simple JSON serialization for pipeline integration. The JSON format
          mirrors the MicroopFn dataclass structure.
    """
    with open(path, "r") as f:
        data = json.load(f)

    fn = MicroopFn(name=data.get("name", "unknown"))
    fn.frame_size = data.get("frame_size", 0)

    for mop_data in data.get("microops", []):
        kind = MicroopKind(mop_data["kind"])
        operands = []
        for op_data in mop_data.get("operands", []):
            tag = op_data["tag"]
            val = op_data["value"]
            if tag == "reg":
                cls = RegClass(val["cls"])
                idx = val["idx"]
                operands.append(Operand.reg(PhysReg(cls, idx)))
            elif tag == "imm":
                operands.append(Operand.imm(val))
            elif tag == "label":
                operands.append(Operand.label(val))
            elif tag == "fn":
                operands.append(Operand.fn_ref(val))
            elif tag == "mem":
                base_cls = RegClass(val["base_cls"])
                base_idx = val["base_idx"]
                offset = val["offset"]
                operands.append(Operand.mem(
                    PhysReg(base_cls, base_idx), offset))
            elif tag == "cond":
                operands.append(Operand.cond(val))
            elif tag == "data":
                operands.append(Operand.data_ref(val))
            else:
                raise ValueError(f"Unknown operand tag: {tag}")

        comment = mop_data.get("comment", "")
        fn.emit(Microop(kind, tuple(operands), comment))

    return fn


def main() -> None:
    """What: CLI entry point. Why: Parses args, encodes, writes output."""
    parser = argparse.ArgumentParser(
        description="UBELoER x86-64 instruction encoder")
    parser.add_argument("input", nargs="?",
                        help="Path to microop_fn.json")
    parser.add_argument("--output", "-o", default="text_bytes.bin",
                        help="Output path for .text bytes (default: text_bytes.bin)")
    parser.add_argument("--exit42", action="store_true",
                        help="Emit hardcoded 'exit 42' program for smoke test")
    parser.add_argument("--hex", action="store_true",
                        help="Print hex dump to stdout instead of writing binary")
    args = parser.parse_args()

    if args.exit42:
        fn = _build_exit42_fn()
    elif args.input:
        fn = _deserialize_fn(args.input)
    else:
        parser.error("Either provide an input JSON file or use --exit42")
        return

    text_bytes, relocations = encode_fn(fn)

    if args.hex:
        # What: Print hex dump for inspection.
        print(f"Function: {fn.name}")
        print(f"Size: {len(text_bytes)} bytes")
        print(f"Relocations: {len(relocations)}")
        hex_str = " ".join(f"{b:02x}" for b in text_bytes)
        print(f"Bytes: {hex_str}")
        for r in relocations:
            print(f"  Reloc: offset={r.offset} kind={r.kind.name} "
                  f"symbol={r.symbol} addend={r.addend}")
    else:
        output_path = args.output
        with open(output_path, "wb") as f:
            f.write(text_bytes)
        print(f"Wrote {len(text_bytes)} bytes to {output_path}")
        if relocations:
            print(f"{len(relocations)} relocation(s) require linker resolution")


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/__main__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# version: 0.1.0

# [UBELoER] — File Metadata
# Author:     eta235
# Project:    UBELoER — self-hosting native x86-64/ELF compiler for Sigil
# Version:    1.0.0
# Updated:    2026-07-25
# Status:     active
# Role:       Python stage-0 / tooling
# Stability:  stable
# ErrorModel: TODO — refuse-loudly vs propagate; state it explicitly
# Depends:    see 'Depends on' in the top docstring
# Exposes:    see 'Owns' in the top docstring
# Lines:      162
