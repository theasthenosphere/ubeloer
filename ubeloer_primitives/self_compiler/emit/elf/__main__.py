"""
UBELoER v4.0.0 Phase 2.16 -- ELF64 Writer CLI
================================================
What: Command-line driver for converting a MicroopCrate JSON file to an
      ELF64 binary.
Why:  Pass 2.21 integration needs a CLI entry point. Also useful for
      manual testing during development.

Usage:
    python3 -m self_compiler.emit.elf <microop_crate.json> --output stage1.elf
    python3 -m self_compiler.emit.elf <microop_crate.json> --output stage1.o --relocatable
    python3 -m self_compiler.emit.elf --help

Owns: main
Depends on: __future__, argparse, json, os, sys, base64, ubeloer_primitives
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# What: Ensure the self_compiler package is importable.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)


def _load_crate_from_json(path: str):
    """
    What: Deserialize a MicroopCrate from a JSON file.
    Why:  The MicroopCrate can be serialized to JSON for inter-pass
          communication. This reconstructs the Python objects.

    JSON schema (expected):
    {
        "name": "crate_name",
        "target": "x86_64-linux",
        "version": "0.1.0",
        "modules": [
            {
                "name": "module_name",
                "functions": [
                    {
                        "name": "fn_name",
                        "machine_code": "base64-encoded bytes or hex string",
                        "microops": [...],
                        "frame_size": 0
                    }
                ],
                "data_segment": { "data": "hex-encoded bytes", "entries": [] },
                "relocations": [...]
            }
        ]
    }
    """
    import base64

    from ubeloer_primitives.self_compiler.mom.microop import (
        MicroopCrate, MicroopModule, MicroopFn, DataSegment, Relocation, Target,
    )

    with open(path, 'r') as f:
        raw = json.load(f)

    modules = []
    for mod_data in raw.get("modules", []):
        functions = []
        for fn_data in mod_data.get("functions", []):
            fn = MicroopFn(
                name=fn_data.get("name", ""),
                frame_size=fn_data.get("frame_size", 0),
            )
            # What: Restore pre-encoded machine code if present.
            mc = fn_data.get("machine_code")
            if mc is not None:
                if isinstance(mc, str):
                    try:
                        fn.machine_code = base64.b64decode(mc)  # type: ignore[attr-defined]
                    except Exception:
                        fn.machine_code = bytes.fromhex(mc)  # type: ignore[attr-defined]
                elif isinstance(mc, list):
                    fn.machine_code = bytes(mc)  # type: ignore[attr-defined]
            functions.append(fn)

        # What: Reconstruct DataSegment.
        ds_data = mod_data.get("data_segment", {})
        ds_bytes = b""
        ds_raw = ds_data.get("data")
        if ds_raw:
            if isinstance(ds_raw, str):
                ds_bytes = bytes.fromhex(ds_raw)
            elif isinstance(ds_raw, list):
                ds_bytes = bytes(ds_raw)
        ds_entries = [tuple(e) for e in ds_data.get("entries", [])]
        data_seg = DataSegment(data=ds_bytes, entries=ds_entries)

        # What: Reconstruct Relocations.
        relocs = []
        for r in mod_data.get("relocations", []):
            relocs.append(Relocation(
                microop_fn_idx=r.get("microop_fn_idx", 0),
                microop_idx=r.get("microop_idx", 0),
                operand_idx=r.get("operand_idx", 0),
                target_fn_name=r.get("target_fn_name", ""),
                kind=r.get("kind", "fn_addr"),
            ))

        modules.append(MicroopModule(
            name=mod_data.get("name", ""),
            functions=functions,
            data_segment=data_seg,
            relocations=relocs,
        ))

    # What: Resolve target enum.
    target_str = raw.get("target", "x86_64-linux")
    target = Target.X86_64Linux
    for t in Target:
        if t.value == target_str:
            target = t
            break

    return MicroopCrate(
        name=raw.get("name", ""),
        modules=modules,
        target=target,
        version=raw.get("version", "0.1.0"),
    )


def main() -> int:
    """
    What: CLI entry point for the ELF writer.
    Why:  Parses arguments, loads the MicroopCrate, and emits the ELF binary.
    """
    parser = argparse.ArgumentParser(
        prog="self_compiler.emit.elf",
        description="Convert a MicroopCrate JSON to an ELF64 binary.",
    )
    parser.add_argument(
        "input",
        help="Path to the MicroopCrate JSON file.",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output ELF file path.",
    )
    parser.add_argument(
        "--relocatable", "-r",
        action="store_true",
        default=False,
        help="Emit a relocatable .o file instead of an executable.",
    )
    parser.add_argument(
        "--entry", "-e",
        default="_start",
        help="Entry point function name (default: _start). Ignored for --relocatable.",
    )
    args = parser.parse_args()

    # What: Load the MicroopCrate from JSON.
    if not os.path.isfile(args.input):
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1

    crate = _load_crate_from_json(args.input)

    # What: Emit the ELF binary.
    from .crate_to_elf import crate_to_elf_relocatable, crate_to_elf_executable

    if args.relocatable:
        elf_bytes = crate_to_elf_relocatable(crate)
    else:
        elf_bytes = crate_to_elf_executable(crate, entry=args.entry)

    # What: Write to output file.
    with open(args.output, 'wb') as f:
        f.write(elf_bytes)

    print(f"wrote {len(elf_bytes)} bytes to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/__main__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: main()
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
# Lines:      201
