"""
UBELoER v4.0.0 Phase 2.18 -- Static Linker CLI
================================================
What: Command-line interface for the static linker, mimicking `ld` invocation
      syntax for familiarity.
Why:  Enables standalone invocation:
        python3 -m self_compiler.emit.linker -o output crt0.o runtime.o main.o

Usage:
    python3 -m ubeloer_primitives.self_compiler.emit.linker \\
        -o output.elf \\
        -e _start \\
        crt0.o runtime.o syscall_stubs.o main.o

Owns: main
Depends on: __future__, argparse, sys, os
"""

from __future__ import annotations

import argparse
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)


def main() -> int:
    """
    What: Parse CLI arguments and invoke the linker.
    Why:  Entry point for `python3 -m ... linker` invocation.
    """
    parser = argparse.ArgumentParser(
        prog="ubeloer-ld",
        description="UBELoER static linker for ELF64 x86-64 binaries",
    )
    parser.add_argument(
        "objects",
        nargs="+",
        metavar="FILE.o",
        help="Input relocatable .o files to link",
    )
    parser.add_argument(
        "-o", "--output",
        default="a.out",
        help="Output executable path (default: a.out)",
    )
    parser.add_argument(
        "-e", "--entry",
        default="_start",
        help="Entry point symbol name (default: _start)",
    )
    parser.add_argument(
        "--base",
        type=lambda x: int(x, 0),
        default=0x400000,
        help="Base virtual address (default: 0x400000)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print diagnostic information during linking",
    )

    args = parser.parse_args()

    # What: Validate input files exist.
    for path in args.objects:
        if not os.path.isfile(path):
            print(f"ubeloer-ld: error: no such file: '{path}'", file=sys.stderr)
            return 1

    # What: Import and invoke the linker.
    from .linker import link
    from .symbol_resolver import LinkError

    try:
        if args.verbose:
            print(f"ubeloer-ld: linking {len(args.objects)} object(s)", file=sys.stderr)
            for p in args.objects:
                print(f"  input: {p}", file=sys.stderr)
            print(f"  output: {args.output}", file=sys.stderr)
            print(f"  entry: {args.entry}", file=sys.stderr)
            print(f"  base: {args.base:#x}", file=sys.stderr)

        link(
            input_objects=args.objects,
            output_path=args.output,
            entry_symbol=args.entry,
            base_vaddr=args.base,
        )

        if args.verbose:
            print(f"ubeloer-ld: linked -> {args.output}", file=sys.stderr)
        return 0

    except LinkError as e:
        print(f"ubeloer-ld: link error: {e}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as e:
        print(f"ubeloer-ld: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/__main__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: main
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
# Lines:      120
