"""
UBELoER v4.0.0 Phase 2.21 -- Native Stage 1 CLI Driver
========================================================
What: Command-line interface for building the native Stage 1 ELF binary.
Why:  Provides a clean entry point for the operator or CI to build the
      Stage 1 binary without writing Python. Wraps build_native_stage1()
      with argument parsing and progress output.

Usage:
    python3 -m self_compiler.bootstrap.native_stage1 --output stage1.elf
    python3 -m self_compiler.bootstrap.native_stage1 --source sample.ub --output stage1.elf
    python3 -m self_compiler.bootstrap.native_stage1 --output stage1.elf --verbose

Owns: main
Depends on: __future__, argparse, os, sys, pathlib, ubeloer_primitives
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# What: Set up import paths.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BOOTSTRAP_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_BOOTSTRAP_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.bootstrap.native_stage1.builder import (
    build_native_stage1,
)


# =============================================================================
# SECTION 1 -- CLI Entry Point
# =============================================================================

def main() -> None:
    """
    What: Parse CLI arguments and invoke the native Stage 1 builder.
    Why:  Single command to build the first real native UBELoER binary.
    """
    parser = argparse.ArgumentParser(
        description="UBELoER Native Stage 1 Builder (Phase 2.21)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Build from the bundled sample_compiler.ub:\n"
            "  python3 -m self_compiler.bootstrap.native_stage1 --output stage1.elf\n"
            "\n"
            "  # Build from custom .ub source:\n"
            "  python3 -m self_compiler.bootstrap.native_stage1 "
            "--source my_compiler.ub --output my.elf\n"
        ),
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output path for the native ELF executable.",
    )
    parser.add_argument(
        "--source", "-s",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "UBELoER .ub source file(s) to compile. "
            "If omitted, uses the bundled sample_compiler.ub."
        ),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=True,
        help="Print progress output (default: on).",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output.",
    )

    args = parser.parse_args()
    verbose = not args.quiet

    # What: Determine source files.
    if args.source:
        source_files = [Path(s) for s in args.source]
        # What: Validate source files exist.
        for sf in source_files:
            if not sf.exists():
                print(f"Error: source file not found: {sf}", file=sys.stderr)
                sys.exit(1)
    else:
        # What: Use the bundled sample_compiler.ub.
        default_source = Path(_THIS_DIR) / "sample_compiler.ub"
        if not default_source.exists():
            print(
                f"Error: default source not found: {default_source}",
                file=sys.stderr,
            )
            sys.exit(1)
        source_files = [default_source]

    # What: Banner.
    if verbose:
        print("=" * 60)
        print("UBELoER Native Stage 1 Builder (Phase 2.21)")
        print("=" * 60)
        print(f"Sources: {len(source_files)} file(s)")
        for sf in source_files:
            print(f"  - {sf}")
        print(f"Output:  {args.output}")
        print("=" * 60)
        print()

    # What: Build.
    result = build_native_stage1(
        ub_source_files=source_files,
        output_path=args.output,
        verbose=verbose,
    )

    # What: Report.
    if verbose:
        print()
        print("=" * 60)
        print(result.summary())
        print("=" * 60)

    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/bootstrap/native_stage1/__main__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.21 (native Stage 1 integration)
# exports: main (CLI entry point)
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
# Lines:      149
