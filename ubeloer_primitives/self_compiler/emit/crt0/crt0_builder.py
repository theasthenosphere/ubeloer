"""
UBELoER v4.0.0 Phase 2.20 -- CRT0 Builder
==========================================
What: Assembles start.s into a relocatable .o file and provides symbol
      metadata for the linker. Stage 0 implementation shells out to the
      system GNU assembler (/usr/bin/as); future passes will replace this
      with direct machine code emission via Pass 2.17's encoder.
Why:  Native UBELoER binaries need a _start entry point. The CRT0 object
      file provides that entry point plus the argc/argv/envp globals.
      The builder is the programmatic interface that the rest of the
      pipeline (ELF writer, linker, bootstrap) calls to obtain the
      assembled CRT0 object.

Interface contracts:
    Pass 2.16 (ELF writer):
        build_crt0_object() returns raw bytes of a relocatable ELF64 .o.
        The ELF writer must set e_entry to _start's resolved address when
        linking the final executable.

    Pass 2.17 (x86-64 encoder):
        Future replacement: encode _start's instructions directly via
        encode_microop() instead of shelling out to `as`. The assembly
        source serves as the specification for that future encoder path.

    Pass 2.18 (linker):
        The linker must resolve relocations in crt0.o (RIP-relative
        references to __ubeloer_argc, __ubeloer_argv, __ubeloer_envp,
        and calls to __ubeloer_runtime_init and main).

    Pass 2.19 (runtime):
        __ubeloer_runtime_init is an undefined symbol in crt0.o that the
        runtime must provide. Similarly, main is undefined and must be
        provided by the user program.

Owns: build_crt0_object, crt0_symbols, crt0_defined_symbols, crt0_undefined_symbols, link_with_crt0
Depends on: __future__, os, subprocess, tempfile, pathlib, typing
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# What: Path to the start.s assembly source, co-located with this module.
# Why:  The builder needs to find start.s regardless of working directory.
_THIS_DIR = Path(__file__).resolve().parent
_START_S = _THIS_DIR / "start.s"

# What: System assembler path. Stage 0 oracle for assembly.
# Why:  Pass 2.20 shells out to `as` because we don't yet have a complete
#       machine code emitter for the full _start sequence (RIP-relative
#       addressing, BSS section directives). Pass 2.17 will eventually
#       replace this.
_SYSTEM_AS = "/usr/bin/as"


# =============================================================================
# SECTION 1 -- CRT0 Object Builder
# =============================================================================

def build_crt0_object(
    output_path: Optional[str] = None,
    assembler: str = _SYSTEM_AS,
) -> bytes:
    """
    What: Assemble start.s into a relocatable ELF64 .o and return its bytes.
    Why:  The pipeline needs crt0.o bytes to link into final executables.
          If output_path is provided, the .o is also written to that path.

    Args:
        output_path: Optional filesystem path to write the .o file.
        assembler:   Path to the GNU assembler binary.

    Returns:
        Raw bytes of the assembled ELF64 relocatable object file.

    Raises:
        FileNotFoundError: If start.s or the assembler is missing.
        RuntimeError: If assembly fails.
    """
    # What: Validate prerequisites.
    # Why:  Fail fast with clear messages rather than cryptic subprocess errors.
    if not _START_S.exists():
        raise FileNotFoundError(
            f"CRT0 assembly source not found: {_START_S}"
        )
    if not os.path.isfile(assembler):
        raise FileNotFoundError(
            f"System assembler not found: {assembler}. "
            f"Install binutils: apt install binutils"
        )

    # What: Assemble to a temporary .o file, then read the bytes.
    # Why:  `as` writes to a file; we need bytes for the pipeline.
    #       Using a tempdir ensures cleanup on all exit paths.
    with tempfile.TemporaryDirectory(prefix="ubeloer_crt0_") as tmpdir:
        tmp_obj = os.path.join(tmpdir, "crt0.o")

        # What: Invoke GNU assembler with --64 for x86-64 output.
        # Why:  Produces a relocatable ELF64 .o with correct relocations
        #       for RIP-relative addressing and external symbol references.
        cmd = [
            assembler,
            "--64",                    # What: Force 64-bit output mode.
            "-o", tmp_obj,             # What: Output object file path.
            str(_START_S),             # What: Input assembly source.
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"CRT0 assembly failed (exit {result.returncode}):\n"
                f"  command: {' '.join(cmd)}\n"
                f"  stderr: {result.stderr.strip()}"
            )

        # What: Read the assembled object bytes.
        with open(tmp_obj, "rb") as f:
            obj_bytes = f.read()

    # What: Optionally persist the .o to a caller-specified path.
    # Why:  Build systems may want the .o on disk for caching or inspection.
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(obj_bytes)

    return obj_bytes


def crt0_symbols() -> List[str]:
    """
    What: Return the list of symbol names that CRT0 defines or references.
    Why:  The linker needs to know which symbols come from crt0.o:
          - _start: defined, global, the ELF entry point
          - __ubeloer_runtime_init: undefined, must be provided by runtime
          - main: undefined, must be provided by user program
          - __ubeloer_argc: defined, global, BSS
          - __ubeloer_argv: defined, global, BSS
          - __ubeloer_envp: defined, global, BSS

    Returns:
        List of symbol name strings.
    """
    return [
        "_start",
        "__ubeloer_runtime_init",
        "main",
        "__ubeloer_argc",
        "__ubeloer_argv",
        "__ubeloer_envp",
    ]


def crt0_defined_symbols() -> List[str]:
    """
    What: Return only the symbols that crt0.o DEFINES (not references).
    Why:  The linker needs to distinguish defined vs undefined symbols
          when resolving cross-object references.
    """
    return [
        "_start",
        "__ubeloer_argc",
        "__ubeloer_argv",
        "__ubeloer_envp",
    ]


def crt0_undefined_symbols() -> List[str]:
    """
    What: Return the symbols that crt0.o references but does NOT define.
    Why:  These must be provided by other object files (runtime, user code).
    """
    return [
        "__ubeloer_runtime_init",
        "main",
    ]


# =============================================================================
# SECTION 2 -- Linking Helper
# =============================================================================

def link_with_crt0(
    main_obj_path: str,
    runtime_obj_path: Optional[str] = None,
    output_path: str = "a.out",
    linker: str = "/usr/bin/ld",
    entry: str = "_start",
    extra_objs: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """
    What: Link crt0.o + main.o + runtime.o into a static executable.
    Why:  Convenience function for the bootstrap pipeline. Assembles CRT0,
          then invokes ld to produce a static ELF64 executable.

    Args:
        main_obj_path:    Path to the user program's .o file.
        runtime_obj_path: Path to the runtime .o (provides __ubeloer_runtime_init).
                          If None, a minimal stub is generated.
        output_path:      Path for the output executable.
        linker:           Path to the system linker.
        entry:            Entry point symbol name.
        extra_objs:       Additional .o files to link.

    Returns:
        (success: bool, detail: str)
    """
    if not os.path.isfile(linker):
        return (False, f"Linker not found: {linker}")

    with tempfile.TemporaryDirectory(prefix="ubeloer_link_") as tmpdir:
        # What: Assemble CRT0.
        crt0_path = os.path.join(tmpdir, "crt0.o")
        try:
            build_crt0_object(output_path=crt0_path)
        except (FileNotFoundError, RuntimeError) as e:
            return (False, f"CRT0 assembly failed: {e}")

        # What: If no runtime .o is provided, generate a minimal stub.
        # Why:  __ubeloer_runtime_init must be defined or ld will fail with
        #       undefined symbol. A no-op stub (just ret) is sufficient for
        #       simple programs that don't need heap or panic handlers.
        if runtime_obj_path is None:
            runtime_obj_path = os.path.join(tmpdir, "runtime_stub.o")
            _build_runtime_stub(runtime_obj_path)

        # What: Build the ld command.
        obj_files = [crt0_path, str(main_obj_path)]
        if runtime_obj_path:
            obj_files.append(str(runtime_obj_path))
        if extra_objs:
            obj_files.extend(extra_objs)

        cmd = [
            linker,
            "--static",                # What: Fully static link (no libc).
            "-e", entry,               # What: Entry point symbol.
            "-o", output_path,         # What: Output executable path.
        ] + obj_files

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            return (False, f"Link failed (exit {result.returncode}): {result.stderr.strip()}")

    return (True, f"Linked executable: {output_path}")


def _build_runtime_stub(output_path: str) -> None:
    """
    What: Generate a minimal __ubeloer_runtime_init that just returns.
    Why:  Simple programs that don't need heap or panic handlers still need
          the symbol defined. This no-op stub satisfies the linker.
    """
    stub_asm = (
        '    .section .text\n'
        '    .global __ubeloer_runtime_init\n'
        '    .type __ubeloer_runtime_init, @function\n'
        '__ubeloer_runtime_init:\n'
        '    ret\n'
        '    .size __ubeloer_runtime_init, .-__ubeloer_runtime_init\n'
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".s", delete=False, prefix="ubeloer_rtstub_"
    ) as f:
        f.write(stub_asm)
        stub_s = f.name

    try:
        result = subprocess.run(
            [_SYSTEM_AS, "--64", "-o", output_path, stub_s],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Runtime stub assembly failed: {result.stderr.strip()}"
            )
    finally:
        os.unlink(stub_s)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/crt0/crt0_builder.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.20 (CRT0 / entry point)
# exports: build_crt0_object, crt0_symbols, crt0_defined_symbols,
#          crt0_undefined_symbols, link_with_crt0
# contract-2.16: _start symbol must be STB_GLOBAL STT_FUNC; e_entry = _start addr
# contract-2.17: future replacement for `as` via encode_microop()
# contract-2.18: linker resolves crt0.o relocations (RIP-relative globals, calls)
# contract-2.19: runtime provides __ubeloer_runtime_init; no-op stub as fallback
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
# Lines:      309
