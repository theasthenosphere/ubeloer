"""
UBELoER v4.0.0 Phase 2.22 -- Bootstrap Closure Attempt Driver
================================================================
What: Orchestrates the full Stage 1 build from the self-compiler source,
      then attempts to produce Stage 2 by running Stage 1 on itself.
Why:  This is the reproducible entry point for bootstrap closure attempts.
      Run it after each fix pass to measure progress toward bit-identity.

Usage:
    python3 -m self_compiler.bootstrap.native_stage2.closure_driver

Output:
    Prints a structured report of which pipeline stages passed/failed,
    with specific bug references for each failure.

Owns: FileDiagnostic, run_closure_attempt, main
Depends on: __future__, glob, os, sys, time, dataclasses, pathlib, typing, ubeloer_primitives, subprocess
"""

from __future__ import annotations

import glob
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# What: Set up import paths for sibling packages.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BOOTSTRAP_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_BOOTSTRAP_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.bootstrap.native_stage1.builder import (
    build_native_stage1,
    BuildResult,
    _compile_ub_source,
    collect_cross_file_context,
)
from ubeloer_primitives.self_compiler.mom.adapter import (
    lower_bytecode_to_microops,
    MomError,
)
from ubeloer_primitives.self_compiler.mom.microop import Target


# =============================================================================
# SECTION 1 -- Inventory
# =============================================================================

def _discover_self_compiler_sources() -> List[Path]:
    """
    What: Find all .ub files that constitute the self-compiler.
    Why:  The full self-compiler = lexer + parser + mir + codegen + mom modules.
          Emit and bootstrap .ub files are support, not the compiler itself.
    """
    base = Path(_SELF_COMPILER_DIR)
    patterns = [
        "lexer/*.ub",
        "parser/*.ub",
        "mir/*.ub",
        "codegen/*.ub",
        "mom/*.ub",
    ]
    files = []
    for pattern in patterns:
        files.extend(sorted(base.glob(pattern)))
    return files


def _discover_stdlib_sources() -> List[Path]:
    """
    What: Find stdlib .ub files to include in the Stage 1 build.
    Why:  Pass 2.23b2 -- the lexer calls HashMap::new, Vec::new, insert, push,
          etc. Without real implementations, these resolve to noop stubs.
          Including stdlib sources provides real compiled functions for any
          that the parser can handle. Functions the parser cannot produce
          (due to complex generics/match/trait bounds) still fall back to stubs.
    """
    stdlib_base = Path(_PRIMITIVES_DIR) / "stdlib"
    stdlib_files = [
        # What: collections/hashmap.ub is DELIBERATELY EXCLUDED from the self-compiler
        #       Stage-1 build (R86 root-cause fix). It defines (a) `struct HashMap`
        #       (the ONLY definition anywhere) and (b) HashMap::new ->
        #       HashMap{ buckets: Vec::new(), len: 0, capacity: 0 }. Compiling it has
        #       two fatal effects on the SELF-COMPILER:
        #         (1) the compiler then KNOWS HashMap as a 24-byte by-value struct, so
        #             it lowers `HashMap::new()` with the struct-return (sret) ABI --
        #             but the runtime intrinsic __ubeloer_hashmap_new returns a *pointer*
        #             in rax. By-value vs pointer-return mismatch -> the map the rest of
        #             the compiler sees is malformed; combined with the from-source
        #             0-capacity bucket store, the q335 smart-dispatch discriminant
        #             (buckets_vec.len==cap>=256) rejects it, so every compiler-internal
        #             HashMap (name_to_local, fn_registry, type_registry, struct_fields,
        #             build_primitive_type_map, regalloc maps) is dead -> fn bodies are
        #             dropped (trivial mis-compiles to exit 0) or NULL-deref SIGSEGVs;
        #         (2) once HashMap::new is DEFINED in program.o, exclude_syms
        #             (builder.py:6379) drops it from the intrinsic-routing stub set, so
        #             __ubeloer_hashmap_new (the correct 256-bucket constructor) becomes
        #             DEAD with zero callers.
        #       The KNOWN-GOOD canon (8ed25db_WORKING.elf) compiled from a bundle with
        #       NO HashMap source: HashMap::new/insert/get/remove/contains_key were all
        #       UNRESOLVED and routed to their runtime intrinsics (__ubeloer_hashmap_new
        #       has 7 refs + 1 live incoming jmp there). Excluding the source here
        #       reproduces that known-good linking topology at the build boundary.
        #       The .ub source is NOT deleted -- it still serves user programs that want
        #       a real from-source HashMap; only the SELF-COMPILER build skips it.
        # stdlib_base / "collections" / "hashmap.ub",   # EXCLUDED -- see above.
        stdlib_base / "collections" / "vec.ub",
        stdlib_base / "collections" / "hashset.ub",
        stdlib_base / "collections" / "btreemap.ub",
        stdlib_base / "option.ub",
        stdlib_base / "result.ub",
        # What: boxed/boxed.ub is EXCLUDED (R86b root-cause). Why: like hashmap.ub it
        #       defines `struct Box<T>` + Box::new with a by-value struct-return ABI
        #       that mismatches the __ubeloer_box_* pointer-return intrinsics, AND its
        #       derived `impl<T: Clone> Clone for Box<T>` is the same type-erased
        #       recurse-into-Self::clone trap. Compiling it makes the self-compiler's
        #       internal Box-shaped values malformed -> EVERY fn body is dropped
        #       (trivial mis-compiles to exit 0). VERIFIED 2026-06-22: building with
        #       boxed.ub present -> trivial exits 0; without it -> trivial exits 7.
        # stdlib_base / "boxed" / "boxed.ub",            # EXCLUDED -- see above.
        # What: Pass 2.24d -- variant constructor functions (Ok, Err, Some, None).
        # Why:  The codegen emits CALL to these as unresolved extern symbols.
        #       Without real implementations, they resolve to noop stubs returning 0
        #       (NULL), causing segfaults when callers dereference the return value
        #       to read the enum discriminant tag.
        stdlib_base / "variant_constructors.ub",
        # What: str_ops.ub is EXCLUDED (R86b root-cause). Why: compiling it SIGSEGVs the
        #       freshly-built canon on the first input (trivial). Its from-source len/
        #       as_bytes &str fat-pointer struct handling conflicts with the canon's
        #       intrinsic str layout; the KNOWN-GOOD 8ed25db canon was built from a disk
        #       tree where NO stdlib .ub existed (untracked) so str_ops routed to its
        #       runtime intrinsic. c9917ba began tracking these files on disk, which
        #       silently pulled str_ops + boxed into the build and re-opened the V1 wall.
        #       VERIFIED 2026-06-22: building with str_ops.ub present -> canon segfaults
        #       compiling trivial; without it -> trivial exits 7.
        # stdlib_base / "str_ops.ub",                    # EXCLUDED -- see above.
    ]
    return [f for f in stdlib_files if f.exists()]


def _discover_runtime_sources() -> List[Path]:
    """
    What: Find runtime .ub files to include in build.
    Why:  Pass 2.24b -- runtime .ub files (alloc.ub, mem.ub) are NOT included
          because static mut globals don't compile correctly to native code
          (they become local vars discarded on return). The allocator, memcpy,
          and free are provided as ASSEMBLY functions in runtime_init.o instead.
          Only syscalls.ub is included because it provides wrapper functions
          (mmap, write, etc.) that other compiled .ub code references.
    """
    runtime_base = Path(_SELF_COMPILER_DIR) / "emit" / "runtime"
    runtime_files = [
        runtime_base / "syscalls.ub",
        # alloc.ub -- EXCLUDED: static mut globals broken in native path.
        #             Real alloc provided by assembly in runtime_init.o.
        # mem.ub   -- EXCLUDED: memcpy provided by assembly in runtime_init.o.
    ]
    return [f for f in runtime_files if f.exists()]


def _discover_emit_sources() -> List[Path]:
    """
    What: Find emit .ub files (encoder + ELF writer) to include in build.
    Why:  Pass 2.24k -- the x86 encoder (encoder.ub) and ELF writer
          (crate_to_elf.ub) are now included in the Stage 1 binary so it can
          emit real ELF output. These were ported from Python in Pass 2.24e/f.
          Dependencies: instructions.ub, modrm.ub, rex.ub (x86 encoding),
          elf_types.ub, section_builder.ub, writer.ub (ELF structure).
    """
    emit_base = Path(_SELF_COMPILER_DIR) / "emit"
    emit_files = [
        # What: x86-64 instruction encoding (low-level byte emitters).
        emit_base / "x86_64" / "rex.ub",
        emit_base / "x86_64" / "modrm.ub",
        emit_base / "x86_64" / "instructions.ub",
        emit_base / "x86_64" / "encoder.ub",
        # What: ELF64 structure types and section builders.
        emit_base / "elf" / "elf_types.ub",
        emit_base / "elf" / "section_builder.ub",
        emit_base / "elf" / "writer.ub",
        emit_base / "elf" / "crate_to_elf.ub",
    ]
    return [f for f in emit_files if f.exists()]


# =============================================================================
# SECTION 2 -- Per-File Diagnostics
# =============================================================================

@dataclass
class FileDiagnostic:
    """
    What: Diagnostic result for a single .ub file through the pipeline.
    Why:  Tracks exactly where each file passes/fails so the closure report
          can be specific about which bugs block which files.
    """
    path: Path
    name: str
    stage0_ok: bool = False
    stage0_fn_count: int = 0
    stage0_error: str = ""
    mom_ok: bool = False
    mom_fn_count: int = 0
    mom_microop_count: int = 0
    mom_error: str = ""
    # What: Extension opcodes used by this file.
    ext_opcodes: List[str] = field(default_factory=list)


def _diagnose_file(path: Path,
                   cross_file_struct_fields: Optional[Dict] = None,
                   cross_file_fn_signatures: Optional[Dict] = None,
                   cross_file_const_values: Optional[Dict] = None,
                   cross_file_enum_variants: Optional[Dict] = None) -> FileDiagnostic:
    """
    What: Run Stage 0 compile + MOM lowering on a single file.
    Why:  Identifies exactly where each file fails in the pipeline.
          Pass 2.24q70 -- accepts cross-file context so diagnostic compilation
          uses the same Phase 0.5 data as the main build. Without this, 85 of
          129 q68 errors were spurious (from compiling files in isolation).
    """
    diag = FileDiagnostic(path=path, name=path.name)

    # What: Stage 0 compile with cross-file context.
    try:
        source = path.read_text(encoding="utf-8")
        bc = _compile_ub_source(source, path.name,
                                cross_file_struct_fields=cross_file_struct_fields,
                                cross_file_fn_signatures=cross_file_fn_signatures,
                                cross_file_const_values=cross_file_const_values,
                                cross_file_enum_variants=cross_file_enum_variants)
        diag.stage0_ok = True
        diag.stage0_fn_count = sum(len(m.functions) for m in bc.modules)
    except Exception as e:
        diag.stage0_error = str(e)[:200]
        return diag

    if diag.stage0_fn_count == 0:
        diag.mom_ok = True  # What: No functions to lower.
        return diag

    # What: Check for extension opcodes.
    from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode
    for m in bc.modules:
        for fn in m.functions:
            for instr in fn.instructions:
                if instr.opcode.value >= 0x100:
                    diag.ext_opcodes.append(instr.opcode.name)

    # What: MOM lowering.
    try:
        mc = lower_bytecode_to_microops(bc, Target.X86_64Linux)
        diag.mom_ok = True
        diag.mom_fn_count = mc.total_functions()
        diag.mom_microop_count = mc.total_microops()
    except Exception as e:
        diag.mom_error = str(e)[:200]

    return diag


# =============================================================================
# SECTION 3 -- Closure Attempt
# =============================================================================

def run_closure_attempt(verbose: bool = True) -> None:
    """
    What: Run the full bootstrap closure attempt and print structured results.
    Why:  Single command to measure current progress toward Stage 2.
    """
    t_start = time.monotonic()

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    _log("=" * 70)
    _log("UBELoER Bootstrap Closure Attempt")
    _log("=" * 70)

    # What: Step 1 -- Discover .ub files.
    all_files = _discover_self_compiler_sources()
    _log(f"\nStep 1: Inventory -- {len(all_files)} .ub files discovered")

    # What: Step 1.5 -- Collect cross-file context for diagnostics.
    # Why:  Pass 2.24q70 -- diagnostic compilation must use the same Phase 0.5
    #       cross-file context as the main build to avoid 85 spurious q68 errors.
    _log("\nStep 1.5: Collecting cross-file context for diagnostics...")
    diag_struct_fields, diag_fn_sigs, diag_const_vals, diag_enum_variants = \
        collect_cross_file_context(all_files)
    _log(f"  Registered {len(diag_struct_fields)} structs, "
         f"{len(diag_fn_sigs)} fn sigs, {len(diag_const_vals)} consts, "
         f"{len(diag_enum_variants)} enums")

    # What: Step 2 -- Per-file diagnostics.
    _log("\nStep 2: Per-file diagnostics")
    diagnostics: List[FileDiagnostic] = []
    for f in all_files:
        diag = _diagnose_file(f,
                              cross_file_struct_fields=diag_struct_fields,
                              cross_file_fn_signatures=diag_fn_sigs,
                              cross_file_const_values=diag_const_vals,
                              cross_file_enum_variants=diag_enum_variants)
        diagnostics.append(diag)
        status = "OK" if diag.mom_ok else ("SKIP" if diag.stage0_fn_count == 0 and diag.mom_ok else "FAIL")
        ext_str = f" [ext: {', '.join(set(diag.ext_opcodes))}]" if diag.ext_opcodes else ""
        _log(f"  {status:4s} {diag.name:40s} "
             f"s0_fns={diag.stage0_fn_count:3d} "
             f"mom_fns={diag.mom_fn_count:3d} "
             f"mops={diag.mom_microop_count:5d}{ext_str}")

    # What: Step 3 -- Summary stats.
    s0_ok = sum(1 for d in diagnostics if d.stage0_ok)
    mom_ok = sum(1 for d in diagnostics if d.mom_ok)
    total_s0_fns = sum(d.stage0_fn_count for d in diagnostics)
    total_mom_fns = sum(d.mom_fn_count for d in diagnostics)
    total_mops = sum(d.mom_microop_count for d in diagnostics)
    ext_opcodes = set()
    for d in diagnostics:
        ext_opcodes.update(d.ext_opcodes)

    _log(f"\n{'='*70}")
    _log(f"Pipeline Summary:")
    _log(f"  Stage 0 compile:  {s0_ok}/{len(diagnostics)} files, {total_s0_fns} functions")
    _log(f"  MOM lowering:     {mom_ok}/{len(diagnostics)} files, {total_mom_fns} functions, {total_mops} microops")
    _log(f"  Extension ops:    {sorted(ext_opcodes)}")

    # What: Step 4 -- Attempt full build with MOM-passing files.
    # Why:  Include struct-only files (stage0_fn_count == 0) so Phase 0.5
    #       cross-file struct pre-registration sees their definitions. Without
    #       this, struct types defined in files with no functions (e.g.,
    #       codegen/bytecode.ub) never get registered, causing downstream
    #       Vec iteration on their fields to fall through to noop stubs.
    #       Pass 2.24q33: separated struct discovery from code discovery.
    mom_passing_files = [
        d.path for d in diagnostics
        if d.mom_ok and (d.stage0_fn_count > 0 or d.stage0_ok)
    ]
    # What: Add sample_compiler.ub for main() entry point.
    sample_ub = Path(_SELF_COMPILER_DIR) / "bootstrap" / "native_stage1" / "sample_compiler.ub"
    # What: Include stdlib .ub files in the build (Pass 2.24a).
    # Why:  The parser correctly handles generic impl blocks (impl<K: Hash + Eq, V>
    #       HashMap<K, V>) and produces qualified method names (HashMap::new,
    #       Vec::push, etc.) through the full Stage 0 + MOM pipeline. Including
    #       stdlib provides real compiled functions instead of noop stubs for
    #       HashMap, Vec, Option, Result, Box operations used by the self-compiler.
    stdlib_files = _discover_stdlib_sources()
    # What: Include runtime .ub files in the build (Pass 2.24b).
    # Why:  The compiled stdlib (HashMap, Vec) needs a real heap allocator.
    #       alloc.ub provides bump-allocator backed by mmap; syscalls.ub provides
    #       the mmap wrapper; mem.ub provides memcpy for realloc. Without these,
    #       alloc::alloc resolves to a noop stub returning NULL -> segfault on
    #       first HashMap::insert or Vec::push that triggers growth.
    runtime_files = _discover_runtime_sources()
    # What: Include emit .ub files (encoder + ELF writer) in the build (Pass 2.24k).
    # Why:  sample_compiler.ub's emit_elf_via_crate_to_elf calls crate_to_elf_executable
    #       which is compiled from crate_to_elf.ub. That function calls encode_fn from
    #       encoder.ub, which calls emitters from instructions.ub, modrm.ub, rex.ub.
    #       All dependencies must be in the binary for the linker to resolve them.
    emit_files = _discover_emit_sources()
    build_files = mom_passing_files + stdlib_files + runtime_files + emit_files + [sample_ub]

    _log(f"\nStep 3: Build attempt with {len(mom_passing_files)} MOM-passing files "
         f"+ {len(stdlib_files)} stdlib + {len(runtime_files)} runtime "
         f"+ {len(emit_files)} emit files + main()")
    output_path = Path("/tmp/ubeloer_stage1_test/stage1_closure.elf")
    build_result = build_native_stage1(
        ub_source_files=build_files,
        output_path=output_path,
        verbose=verbose,
    )

    _log(f"\n{'='*70}")
    _log(f"Build Result:")
    _log(build_result.summary())

    # What: Step 5 -- If build succeeded, test execution.
    if build_result.success:
        _log(f"\nStep 4: Testing Stage 1 binary execution...")
        import subprocess
        try:
            proc = subprocess.run(
                [str(output_path)],
                capture_output=True,
                timeout=10,
            )
            _log(f"  Exit code: {proc.returncode}")
            if proc.stdout:
                _log(f"  stdout: {proc.stdout[:200]}")
        except Exception as e:
            _log(f"  Execution failed: {e}")

    elapsed = time.monotonic() - t_start
    _log(f"\n{'='*70}")
    _log(f"Total closure attempt time: {elapsed:.2f}s")

    # What: Closure verdict.
    if build_result.success and len(mom_passing_files) == len([
        d for d in diagnostics if d.stage0_fn_count > 0
    ]):
        _log("VERDICT: STAGE 1 BUILD FROM FULL SELF-COMPILER -- SUCCESS")
        _log("Next: Run Stage 1 binary on self-compiler source for Stage 2")
    else:
        blocked = len([d for d in diagnostics if d.stage0_fn_count > 0 and not d.mom_ok])
        _log(f"VERDICT: BLOCKED -- {blocked} files fail MOM, "
             f"{len(build_result.encoder_failures)} encoder failures, "
             f"{len(build_result.errors)} link errors")


# =============================================================================
# SECTION 4 -- CLI Entry Point
# =============================================================================

def main() -> None:
    """What: CLI entry point for closure driver."""
    run_closure_attempt(verbose=True)


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/bootstrap/native_stage2/closure_driver.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.22 (bootstrap closure attempt)
# exports: run_closure_attempt, main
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
# Lines:      435
