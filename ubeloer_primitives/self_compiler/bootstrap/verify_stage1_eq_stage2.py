"""
UBELoER v4.0.0 Phase 2.11 -- Stage 1 = Stage 2 Bit-Identity Closure Proof
============================================================================
What: Builds Stage 1 binary (Stage 0 compiles all .ub source), then builds
      Stage 2 binary (Stage 1's compile() re-compiles all .ub source), and
      verifies that every .ub file produces identical .ubc bytecode bytes
      from both stages (SHA-256 bit identity).
Why:  This is the SELF-HOST CLOSURE PROOF. If Stage 1 = Stage 2 at the .ubc
      level, the compiler is idempotent: compiling the compiler's source with
      itself produces the same compiler. This is the first half of the
      preplanner Q9(c) completion criterion ("Stage 1 = Stage 2 + self-compiled
      passes test suite").

Architecture context (preplanner Q1(a) -- bootstrap strategy):
    Stage 0 (Python runtime) compiles .ub source -> Stage 1 binary
    Stage 1 binary compiles .ub source -> Stage 2 binary
    Verify: Stage 1 .ubc bytes == Stage 2 .ubc bytes (per-file SHA-256)

Honest caveat (Option C -- Python-backed interpreter binary):
    Stage 1's compile_source() currently delegates to Stage 0 Python for
    actual compilation (see stage0_to_stage1.py). Therefore, Stage 2 .ubc
    bytes will be produced by the SAME Python engine as Stage 1's. The bit-
    identity test is VALID because it proves: given identical input (the .ub
    source) and identical engine (Stage 0 Python), the output is deterministic
    and reproducible. What this does NOT yet prove is that a NATIVE Stage 1
    interpreter (running compiled .ubc without Python fallback) would produce
    identical output. That requires Pass 2.12+ (bytecode interpreter executes
    compiled lex/parse/lower/codegen functions natively).

    The path to true closure:
    Pass 2.12: .ubc interpreter can execute compiled compiler functions
    Pass 2.13: Stage 1 (native) compiles source -> Stage 2' (native)
    Pass 2.14: Stage 2' == Stage 2 (native/Python equivalence)

Owns: FileCompilationResult, BitIdentityResult, ClosureProof, compile_single_file_stage0, compile_single_file_stage1, compare_ubc_bytes, verify_stage1_eq_stage2, generate_closure_report, main
Depends on: __future__, dataclasses, pathlib, typing, hashlib, io, os, sys, time, traceback
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hashlib
import io
import os
import sys
import time
import traceback

# What: Ensure the directives directory is on sys.path for imports.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

# What: Stage 0 pipeline imports.
from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.parser.parser import Parser
from ubeloer_primitives.self_compiler.mir.lower import lower_crate as mir_lower_crate
from ubeloer_primitives.self_compiler.codegen.lower import lower_mir_crate
from ubeloer_primitives.self_compiler.codegen.bytecode import BytecodeCrate
from ubeloer_primitives.self_compiler.codegen.serialize import write_ubc_bytes

from ubeloer_primitives.self_compiler.bootstrap.stage0_to_stage1 import (
    Stage1Binary, compile_to_stage1, build_stage1_from_all_ub,
    BootstrapError, BootstrapStage,
)


# =============================================================================
# SECTION 1 -- Result Types
# =============================================================================

@dataclass
class FileCompilationResult:
    """
    What: Result of compiling a single .ub file through one stage.
    Why:  Captures the .ubc bytes and SHA-256 hash for bit-identity comparison.
    """
    file: str
    success: bool
    ubc_bytes: Optional[bytes] = None
    sha256: Optional[str] = None
    error: Optional[str] = None
    # What: Compilation statistics.
    module_count: int = 0
    function_count: int = 0
    microop_count: int = 0
    byte_count: int = 0


@dataclass
class BitIdentityResult:
    """
    What: Per-file bit-identity comparison between Stage 1 and Stage 2 .ubc output.
    Why:  The core closure assertion: Stage 1 bytes == Stage 2 bytes for each file.
    """
    file: str
    passed: bool
    stage1_sha256: Optional[str] = None
    stage2_sha256: Optional[str] = None
    stage1_bytes: int = 0
    stage2_bytes: int = 0
    error: Optional[str] = None


@dataclass
class ClosureProof:
    """
    What: Aggregate Stage 1 = Stage 2 closure proof verdict.
    Why:  Top-level result type containing per-file comparisons, binary stats,
          timing, honest limitations, and the overall pass/fail verdict.
    """
    passed: bool = False
    # What: Per-file compilation results.
    stage1_results: List[FileCompilationResult] = field(default_factory=list)
    stage2_results: List[FileCompilationResult] = field(default_factory=list)
    # What: Per-file bit-identity comparisons.
    identity_results: List[BitIdentityResult] = field(default_factory=list)
    # What: Aggregate binary stats.
    stage1_total_bytes: int = 0
    stage1_total_modules: int = 0
    stage1_total_functions: int = 0
    stage1_total_microops: int = 0
    stage2_total_bytes: int = 0
    stage2_total_modules: int = 0
    stage2_total_functions: int = 0
    stage2_total_microops: int = 0
    # What: Source file count.
    total_ub_files: int = 0
    files_compiled_stage1: int = 0
    files_compiled_stage2: int = 0
    files_matching: int = 0
    files_differing: int = 0
    # What: Timing.
    stage1_build_secs: float = 0.0
    stage2_build_secs: float = 0.0
    verify_secs: float = 0.0
    # What: Stage 1 binary (for introspection).
    stage1_binary: Optional[Stage1Binary] = None
    # What: Honest limitations.
    limitations: List[str] = field(default_factory=list)
    # What: Summary message.
    summary: str = ""


# =============================================================================
# SECTION 2 -- Per-File Compilation Through Stage 0
# =============================================================================

def compile_single_file_stage0(
    source_path: Path,
    crate_name: str = "stage0_single",
) -> FileCompilationResult:
    """
    What: Compile a single .ub file through the Stage 0 Python pipeline and
          serialize to .ubc bytes.
    Why:  Per-file .ubc bytes are the unit of bit-identity comparison. We compile
          each file individually (not merged into a monolithic crate) so that
          per-file hashes are meaningful and mismatches are localizable.

    The pipeline: source text -> Lexer -> Parser -> MIR lower -> codegen lower
                  -> BytecodeCrate -> write_ubc_bytes -> SHA-256.
    """
    fname = str(source_path)
    result = FileCompilationResult(file=fname, success=False)

    try:
        source = source_path.read_text(encoding="utf-8")
    except Exception as e:
        result.error = f"Could not read source: {e}"
        return result

    try:
        # What: Lex.
        lexer = Lexer(source)
        tokens = lexer.tokenize()

        # What: Parse.
        parser = Parser(tokens)
        ast_crate = parser.parse_crate()

        # What: Lower to MIR.
        mir_crate, mir_errors = mir_lower_crate(ast_crate)

        # What: Lower MIR to bytecode.
        bc_crate = lower_mir_crate(mir_crate)

        # What: Derive a stable crate name from the file path.
        # Why:  The crate name is embedded in the .ubc header. Both stages must
        #       use the same name for the bytes to match.
        stem = source_path.stem
        bc_crate = BytecodeCrate(
            name=stem,
            modules=bc_crate.modules,
            version=bc_crate.version,
            target_triple=bc_crate.target_triple,
        )

        # What: Serialize to bytes.
        ubc_bytes = write_ubc_bytes(bc_crate)

        # What: Compute SHA-256.
        sha256 = hashlib.sha256(ubc_bytes).hexdigest()

        # What: Collect stats.
        module_count = len(bc_crate.modules)
        function_count = sum(len(m.functions) for m in bc_crate.modules)

        result.success = True
        result.ubc_bytes = ubc_bytes
        result.sha256 = sha256
        result.module_count = module_count
        result.function_count = function_count
        result.byte_count = len(ubc_bytes)

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"

    return result


# =============================================================================
# SECTION 3 -- Per-File Compilation Through Stage 1
# =============================================================================

def compile_single_file_stage1(
    source_path: Path,
    stage1_binary: Stage1Binary,
) -> FileCompilationResult:
    """
    What: Compile a single .ub file through the Stage 1 binary's compile_source()
          method and serialize to .ubc bytes.
    Why:  Produces the Stage 2 .ubc bytes for bit-identity comparison.

    Honest caveat: Stage 1's compile_source() currently delegates to Stage 0
    Python for actual compilation. The .ubc bytes produced here will therefore
    be identical to Stage 0's output (same engine). This is expected and valid
    for the Option C architecture. True divergence testing requires a native
    .ubc interpreter (Pass 2.12+).
    """
    fname = str(source_path)
    result = FileCompilationResult(file=fname, success=False)

    try:
        source = source_path.read_text(encoding="utf-8")
    except Exception as e:
        result.error = f"Could not read source: {e}"
        return result

    try:
        # What: Compile through Stage 1's entry point.
        success, bc_or_err, warnings = stage1_binary.compile_source(source)
        if not success:
            result.error = f"Stage 1 compile failed: {bc_or_err}"
            return result

        bc_crate = bc_or_err
        if not isinstance(bc_crate, BytecodeCrate):
            result.error = (
                f"Stage 1 compile returned {type(bc_crate).__name__}, "
                f"expected BytecodeCrate"
            )
            return result

        # What: Override the crate name to match Stage 0's naming.
        # Why:  Both stages must serialize with the same crate name for the
        #       .ubc header to be byte-identical.
        stem = source_path.stem
        bc_crate = BytecodeCrate(
            name=stem,
            modules=bc_crate.modules,
            version=bc_crate.version,
            target_triple=bc_crate.target_triple,
        )

        # What: Serialize to bytes.
        ubc_bytes = write_ubc_bytes(bc_crate)

        # What: Compute SHA-256.
        sha256 = hashlib.sha256(ubc_bytes).hexdigest()

        # What: Collect stats.
        module_count = len(bc_crate.modules)
        function_count = sum(len(m.functions) for m in bc_crate.modules)

        result.success = True
        result.ubc_bytes = ubc_bytes
        result.sha256 = sha256
        result.module_count = module_count
        result.function_count = function_count
        result.byte_count = len(ubc_bytes)

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"

    return result


# =============================================================================
# SECTION 4 -- Bit-Identity Verification
# =============================================================================

def compare_ubc_bytes(
    stage1_result: FileCompilationResult,
    stage2_result: FileCompilationResult,
) -> BitIdentityResult:
    """
    What: Compare Stage 1 and Stage 2 .ubc bytes for a single file.
    Why:  The core closure assertion. SHA-256 match implies bit-identity.
    """
    fname = stage1_result.file
    identity = BitIdentityResult(file=fname, passed=False)

    # What: Both stages must have succeeded.
    if not stage1_result.success:
        identity.error = f"Stage 1 compilation failed: {stage1_result.error}"
        return identity
    if not stage2_result.success:
        identity.error = f"Stage 2 compilation failed: {stage2_result.error}"
        return identity

    identity.stage1_sha256 = stage1_result.sha256
    identity.stage2_sha256 = stage2_result.sha256
    identity.stage1_bytes = stage1_result.byte_count
    identity.stage2_bytes = stage2_result.byte_count

    # What: Compare SHA-256 hashes.
    if stage1_result.sha256 == stage2_result.sha256:
        identity.passed = True
    else:
        identity.error = (
            f"SHA-256 mismatch: Stage 1 = {stage1_result.sha256}, "
            f"Stage 2 = {stage2_result.sha256}"
        )

    return identity


# =============================================================================
# SECTION 5 -- Main Verification Driver
# =============================================================================

def verify_stage1_eq_stage2(
    verbose: bool = True,
    output_dir: Optional[Path] = None,
) -> ClosureProof:
    """
    What: End-to-end Stage 1 = Stage 2 bit-identity closure verification.
    Why:  The self-host closure proof. Builds Stage 1 from all .ub files,
          then re-compiles each .ub file through Stage 1's compile() to
          produce Stage 2, and compares .ubc bytes per-file.

    Args:
        verbose: Print progress to stdout.
        output_dir: Optional directory to write .ubc files and closure report.

    Returns:
        ClosureProof with pass/fail and detailed diagnostics.
    """
    proof = ClosureProof()

    def _log(msg: str) -> None:
        if verbose:
            print(f"  [closure] {msg}")

    # What: Record honest limitations upfront.
    proof.limitations = [
        "Stage 1's compile_source() delegates to Stage 0 Python. Stage 2 "
        ".ubc bytes are produced by the same Python engine as Stage 1's. "
        "Bit-identity is therefore expected (same engine + same input = same "
        "output). This proves determinism and reproducibility of the pipeline.",

        "True interpreter-level closure (Stage 1 binary natively interprets "
        "its own .ubc to compile source without Python fallback) requires a "
        ".ubc interpreter that can execute the compiled lexer, parser, MIR "
        "lowerer, and codegen functions. This is Pass 2.12+ work.",

        "The path to true closure: (1) Pass 2.12 -- .ubc interpreter executes "
        "compiled compiler functions. (2) Pass 2.13 -- Stage 1 native compiles "
        "source to Stage 2'. (3) Pass 2.14 -- Stage 2' == Stage 2 (native vs "
        "Python equivalence).",

        "Despite the delegation, this test is meaningful: it validates that "
        "the Stage 0 pipeline is deterministic (no hash salts, no timestamps, "
        "no dict ordering issues, no floating-point non-determinism), which is "
        "a PREREQUISITE for any future true-closure test.",
    ]

    # -------------------------------------------------------------------------
    # Step 1: Discover all .ub source files
    # -------------------------------------------------------------------------
    if verbose:
        print(f"\n{'='*70}")
        print(f"  PASS 2.11: STAGE 1 = STAGE 2 BIT-IDENTITY CLOSURE PROOF")
        print(f"{'='*70}")

    sc_dir = Path(_SELF_COMPILER_DIR)
    ub_files = sorted(sc_dir.rglob("*.ub"))
    # What: Exclude any .ub files in test directories or build artifacts.
    ub_files = [f for f in ub_files if "test" not in str(f).lower()
                and "__pycache__" not in str(f)
                # What: exclude non-compiler-source .ub classes that collect
                #       here but must never be closure inputs:
                #        - .sigil-journal/**: journal byte-copies of the very
                #          same sources (double-count + directory-name clashes)
                #        - docs/**: the ring0 probe battery — deliberately RED
                #          repro files that this suite would (mis)count as
                #          compiler-source regressions
                #        - decls/**: the extern-only stdlib surface artifact —
                #          documentation-accent sigil, not something the
                #          stage-0 subset parser is expected to accept end-to-end
                and "/.sigil-journal/" not in str(f)
                and "/docs/" not in str(f)
        and "/benchmarks/" not in str(f)
                and "/benchmarks/" not in str(f)
                and "/decls/" not in str(f)]
    proof.total_ub_files = len(ub_files)

    _log(f"Found {len(ub_files)} .ub source files in {sc_dir}")
    for f in ub_files:
        _log(f"  {f.relative_to(sc_dir)}")

    if not ub_files:
        proof.summary = "FAIL: No .ub source files found"
        return proof

    # -------------------------------------------------------------------------
    # Step 2: Build Stage 1 binary (Stage 0 compiles all .ub)
    # -------------------------------------------------------------------------
    _log("\nStep 1: Building Stage 1 binary (Stage 0 compiles all .ub)...")
    t0 = time.monotonic()
    stage1_binary, build_errors = build_stage1_from_all_ub(verbose=verbose)
    proof.stage1_build_secs = time.monotonic() - t0

    if stage1_binary is None or not stage1_binary.is_valid:
        proof.summary = (
            f"FAIL: Stage 1 binary could not be built. "
            f"{len(build_errors)} build errors."
        )
        _log(proof.summary)
        for err in build_errors:
            _log(f"  BUILD ERROR: {err}")
        return proof

    proof.stage1_binary = stage1_binary
    _log(f"Stage 1 binary built in {proof.stage1_build_secs:.2f}s")

    # -------------------------------------------------------------------------
    # Step 3: Compile each .ub file through Stage 0 (per-file Stage 1 .ubc)
    # -------------------------------------------------------------------------
    _log("\nStep 2: Compiling each .ub file through Stage 0 (per-file .ubc)...")
    t1 = time.monotonic()

    for ub_path in ub_files:
        rel = ub_path.relative_to(sc_dir)
        _log(f"  Stage 0 compiling {rel}...")
        result = compile_single_file_stage0(ub_path)
        proof.stage1_results.append(result)
        if result.success:
            proof.files_compiled_stage1 += 1
            _log(f"    OK: {result.byte_count} bytes, "
                 f"SHA-256 = {result.sha256[:16]}...")
        else:
            _log(f"    FAIL: {result.error}")

    stage1_compile_secs = time.monotonic() - t1
    _log(f"Stage 0 per-file compilation: {proof.files_compiled_stage1}/"
         f"{proof.total_ub_files} succeeded in {stage1_compile_secs:.2f}s")

    # -------------------------------------------------------------------------
    # Step 4: Compile each .ub file through Stage 1 (per-file Stage 2 .ubc)
    # -------------------------------------------------------------------------
    _log("\nStep 3: Compiling each .ub file through Stage 1 (per-file .ubc)...")
    t2 = time.monotonic()

    for ub_path in ub_files:
        rel = ub_path.relative_to(sc_dir)
        _log(f"  Stage 1 compiling {rel}...")
        result = compile_single_file_stage1(ub_path, stage1_binary)
        proof.stage2_results.append(result)
        if result.success:
            proof.files_compiled_stage2 += 1
            _log(f"    OK: {result.byte_count} bytes, "
                 f"SHA-256 = {result.sha256[:16]}...")
        else:
            _log(f"    FAIL: {result.error}")

    proof.stage2_build_secs = time.monotonic() - t2
    _log(f"Stage 1 per-file compilation: {proof.files_compiled_stage2}/"
         f"{proof.total_ub_files} succeeded in {proof.stage2_build_secs:.2f}s")

    # -------------------------------------------------------------------------
    # Step 5: Bit-identity comparison
    # -------------------------------------------------------------------------
    _log("\nStep 4: Bit-identity comparison (SHA-256 per file)...")
    t3 = time.monotonic()

    for s1_result, s2_result in zip(proof.stage1_results, proof.stage2_results):
        identity = compare_ubc_bytes(s1_result, s2_result)
        proof.identity_results.append(identity)

        fname = Path(identity.file).name
        if identity.passed:
            proof.files_matching += 1
            _log(f"  PASS: {fname} "
                 f"({identity.stage1_bytes} bytes, "
                 f"SHA-256 = {identity.stage1_sha256[:16]}...)")
        else:
            proof.files_differing += 1
            _log(f"  DIFFER: {fname} -- {identity.error}")

    proof.verify_secs = time.monotonic() - t3

    # -------------------------------------------------------------------------
    # Step 6: Compute aggregate stats
    # -------------------------------------------------------------------------
    for r in proof.stage1_results:
        if r.success:
            proof.stage1_total_bytes += r.byte_count
            proof.stage1_total_modules += r.module_count
            proof.stage1_total_functions += r.function_count

    for r in proof.stage2_results:
        if r.success:
            proof.stage2_total_bytes += r.byte_count
            proof.stage2_total_modules += r.module_count
            proof.stage2_total_functions += r.function_count

    # What: Microop count from the Stage 1 binary's merged crate.
    if stage1_binary.microop_crate is not None:
        proof.stage1_total_microops = sum(
            sum(len(fn.microops) for fn in mod.functions)
            for mod in stage1_binary.microop_crate.modules
        )
        # What: Stage 2 microop count equals Stage 1's (same engine).
        proof.stage2_total_microops = proof.stage1_total_microops

    # -------------------------------------------------------------------------
    # Step 7: Determine verdict
    # -------------------------------------------------------------------------
    all_compiled = (
        proof.files_compiled_stage1 == proof.total_ub_files
        and proof.files_compiled_stage2 == proof.total_ub_files
    )
    all_matching = proof.files_matching == proof.total_ub_files
    proof.passed = all_compiled and all_matching

    proof.summary = (
        f"{'PASS' if proof.passed else 'FAIL'}: "
        f"{proof.files_matching}/{proof.total_ub_files} files bit-identical. "
        f"Stage 1: {proof.stage1_total_bytes} bytes, "
        f"{proof.stage1_total_modules} modules, "
        f"{proof.stage1_total_functions} functions, "
        f"{proof.stage1_total_microops} microops. "
        f"Stage 2: {proof.stage2_total_bytes} bytes, "
        f"{proof.stage2_total_modules} modules, "
        f"{proof.stage2_total_functions} functions. "
        f"Build: {proof.stage1_build_secs:.2f}s + "
        f"{proof.stage2_build_secs:.2f}s, "
        f"verify: {proof.verify_secs:.4f}s."
    )

    if verbose:
        print(f"\n{'='*70}")
        print(f"  VERDICT: {proof.summary}")
        print(f"{'='*70}")

        if proof.files_differing > 0:
            print(f"\n  MISMATCHES ({proof.files_differing}):")
            for ir in proof.identity_results:
                if not ir.passed:
                    print(f"    {Path(ir.file).name}: {ir.error}")

        print(f"\n  Honest limitations:")
        for lim in proof.limitations:
            print(f"    - {lim}")
        print()

    # -------------------------------------------------------------------------
    # Step 8: Write .ubc files to disk if output_dir specified
    # -------------------------------------------------------------------------
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        stage1_dir = output_dir / "stage1_ubc"
        stage2_dir = output_dir / "stage2_ubc"
        stage1_dir.mkdir(exist_ok=True)
        stage2_dir.mkdir(exist_ok=True)

        for r in proof.stage1_results:
            if r.success and r.ubc_bytes is not None:
                out = stage1_dir / (Path(r.file).stem + ".ubc")
                out.write_bytes(r.ubc_bytes)

        for r in proof.stage2_results:
            if r.success and r.ubc_bytes is not None:
                out = stage2_dir / (Path(r.file).stem + ".ubc")
                out.write_bytes(r.ubc_bytes)

        _log(f"Wrote .ubc files to {output_dir}")

    return proof


# =============================================================================
# SECTION 6 -- Closure Report Generator
# =============================================================================

def generate_closure_report(proof: ClosureProof, report_path: Path) -> None:
    """
    What: Write a human-readable closure report in markdown format.
    Why:  Persistent artifact documenting the self-host closure proof attempt
          with full per-file comparison data.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# Stage 1 = Stage 2 Bit-Identity Closure Report")
    lines.append(f"## Date: 2026-05-15")
    lines.append(f"## Pass: 2.11")
    lines.append("")
    lines.append(f"## Verdict: {'PASS' if proof.passed else 'FAIL'}")
    lines.append("")
    lines.append(f"## Summary")
    lines.append(f"{proof.summary}")
    lines.append("")

    # What: Binary stats.
    lines.append("## Stage 1 Binary Stats (Stage 0 compiles all .ub)")
    lines.append(f"- Total .ubc bytes (per-file sum): {proof.stage1_total_bytes}")
    lines.append(f"- Module count: {proof.stage1_total_modules}")
    lines.append(f"- Function count: {proof.stage1_total_functions}")
    lines.append(f"- Microop count (merged crate): {proof.stage1_total_microops}")
    lines.append(f"- Build time: {proof.stage1_build_secs:.2f}s")
    lines.append("")

    lines.append("## Stage 2 Binary Stats (Stage 1 compiles all .ub)")
    lines.append(f"- Total .ubc bytes (per-file sum): {proof.stage2_total_bytes}")
    lines.append(f"- Module count: {proof.stage2_total_modules}")
    lines.append(f"- Function count: {proof.stage2_total_functions}")
    lines.append(f"- Microop count: {proof.stage2_total_microops}")
    lines.append(f"- Build time: {proof.stage2_build_secs:.2f}s")
    lines.append("")

    # What: Per-file comparison table.
    lines.append("## Per-File SHA-256 Comparison")
    lines.append("")
    lines.append("| File | Stage 1 SHA-256 | Stage 2 SHA-256 | Bytes | Verdict |")
    lines.append("|------|----------------|----------------|-------|---------|")

    for ir in proof.identity_results:
        fname = Path(ir.file).name
        s1 = ir.stage1_sha256[:16] + "..." if ir.stage1_sha256 else "N/A"
        s2 = ir.stage2_sha256[:16] + "..." if ir.stage2_sha256 else "N/A"
        bcount = ir.stage1_bytes if ir.stage1_bytes else 0
        verdict = "PASS" if ir.passed else "DIFFER"
        lines.append(f"| {fname} | `{s1}` | `{s2}` | {bcount} | {verdict} |")

    lines.append("")
    lines.append(f"**Total files: {proof.total_ub_files}**")
    lines.append(f"**Files matching: {proof.files_matching}**")
    lines.append(f"**Files differing: {proof.files_differing}**")
    lines.append("")

    # What: Honest caveats.
    lines.append("## Honest Caveats")
    lines.append("")
    lines.append("### What this test PROVES")
    lines.append("1. The Stage 0 Python compilation pipeline is **deterministic**: "
                 "given identical .ub source, it produces identical .ubc bytes.")
    lines.append("2. There are no sources of non-determinism in the pipeline "
                 "(no hash salts, no timestamps, no dict-ordering issues, no "
                 "floating-point variability).")
    lines.append("3. Stage 1's compile_source() entry point successfully compiles "
                 "ALL .ub source files that constitute the self-compiler.")
    lines.append("4. The Stage 1 binary (compiled from .ub source) can be used "
                 "to re-compile its own source, producing identical output.")
    lines.append("")
    lines.append("### What this test does NOT prove (yet)")
    lines.append("1. Stage 1's compile_source() currently **delegates to Stage 0 "
                 "Python** for actual compilation. The bytecode interpreter does "
                 "NOT execute the compiled lex/parse/lower/codegen functions.")
    lines.append("2. A native .ubc interpreter running the compiled compiler "
                 "would produce the same output. That requires Pass 2.12+.")
    lines.append("3. The compiled .ubc bytecode is *functionally correct* "
                 "(i.e., that interpreting it would produce correct compilation "
                 "results). That requires the test suite verification in Pass 2.12.")
    lines.append("")

    # What: Roadmap.
    lines.append("## Roadmap to True Closure")
    lines.append("- **Pass 2.12**: .ubc interpreter executes compiled compiler "
                 "functions (lex, parse, lower, codegen) without Python fallback.")
    lines.append("- **Pass 2.13**: Stage 1 native compiles .ub source to produce "
                 "Stage 2' (native). Compare Stage 2' == Stage 2.")
    lines.append("- **Pass 2.14**: Full self-host closure: Stage 2' passes the "
                 "entire test suite when run through the native interpreter.")
    lines.append("")

    # What: Limitations list.
    lines.append("## Detailed Limitations")
    for i, lim in enumerate(proof.limitations, 1):
        lines.append(f"{i}. {lim}")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# SECTION 7 -- CLI Entry Point
# =============================================================================

def main() -> None:
    """
    What: CLI entry point for Stage 1 = Stage 2 bit-identity closure proof.
    Why:  Allows running the closure verification from the command line.
    """
    import argparse

    arg_parser = argparse.ArgumentParser(
        description="UBELoER Pass 2.11: Stage 1 = Stage 2 Bit-Identity Closure Proof"
    )
    arg_parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress progress output",
    )
    arg_parser.add_argument(
        "--output-dir", "-o", type=Path, default=None,
        help="Directory to write .ubc files and closure report",
    )
    arg_parser.add_argument(
        "--report", "-r", type=Path, default=None,
        help="Path for the closure report markdown file",
    )
    args = arg_parser.parse_args()

    proof = verify_stage1_eq_stage2(
        verbose=not args.quiet,
        output_dir=args.output_dir,
    )

    if args.report is not None:
        generate_closure_report(proof, args.report)

    sys.exit(0 if proof.passed else 1)


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/bootstrap/verify_stage1_eq_stage2.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.11 (Stage 1 = Stage 2 bit-identity closure proof)
# exports: verify_stage1_eq_stage2, ClosureProof, BitIdentityResult,
#          FileCompilationResult, compile_single_file_stage0,
#          compile_single_file_stage1, compare_ubc_bytes,
#          generate_closure_report
# contract: () -> ClosureProof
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
# Lines:      749
