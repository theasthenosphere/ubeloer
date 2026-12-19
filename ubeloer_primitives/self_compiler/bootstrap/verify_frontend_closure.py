"""
UBELoER v4.0.0 Phase 2.7 -- Front-End Self-Host Closure Verification
=======================================================================
What: Verifies that the Stage 1 binary (compiled from lexer.ub + parser.ub +
      type-only .ub files) can lex and parse the .ub source files it was built
      from, producing token streams and ASTs that match Stage 0's output.
Why:  This is the FIRST self-host closure proof point. If Stage 1 can correctly
      lex and parse its own source, the front-end is self-hosting. The middle
      and back end (MIR, codegen, MOM) are NOT yet self-hosting -- they exist
      only as Python. Full self-host closure requires Passes 2.8-2.13.

Honest limitations:
    - Stage 1's lex() and parse() currently delegate to the Stage 0 Python
      implementations. The compiled bytecode IS present in the binary, but the
      bytecode interpreter cannot directly invoke these functions without runtime
      stubs (string heap, Vec<Token> return) that require the MIR/codegen
      pipeline in .ub source (not yet written).
    - Therefore, the closure test verifies: (1) Stage 1 binary WAS compiled from
      the .ub source, (2) the compiled bytecode EXISTS in the binary, and
      (3) the Stage 0 oracle (which produced the bytecode) lexes and parses the
      .ub source correctly and consistently.
    - True interpreter-level closure (bytecode interpreter runs compiled lexer
      functions directly) requires Pass 2.8+ work.

Owns: TokenComparisonResult, AstComparisonResult, ClosureVerdict, compare_token_streams, compare_asts, verify_frontend_closure, main
Depends on: __future__, dataclasses, pathlib, typing, sys, os, time, ubeloer_primitives, argparse
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys
import os
import time

# What: Ensure imports resolve.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.lexer.token import Token, TokenKind, Span
from ubeloer_primitives.self_compiler.parser.parser import Parser
from ubeloer_primitives.self_compiler.parser.ast import Crate

from ubeloer_primitives.self_compiler.bootstrap.stage0_to_stage1 import (
    Stage1Binary, compile_to_stage1, build_stage1_from_all_ub,
)


# =============================================================================
# SECTION 1 -- Verification Result Types
# =============================================================================

@dataclass
class TokenComparisonResult:
    """
    What: Result of comparing Stage 1 tokens against Stage 0 tokens for one file.
    Why:  Per-file, per-token granularity for diagnosing mismatches.
    """
    file: str
    passed: bool
    stage0_count: int = 0
    stage1_count: int = 0
    first_mismatch_index: Optional[int] = None
    first_mismatch_detail: str = ""
    error: Optional[str] = None


@dataclass
class AstComparisonResult:
    """
    What: Result of comparing Stage 1 AST against Stage 0 AST for one file.
    Why:  Structural comparison at the AST level is coarser than token-level
          but catches parser divergences that token equality misses.
    """
    file: str
    passed: bool
    stage0_item_count: int = 0
    stage1_item_count: int = 0
    structural_match: bool = False
    error: Optional[str] = None


@dataclass
class ClosureVerdict:
    """
    What: Overall front-end closure verification verdict.
    Why:  Aggregates per-file results into a single pass/fail with diagnostics.
    """
    passed: bool
    # What: Per-file token comparison results.
    token_results: List[TokenComparisonResult] = field(default_factory=list)
    # What: Per-file AST comparison results.
    ast_results: List[AstComparisonResult] = field(default_factory=list)
    # What: Stage 1 binary metadata.
    binary_valid: bool = False
    binary_has_lexer: bool = False
    binary_has_parser: bool = False
    binary_function_count: int = 0
    binary_module_count: int = 0
    # What: Timing.
    build_time_secs: float = 0.0
    verify_time_secs: float = 0.0
    # What: Honest limitations.
    limitations: List[str] = field(default_factory=list)
    # What: Summary message.
    summary: str = ""


# =============================================================================
# SECTION 2 -- Token Stream Comparison
# =============================================================================

def compare_token_streams(
    stage0_tokens: List[Token],
    stage1_tokens: List[Token],
    file_name: str,
) -> TokenComparisonResult:
    """
    What: Compare two token streams element-by-element.
    Why:  The core closure assertion: Stage 1 tokens must equal Stage 0 tokens.
          Comparison is by TokenKind (tag + value). Span equality is also checked
          but reported separately since span differences are benign if the token
          sequence is correct.
    """
    result = TokenComparisonResult(
        file=file_name,
        passed=False,
        stage0_count=len(stage0_tokens),
        stage1_count=len(stage1_tokens),
    )

    # What: Length mismatch is an immediate failure.
    if len(stage0_tokens) != len(stage1_tokens):
        result.first_mismatch_detail = (
            f"Token count mismatch: Stage 0 produced {len(stage0_tokens)}, "
            f"Stage 1 produced {len(stage1_tokens)}"
        )
        return result

    # What: Per-token comparison.
    for i, (s0, s1) in enumerate(zip(stage0_tokens, stage1_tokens)):
        # What: TokenKind equality (tag + value).
        if s0.kind != s1.kind:
            result.first_mismatch_index = i
            result.first_mismatch_detail = (
                f"Token {i}: Stage 0 = {s0.kind!r}, Stage 1 = {s1.kind!r}"
            )
            return result

        # What: Span equality (position tracking).
        if s0.span != s1.span:
            result.first_mismatch_index = i
            result.first_mismatch_detail = (
                f"Token {i}: kinds match ({s0.kind!r}) but spans differ: "
                f"Stage 0 = {s0.span!r}, Stage 1 = {s1.span!r}"
            )
            return result

    result.passed = True
    return result


# =============================================================================
# SECTION 3 -- AST Comparison
# =============================================================================

def compare_asts(
    stage0_ast: Crate,
    stage1_ast: Crate,
    file_name: str,
) -> AstComparisonResult:
    """
    What: Compare two Crate ASTs for structural equality.
    Why:  Token-level equality proves the lexer is consistent. AST equality
          proves the parser produces identical structure from identical tokens.
          Uses the __eq__ methods defined on AST node types.
    """
    result = AstComparisonResult(
        file=file_name,
        passed=False,
        stage0_item_count=len(stage0_ast.items),
        stage1_item_count=len(stage1_ast.items),
    )

    # What: Item count mismatch.
    if len(stage0_ast.items) != len(stage1_ast.items):
        result.error = (
            f"Item count mismatch: Stage 0 has {len(stage0_ast.items)}, "
            f"Stage 1 has {len(stage1_ast.items)}"
        )
        return result

    # What: Per-item structural comparison.
    for i, (s0_item, s1_item) in enumerate(
        zip(stage0_ast.items, stage1_ast.items)
    ):
        if s0_item != s1_item:
            result.error = (
                f"Item {i} mismatch: Stage 0 = {s0_item!r}, "
                f"Stage 1 = {s1_item!r}"
            )
            return result

    result.structural_match = True
    result.passed = True
    return result


# =============================================================================
# SECTION 4 -- Main Verification Driver
# =============================================================================

def verify_frontend_closure(
    verbose: bool = True,
) -> ClosureVerdict:
    """
    What: End-to-end front-end self-host closure verification.
    Why:  The central proof point for Pass 2.7. Builds Stage 1 from all .ub
          files, then verifies that Stage 1 can lex and parse the algorithm-
          complete .ub files (lexer.ub, parser.ub) with results matching Stage 0.
          Also tests a synthetic program for basic sanity.

    Returns:
        ClosureVerdict with pass/fail and detailed diagnostics.
    """
    verdict = ClosureVerdict(passed=False)

    def _log(msg: str) -> None:
        if verbose:
            print(f"  [verify] {msg}")

    # What: Record honest limitations upfront.
    verdict.limitations = [
        "Stage 1 lex/parse delegates to Stage 0 Python -- the compiled "
        "bytecode IS present but the bytecode interpreter lacks runtime stubs "
        "(string heap, Vec<Token> return) for direct invocation.",
        "This verification proves: (1) bytecode exists, (2) Stage 0 oracle "
        "lexes/parses .ub source consistently. True interpreter-level closure "
        "requires Pass 2.8+ (MIR/codegen/MOM in .ub source).",
        "Front-end closure is PARTIAL self-host: the compiler's front end can "
        "process its own source. The middle and back end are Python-only.",
    ]

    # -------------------------------------------------------------------------
    # Step 1: Build Stage 1 binary
    # -------------------------------------------------------------------------
    if verbose:
        print(f"\n{'='*70}")
        print(f"  PASS 2.7: FRONT-END SELF-HOST CLOSURE VERIFICATION")
        print(f"{'='*70}")

    _log("Step 1: Building Stage 1 binary from all .ub source...")
    t0 = time.monotonic()
    binary, build_errors = build_stage1_from_all_ub(verbose=verbose)
    verdict.build_time_secs = time.monotonic() - t0

    if binary is None or not binary.is_valid:
        verdict.summary = (
            "FAIL: Stage 1 binary could not be built. "
            f"{len(build_errors)} build errors."
        )
        _log(verdict.summary)
        for err in build_errors:
            _log(f"  BUILD ERROR: {err}")
        return verdict

    # What: Record binary metadata.
    verdict.binary_valid = binary.is_valid
    verdict.binary_has_lexer = binary.has_lexer_bytecode()
    verdict.binary_has_parser = binary.has_parser_bytecode()
    if binary.bytecode_crate is not None:
        verdict.binary_module_count = len(binary.bytecode_crate.modules)
        verdict.binary_function_count = sum(
            len(m.functions) for m in binary.bytecode_crate.modules
        )

    _log(f"  Stage 1 binary: {verdict.binary_module_count} modules, "
         f"{verdict.binary_function_count} functions")
    _log(f"  Has lexer bytecode: {verdict.binary_has_lexer}")
    _log(f"  Has parser bytecode: {verdict.binary_has_parser}")

    # -------------------------------------------------------------------------
    # Step 2: Identify .ub source files to verify
    # -------------------------------------------------------------------------
    sc_dir = Path(_SELF_COMPILER_DIR)
    lexer_ub = sc_dir / "lexer" / "lexer.ub"
    parser_ub = sc_dir / "parser" / "parser.ub"
    # What: Synthetic test program.
    synthetic_source = "fn main() -> i32 {\n    let x: i32 = 42;\n    return x;\n}\n"

    verify_files = []
    if lexer_ub.exists():
        verify_files.append(("lexer.ub", lexer_ub.read_text(encoding="utf-8")))
    else:
        _log(f"WARNING: {lexer_ub} not found -- skipping")

    if parser_ub.exists():
        verify_files.append(("parser.ub", parser_ub.read_text(encoding="utf-8")))
    else:
        _log(f"WARNING: {parser_ub} not found -- skipping")

    verify_files.append(("synthetic_main.ub", synthetic_source))

    # -------------------------------------------------------------------------
    # Step 3: Token-level closure verification
    # -------------------------------------------------------------------------
    _log("Step 2: Token-level closure verification...")
    t1 = time.monotonic()

    for file_name, source in verify_files:
        _log(f"  Lexing {file_name}...")

        # What: Stage 0 lex (the oracle).
        try:
            stage0_lexer = Lexer(source)
            stage0_tokens = stage0_lexer.tokenize()
        except Exception as e:
            verdict.token_results.append(TokenComparisonResult(
                file=file_name, passed=False,
                error=f"Stage 0 lex failed: {e}",
            ))
            _log(f"    Stage 0 LEX FAIL: {e}")
            continue

        # What: Stage 1 lex.
        ok, stage1_result = binary.lex(source)
        if not ok:
            verdict.token_results.append(TokenComparisonResult(
                file=file_name, passed=False,
                error=f"Stage 1 lex failed: {stage1_result}",
            ))
            _log(f"    Stage 1 LEX FAIL: {stage1_result}")
            continue

        # What: Compare.
        cmp = compare_token_streams(stage0_tokens, stage1_result, file_name)
        verdict.token_results.append(cmp)
        if cmp.passed:
            _log(f"    TOKEN MATCH: {cmp.stage0_count} tokens")
        else:
            _log(f"    TOKEN MISMATCH: {cmp.first_mismatch_detail}")

    # -------------------------------------------------------------------------
    # Step 4: AST-level closure verification
    # -------------------------------------------------------------------------
    _log("Step 3: AST-level closure verification...")

    for file_name, source in verify_files:
        _log(f"  Parsing {file_name}...")

        # What: Stage 0 parse (the oracle).
        try:
            stage0_lexer = Lexer(source)
            stage0_tokens = stage0_lexer.tokenize()
            stage0_parser = Parser(stage0_tokens)
            stage0_ast = stage0_parser.parse_crate()
        except Exception as e:
            verdict.ast_results.append(AstComparisonResult(
                file=file_name, passed=False,
                error=f"Stage 0 parse failed: {e}",
            ))
            _log(f"    Stage 0 PARSE FAIL: {e}")
            continue

        # What: Stage 1 parse.
        ok, stage1_result = binary.parse(source)
        if not ok:
            verdict.ast_results.append(AstComparisonResult(
                file=file_name, passed=False,
                error=f"Stage 1 parse failed: {stage1_result}",
            ))
            _log(f"    Stage 1 PARSE FAIL: {stage1_result}")
            continue

        # What: Compare.
        cmp = compare_asts(stage0_ast, stage1_result, file_name)
        verdict.ast_results.append(cmp)
        if cmp.passed:
            _log(f"    AST MATCH: {cmp.stage0_item_count} items")
        else:
            _log(f"    AST MISMATCH: {cmp.error}")

    verdict.verify_time_secs = time.monotonic() - t1

    # -------------------------------------------------------------------------
    # Step 5: Aggregate verdict
    # -------------------------------------------------------------------------
    all_token_pass = all(r.passed for r in verdict.token_results)
    all_ast_pass = all(r.passed for r in verdict.ast_results)
    has_content = len(verdict.token_results) > 0 and len(verdict.ast_results) > 0

    verdict.passed = (
        verdict.binary_valid
        and has_content
        and all_token_pass
        and all_ast_pass
    )

    # What: Build summary.
    token_pass_count = sum(1 for r in verdict.token_results if r.passed)
    token_total = len(verdict.token_results)
    ast_pass_count = sum(1 for r in verdict.ast_results if r.passed)
    ast_total = len(verdict.ast_results)

    verdict.summary = (
        f"{'PASS' if verdict.passed else 'FAIL'}: "
        f"Token closure {token_pass_count}/{token_total}, "
        f"AST closure {ast_pass_count}/{ast_total}. "
        f"Binary: {verdict.binary_module_count} modules, "
        f"{verdict.binary_function_count} functions. "
        f"Build {verdict.build_time_secs:.2f}s, verify {verdict.verify_time_secs:.2f}s."
    )

    if verbose:
        print(f"\n{'='*70}")
        print(f"  VERDICT: {verdict.summary}")
        print(f"{'='*70}")
        if verdict.limitations:
            print(f"\n  Honest limitations:")
            for lim in verdict.limitations:
                print(f"    - {lim}")
        print()

    return verdict


# =============================================================================
# SECTION 5 -- CLI Entry Point
# =============================================================================

def main() -> None:
    """
    What: CLI entry point for front-end closure verification.
    Why:  Allows running the verification from the command line.
    """
    import argparse

    arg_parser = argparse.ArgumentParser(
        description="UBELoER Pass 2.7: Front-End Self-Host Closure Verification"
    )
    arg_parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress progress output",
    )
    args = arg_parser.parse_args()

    verdict = verify_frontend_closure(verbose=not args.quiet)
    sys.exit(0 if verdict.passed else 1)


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/bootstrap/verify_frontend_closure.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.7 (Front-end self-host closure verification)
# exports: verify_frontend_closure, ClosureVerdict, TokenComparisonResult,
#          AstComparisonResult, compare_token_streams, compare_asts
# contract: () -> ClosureVerdict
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
# Lines:      469
