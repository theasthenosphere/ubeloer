"""
UBELoER v4.0.0 Phase 2.3 -- MIR Diagnostics
===============================================
What: Error types and pretty-printing for MIR pass diagnostics: type errors,
      lowering errors, and borrow errors.
Why:  The MIR pass generates structured diagnostics with source spans, reasons,
      notes, and hints. The pretty-printer formats these into human-readable
      source-window + caret + reason output matching Rust's diagnostic style.

Owns: Diagnostic, MirError, TypeError, LowerError, BorrowError, ConstEvalError, format_diagnostic, format_error
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span


# =============================================================================
# SECTION 1 -- Diagnostic Base
# =============================================================================

@dataclass
class Diagnostic:
    """
    What: A single diagnostic message with source location, reason, notes, and hints.
    Why:  All MIR-pass errors carry structured data for both machine-readable
          processing and human-readable formatting.
    """
    span: Optional[Span] = None
    reason: str = ""
    notes: List[Tuple[Optional[Span], str]] = field(default_factory=list)
    hint: Optional[str] = None
    severity: str = "error"  # "error", "warning", "note"

    def add_note(self, note: str, span: Optional[Span] = None) -> Diagnostic:
        """What: Append a note to this diagnostic. Returns self for chaining."""
        self.notes.append((span, note))
        return self

    def with_hint(self, hint: str) -> Diagnostic:
        """What: Set the hint. Returns self for chaining."""
        self.hint = hint
        return self


# =============================================================================
# SECTION 2 -- Error Types
# =============================================================================

class MirError(Exception):
    """
    What: Base error class for all MIR-pass errors.
    Why:  Common interface for diagnostic extraction.
    """

    def __init__(self, message: str, diagnostic: Optional[Diagnostic] = None) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic or Diagnostic(reason=message)


class TypeError(MirError):
    """
    What: Type inference or type-checking error.
    Why:  Raised when unification fails, a trait bound is unsatisfied,
          or a type mismatch is detected.
    """

    def __init__(self, message: str, span: Optional[Span] = None,
                 notes: Optional[List[Tuple[Optional[Span], str]]] = None,
                 hint: Optional[str] = None) -> None:
        diag = Diagnostic(
            span=span, reason=message,
            notes=notes or [], hint=hint, severity="error",
        )
        super().__init__(message, diag)
        self.span = span


class LowerError(MirError):
    """
    What: AST-to-MIR lowering error.
    Why:  Raised when the lowering pass encounters an AST construct it cannot
          lower (e.g., unresolved path, unsupported feature).
    """

    def __init__(self, message: str, span: Optional[Span] = None,
                 notes: Optional[List[Tuple[Optional[Span], str]]] = None,
                 hint: Optional[str] = None) -> None:
        diag = Diagnostic(
            span=span, reason=message,
            notes=notes or [], hint=hint, severity="error",
        )
        super().__init__(message, diag)
        self.span = span


class BorrowError(MirError):
    """
    What: Borrow-check violation on MIR.
    Why:  Raised when the MIR borrow check bridge detects aliasing violations,
          use-after-move, or lifetime errors.
    """

    def __init__(self, message: str, span: Optional[Span] = None,
                 notes: Optional[List[Tuple[Optional[Span], str]]] = None,
                 hint: Optional[str] = None) -> None:
        diag = Diagnostic(
            span=span, reason=message,
            notes=notes or [], hint=hint, severity="error",
        )
        super().__init__(message, diag)
        self.span = span


class ConstEvalError(MirError):
    """
    What: Compile-time constant evaluation error.
    Why:  Raised when const evaluation encounters a non-const-evaluable expression
          or arithmetic overflow.
    """

    def __init__(self, message: str, span: Optional[Span] = None,
                 notes: Optional[List[Tuple[Optional[Span], str]]] = None,
                 hint: Optional[str] = None) -> None:
        diag = Diagnostic(
            span=span, reason=message,
            notes=notes or [], hint=hint, severity="error",
        )
        super().__init__(message, diag)
        self.span = span


# =============================================================================
# SECTION 3 -- Pretty Printer
# =============================================================================

def format_diagnostic(diag: Diagnostic, source: str = "") -> str:
    """
    What: Format a diagnostic into a human-readable string with source window,
          caret pointing, reason, notes, and hint.
    Why:  Matches Rust's diagnostic style for familiarity: severity, location,
          source line, caret, reason, then notes/hints.

    Args:
        diag: The diagnostic to format.
        source: The full source text (for extracting context lines).

    Returns:
        Formatted diagnostic string.
    """
    parts: List[str] = []

    # What: Header line with severity and location.
    loc = ""
    if diag.span is not None:
        loc = f" --> {diag.span.line}:{diag.span.col}"
    parts.append(f"{diag.severity}{loc}: {diag.reason}")

    # What: Source window with caret if span and source are available.
    if diag.span is not None and source:
        lines = source.split("\n")
        line_idx = diag.span.line - 1
        if 0 <= line_idx < len(lines):
            source_line = lines[line_idx]
            line_num_str = str(diag.span.line)
            padding = " " * len(line_num_str)

            parts.append(f" {padding} |")
            parts.append(f" {line_num_str} | {source_line}")

            # What: Caret pointing to the error column.
            col = max(0, diag.span.col - 1)
            caret_len = max(1, diag.span.length())
            caret = " " * col + "^" * caret_len
            parts.append(f" {padding} | {caret}")

    # What: Notes.
    for note_span, note_text in diag.notes:
        note_loc = ""
        if note_span is not None:
            note_loc = f" --> {note_span.line}:{note_span.col}"
        parts.append(f" = note{note_loc}: {note_text}")

    # What: Hint.
    if diag.hint:
        parts.append(f" = hint: {diag.hint}")

    return "\n".join(parts)


def format_error(error: MirError, source: str = "") -> str:
    """
    What: Format a MirError's diagnostic.
    Why:  Convenience wrapper for format_diagnostic.
    """
    return format_diagnostic(error.diagnostic, source)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/diagnostics.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
# exports: Diagnostic, MirError, TypeError, LowerError, BorrowError,
#          ConstEvalError, format_diagnostic, format_error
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
# Lines:      218
