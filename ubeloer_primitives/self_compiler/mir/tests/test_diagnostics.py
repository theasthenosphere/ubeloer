"""
UBELoER v4.0.0 Phase 2.3 -- Diagnostics Tests
=================================================
What: Tests for diagnostic formatting and error types.
Why:  Validates that TypeError, LowerError, BorrowError carry structured
      data and format correctly with source windows and carets.
"""

import sys
import os
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MIR_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_MIR_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span
from ubeloer_primitives.self_compiler.mir.diagnostics import (
    Diagnostic, MirError, TypeError, LowerError, BorrowError, ConstEvalError,
    format_diagnostic, format_error,
)


# =============================================================================
# Error Types
# =============================================================================

class TestErrorTypes:
    """What: Tests that error types carry correct fields."""

    def test_type_error_basic(self):
        err = TypeError("type mismatch: expected i32, found bool")
        assert "type mismatch" in str(err)
        assert err.diagnostic is not None
        assert err.diagnostic.severity == "error"

    def test_type_error_with_span(self):
        span = Span(10, 15, 3, 5)
        err = TypeError("type mismatch", span=span)
        assert err.span == span
        assert err.diagnostic.span == span

    def test_type_error_with_notes(self):
        span1 = Span(10, 15, 3, 5)
        span2 = Span(20, 25, 5, 1)
        err = TypeError(
            "type mismatch",
            span=span1,
            notes=[(span2, "expected due to this")],
        )
        assert len(err.diagnostic.notes) == 1

    def test_type_error_with_hint(self):
        err = TypeError(
            "type mismatch",
            hint="consider adding a type annotation",
        )
        assert err.diagnostic.hint is not None
        assert "annotation" in err.diagnostic.hint

    def test_lower_error(self):
        err = LowerError("unsupported construct")
        assert "unsupported" in str(err)
        assert err.diagnostic.severity == "error"

    def test_borrow_error(self):
        err = BorrowError("cannot borrow `x` as mutable")
        assert "mutable" in str(err)

    def test_const_eval_error(self):
        err = ConstEvalError("function call in const context")
        assert "function call" in str(err)


# =============================================================================
# Diagnostic Formatting
# =============================================================================

class TestDiagnosticFormatting:
    """What: Tests for the diagnostic pretty-printer."""

    def test_basic_format(self):
        diag = Diagnostic(reason="something went wrong")
        output = format_diagnostic(diag)
        assert "error" in output
        assert "something went wrong" in output

    def test_format_with_span(self):
        diag = Diagnostic(
            span=Span(0, 5, 1, 1),
            reason="type mismatch",
        )
        output = format_diagnostic(diag)
        assert "1:1" in output
        assert "type mismatch" in output

    def test_format_with_source(self):
        """What: Source window with caret display."""
        source = "let x: i32 = true;\nlet y = 42;"
        diag = Diagnostic(
            span=Span(14, 18, 1, 15),
            reason="expected i32, found bool",
        )
        output = format_diagnostic(diag, source=source)
        assert "1:15" in output
        assert "expected i32, found bool" in output
        assert "let x: i32 = true;" in output
        assert "^" in output

    def test_format_with_notes(self):
        diag = Diagnostic(
            reason="type mismatch",
            notes=[
                (Span(0, 5, 1, 1), "expected type defined here"),
                (None, "consider using .into()"),
            ],
        )
        output = format_diagnostic(diag)
        assert "note" in output
        assert "expected type defined here" in output
        assert "consider using .into()" in output

    def test_format_with_hint(self):
        diag = Diagnostic(
            reason="type mismatch",
            hint="add explicit type annotation",
        )
        output = format_diagnostic(diag)
        assert "hint" in output
        assert "add explicit type annotation" in output

    def test_format_error_convenience(self):
        err = TypeError("type mismatch", span=Span(0, 5, 1, 1))
        output = format_error(err)
        assert "type mismatch" in output

    def test_diagnostic_chaining(self):
        """What: add_note and with_hint return self for chaining."""
        diag = Diagnostic(reason="something")
        result = diag.add_note("note 1").add_note("note 2").with_hint("try this")
        assert result is diag
        assert len(diag.notes) == 2
        assert diag.hint == "try this"

    def test_multi_note_diagnostics(self):
        """What: Multiple notes are all formatted."""
        diag = Diagnostic(reason="complex error")
        diag.add_note("first note", Span(0, 5, 1, 1))
        diag.add_note("second note", Span(10, 15, 3, 5))
        diag.add_note("third note")
        output = format_diagnostic(diag)
        assert output.count("note") >= 3


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_diagnostics.py
# test_count: 15
# version: 0.1.0
