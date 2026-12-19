"""
UBELoER v4.0.0 Phase 2.2 -- Parser Error Types Stage 0 Runtime
=================================================================
What: Python-backed runtime for parser error types. Semantically mirrors
      error.ub -- every ParseErrorKind variant has a Python counterpart.
Why:  Stage 0 needs concrete error objects with span information for
      diagnostic rendering. Implements the Error trait protocol.

Design:
    - ParseErrorKind is a string-tagged enum (same pattern as LexErrorKind).
    - ParseError carries kind + span + context and is a Python Exception
      subclass so it can be raised/caught in Stage 0 code.
    - Recovery: the parser can accumulate errors and continue past sync points
      (`;`, `}`, top-level keywords).

Owns: ParseErrorKind, ParseError
Depends on: __future__, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from typing import Any, List, Optional

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span, TokenKind


# =============================================================================
# SECTION 1 -- ParseErrorKind
# =============================================================================

class ParseErrorKind:
    """
    What: Classifies the cause of a parse error.
    Why:  Exhaustive set lets error recovery and diagnostics handle each case
          differently. The parser reports what it expected vs what it found.
    """

    __slots__ = ("tag", "value")

    def __init__(self, tag: str, value: Any = None) -> None:
        # What: Internal constructor -- use factory staticmethods below.
        self.tag = tag
        self.value = value

    def __eq__(self, other: Any) -> bool:
        """What: Equality by tag + value."""
        if not isinstance(other, ParseErrorKind):
            return NotImplemented
        return self.tag == other.tag and self.value == other.value

    def __repr__(self) -> str:
        """What: Debug formatting."""
        if self.value is not None:
            return f"ParseErrorKind::{self.tag}({self.value!r})"
        return f"ParseErrorKind::{self.tag}"

    @staticmethod
    def ExpectedToken(expected: str, got: str) -> ParseErrorKind:
        """What: Expected a specific token kind, got something else."""
        return ParseErrorKind("ExpectedToken", (expected, got))

    @staticmethod
    def ExpectedOneOf(expected: List[str], got: str) -> ParseErrorKind:
        """What: Expected one of several token kinds, got something else."""
        return ParseErrorKind("ExpectedOneOf", (expected, got))

    @staticmethod
    def ExpectedExpression(got: str) -> ParseErrorKind:
        """What: Expected an expression, got an unexpected token."""
        return ParseErrorKind("ExpectedExpression", got)

    @staticmethod
    def ExpectedType(got: str) -> ParseErrorKind:
        """What: Expected a type, got an unexpected token."""
        return ParseErrorKind("ExpectedType", got)

    @staticmethod
    def ExpectedPattern(got: str) -> ParseErrorKind:
        """What: Expected a pattern, got an unexpected token."""
        return ParseErrorKind("ExpectedPattern", got)

    @staticmethod
    def ExpectedItem(got: str) -> ParseErrorKind:
        """What: Expected an item (fn, struct, etc.), got an unexpected token."""
        return ParseErrorKind("ExpectedItem", got)

    @staticmethod
    def ExpectedIdent(got: str) -> ParseErrorKind:
        """What: Expected an identifier, got something else."""
        return ParseErrorKind("ExpectedIdent", got)

    @staticmethod
    def UnexpectedEof() -> ParseErrorKind:
        """What: Hit end of file while still parsing."""
        return ParseErrorKind("UnexpectedEof")

    @staticmethod
    def UnexpectedToken(got: str) -> ParseErrorKind:
        """What: Encountered an unexpected token in the current context."""
        return ParseErrorKind("UnexpectedToken", got)

    @staticmethod
    def InvalidAssignmentTarget() -> ParseErrorKind:
        """What: Left-hand side of assignment is not valid."""
        return ParseErrorKind("InvalidAssignmentTarget")


# =============================================================================
# SECTION 2 -- ParseError
# =============================================================================

class ParseError(Exception):
    """
    What: Parser error with location, cause, and context description.
    Why:  The Error trait requires Debug + Display; span enables precise
          diagnostic rendering with source-line underlining. Context tracks
          what the parser was trying to parse when the error occurred.
          Subclasses Python's Exception so it can be used with raise/except.
    """

    def __init__(
        self,
        kind: ParseErrorKind,
        span: Span,
        context: str = "",
    ) -> None:
        # What: Store kind, span, and context; compute human-readable message.
        self.kind = kind
        self.span = span
        self.context = context
        super().__init__(self.display_fmt())

    def display_fmt(self) -> str:
        """
        What: Human-readable error message with location.
        Why:  Display trait implementation.
        """
        tag = self.kind.tag
        val = self.kind.value
        loc = f"at {self.span.line}:{self.span.col}"
        ctx = f" (while parsing {self.context})" if self.context else ""

        if tag == "ExpectedToken":
            expected, got = val
            return f"expected `{expected}`, found `{got}` {loc}{ctx}"
        elif tag == "ExpectedOneOf":
            expected_list, got = val
            choices = ", ".join(f"`{e}`" for e in expected_list)
            return f"expected one of [{choices}], found `{got}` {loc}{ctx}"
        elif tag == "ExpectedExpression":
            return f"expected expression, found `{val}` {loc}{ctx}"
        elif tag == "ExpectedType":
            return f"expected type, found `{val}` {loc}{ctx}"
        elif tag == "ExpectedPattern":
            return f"expected pattern, found `{val}` {loc}{ctx}"
        elif tag == "ExpectedItem":
            return f"expected item, found `{val}` {loc}{ctx}"
        elif tag == "ExpectedIdent":
            return f"expected identifier, found `{val}` {loc}{ctx}"
        elif tag == "UnexpectedEof":
            return f"unexpected end of file {loc}{ctx}"
        elif tag == "UnexpectedToken":
            return f"unexpected token `{val}` {loc}{ctx}"
        elif tag == "InvalidAssignmentTarget":
            return f"invalid left-hand side of assignment {loc}{ctx}"
        else:
            return f"parse error ({tag}) {loc}{ctx}"

    def debug_fmt(self) -> str:
        """What: Debug formatting."""
        return f"ParseError({self.kind!r} @ {self.span!r}, ctx={self.context!r})"

    def source(self) -> Optional[ParseError]:
        """
        What: Return the underlying cause, or None.
        Why:  Error trait source() method -- parse errors have no cause chain.
        """
        return None

    def __repr__(self) -> str:
        return self.debug_fmt()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/parser/error.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.2 (Parser Bootstrap)
# exports: ParseErrorKind, ParseError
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
# Lines:      198
