"""
UBELoER v4.0.0 Phase 2.1 -- Lexer Error Types Stage 0 Runtime
================================================================
What: Python-backed runtime for lexer error types. Semantically mirrors
      error.ub -- every LexErrorKind variant has a Python counterpart.
Why:  Stage 0 needs concrete error objects with span information for
      diagnostic rendering. Implements the Error trait protocol via
      ErrorTrait base class.

Design:
    - LexErrorKind is a string-tagged enum (same pattern as TokenKind).
    - LexError carries kind + span and is a Python Exception subclass so
      it can be raised/caught in Stage 0 code.

Owns: LexErrorKind, LexError
Depends on: __future__, typing
"""

from __future__ import annotations
from typing import Any, Optional

from .token import Span


# =============================================================================
# SECTION 1 -- LexErrorKind
# =============================================================================

class LexErrorKind:
    """
    What: Classifies the cause of a lexical error.
    Why:  Exhaustive set lets error recovery and diagnostics handle each case
          differently.
    """

    __slots__ = ("tag", "value")

    def __init__(self, tag: str, value: Any = None) -> None:
        # What: Internal constructor -- use factory staticmethods below.
        self.tag = tag
        self.value = value

    def __eq__(self, other: Any) -> bool:
        """What: Equality by tag + value."""
        if not isinstance(other, LexErrorKind):
            return NotImplemented
        return self.tag == other.tag and self.value == other.value

    def __repr__(self) -> str:
        """What: Debug formatting."""
        if self.value is not None:
            return f"LexErrorKind::{self.tag}({self.value!r})"
        return f"LexErrorKind::{self.tag}"

    @staticmethod
    def UnexpectedChar(ch: str) -> LexErrorKind:
        return LexErrorKind("UnexpectedChar", ch)

    @staticmethod
    def UnterminatedString() -> LexErrorKind:
        return LexErrorKind("UnterminatedString")

    @staticmethod
    def UnterminatedBlockComment() -> LexErrorKind:
        return LexErrorKind("UnterminatedBlockComment")

    @staticmethod
    def UnterminatedCharLiteral() -> LexErrorKind:
        return LexErrorKind("UnterminatedCharLiteral")

    @staticmethod
    def UnterminatedByteString() -> LexErrorKind:
        return LexErrorKind("UnterminatedByteString")

    @staticmethod
    def UnterminatedRawString() -> LexErrorKind:
        return LexErrorKind("UnterminatedRawString")

    @staticmethod
    def InvalidEscape(ch: str) -> LexErrorKind:
        return LexErrorKind("InvalidEscape", ch)

    @staticmethod
    def InvalidUnicodeEscape(s: str) -> LexErrorKind:
        return LexErrorKind("InvalidUnicodeEscape", s)

    @staticmethod
    def InvalidNumber(s: str) -> LexErrorKind:
        return LexErrorKind("InvalidNumber", s)

    @staticmethod
    def InvalidLifetime(s: str) -> LexErrorKind:
        return LexErrorKind("InvalidLifetime", s)

    @staticmethod
    def InvalidByteLiteral(s: str) -> LexErrorKind:
        return LexErrorKind("InvalidByteLiteral", s)

    @staticmethod
    def EmptyCharLiteral() -> LexErrorKind:
        return LexErrorKind("EmptyCharLiteral")

    @staticmethod
    def MultiCharCharLiteral() -> LexErrorKind:
        return LexErrorKind("MultiCharCharLiteral")


# =============================================================================
# SECTION 2 -- LexError
# =============================================================================

class LexError(Exception):
    """
    What: Lexer error with location and cause.
    Why:  The Error trait requires Debug + Display; span enables precise
          diagnostic rendering with source-line underlining. Subclasses
          Python's Exception so it can be used with raise/except.
    """

    def __init__(self, kind: LexErrorKind, span: Span) -> None:
        # What: Store kind and span, compute human-readable message.
        self.kind = kind
        self.span = span
        super().__init__(self.display_fmt())

    def display_fmt(self) -> str:
        """
        What: Human-readable error message with location.
        Why:  Display trait implementation.
        """
        tag = self.kind.tag
        val = self.kind.value
        loc = f"at {self.span.line}:{self.span.col}"

        if tag == "UnexpectedChar":
            return f"unexpected character {val!r} {loc}"
        elif tag == "UnterminatedString":
            return f"unterminated string literal {loc}"
        elif tag == "UnterminatedBlockComment":
            return f"unterminated block comment {loc}"
        elif tag == "UnterminatedCharLiteral":
            return f"unterminated character literal {loc}"
        elif tag == "UnterminatedByteString":
            return f"unterminated byte string {loc}"
        elif tag == "UnterminatedRawString":
            return f"unterminated raw string {loc}"
        elif tag == "InvalidEscape":
            return f"invalid escape sequence '\\{val}' {loc}"
        elif tag == "InvalidUnicodeEscape":
            return f"invalid unicode escape '{val}' {loc}"
        elif tag == "InvalidNumber":
            return f"invalid number literal '{val}' {loc}"
        elif tag == "InvalidLifetime":
            return f"invalid lifetime '{val}' {loc}"
        elif tag == "InvalidByteLiteral":
            return f"invalid byte literal '{val}' {loc}"
        elif tag == "EmptyCharLiteral":
            return f"empty character literal {loc}"
        elif tag == "MultiCharCharLiteral":
            return f"multi-character character literal {loc}"
        else:
            return f"lexer error ({tag}) {loc}"

    def debug_fmt(self) -> str:
        """What: Debug formatting."""
        return f"LexError({self.kind!r} @ {self.span!r})"

    def source(self) -> Optional[LexError]:
        """
        What: Return the underlying cause, or None.
        Why:  Error trait source() method -- lexer errors have no cause chain.
        """
        return None

    def __repr__(self) -> str:
        return self.debug_fmt()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/lexer/error.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.1 (Lexer Bootstrap)
# exports: LexErrorKind, LexError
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
# Lines:      184
