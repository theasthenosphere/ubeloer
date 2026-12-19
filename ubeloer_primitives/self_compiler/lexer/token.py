"""
UBELoER v4.0.0 Phase 2.1 -- Token Types Stage 0 Runtime
=========================================================
What: Python-backed runtime for Token, Span, and TokenKind. Semantically
      mirrors token.ub -- every variant in the UBELoER enum has a Python
      counterpart here.
Why:  Stage 0 bootstrap executes the lexer in Python. This file defines
      the data structures the lexer produces and the parser consumes.
      Must stay in lockstep with token.ub.

Design:
    - TokenKind is a string-tagged enum simulated with a class. Each variant
      is a class method returning a (tag, payload) pair. Using string tags
      (not Python Enum) because variants carry heterogeneous payloads.
    - Span is a simple dataclass with offset + line:col.
    - Token pairs kind + span.

Owns: Span, TokenKind, Token
Depends on: __future__, dataclasses, typing
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union


# =============================================================================
# SECTION 1 -- Span
# =============================================================================

@dataclass(frozen=True)
class Span:
    """
    What: Source location span -- byte offsets plus human-readable line:col.
    Why:  Error messages need both: offsets for programmatic slicing, line:col
          for display. Recording start_offset + end_offset lets us re-extract
          the source text for diagnostics without storing a copy.
    """

    start_offset: int
    end_offset: int
    line: int
    col: int

    def length(self) -> int:
        """What: Number of bytes this span covers."""
        return self.end_offset - self.start_offset

    def __repr__(self) -> str:
        """What: Debug formatting."""
        return f"{self.line}:{self.col} [{self.start_offset}-{self.end_offset})"


# =============================================================================
# SECTION 2 -- TokenKind
# =============================================================================

class TokenKind:
    """
    What: Enumeration of every distinct syntactic element in UBELoER source.
    Why:  Each variant is a (tag, payload) pair. Unit variants have None payload.
          Data-carrying variants (literals, identifiers) store their value.
          Tag strings match the UBELoER enum variant names exactly.
    """

    __slots__ = ("tag", "value", "suffix")

    def __init__(self, tag: str, value: Any = None, suffix: str = "") -> None:
        # What: Internal constructor -- use factory classmethods below.
        # Why: `suffix` carries an integer-literal type suffix ("u8", "i64", ...)
        #      for IntLit; "" means no suffix (behavior-identical to no field).
        self.tag = tag
        self.value = value
        self.suffix = suffix

    def __eq__(self, other: Any) -> bool:
        """What: Equality by tag + value."""
        if not isinstance(other, TokenKind):
            return NotImplemented
        return self.tag == other.tag and self.value == other.value

    def __hash__(self) -> int:
        """What: Hash by tag + value for use as HashMap keys in tests."""
        try:
            return hash((self.tag, self.value))
        except TypeError:
            # What: Unhashable value (e.g., list for ByteStringLit).
            return hash((self.tag, str(self.value)))

    def __repr__(self) -> str:
        """What: Debug formatting."""
        if self.value is not None:
            return f"TokenKind::{self.tag}({self.value!r})"
        return f"TokenKind::{self.tag}"

    def is_keyword(self) -> bool:
        """What: Returns True if this token kind is a keyword."""
        return self.tag in _KEYWORD_TAGS

    def is_literal(self) -> bool:
        """What: Returns True if this token kind is a literal."""
        return self.tag in _LITERAL_TAGS

    def is_punctuation(self) -> bool:
        """What: Returns True if this token kind is punctuation/operator."""
        return self.tag in _PUNCTUATION_TAGS

    # -- Keywords --
    @staticmethod
    def Fn() -> TokenKind: return TokenKind("Fn")
    @staticmethod
    def Let() -> TokenKind: return TokenKind("Let")
    @staticmethod
    def Mut() -> TokenKind: return TokenKind("Mut")
    @staticmethod
    def If() -> TokenKind: return TokenKind("If")
    @staticmethod
    def Else() -> TokenKind: return TokenKind("Else")
    @staticmethod
    def While() -> TokenKind: return TokenKind("While")
    @staticmethod
    def For() -> TokenKind: return TokenKind("For")
    @staticmethod
    def Loop() -> TokenKind: return TokenKind("Loop")
    @staticmethod
    def Break() -> TokenKind: return TokenKind("Break")
    @staticmethod
    def Continue() -> TokenKind: return TokenKind("Continue")
    @staticmethod
    def Return() -> TokenKind: return TokenKind("Return")
    @staticmethod
    def Struct() -> TokenKind: return TokenKind("Struct")
    @staticmethod
    def Enum() -> TokenKind: return TokenKind("Enum")
    @staticmethod
    def Trait() -> TokenKind: return TokenKind("Trait")
    @staticmethod
    def Impl() -> TokenKind: return TokenKind("Impl")
    @staticmethod
    def Mod() -> TokenKind: return TokenKind("Mod")
    @staticmethod
    def Pub() -> TokenKind: return TokenKind("Pub")
    @staticmethod
    def Use() -> TokenKind: return TokenKind("Use")
    @staticmethod
    def Crate() -> TokenKind: return TokenKind("Crate")
    @staticmethod
    def Self_() -> TokenKind: return TokenKind("Self_")
    @staticmethod
    def SelfType() -> TokenKind: return TokenKind("SelfType")
    @staticmethod
    def Super() -> TokenKind: return TokenKind("Super")
    @staticmethod
    def Async() -> TokenKind: return TokenKind("Async")
    @staticmethod
    def Await() -> TokenKind: return TokenKind("Await")
    @staticmethod
    def Move() -> TokenKind: return TokenKind("Move")
    @staticmethod
    def Ref() -> TokenKind: return TokenKind("Ref")
    @staticmethod
    def Const() -> TokenKind: return TokenKind("Const")
    @staticmethod
    def Static() -> TokenKind: return TokenKind("Static")
    @staticmethod
    def Type() -> TokenKind: return TokenKind("Type")
    @staticmethod
    def As() -> TokenKind: return TokenKind("As")
    @staticmethod
    def Where() -> TokenKind: return TokenKind("Where")
    @staticmethod
    def Dyn() -> TokenKind: return TokenKind("Dyn")
    @staticmethod
    def Match() -> TokenKind: return TokenKind("Match")
    @staticmethod
    def In() -> TokenKind: return TokenKind("In")
    @staticmethod
    def True_() -> TokenKind: return TokenKind("True")
    @staticmethod
    def False_() -> TokenKind: return TokenKind("False")
    @staticmethod
    def Extern() -> TokenKind: return TokenKind("Extern")

    # -- Literals --
    @staticmethod
    def IntLit(value: int, suffix: str = "") -> TokenKind: return TokenKind("IntLit", value, suffix)
    @staticmethod
    def FloatLit(value: float) -> TokenKind: return TokenKind("FloatLit", value)
    @staticmethod
    def StringLit(value: str) -> TokenKind: return TokenKind("StringLit", value)
    @staticmethod
    def CharLit(value: str) -> TokenKind: return TokenKind("CharLit", value)
    @staticmethod
    def ByteLit(value: int) -> TokenKind: return TokenKind("ByteLit", value)
    @staticmethod
    def ByteStringLit(value: Union[bytes, List[int]]) -> TokenKind:
        return TokenKind("ByteStringLit", value)
    @staticmethod
    def RawStringLit(value: str) -> TokenKind: return TokenKind("RawStringLit", value)

    # -- Identifiers --
    @staticmethod
    def Ident(name: str) -> TokenKind: return TokenKind("Ident", name)
    @staticmethod
    def Lifetime(name: str) -> TokenKind: return TokenKind("Lifetime", name)

    # -- Punctuation / Operators --
    @staticmethod
    def LParen() -> TokenKind: return TokenKind("LParen")
    @staticmethod
    def RParen() -> TokenKind: return TokenKind("RParen")
    @staticmethod
    def LBrace() -> TokenKind: return TokenKind("LBrace")
    @staticmethod
    def RBrace() -> TokenKind: return TokenKind("RBrace")
    @staticmethod
    def LBracket() -> TokenKind: return TokenKind("LBracket")
    @staticmethod
    def RBracket() -> TokenKind: return TokenKind("RBracket")
    @staticmethod
    def Comma() -> TokenKind: return TokenKind("Comma")
    @staticmethod
    def Semicolon() -> TokenKind: return TokenKind("Semicolon")
    @staticmethod
    def Colon() -> TokenKind: return TokenKind("Colon")
    @staticmethod
    def DoubleColon() -> TokenKind: return TokenKind("DoubleColon")
    @staticmethod
    def Arrow() -> TokenKind: return TokenKind("Arrow")
    @staticmethod
    def FatArrow() -> TokenKind: return TokenKind("FatArrow")
    @staticmethod
    def Dot() -> TokenKind: return TokenKind("Dot")
    @staticmethod
    def DotDot() -> TokenKind: return TokenKind("DotDot")
    @staticmethod
    def DotDotDot() -> TokenKind: return TokenKind("DotDotDot")
    @staticmethod
    def DotDotEq() -> TokenKind: return TokenKind("DotDotEq")
    @staticmethod
    def Hash() -> TokenKind: return TokenKind("Hash")
    @staticmethod
    def At() -> TokenKind: return TokenKind("At")
    @staticmethod
    def Question() -> TokenKind: return TokenKind("Question")
    @staticmethod
    def Underscore() -> TokenKind: return TokenKind("Underscore")
    @staticmethod
    def Amp() -> TokenKind: return TokenKind("Amp")
    @staticmethod
    def AmpAmp() -> TokenKind: return TokenKind("AmpAmp")
    @staticmethod
    def Pipe() -> TokenKind: return TokenKind("Pipe")
    @staticmethod
    def PipePipe() -> TokenKind: return TokenKind("PipePipe")
    @staticmethod
    def Bang() -> TokenKind: return TokenKind("Bang")
    @staticmethod
    def Eq() -> TokenKind: return TokenKind("Eq")
    @staticmethod
    def EqEq() -> TokenKind: return TokenKind("EqEq")
    @staticmethod
    def Ne() -> TokenKind: return TokenKind("Ne")
    @staticmethod
    def Lt() -> TokenKind: return TokenKind("Lt")
    @staticmethod
    def Le() -> TokenKind: return TokenKind("Le")
    @staticmethod
    def Gt() -> TokenKind: return TokenKind("Gt")
    @staticmethod
    def Ge() -> TokenKind: return TokenKind("Ge")
    @staticmethod
    def Plus() -> TokenKind: return TokenKind("Plus")
    @staticmethod
    def Minus() -> TokenKind: return TokenKind("Minus")
    @staticmethod
    def Star() -> TokenKind: return TokenKind("Star")
    @staticmethod
    def Slash() -> TokenKind: return TokenKind("Slash")
    @staticmethod
    def Percent() -> TokenKind: return TokenKind("Percent")
    @staticmethod
    def Caret() -> TokenKind: return TokenKind("Caret")
    @staticmethod
    def Tilde() -> TokenKind: return TokenKind("Tilde")
    @staticmethod
    def Shl() -> TokenKind: return TokenKind("Shl")
    @staticmethod
    def Shr() -> TokenKind: return TokenKind("Shr")
    @staticmethod
    def PlusEq() -> TokenKind: return TokenKind("PlusEq")
    @staticmethod
    def MinusEq() -> TokenKind: return TokenKind("MinusEq")
    @staticmethod
    def StarEq() -> TokenKind: return TokenKind("StarEq")
    @staticmethod
    def SlashEq() -> TokenKind: return TokenKind("SlashEq")
    @staticmethod
    def PercentEq() -> TokenKind: return TokenKind("PercentEq")
    @staticmethod
    def CaretEq() -> TokenKind: return TokenKind("CaretEq")
    @staticmethod
    def AmpEq() -> TokenKind: return TokenKind("AmpEq")
    @staticmethod
    def PipeEq() -> TokenKind: return TokenKind("PipeEq")
    @staticmethod
    def ShlEq() -> TokenKind: return TokenKind("ShlEq")
    @staticmethod
    def ShrEq() -> TokenKind: return TokenKind("ShrEq")

    # -- EOF --
    @staticmethod
    def Eof() -> TokenKind: return TokenKind("Eof")


# What: Sets for classification methods.
# Why:  O(1) membership test instead of long if-chains.

_KEYWORD_TAGS = frozenset({
    "Fn", "Let", "Mut", "If", "Else", "While", "For", "Loop", "Break",
    "Continue", "Return", "Struct", "Enum", "Trait", "Impl", "Mod", "Pub",
    "Use", "Crate", "Self_", "SelfType", "Super", "Async", "Await", "Move",
    "Ref", "Const", "Static", "Type", "As", "Where", "Dyn", "Match", "In",
    "True", "False", "Extern",
})

_LITERAL_TAGS = frozenset({
    "IntLit", "FloatLit", "StringLit", "CharLit", "ByteLit",
    "ByteStringLit", "RawStringLit",
})

_PUNCTUATION_TAGS = frozenset({
    "LParen", "RParen", "LBrace", "RBrace", "LBracket", "RBracket",
    "Comma", "Semicolon", "Colon", "DoubleColon", "Arrow", "FatArrow",
    "Dot", "DotDot", "DotDotDot", "DotDotEq", "Hash", "At", "Question",
    "Underscore", "Amp", "AmpAmp", "Pipe", "PipePipe", "Bang", "Eq",
    "EqEq", "Ne", "Lt", "Le", "Gt", "Ge", "Plus", "Minus", "Star",
    "Slash", "Percent", "Caret", "Tilde", "Shl", "Shr", "PlusEq",
    "MinusEq", "StarEq", "SlashEq", "PercentEq", "CaretEq", "AmpEq",
    "PipeEq", "ShlEq", "ShrEq",
})


# =============================================================================
# SECTION 3 -- Token
# =============================================================================

@dataclass
class Token:
    """
    What: A single token produced by the lexer.
    Why:  Pairs the syntactic category (kind) with its source location (span).
          The parser consumes a list of Tokens and matches on kind.
    """

    kind: TokenKind
    span: Span

    def __repr__(self) -> str:
        """What: Debug formatting."""
        return f"Token({self.kind!r} @ {self.span!r})"


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/lexer/token.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.1 (Lexer Bootstrap)
# exports: TokenKind, Token, Span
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
# Lines:      369
