"""
UBELoER v4.0.0 Phase 2.1 -- Lexer Package
===========================================
What: Lexical analysis for UBELoER source (.ub files).
Why:  First stage of the self-compiler bootstrap. Converts raw source text
      into a stream of typed tokens with span information.

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .token import TokenKind, Token, Span
from .lexer import Lexer
from .error import LexError, LexErrorKind

__all__ = ["TokenKind", "Token", "Span", "Lexer", "LexError", "LexErrorKind"]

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
# Lines:      14
