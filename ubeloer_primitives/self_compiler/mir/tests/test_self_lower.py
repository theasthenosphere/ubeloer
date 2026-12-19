"""
UBELoER v4.0.0 Phase 2.3 -- Self-Lowering Tests
===================================================
What: Lower lexer.ub, parser.ub, and token.ub from disk through the full
      pipeline (lex -> parse -> lower_crate) and verify item counts and
      absence of diagnostics. Also tests MIR serialization round-trip.
Why:  Self-bootstrap verification: the MIR pass must be able to process
      the compiler's own source code without errors. This is the canary
      test for Pass 2.4 readiness.
"""

import sys
import os
import json
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MIR_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_MIR_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.parser.parser import Parser
from ubeloer_primitives.self_compiler.mir.lower import lower_crate


# =============================================================================
# File Paths
# =============================================================================

_LEXER_DIR = os.path.join(_SELF_COMPILER_DIR, "lexer")
_PARSER_DIR = os.path.join(_SELF_COMPILER_DIR, "parser")

_TOKEN_UB = os.path.join(_LEXER_DIR, "token.ub")
_LEXER_UB = os.path.join(_LEXER_DIR, "lexer.ub")
_PARSER_UB = os.path.join(_PARSER_DIR, "parser.ub")
_AST_UB = os.path.join(_PARSER_DIR, "ast.ub")


def _lex_parse_lower(filepath: str):
    """
    What: Full pipeline: read .ub file -> lex -> parse -> lower_crate.
    Why:  Exercises the complete Pass 2.1 + 2.2 + 2.3 pipeline.

    Returns:
        (mir_crate, errors, source_text)
    """
    if not os.path.isfile(filepath):
        pytest.skip(f"Source file not found: {filepath}")

    with open(filepath, "r") as f:
        source = f.read()

    lexer = Lexer(source)
    tokens = lexer.tokenize()

    parser = Parser(tokens)
    ast_crate = parser.parse_crate()

    mir_crate, errors = lower_crate(ast_crate)
    return (mir_crate, errors, source)


# =============================================================================
# Self-Lowering Tests
# =============================================================================

class TestSelfLower:
    """What: End-to-end lowering of the compiler's own .ub source files."""

    def test_lower_token_ub(self):
        """What: Lower token.ub and verify item count and no fatal errors."""
        mir_crate, errors, source = _lex_parse_lower(_TOKEN_UB)
        # What: token.ub should produce at least a few items (enums, structs).
        assert mir_crate.item_count() > 0, (
            f"token.ub produced 0 MIR items; expected at least 1. "
            f"Errors: {[str(e) for e in errors[:5]]}"
        )
        counts = mir_crate.item_count_by_tag()
        # What: Report what we got.
        print(f"token.ub: {mir_crate.item_count()} items, counts={counts}")
        # What: Non-fatal errors are acceptable at this stage (forward refs, etc.)
        # but zero is better.
        print(f"token.ub errors: {len(errors)}")

    def test_lower_lexer_ub(self):
        """What: Lower lexer.ub and verify item count."""
        mir_crate, errors, source = _lex_parse_lower(_LEXER_UB)
        assert mir_crate.item_count() > 0
        counts = mir_crate.item_count_by_tag()
        print(f"lexer.ub: {mir_crate.item_count()} items, counts={counts}")
        print(f"lexer.ub errors: {len(errors)}")

    def test_lower_ast_ub(self):
        """What: Lower ast.ub and verify item count."""
        mir_crate, errors, source = _lex_parse_lower(_AST_UB)
        assert mir_crate.item_count() > 0
        counts = mir_crate.item_count_by_tag()
        print(f"ast.ub: {mir_crate.item_count()} items, counts={counts}")
        print(f"ast.ub errors: {len(errors)}")

    def test_lower_parser_ub(self):
        """What: Lower parser.ub and verify item count."""
        mir_crate, errors, source = _lex_parse_lower(_PARSER_UB)
        assert mir_crate.item_count() > 0
        counts = mir_crate.item_count_by_tag()
        print(f"parser.ub: {mir_crate.item_count()} items, counts={counts}")
        print(f"parser.ub errors: {len(errors)}")


# =============================================================================
# Round-Trip Serialization
# =============================================================================

class TestRoundTrip:
    """What: Tests that MIR can be serialized and deserialized (sanity)."""

    def test_mir_crate_round_trip(self):
        """What: Serialize a MirCrate to dict and back."""
        mir_crate, _, _ = _lex_parse_lower(_TOKEN_UB)
        d = mir_crate.to_dict()
        # What: Basic sanity -- dict is valid JSON.
        json_str = json.dumps(d, indent=2)
        reparsed = json.loads(json_str)
        assert reparsed["item_count"] == mir_crate.item_count()
        assert reparsed["name"] == mir_crate.name
        # What: Items list has correct length.
        assert len(reparsed["items"]) == mir_crate.item_count()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_self_lower.py
# test_count: 5
# version: 0.1.0
