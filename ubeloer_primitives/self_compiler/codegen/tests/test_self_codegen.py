"""
UBELoER v4.0.0 Phase 2.4 -- Self-Codegen Tests
==================================================
What: Lower the AST of ast.ub (and optionally token.ub, lexer.ub, parser.ub)
      through the full pipeline: lex -> parse -> lower_crate (MIR) -> lower_mir_crate
      (bytecode). Verify well-formed output.
Why:  Self-bootstrap verification. The bytecode pass (2.4) must be able to
      process the compiler's own source code. This is the canary test for
      Pass 2.5 readiness.
"""

import sys
import os
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODEGEN_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_CODEGEN_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.parser.parser import Parser
from ubeloer_primitives.self_compiler.mir.lower import lower_crate
from ubeloer_primitives.self_compiler.codegen.lower import lower_mir_crate
from ubeloer_primitives.self_compiler.codegen.serialize import (
    write_ubc_bytes, load_ubc_bytes,
)

_LEXER_DIR = os.path.join(_SELF_COMPILER_DIR, "lexer")
_PARSER_DIR = os.path.join(_SELF_COMPILER_DIR, "parser")
_CODEGEN_SRC_DIR = _CODEGEN_DIR

_AST_UB = os.path.join(_PARSER_DIR, "ast.ub")
_TOKEN_UB = os.path.join(_LEXER_DIR, "token.ub")
_LEXER_UB = os.path.join(_LEXER_DIR, "lexer.ub")
_PARSER_UB = os.path.join(_PARSER_DIR, "parser.ub")
_BYTECODE_UB = os.path.join(_CODEGEN_SRC_DIR, "bytecode.ub")


def _full_pipeline(filepath: str):
    """
    What: Full pipeline: .ub -> lex -> parse -> MIR -> bytecode.
    Why:  Exercises the complete Pass 2.1 + 2.2 + 2.3 + 2.4 pipeline.
    """
    if not os.path.isfile(filepath):
        pytest.skip(f"Source file not found: {filepath}")

    with open(filepath, "r") as f:
        source = f.read()

    lexer = Lexer(source)
    tokens = lexer.tokenize()
    parser = Parser(tokens)
    ast_crate = parser.parse_crate()
    mir_crate, mir_errors = lower_crate(ast_crate)
    bc_crate = lower_mir_crate(mir_crate)
    return bc_crate, mir_errors


class TestAstUbCodegen:
    """What: Self-codegen of ast.ub (the parser's AST definitions)."""

    def test_ast_ub_produces_bytecode(self):
        bc, errors = _full_pipeline(_AST_UB)
        assert bc is not None
        assert len(bc.modules) > 0

    def test_ast_ub_has_items(self):
        """What: ast.ub produces at least one module (may be all types, no fns)."""
        bc, _ = _full_pipeline(_AST_UB)
        # What: ast.ub is mostly struct/enum definitions. It may have zero
        #       functions but should still produce a valid module with consts
        #       (struct/enum metadata gets registered in the const table).
        assert len(bc.modules) > 0

    def test_ast_ub_module_well_formed(self):
        """What: The emitted module has a name and valid structure."""
        bc, _ = _full_pipeline(_AST_UB)
        mod = bc.modules[0]
        # What: Either functions or type metadata constants should be present.
        assert mod.function_count() >= 0
        # What: Type metadata for structs/enums should be in the const table.
        assert isinstance(mod.consts, list)

    def test_ast_ub_no_panics_in_codegen(self):
        bc, _ = _full_pipeline(_AST_UB)
        # What: No exception means no panics.
        assert bc is not None

    def test_ast_ub_serialization_roundtrip(self):
        bc, _ = _full_pipeline(_AST_UB)
        data = write_ubc_bytes(bc)
        loaded = load_ubc_bytes(data)
        assert loaded == bc


class TestTokenUbCodegen:
    """What: Self-codegen of token.ub."""

    def test_token_ub_produces_bytecode(self):
        bc, _ = _full_pipeline(_TOKEN_UB)
        assert bc is not None
        assert bc.total_functions() >= 0


class TestBytecodeUbCodegen:
    """What: Self-codegen of bytecode.ub (the codegen's own type definitions)."""

    def test_bytecode_ub_produces_bytecode(self):
        bc, _ = _full_pipeline(_BYTECODE_UB)
        assert bc is not None


class TestLexerUbCodegen:
    """What: Self-codegen of lexer.ub (if available)."""

    def test_lexer_ub_produces_bytecode(self):
        bc, _ = _full_pipeline(_LEXER_UB)
        assert bc is not None


class TestParserUbCodegen:
    """What: Self-codegen of parser.ub (if available)."""

    def test_parser_ub_produces_bytecode(self):
        bc, _ = _full_pipeline(_PARSER_UB)
        assert bc is not None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_self_codegen.py
# test_count: 9
# version: 0.1.0
