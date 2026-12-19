"""
UBELoER v4.0.0 Phase 2.3 -- Const Evaluation Tests
=====================================================
What: Tests for compile-time constant evaluation.
Why:  Validates arithmetic, struct construction, array length evaluation,
      and non-const error detection.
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

from ubeloer_primitives.self_compiler.parser.ast import (
    Expr, LitKind, BinOp, UnaryOp, Path, PathSegment, Pattern, Stmt, Type,
)
from ubeloer_primitives.self_compiler.mir.const_eval import (
    const_eval_expr, eval_const_item, eval_array_length,
    eval_enum_discriminant, ConstEnv,
)
from ubeloer_primitives.self_compiler.mir.mir import Const, Ty, IntTy
from ubeloer_primitives.self_compiler.mir.diagnostics import ConstEvalError


# =============================================================================
# Arithmetic
# =============================================================================

class TestConstArithmetic:
    """What: Tests for compile-time arithmetic evaluation."""

    def test_int_literal(self):
        result = const_eval_expr(Expr.Lit(LitKind.Int(42)))
        assert result.tag == "Scalar"
        val, _ = result.data
        assert val == 42

    def test_float_literal(self):
        result = const_eval_expr(Expr.Lit(LitKind.Float(3.14)))
        assert result.tag == "Scalar"
        val, _ = result.data
        assert abs(val - 3.14) < 0.001

    def test_bool_literal(self):
        result = const_eval_expr(Expr.Lit(LitKind.Bool(True)))
        assert result.tag == "Scalar"
        val, _ = result.data
        assert val is True

    def test_addition(self):
        expr = Expr.Binary(BinOp.Add(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 3

    def test_subtraction(self):
        expr = Expr.Binary(BinOp.Sub(), Expr.Lit(LitKind.Int(10)), Expr.Lit(LitKind.Int(3)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 7

    def test_multiplication(self):
        expr = Expr.Binary(BinOp.Mul(), Expr.Lit(LitKind.Int(6)), Expr.Lit(LitKind.Int(7)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 42

    def test_division(self):
        expr = Expr.Binary(BinOp.Div(), Expr.Lit(LitKind.Int(10)), Expr.Lit(LitKind.Int(3)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 3  # What: Integer division.

    def test_remainder(self):
        expr = Expr.Binary(BinOp.Rem(), Expr.Lit(LitKind.Int(10)), Expr.Lit(LitKind.Int(3)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 1

    def test_negation(self):
        expr = Expr.Unary(UnaryOp.Neg(), Expr.Lit(LitKind.Int(42)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == -42

    def test_logical_not(self):
        expr = Expr.Unary(UnaryOp.Not(), Expr.Lit(LitKind.Bool(True)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val is False

    def test_comparison_lt(self):
        expr = Expr.Binary(BinOp.Lt(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val is True

    def test_comparison_eq(self):
        expr = Expr.Binary(BinOp.Eq(), Expr.Lit(LitKind.Int(5)), Expr.Lit(LitKind.Int(5)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val is True

    def test_bitwise_and(self):
        expr = Expr.Binary(BinOp.BitAnd(), Expr.Lit(LitKind.Int(0b1010)), Expr.Lit(LitKind.Int(0b1100)))
        result = const_eval_expr(expr)
        val, _ = result.data
        assert val == 0b1000

    def test_nested_expression(self):
        """What: (1 + 2) * 3 == 9."""
        inner = Expr.Binary(BinOp.Add(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)))
        outer = Expr.Binary(BinOp.Mul(), inner, Expr.Lit(LitKind.Int(3)))
        result = const_eval_expr(outer)
        val, _ = result.data
        assert val == 9


# =============================================================================
# Const Struct
# =============================================================================

class TestConstStruct:
    """What: Tests for const struct literal evaluation."""

    def test_const_tuple(self):
        expr = Expr.TupleExpr([Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Bool(True))])
        result = const_eval_expr(expr)
        assert result.tag == "Aggregate"
        fields, _ = result.data
        assert len(fields) == 2

    def test_const_array(self):
        expr = Expr.ArrayExpr([Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)), Expr.Lit(LitKind.Int(3))])
        result = const_eval_expr(expr)
        assert result.tag == "Aggregate"
        fields, _ = result.data
        assert len(fields) == 3


# =============================================================================
# Array Length and Enum Discriminant
# =============================================================================

class TestArrayLengthAndDiscriminant:
    """What: Tests for array length and enum discriminant evaluation."""

    def test_array_length_literal(self):
        length = eval_array_length(Expr.Lit(LitKind.Int(10)))
        assert length == 10

    def test_array_length_expression(self):
        expr = Expr.Binary(BinOp.Add(), Expr.Lit(LitKind.Int(3)), Expr.Lit(LitKind.Int(7)))
        length = eval_array_length(expr)
        assert length == 10

    def test_array_length_negative_fails(self):
        with pytest.raises(ConstEvalError):
            eval_array_length(Expr.Unary(UnaryOp.Neg(), Expr.Lit(LitKind.Int(1))))

    def test_enum_discriminant(self):
        disc = eval_enum_discriminant(Expr.Lit(LitKind.Int(42)))
        assert disc == 42

    def test_enum_discriminant_expression(self):
        expr = Expr.Binary(BinOp.Mul(), Expr.Lit(LitKind.Int(6)), Expr.Lit(LitKind.Int(7)))
        disc = eval_enum_discriminant(expr)
        assert disc == 42


# =============================================================================
# Non-Const Errors
# =============================================================================

class TestNonConstErrors:
    """What: Tests that non-const expressions produce ConstEvalError."""

    def test_fn_call_rejected(self):
        expr = Expr.Call(
            Expr.PathExpr(Path(segments=[PathSegment("foo")])),
            [],
        )
        with pytest.raises(ConstEvalError, match="function call"):
            const_eval_expr(expr)

    def test_division_by_zero(self):
        expr = Expr.Binary(BinOp.Div(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(0)))
        with pytest.raises(ConstEvalError, match="division by zero"):
            const_eval_expr(expr)

    def test_remainder_by_zero(self):
        expr = Expr.Binary(BinOp.Rem(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(0)))
        with pytest.raises(ConstEvalError, match="divisor of zero"):
            const_eval_expr(expr)

    def test_unresolved_path(self):
        expr = Expr.PathExpr(Path(segments=[PathSegment("UNKNOWN_CONST")]))
        with pytest.raises(ConstEvalError, match="unresolved"):
            const_eval_expr(expr)


# =============================================================================
# Const Item Evaluation
# =============================================================================

class TestConstItemEval:
    """What: Tests for const item declaration and reference."""

    def test_const_item_registered(self):
        env = ConstEnv()
        result = eval_const_item("X", None, Expr.Lit(LitKind.Int(42)), env)
        assert result.tag == "Scalar"
        val, _ = result.data
        assert val == 42
        # What: Should be retrievable.
        assert env.lookup("X") is not None

    def test_const_item_referenced(self):
        env = ConstEnv()
        eval_const_item("X", None, Expr.Lit(LitKind.Int(10)), env)
        # What: Reference X in another expression.
        expr = Expr.Binary(
            BinOp.Add(),
            Expr.PathExpr(Path(segments=[PathSegment("X")])),
            Expr.Lit(LitKind.Int(5)),
        )
        result = const_eval_expr(expr, env)
        val, _ = result.data
        assert val == 15


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_const_eval.py
# test_count: 26
# version: 0.1.0
