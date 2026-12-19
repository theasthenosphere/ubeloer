"""
UBELoER v4.0.0 Phase 2.3 -- Type Inference Tests
===================================================
What: Tests for the Hindley-Milner-Damas type inference engine.
Why:  Validates monomorphic inference, generic inference, trait-bounded inference,
      unification, occurs check, and error reporting.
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
    Expr, LitKind, BinOp, UnaryOp, Type, Path, PathSegment, Pattern,
    Param, Stmt, Arm,
)
from ubeloer_primitives.self_compiler.mir.mir import (
    Ty, IntTy, UIntTy, FloatTy, Mutability, Region,
)
from ubeloer_primitives.self_compiler.mir.type_inference import (
    TypeContext, unify, infer_expr, infer_stmt, infer_pattern,
    ast_type_to_mir_ty,
)
from ubeloer_primitives.self_compiler.mir.diagnostics import TypeError


# =============================================================================
# Monomorphic Inference
# =============================================================================

class TestMonomorphicInference:
    """What: Tests for inference of concrete (non-generic) types."""

    def test_int_literal(self):
        """What: Integer literal defaults to i32."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.Int(42))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_int(IntTy.I32)

    def test_float_literal(self):
        """What: Float literal defaults to f64."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.Float(3.14))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_float(FloatTy.F64)

    def test_bool_literal(self):
        """What: Bool literal infers to bool."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.Bool(True))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_bool()

    def test_string_literal(self):
        """What: String literal infers to &'static str."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.String_("hello"))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.tag == "Ref"

    def test_char_literal(self):
        """What: Char literal infers to char."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.Char('x'))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_char()

    def test_tuple_expression(self):
        """What: Tuple expression infers element types."""
        ctx = TypeContext()
        expr = Expr.TupleExpr([
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Bool(True)),
        ])
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.tag == "Tuple"
        assert len(ty.data) == 2

    def test_array_expression(self):
        """What: Array expression infers element type and length."""
        ctx = TypeContext()
        expr = Expr.ArrayExpr([
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Int(2)),
            Expr.Lit(LitKind.Int(3)),
        ])
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.tag == "Array"
        elem, count = ty.data
        assert count == 3

    def test_binary_add(self):
        """What: Addition of two integers produces an integer."""
        ctx = TypeContext()
        expr = Expr.Binary(
            BinOp.Add(),
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Int(2)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.is_integer()

    def test_binary_comparison(self):
        """What: Comparison operators produce bool."""
        ctx = TypeContext()
        expr = Expr.Binary(
            BinOp.Eq(),
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Int(2)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_bool()

    def test_binary_logical(self):
        """What: Logical AND/OR produce bool."""
        ctx = TypeContext()
        expr = Expr.Binary(
            BinOp.And(),
            Expr.Lit(LitKind.Bool(True)),
            Expr.Lit(LitKind.Bool(False)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_bool()

    def test_unary_negation(self):
        """What: Unary negation preserves numeric type."""
        ctx = TypeContext()
        expr = Expr.Unary(
            UnaryOp.Neg(),
            Expr.Lit(LitKind.Int(42)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.is_integer()

    def test_unary_not_bool(self):
        """What: Logical NOT on bool produces bool."""
        ctx = TypeContext()
        expr = Expr.Unary(
            UnaryOp.Not(),
            Expr.Lit(LitKind.Bool(True)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_bool()

    def test_unit_expression(self):
        """What: Empty tuple is unit type."""
        ctx = TypeContext()
        expr = Expr.TupleExpr([])
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.is_unit()


# =============================================================================
# Unification
# =============================================================================

class TestUnification:
    """What: Tests for the unification algorithm."""

    def test_identical_types_unify(self):
        """What: Identical concrete types unify without error."""
        ctx = TypeContext()
        err = unify(Ty.mk_int(IntTy.I32), Ty.mk_int(IntTy.I32), ctx)
        assert err is None

    def test_different_types_fail(self):
        """What: Different concrete types fail to unify."""
        ctx = TypeContext()
        err = unify(Ty.mk_int(IntTy.I32), Ty.mk_bool(), ctx)
        assert err is not None
        assert "mismatch" in str(err).lower()

    def test_infer_var_binds(self):
        """What: An inference variable unifies with any concrete type."""
        ctx = TypeContext()
        t = ctx.fresh_infer()
        err = unify(t, Ty.mk_int(IntTy.I32), ctx)
        assert err is None
        assert ctx.resolve(t) == Ty.mk_int(IntTy.I32)

    def test_two_infer_vars_chain(self):
        """What: Two inference variables can be chained."""
        ctx = TypeContext()
        a = ctx.fresh_infer()
        b = ctx.fresh_infer()
        err1 = unify(a, b, ctx)
        assert err1 is None
        err2 = unify(b, Ty.mk_bool(), ctx)
        assert err2 is None
        assert ctx.resolve(a) == Ty.mk_bool()

    def test_occurs_check(self):
        """What: Occurs check prevents infinite types."""
        ctx = TypeContext()
        a = ctx.fresh_infer()
        err = unify(a, Ty.mk_tuple([a]), ctx)
        assert err is not None
        assert "infinite" in str(err).lower()

    def test_tuple_unification(self):
        """What: Tuples unify element-wise."""
        ctx = TypeContext()
        t1 = Ty.mk_tuple([Ty.mk_int(IntTy.I32), ctx.fresh_infer()])
        t2 = Ty.mk_tuple([Ty.mk_int(IntTy.I32), Ty.mk_bool()])
        err = unify(t1, t2, ctx)
        assert err is None

    def test_tuple_length_mismatch(self):
        """What: Tuples of different lengths fail to unify."""
        ctx = TypeContext()
        t1 = Ty.mk_tuple([Ty.mk_int(IntTy.I32)])
        t2 = Ty.mk_tuple([Ty.mk_int(IntTy.I32), Ty.mk_bool()])
        err = unify(t1, t2, ctx)
        assert err is not None

    def test_ref_unification(self):
        """What: References unify inner types and mutability."""
        ctx = TypeContext()
        t1 = Ty.mk_ref(Region(), Ty.mk_int(IntTy.I32), Mutability.IMMUT)
        t2 = Ty.mk_ref(Region(), Ty.mk_int(IntTy.I32), Mutability.IMMUT)
        err = unify(t1, t2, ctx)
        assert err is None

    def test_ref_mutability_mismatch(self):
        """What: References with different mutability fail to unify."""
        ctx = TypeContext()
        t1 = Ty.mk_ref(Region(), Ty.mk_int(IntTy.I32), Mutability.IMMUT)
        t2 = Ty.mk_ref(Region(), Ty.mk_int(IntTy.I32), Mutability.MUT)
        err = unify(t1, t2, ctx)
        assert err is not None

    def test_never_unifies_with_anything(self):
        """What: Never type unifies with any type."""
        ctx = TypeContext()
        err = unify(Ty.mk_never(), Ty.mk_int(IntTy.I32), ctx)
        assert err is None

    def test_error_unifies_with_anything(self):
        """What: Error type unifies with any type (error propagation)."""
        ctx = TypeContext()
        err = unify(Ty.mk_error(), Ty.mk_bool(), ctx)
        assert err is None


# =============================================================================
# Generic Inference
# =============================================================================

class TestGenericInference:
    """What: Tests for inference with generic types and function calls."""

    def test_variable_lookup(self):
        """What: Variable lookup returns bound type."""
        ctx = TypeContext()
        ctx.bind("x", Ty.mk_int(IntTy.I32))
        expr = Expr.PathExpr(Path(segments=[PathSegment("x")]))
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_int(IntTy.I32)

    def test_fn_call_return_type(self):
        """What: Function call infers return type from registry."""
        ctx = TypeContext()
        ctx.register_fn("foo", [Ty.mk_int(IntTy.I32)], Ty.mk_bool())
        expr = Expr.Call(
            Expr.PathExpr(Path(segments=[PathSegment("foo")])),
            [Expr.Lit(LitKind.Int(42))],
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_bool()

    def test_fn_call_arg_count_mismatch(self):
        """What: Wrong argument count produces error."""
        ctx = TypeContext()
        ctx.register_fn("foo", [Ty.mk_int(IntTy.I32)], Ty.mk_bool())
        expr = Expr.Call(
            Expr.PathExpr(Path(segments=[PathSegment("foo")])),
            [],
        )
        ty, _ = infer_expr(expr, ctx)
        # What: Error is recorded in ctx, type is Error sentinel.
        assert ctx.errors or ty.is_error()

    def test_if_branches_unify(self):
        """What: If/else branches must have the same type."""
        ctx = TypeContext()
        expr = Expr.IfExpr(
            Expr.Lit(LitKind.Bool(True)),
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Int(2)),
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty.is_integer()

    def test_expected_type_constrains_literal(self):
        """What: Expected type flows down to constrain literal inference."""
        ctx = TypeContext()
        expr = Expr.Lit(LitKind.Int(42))
        ty, err = infer_expr(expr, ctx, expected_ty=Ty.mk_int(IntTy.I64))
        assert err is None
        assert ty == Ty.mk_int(IntTy.I64)


# =============================================================================
# Trait-Bounded Inference
# =============================================================================

class TestTraitBoundedInference:
    """What: Tests for trait obligation collection during inference."""

    def test_method_call_records_obligation(self):
        """What: Method call on unknown type records a trait obligation."""
        ctx = TypeContext()
        ctx.bind("x", Ty.mk_path("MyType"))
        expr = Expr.MethodCall(
            Expr.PathExpr(Path(segments=[PathSegment("x")])),
            "unknown_method",
            [],
        )
        ty, err = infer_expr(expr, ctx)
        assert len(ctx.obligations) > 0

    def test_vec_method_known(self):
        """What: Known Vec methods return correct types."""
        ctx = TypeContext()
        ctx.bind("v", Ty.mk_path("Vec"))
        expr = Expr.MethodCall(
            Expr.PathExpr(Path(segments=[PathSegment("v")])),
            "len",
            [],
        )
        ty, err = infer_expr(expr, ctx)
        assert err is None
        assert ty == Ty.mk_uint(UIntTy.USIZE)


# =============================================================================
# AST Type Conversion
# =============================================================================

class TestAstTypeConversion:
    """What: Tests for converting AST types to MIR types."""

    def test_primitive_i32(self):
        ctx = TypeContext()
        ast_ty = Type.PathType(Path(segments=[PathSegment("i32")]))
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty == Ty.mk_int(IntTy.I32)

    def test_primitive_bool(self):
        ctx = TypeContext()
        ast_ty = Type.PathType(Path(segments=[PathSegment("bool")]))
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty == Ty.mk_bool()

    def test_reference_type(self):
        ctx = TypeContext()
        ast_ty = Type.RefType(
            Type.PathType(Path(segments=[PathSegment("i32")])),
            is_mut=False,
        )
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty.tag == "Ref"

    def test_tuple_type(self):
        ctx = TypeContext()
        ast_ty = Type.TupleType([
            Type.PathType(Path(segments=[PathSegment("i32")])),
            Type.PathType(Path(segments=[PathSegment("bool")])),
        ])
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty.tag == "Tuple"

    def test_never_type(self):
        ctx = TypeContext()
        ast_ty = Type.NeverType()
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty == Ty.mk_never()

    def test_infer_type(self):
        ctx = TypeContext()
        ast_ty = Type.InferType()
        ty = ast_type_to_mir_ty(ast_ty, ctx)
        assert ty.tag == "Infer"


# =============================================================================
# Statement and Pattern Inference
# =============================================================================

class TestStmtPatternInference:
    """What: Tests for statement and pattern type inference."""

    def test_let_with_annotation(self):
        """What: Let binding with type annotation binds correctly."""
        ctx = TypeContext()
        stmt = Stmt.LetStmt(
            Pattern.IdentPat("x"),
            Type.PathType(Path(segments=[PathSegment("i32")])),
            Expr.Lit(LitKind.Int(42)),
        )
        infer_stmt(stmt, ctx)
        assert ctx.lookup("x") == Ty.mk_int(IntTy.I32)

    def test_let_without_annotation(self):
        """What: Let binding without annotation infers from initializer."""
        ctx = TypeContext()
        stmt = Stmt.LetStmt(
            Pattern.IdentPat("x"),
            None,
            Expr.Lit(LitKind.Int(42)),
        )
        infer_stmt(stmt, ctx)
        resolved = ctx.resolve(ctx.lookup("x"))
        assert resolved.is_integer()

    def test_wildcard_pattern(self):
        """What: Wildcard pattern does not bind a name."""
        ctx = TypeContext()
        infer_pattern(Pattern.Wildcard(), Ty.mk_int(IntTy.I32), ctx)
        assert ctx.lookup("_") is None

    def test_tuple_pattern_destructuring(self):
        """What: Tuple pattern binds sub-pattern types."""
        ctx = TypeContext()
        pat = Pattern.TuplePat([
            Pattern.IdentPat("a"),
            Pattern.IdentPat("b"),
        ])
        ty = Ty.mk_tuple([Ty.mk_int(IntTy.I32), Ty.mk_bool()])
        infer_pattern(pat, ty, ctx)
        assert ctx.lookup("a") == Ty.mk_int(IntTy.I32)
        assert ctx.lookup("b") == Ty.mk_bool()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_type_inference.py
# test_count: 35
# version: 0.1.0
