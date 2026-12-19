"""
UBELoER v4.0.0 Phase 2.3 -- Compile-Time Constant Evaluation
===============================================================
What: Limited interpreter for compile-time evaluation of const items, array
      lengths, enum discriminants, and const-evaluable expressions.
Why:  Certain expressions must be evaluated at compile time: `const X: i32 = 1 + 2`,
      `[0u8; N]` where N is a const, enum discriminant values. This module evaluates
      those expressions in a restricted interpreter that supports arithmetic, type
      casts, struct/tuple construction, and pattern matching, but rejects anything
      that requires runtime (function calls to non-const fns, I/O, etc.).

Design:
    - Only processes AST Expr nodes (not MIR -- const eval runs during lowering).
    - Returns Const values from mir.py.
    - Errors out with ConstEvalError for non-const expressions.

Owns: ConstEnv, const_eval_expr, eval_const_item, eval_array_length, eval_enum_discriminant
Depends on: __future__, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Union

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.parser import ast
from ubeloer_primitives.self_compiler.mir.mir import (
    Ty, IntTy, UIntTy, FloatTy, Const,
)
from ubeloer_primitives.self_compiler.mir.diagnostics import ConstEvalError


# =============================================================================
# SECTION 1 -- Const Environment
# =============================================================================

class ConstEnv:
    """
    What: Environment for compile-time constant evaluation.
    Why:  Holds known const bindings (from const items and const fn params)
          so that references to previously-defined consts can be resolved.
    """

    def __init__(self) -> None:
        # What: Map from const item name to its evaluated value.
        self.bindings: Dict[str, Any] = {}

    def define(self, name: str, value: Any) -> None:
        """What: Register a const binding."""
        self.bindings[name] = value

    def lookup(self, name: str) -> Optional[Any]:
        """What: Look up a const binding by name."""
        return self.bindings.get(name)


# =============================================================================
# SECTION 2 -- Const Evaluator
# =============================================================================

def const_eval_expr(expr: ast.Expr, env: Optional[ConstEnv] = None) -> Const:
    """
    What: Evaluate a compile-time constant expression.
    Why:  Produces a Const value for use in MIR (array lengths, const items,
          enum discriminants).

    Raises:
        ConstEvalError: If the expression is not const-evaluable.
    """
    if env is None:
        env = ConstEnv()

    if expr is None:
        return Const.zero_sized(Ty.mk_unit())

    tag = expr.tag

    if tag == "Lit":
        return _eval_lit(expr.data)

    if tag == "Unary":
        return _eval_unary(expr.data, env)

    if tag == "Binary":
        return _eval_binary(expr.data, env)

    if tag == "Path":
        return _eval_path(expr.data, env)

    if tag == "Tuple":
        elems = expr.data or []
        elem_consts = [const_eval_expr(e, env) for e in elems]
        return Const.aggregate(elem_consts, Ty.mk_tuple([Ty.mk_unit()] * len(elems)))

    if tag == "Array":
        elems = expr.data or []
        elem_consts = [const_eval_expr(e, env) for e in elems]
        return Const.aggregate(elem_consts, Ty.mk_array(Ty.mk_unit(), len(elems)))

    if tag == "Struct":
        return _eval_struct(expr.data, env)

    if tag == "If":
        return _eval_if(expr.data, env)

    if tag == "Block":
        return _eval_block(expr.data, env)

    if tag == "As":
        return _eval_cast(expr.data, env)

    if tag == "Paren":
        return const_eval_expr(expr.data, env)

    if tag == "Call":
        raise ConstEvalError(
            f"function calls are not allowed in const context",
            span=expr.span,
            hint="only const fn can be called in const expressions",
        )

    raise ConstEvalError(
        f"expression `{tag}` is not const-evaluable",
        span=expr.span,
    )


# =============================================================================
# SECTION 3 -- Evaluation Helpers
# =============================================================================

def _eval_lit(lit: Any) -> Const:
    """What: Evaluate a literal to a Const."""
    if not hasattr(lit, "tag"):
        return Const.scalar(0, Ty.mk_int(IntTy.I32))

    tag = lit.tag
    val = lit.value if hasattr(lit, "value") else None

    if tag == "Int":
        return Const.scalar(val or 0, Ty.mk_int(IntTy.I32))

    if tag == "Float":
        return Const.scalar(val or 0.0, Ty.mk_float(FloatTy.F64))

    if tag == "Bool":
        return Const.scalar(bool(val), Ty.mk_bool())

    if tag == "Char":
        return Const.scalar(val or '\0', Ty.mk_char())

    if tag in ("String", "RawString"):
        return Const.scalar(val or "", Ty.mk_str())

    if tag == "Byte":
        return Const.scalar(val or 0, Ty.mk_uint(UIntTy.U8))

    return Const.scalar(0, Ty.mk_int(IntTy.I32))


def _eval_unary(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a unary operation at compile time."""
    inner = const_eval_expr(data["expr"], env)
    op = data["op"]
    op_tag = op.tag if hasattr(op, "tag") else str(op)

    if inner.tag != "Scalar":
        raise ConstEvalError(f"cannot apply unary `{op_tag}` to non-scalar const")

    val, ty = inner.data

    if op_tag == "Neg":
        if isinstance(val, (int, float)):
            return Const.scalar(-val, ty)
        raise ConstEvalError(f"cannot negate `{type(val).__name__}`")

    if op_tag == "Not":
        if isinstance(val, bool):
            return Const.scalar(not val, ty)
        if isinstance(val, int):
            return Const.scalar(~val, ty)
        raise ConstEvalError(f"cannot bitwise-not `{type(val).__name__}`")

    raise ConstEvalError(f"unsupported const unary operator: `{op_tag}`")


def _eval_binary(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a binary operation at compile time."""
    lhs = const_eval_expr(data["lhs"], env)
    rhs = const_eval_expr(data["rhs"], env)
    op = data["op"]
    op_tag = op.tag if hasattr(op, "tag") else str(op)

    if lhs.tag != "Scalar" or rhs.tag != "Scalar":
        raise ConstEvalError(
            f"cannot apply binary `{op_tag}` to non-scalar consts"
        )

    lval, lty = lhs.data
    rval, rty = rhs.data

    # What: Arithmetic operations.
    if op_tag == "Add":
        return Const.scalar(lval + rval, lty)
    if op_tag == "Sub":
        return Const.scalar(lval - rval, lty)
    if op_tag == "Mul":
        return Const.scalar(lval * rval, lty)
    if op_tag == "Div":
        if rval == 0:
            raise ConstEvalError("division by zero in const evaluation")
        if isinstance(lval, int) and isinstance(rval, int):
            return Const.scalar(lval // rval, lty)
        return Const.scalar(lval / rval, lty)
    if op_tag == "Rem":
        if rval == 0:
            raise ConstEvalError("remainder with divisor of zero in const evaluation")
        return Const.scalar(lval % rval, lty)

    # What: Bitwise operations.
    if op_tag == "BitAnd":
        return Const.scalar(lval & rval, lty)
    if op_tag == "BitOr":
        return Const.scalar(lval | rval, lty)
    if op_tag == "BitXor":
        return Const.scalar(lval ^ rval, lty)
    if op_tag == "Shl":
        return Const.scalar(lval << rval, lty)
    if op_tag == "Shr":
        return Const.scalar(lval >> rval, lty)

    # What: Comparison operations.
    if op_tag == "Eq":
        return Const.scalar(lval == rval, Ty.mk_bool())
    if op_tag == "Ne":
        return Const.scalar(lval != rval, Ty.mk_bool())
    if op_tag == "Lt":
        return Const.scalar(lval < rval, Ty.mk_bool())
    if op_tag == "Gt":
        return Const.scalar(lval > rval, Ty.mk_bool())
    if op_tag == "Le":
        return Const.scalar(lval <= rval, Ty.mk_bool())
    if op_tag == "Ge":
        return Const.scalar(lval >= rval, Ty.mk_bool())

    # What: Logical operations.
    if op_tag == "And":
        return Const.scalar(bool(lval) and bool(rval), Ty.mk_bool())
    if op_tag == "Or":
        return Const.scalar(bool(lval) or bool(rval), Ty.mk_bool())

    raise ConstEvalError(f"unsupported const binary operator: `{op_tag}`")


def _eval_path(path: Any, env: ConstEnv) -> Const:
    """What: Evaluate a path expression (const reference) in const context."""
    if path and hasattr(path, "segments") and path.segments:
        name = path.segments[0].ident

        # What: Check environment for known const values.
        val = env.lookup(name)
        if val is not None:
            if isinstance(val, Const):
                return val
            return Const.scalar(val, Ty.mk_int(IntTy.I32))

        # What: Boolean literals.
        if name == "true":
            return Const.scalar(True, Ty.mk_bool())
        if name == "false":
            return Const.scalar(False, Ty.mk_bool())

    raise ConstEvalError(
        f"unresolved const reference: `{path}`",
        hint="only previously-defined const items can be referenced in const context",
    )


def _eval_struct(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a struct literal in const context."""
    fields = data.get("fields") or []
    field_consts = [const_eval_expr(fexpr, env) for _, fexpr in fields]

    name = ""
    path = data.get("path")
    if path and hasattr(path, "segments") and path.segments:
        name = path.segments[0].ident

    return Const.aggregate(field_consts, Ty.mk_path(name))


def _eval_if(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a const-if expression."""
    cond = const_eval_expr(data["cond"], env)
    if cond.tag != "Scalar":
        raise ConstEvalError("const-if condition must be a scalar")

    cond_val, _ = cond.data
    if cond_val:
        return const_eval_expr(data["then"], env)
    elif data.get("else"):
        return const_eval_expr(data["else"], env)
    return Const.zero_sized(Ty.mk_unit())


def _eval_block(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a const block expression."""
    stmts = data.get("stmts") or []
    for stmt in stmts:
        if hasattr(stmt, "tag") and stmt.tag == "Let":
            sdata = stmt.data
            if sdata.get("init"):
                val = const_eval_expr(sdata["init"], env)
                if sdata.get("pat") and sdata["pat"].tag == "Ident":
                    pat_data = sdata["pat"].data
                    name = pat_data["name"] if isinstance(pat_data, dict) else str(pat_data)
                    env.define(name, val)
        # What: Expression/semi statements are ignored in const blocks.

    tail = data.get("expr")
    if tail:
        return const_eval_expr(tail, env)
    return Const.zero_sized(Ty.mk_unit())


def _eval_cast(data: dict, env: ConstEnv) -> Const:
    """What: Evaluate a const type cast."""
    inner = const_eval_expr(data["expr"], env)
    if inner.tag != "Scalar":
        raise ConstEvalError("const cast requires a scalar value")

    val, _ = inner.data
    # What: For const eval, we just change the type tag.
    # Full numeric conversion would be done at codegen time.
    from ubeloer_primitives.self_compiler.mir.type_inference import ast_type_to_mir_ty, TypeContext
    target_ty = ast_type_to_mir_ty(data["ty"], TypeContext())
    return Const.scalar(val, target_ty)


# =============================================================================
# SECTION 4 -- Const Item Evaluation
# =============================================================================

def eval_const_item(name: str, ty_ast: Any, value_expr: ast.Expr,
                    env: Optional[ConstEnv] = None) -> Const:
    """
    What: Evaluate a const item declaration and register it in the environment.
    Why:  `const X: i32 = 1 + 2;` must be evaluated at compile time and made
          available for subsequent const references.

    Returns:
        The evaluated Const value.
    """
    if env is None:
        env = ConstEnv()

    result = const_eval_expr(value_expr, env)
    env.define(name, result)
    return result


def eval_array_length(size_expr: ast.Expr, env: Optional[ConstEnv] = None) -> int:
    """
    What: Evaluate an array length expression to an integer.
    Why:  `[T; N]` requires N to be a compile-time constant integer.

    Raises:
        ConstEvalError: If the expression is not a constant integer.
    """
    result = const_eval_expr(size_expr, env)
    if result.tag != "Scalar":
        raise ConstEvalError("array length must be a constant integer")
    val, _ = result.data
    if not isinstance(val, int):
        raise ConstEvalError(f"array length must be an integer, got {type(val).__name__}")
    if val < 0:
        raise ConstEvalError(f"array length must be non-negative, got {val}")
    return val


def eval_enum_discriminant(disc_expr: ast.Expr,
                           env: Optional[ConstEnv] = None) -> int:
    """
    What: Evaluate an enum discriminant expression to an integer.
    Why:  Explicit discriminants like `Foo = 42` must be compile-time integers.

    Raises:
        ConstEvalError: If the expression is not a constant integer.
    """
    result = const_eval_expr(disc_expr, env)
    if result.tag != "Scalar":
        raise ConstEvalError("enum discriminant must be a constant integer")
    val, _ = result.data
    if not isinstance(val, int):
        raise ConstEvalError(f"enum discriminant must be an integer, got {type(val).__name__}")
    return val


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/const_eval.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
# exports: ConstEnv, const_eval_expr, eval_const_item, eval_array_length,
#          eval_enum_discriminant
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
# Lines:      413
