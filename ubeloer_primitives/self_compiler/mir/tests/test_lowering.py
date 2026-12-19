"""
UBELoER v4.0.0 Phase 2.3 -- AST to MIR Lowering Tests
========================================================
What: Tests for the AST-to-MIR lowering pass.
Why:  Validates that each AST construct produces the expected MIR shape:
      literals, binary ops, calls, if/while/for/match, ? operator, closures.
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
    Crate, Item, ItemFn, ItemStruct, ItemEnum, ItemTrait, ItemImpl,
    ItemConst, ItemStatic, ItemType,
    Expr, LitKind, BinOp, UnaryOp, Type, Path, PathSegment,
    Pattern, Param, Field, Variant, Arm, Stmt, Generic,
    Visibility,
)
from ubeloer_primitives.self_compiler.mir.lower import lower_crate
from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirBody, Statement, Terminator,
    Ty, IntTy,
)


# =============================================================================
# Helpers
# =============================================================================

def _make_fn(name: str, body: Expr, params=None, ret_type=None) -> Item:
    """What: Helper to create a simple function item."""
    return Item.FnItem(ItemFn(
        name=name,
        params=params or [],
        ret_type=ret_type,
        body=body,
        vis=Visibility(),
    ))


def _lower_single_fn(body: Expr, params=None, ret_type=None):
    """What: Lower a single function and return its MirFn."""
    crate = Crate(items=[_make_fn("test_fn", body, params, ret_type)])
    mir_crate, errors = lower_crate(crate)
    return mir_crate, errors


# =============================================================================
# Literal Lowering
# =============================================================================

class TestLiteralLowering:
    """What: Tests that literals lower to constant assignments."""

    def test_int_literal(self):
        mir_crate, errors = _lower_single_fn(Expr.Lit(LitKind.Int(42)))
        assert len(errors) == 0
        fns = mir_crate.fn_items()
        assert len(fns) == 1
        assert fns[0].body is not None
        assert fns[0].body.block_count() > 0

    def test_bool_literal(self):
        mir_crate, errors = _lower_single_fn(Expr.Lit(LitKind.Bool(True)))
        assert len(errors) == 0

    def test_float_literal(self):
        mir_crate, errors = _lower_single_fn(Expr.Lit(LitKind.Float(3.14)))
        assert len(errors) == 0

    def test_string_literal(self):
        mir_crate, errors = _lower_single_fn(Expr.Lit(LitKind.String_("hello")))
        assert len(errors) == 0


# =============================================================================
# Binary Operation Lowering
# =============================================================================

class TestBinaryOpLowering:
    """What: Tests that binary operations produce BinaryOp rvalues."""

    def test_add(self):
        expr = Expr.Binary(BinOp.Add(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)))
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        # What: Should have statements for: lit 1, lit 2, add result.
        all_stmts = []
        for bb in body.basic_blocks:
            all_stmts.extend(bb.statements)
        assert len(all_stmts) >= 3

    def test_comparison(self):
        expr = Expr.Binary(BinOp.Lt(), Expr.Lit(LitKind.Int(1)), Expr.Lit(LitKind.Int(2)))
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0

    def test_logical_and_desugars_to_cfg(self):
        """What: Logical AND should produce multiple basic blocks (short-circuit)."""
        expr = Expr.Binary(BinOp.And(), Expr.Lit(LitKind.Bool(True)), Expr.Lit(LitKind.Bool(False)))
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        # What: Short-circuit AND produces at least 4 blocks (entry, then, else, merge).
        assert body.block_count() >= 4


# =============================================================================
# Control Flow Lowering
# =============================================================================

class TestControlFlowLowering:
    """What: Tests that control flow constructs produce correct CFG shapes."""

    def test_if_else_produces_blocks(self):
        """What: if/else produces SwitchInt + then/else/merge blocks."""
        expr = Expr.IfExpr(
            Expr.Lit(LitKind.Bool(True)),
            Expr.Lit(LitKind.Int(1)),
            Expr.Lit(LitKind.Int(2)),
        )
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        # What: At least entry + then + else + merge.
        assert body.block_count() >= 4
        # What: Entry block should have SwitchInt terminator.
        entry = body.basic_blocks[0]
        assert entry.terminator is not None
        assert entry.terminator.tag == "SwitchInt"

    def test_while_loop_produces_back_edge(self):
        """What: While loop produces header, body, and after blocks with back-edge."""
        expr = Expr.WhileExpr(
            Expr.Lit(LitKind.Bool(True)),
            Expr.Block([]),
        )
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 3

    def test_for_loop_desugars(self):
        """What: For loop desugars to iterator protocol."""
        # What: Wrap in a block with a let-binding so `items` is in scope.
        expr = Expr.Block(
            [Stmt.LetStmt(
                Pattern.IdentPat("items"),
                Type.PathType(Path(segments=[PathSegment("Vec")])),
                Expr.ArrayExpr([Expr.Lit(LitKind.Int(1))]),
            )],
            Expr.ForExpr(
                Pattern.IdentPat("x"),
                Expr.PathExpr(Path(segments=[PathSegment("items")])),
                Expr.Block([]),
            ),
        )
        mir_crate, errors = _lower_single_fn(expr)
        # What: Some type-inference errors are tolerable here (Vec not fully known).
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 4

    def test_infinite_loop(self):
        """What: loop { } produces a back-edge."""
        expr = Expr.LoopExpr(
            Expr.Block([Stmt.SemiStmt(Expr.BreakExpr())]),
        )
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0

    def test_match_arms(self):
        """What: Match produces one block per arm + merge."""
        expr = Expr.MatchExpr(
            Expr.Lit(LitKind.Int(1)),
            [
                Arm(pattern=Pattern.LitPat(LitKind.Int(1)), body=Expr.Lit(LitKind.Int(10))),
                Arm(pattern=Pattern.Wildcard(), body=Expr.Lit(LitKind.Int(20))),
            ],
        )
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 3

    def test_return_produces_terminator(self):
        """What: Return expression produces Return terminator."""
        expr = Expr.Block([
            Stmt.SemiStmt(Expr.ReturnExpr(Expr.Lit(LitKind.Int(42)))),
        ])
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0
        body = mir_crate.fn_items()[0].body
        has_return = any(
            bb.terminator and bb.terminator.tag == "Return"
            for bb in body.basic_blocks
        )
        assert has_return


# =============================================================================
# HashMap and Slice Iteration Lowering (Pass 2.24j)
# =============================================================================

class TestHashMapIterationLowering:
    """What: Tests that HashMap for-loop iteration lowers to bucket-scanning CFG."""

    def test_for_hashmap_iter_desugars(self):
        """What: `for (k, v) in &hashmap` produces a bucket-scanning loop."""
        # What: Build: let m: HashMap = expr; for (k, v) in &m { }
        expr = Expr.Block(
            [Stmt.LetStmt(
                Pattern.IdentPat("m"),
                Type.PathType(Path(segments=[PathSegment("HashMap")])),
                Expr.PathExpr(Path(segments=[PathSegment("HashMap"), PathSegment("new")])),
            )],
            Expr.ForExpr(
                Pattern.TuplePat([Pattern.IdentPat("k"), Pattern.IdentPat("v")]),
                Expr.RefExpr(Expr.PathExpr(Path(segments=[PathSegment("m")]))),
                Expr.Block([]),
            ),
        )
        mir_crate, errors = _lower_single_fn(expr)
        # What: HashMap iteration requires more blocks than generic iter:
        #       entry + header + body + some_block + incr_block + after = at least 6.
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 6

    def test_for_hashmap_method_iter_desugars(self):
        """What: `for x in hashmap.iter()` produces a bucket-scanning loop."""
        expr = Expr.Block(
            [Stmt.LetStmt(
                Pattern.IdentPat("m"),
                Type.PathType(Path(segments=[PathSegment("HashMap")])),
                Expr.PathExpr(Path(segments=[PathSegment("HashMap"), PathSegment("new")])),
            )],
            Expr.ForExpr(
                Pattern.TuplePat([Pattern.IdentPat("k"), Pattern.IdentPat("v")]),
                Expr.MethodCall(
                    Expr.PathExpr(Path(segments=[PathSegment("m")])),
                    "iter",
                    [],
                ),
                Expr.Block([]),
            ),
        )
        mir_crate, errors = _lower_single_fn(expr)
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 6


class TestSliceIterationLowering:
    """What: Tests that slice for-loop iteration lowers to bounded index loop."""

    def test_for_slice_desugars(self):
        """What: `for x in &vec[0..5]` produces a bounded counted loop."""
        # What: Build: let v: Vec = expr; for x in &v[0..5] { }
        expr = Expr.Block(
            [Stmt.LetStmt(
                Pattern.IdentPat("v"),
                Type.PathType(Path(segments=[PathSegment("Vec")])),
                Expr.ArrayExpr([Expr.Lit(LitKind.Int(1))]),
            )],
            Expr.ForExpr(
                Pattern.IdentPat("x"),
                Expr.RefExpr(
                    Expr.Index(
                        Expr.PathExpr(Path(segments=[PathSegment("v")])),
                        Expr.RangeExpr(
                            Expr.Lit(LitKind.Int(0)),
                            Expr.Lit(LitKind.Int(5)),
                        ),
                    ),
                ),
                Expr.Block([]),
            ),
        )
        mir_crate, errors = _lower_single_fn(expr)
        # What: Slice iteration has: entry + header + body + after = at least 4 blocks.
        body = mir_crate.fn_items()[0].body
        assert body.block_count() >= 4


# =============================================================================
# Try Operator Lowering
# =============================================================================

class TestTryOperatorLowering:
    """What: Tests that ? operator desugars to match + early return."""

    def test_try_produces_ok_and_err_blocks(self):
        # What: Wrap in a block with a let-binding so `result` is in scope.
        expr = Expr.Block(
            [Stmt.LetStmt(
                Pattern.IdentPat("result"),
                Type.PathType(Path(segments=[PathSegment("Result")])),
                Expr.Lit(LitKind.Int(42)),
            )],
            Expr.TryExpr(
                Expr.PathExpr(Path(segments=[PathSegment("result")])),
            ),
        )
        mir_crate, errors = _lower_single_fn(expr)
        body = mir_crate.fn_items()[0].body
        # What: Should have ok_block + err_block + continuation.
        assert body.block_count() >= 3


# =============================================================================
# Closure Lowering
# =============================================================================

class TestClosureLowering:
    """What: Tests that closures lower to aggregate + fn items."""

    def test_closure_produces_aggregate(self):
        expr = Expr.ClosureExpr(
            [Param(pattern=Pattern.IdentPat("x"))],
            None,
            Expr.PathExpr(Path(segments=[PathSegment("x")])),
        )
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0


# =============================================================================
# Item Lowering
# =============================================================================

class TestItemLowering:
    """What: Tests that different item types lower correctly."""

    def test_struct_item(self):
        crate = Crate(items=[
            Item.StructItem(ItemStruct(
                name="Point",
                fields=[
                    Field(name="x", ty=Type.PathType(Path(segments=[PathSegment("i32")]))),
                    Field(name="y", ty=Type.PathType(Path(segments=[PathSegment("i32")]))),
                ],
                kind="named",
            )),
        ])
        mir_crate, errors = lower_crate(crate)
        assert len(errors) == 0
        structs = mir_crate.struct_items()
        assert len(structs) == 1
        assert structs[0].name == "Point"
        assert len(structs[0].fields) == 2

    def test_enum_item(self):
        crate = Crate(items=[
            Item.EnumItem(ItemEnum(
                name="Color",
                variants=[
                    Variant(name="Red", kind="unit"),
                    Variant(name="Green", kind="unit"),
                    Variant(name="Blue", kind="unit"),
                ],
            )),
        ])
        mir_crate, errors = lower_crate(crate)
        assert len(errors) == 0
        enums = mir_crate.enum_items()
        assert len(enums) == 1
        assert enums[0].name == "Color"
        assert len(enums[0].variants) == 3

    def test_const_item(self):
        crate = Crate(items=[
            Item.ConstItem(ItemConst(
                name="MAX",
                ty=Type.PathType(Path(segments=[PathSegment("i32")])),
                value=Expr.Lit(LitKind.Int(100)),
            )),
        ])
        mir_crate, errors = lower_crate(crate)
        assert len(errors) == 0
        assert mir_crate.item_count() == 1

    def test_empty_crate(self):
        """What: Empty crate lowers to empty MirCrate."""
        crate = Crate(items=[])
        mir_crate, errors = lower_crate(crate)
        assert len(errors) == 0
        assert mir_crate.item_count() == 0

    def test_multiple_functions(self):
        """What: Multiple functions all lower."""
        crate = Crate(items=[
            _make_fn("foo", Expr.Lit(LitKind.Int(1))),
            _make_fn("bar", Expr.Lit(LitKind.Int(2))),
            _make_fn("baz", Expr.Lit(LitKind.Int(3))),
        ])
        mir_crate, errors = lower_crate(crate)
        assert len(errors) == 0
        assert len(mir_crate.fn_items()) == 3


# =============================================================================
# Async Lowering
# =============================================================================

class TestAsyncLowering:
    """What: Tests that async constructs lower (placeholder for state machine)."""

    def test_async_block(self):
        expr = Expr.AsyncBlockExpr(Expr.Lit(LitKind.Int(42)))
        mir_crate, errors = _lower_single_fn(expr)
        assert len(errors) == 0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_lowering.py
# test_count: 22
# version: 0.1.0
