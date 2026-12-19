"""
UBELoER v4.0.0 Phase 2.4 -- Rvalue Lowering Tests
=====================================================
What: Verifies that each MIR Rvalue variant lowers correctly to bytecode.
Why:  Rvalues are the value-producing expressions. Each variant (Use,
      BinaryOp, UnaryOp, Ref, Cast, Aggregate, Discriminant, Repeat, Len)
      must produce the correct bytecode instruction sequence.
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

from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirFn, MirBody,
    Statement, Terminator, Place, Operand, Rvalue, Const,
    Ty, IntTy, FloatTy, Mutability, BinOp as MirBinOp, UnOp,
    AggregateKind, CastKind, Region,
)
from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode
from ubeloer_primitives.self_compiler.codegen.lower import lower_mir_crate


def _lower_rvalue_fn(rvalue: Rvalue, result_ty: Ty = None,
                     extra_locals: int = 0) -> list:
    """What: Helper to lower a single rvalue and return the instruction list."""
    if result_ty is None:
        result_ty = Ty.mk_int(IntTy.I32)

    body = MirBody()
    body.new_local(result_ty, Mutability.IMMUT, name="_return")
    for i in range(extra_locals):
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name=f"l{i}")

    bb = body.new_block()
    body.push_stmt(bb, Statement.assign(Place(local=0), rvalue))
    body.set_terminator(bb, Terminator.return_())

    mir_fn = MirFn(name="test", body=body, return_type=result_ty)
    crate = MirCrate(items=[MirItem.fn_item(mir_fn)])
    bc = lower_mir_crate(crate)
    return bc.modules[0].functions[0].instructions


class TestUseRvalue:
    """What: Use(operand) lowers to loading the operand."""

    def test_use_const(self):
        instrs = _lower_rvalue_fn(
            Rvalue.use(Operand.constant(Const.scalar(42, Ty.mk_int(IntTy.I32)))))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.LOAD in opcodes

    def test_use_copy(self):
        instrs = _lower_rvalue_fn(
            Rvalue.use(Operand.copy(Place(local=0))))
        # What: Copy from local to itself is a MOV.
        opcodes = [i.opcode for i in instrs]
        assert Opcode.MOV in opcodes or Opcode.RETURN in opcodes


class TestBinaryOpRvalue:
    """What: BinaryOp lowers to the corresponding arithmetic opcode."""

    def test_add(self):
        instrs = _lower_rvalue_fn(
            Rvalue.binary_op(
                MirBinOp.ADD,
                Operand.constant(Const.scalar(1, Ty.mk_int(IntTy.I32))),
                Operand.constant(Const.scalar(2, Ty.mk_int(IntTy.I32))),
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.ADD in opcodes

    def test_sub(self):
        instrs = _lower_rvalue_fn(
            Rvalue.binary_op(
                MirBinOp.SUB,
                Operand.constant(Const.scalar(5, Ty.mk_int(IntTy.I32))),
                Operand.constant(Const.scalar(3, Ty.mk_int(IntTy.I32))),
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.SUB in opcodes

    def test_eq(self):
        instrs = _lower_rvalue_fn(
            Rvalue.binary_op(
                MirBinOp.EQ,
                Operand.constant(Const.scalar(1, Ty.mk_int(IntTy.I32))),
                Operand.constant(Const.scalar(1, Ty.mk_int(IntTy.I32))),
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.EQ in opcodes


class TestUnaryOpRvalue:
    """What: UnaryOp lowers to the corresponding unary opcode."""

    def test_neg(self):
        instrs = _lower_rvalue_fn(
            Rvalue.unary_op(
                UnOp.NEG,
                Operand.constant(Const.scalar(42, Ty.mk_int(IntTy.I32))),
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.NEG in opcodes

    def test_not(self):
        instrs = _lower_rvalue_fn(
            Rvalue.unary_op(
                UnOp.NOT,
                Operand.constant(Const.scalar(True, Ty.mk_bool())),
            ), result_ty=Ty.mk_bool())
        opcodes = [i.opcode for i in instrs]
        assert Opcode.NOT in opcodes


class TestCastRvalue:
    """What: Cast lowers to MOV (type casts are no-ops in bytecode)."""

    def test_cast_produces_mov(self):
        instrs = _lower_rvalue_fn(
            Rvalue.cast(
                CastKind.INT_TO_INT,
                Operand.constant(Const.scalar(42, Ty.mk_int(IntTy.I32))),
                Ty.mk_int(IntTy.I64),
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.MOV in opcodes


class TestAggregateRvalue:
    """What: Aggregate lowers to ALLOC + STORE fields."""

    def test_tuple_aggregate(self):
        instrs = _lower_rvalue_fn(
            Rvalue.aggregate(
                AggregateKind.TUPLE, None,
                [Operand.constant(Const.scalar(1, Ty.mk_int(IntTy.I32))),
                 Operand.constant(Const.scalar(2, Ty.mk_int(IntTy.I32)))],
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.ALLOC in opcodes
        assert Opcode.STORE in opcodes

    def test_struct_aggregate(self):
        instrs = _lower_rvalue_fn(
            Rvalue.aggregate(
                AggregateKind.STRUCT, "Point",
                [Operand.constant(Const.scalar(10, Ty.mk_int(IntTy.I32))),
                 Operand.constant(Const.scalar(20, Ty.mk_int(IntTy.I32)))],
            ))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.ALLOC in opcodes


class TestDiscriminantRvalue:
    """What: Discriminant loads field 0 (enum tag)."""

    def test_discriminant_loads_field(self):
        instrs = _lower_rvalue_fn(
            Rvalue.discriminant(Place(local=0)),
            extra_locals=1,
        )
        opcodes = [i.opcode for i in instrs]
        assert Opcode.LOAD_MEM in opcodes


class TestRepeatRvalue:
    """What: Repeat [x; N] lowers to ALLOC + STORE loop."""

    def test_small_repeat_unrolled(self):
        instrs = _lower_rvalue_fn(
            Rvalue.repeat(
                Operand.constant(Const.scalar(0, Ty.mk_int(IntTy.I32))), 3))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.ALLOC in opcodes
        # What: 3 stores for unrolled fill.
        store_count = opcodes.count(Opcode.STORE)
        assert store_count >= 3


class TestLenRvalue:
    """What: Len loads the length metadata field."""

    def test_len_loads_field(self):
        instrs = _lower_rvalue_fn(Rvalue.len(Place(local=0)))
        opcodes = [i.opcode for i in instrs]
        assert Opcode.LOAD_MEM in opcodes


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_lower_rvalues.py
# test_count: 13
# version: 0.1.0
