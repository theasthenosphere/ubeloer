"""
UBELoER v4.0.0 Phase 2.4 -- Statement Lowering Tests
=======================================================
What: Verifies that each MIR Statement variant lowers to the expected
      bytecode instructions.
Why:  Statement lowering is the core of the codegen. Each variant (Assign,
      StorageLive, StorageDead, Nop) must produce correct bytecode.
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
    MirCrate, MirItem, MirFn, MirBody, Local, BasicBlock,
    Statement, Terminator, Place, Operand, Rvalue, Const,
    Ty, IntTy, Mutability, BinOp as MirBinOp,
)
from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, BytecodeFn, BytecodeModule,
)
from ubeloer_primitives.self_compiler.codegen.lower import (
    lower_mir_crate, FnLowerer,
)
from ubeloer_primitives.self_compiler.codegen.regalloc import (
    LinearScanAllocator,
)


def _make_simple_fn(name: str, body: MirBody) -> MirFn:
    """What: Helper to create a MirFn with a given body."""
    return MirFn(
        name=name,
        params=[],
        return_type=Ty.mk_unit(),
        body=body,
    )


def _make_body_with_assign(val: int = 42) -> MirBody:
    """What: Create a MIR body: _0 = val; return."""
    body = MirBody()
    body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="_return")
    bb = body.new_block()
    body.push_stmt(bb, Statement.assign(
        Place(local=0),
        Rvalue.use(Operand.constant(Const.scalar(val, Ty.mk_int(IntTy.I32)))),
    ))
    body.set_terminator(bb, Terminator.return_())
    return body


class TestAssignStatement:
    """What: Assign statement lowering."""

    def test_assign_const_to_return(self):
        body = _make_body_with_assign(42)
        mir_fn = _make_simple_fn("test_assign", body)
        crate = MirCrate(items=[MirItem.fn_item(mir_fn)], name="test")
        bc = lower_mir_crate(crate)

        fn = bc.modules[0].functions[0]
        assert fn.name == "test_assign"
        assert fn.instruction_count() > 0
        # What: Should have at least a LOAD (const) and MOV and RETURN.
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.RETURN in opcodes

    def test_assign_binary_op(self):
        body = MirBody()
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="a")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="b")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="c")
        body.arg_count = 2

        bb = body.new_block()
        # c = a + b
        body.push_stmt(bb, Statement.assign(
            Place(local=3),
            Rvalue.binary_op(
                MirBinOp.ADD,
                Operand.copy(Place(local=1)),
                Operand.copy(Place(local=2)),
            ),
        ))
        body.push_stmt(bb, Statement.assign(
            Place(local=0),
            Rvalue.use(Operand.copy(Place(local=3))),
        ))
        body.set_terminator(bb, Terminator.return_())

        mir_fn = _make_simple_fn("add", body)
        crate = MirCrate(items=[MirItem.fn_item(mir_fn)], name="test")
        bc = lower_mir_crate(crate)

        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.ADD in opcodes


class TestStorageLive:
    """What: StorageLive is a no-op at bytecode level."""

    def test_storage_live_produces_no_bytecode(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="x")

        bb = body.new_block()
        body.push_stmt(bb, Statement.storage_live(1))
        body.set_terminator(bb, Terminator.return_())

        mir_fn = _make_simple_fn("test_sl", body)
        crate = MirCrate(items=[MirItem.fn_item(mir_fn)], name="test")
        bc = lower_mir_crate(crate)

        fn = bc.modules[0].functions[0]
        # What: Only RETURN should be present (StorageLive is no-op).
        assert fn.instruction_count() == 1
        assert fn.instructions[0].opcode == Opcode.RETURN


class TestStorageDead:
    """What: StorageDead is a no-op at bytecode level."""

    def test_storage_dead_produces_no_bytecode(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="x")

        bb = body.new_block()
        body.push_stmt(bb, Statement.storage_dead(1))
        body.set_terminator(bb, Terminator.return_())

        mir_fn = _make_simple_fn("test_sd", body)
        crate = MirCrate(items=[MirItem.fn_item(mir_fn)], name="test")
        bc = lower_mir_crate(crate)

        fn = bc.modules[0].functions[0]
        assert fn.instruction_count() == 1


class TestNopStatement:
    """What: Nop statements are skipped entirely."""

    def test_nop_skipped(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")

        bb = body.new_block()
        body.push_stmt(bb, Statement.nop())
        body.push_stmt(bb, Statement.nop())
        body.set_terminator(bb, Terminator.return_())

        mir_fn = _make_simple_fn("test_nop", body)
        crate = MirCrate(items=[MirItem.fn_item(mir_fn)], name="test")
        bc = lower_mir_crate(crate)

        fn = bc.modules[0].functions[0]
        assert fn.instruction_count() == 1  # What: Only RETURN.


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_lower_statements.py
# test_count: 6
# version: 0.1.0
