"""
UBELoER v4.0.0 Phase 2.4 -- Terminator Lowering Tests
========================================================
What: Verifies that each MIR Terminator variant lowers correctly to bytecode.
Why:  Terminators are the control flow backbone -- Goto, SwitchInt, Return,
      Unreachable, Drop, Call, Assert each have specific lowering patterns.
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
    Ty, IntTy, Mutability, SwitchTargets,
)
from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode
from ubeloer_primitives.self_compiler.codegen.lower import lower_mir_crate


def _make_fn(name: str, body: MirBody) -> MirFn:
    return MirFn(name=name, params=[], return_type=Ty.mk_unit(), body=body)


class TestGoto:
    """What: Goto terminator lowers to JMP."""

    def test_goto_produces_jmp(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        bb0 = body.new_block()
        bb1 = body.new_block()
        body.set_terminator(bb0, Terminator.goto(bb1))
        body.set_terminator(bb1, Terminator.return_())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.JMP in opcodes


class TestSwitchInt:
    """What: SwitchInt lowers to EQ + JNZ chain."""

    def test_switch_two_arms(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="discr")

        bb0 = body.new_block()
        bb_arm0 = body.new_block()
        bb_arm1 = body.new_block()

        targets = SwitchTargets(values=[(0, bb_arm0)], otherwise=bb_arm1)
        body.set_terminator(bb0, Terminator.switch_int(
            Operand.copy(Place(local=1)), targets))
        body.set_terminator(bb_arm0, Terminator.return_())
        body.set_terminator(bb_arm1, Terminator.return_())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        # What: Should have EQ, JNZ, and JMP for the switch chain.
        assert Opcode.EQ in opcodes
        assert Opcode.JNZ in opcodes


class TestReturn:
    """What: Return terminator lowers to RETURN opcode."""

    def test_return_emits_return(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        bb = body.new_block()
        body.set_terminator(bb, Terminator.return_())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        assert fn.instructions[-1].opcode == Opcode.RETURN


class TestUnreachable:
    """What: Unreachable terminator lowers to PANIC."""

    def test_unreachable_emits_panic(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        bb = body.new_block()
        body.set_terminator(bb, Terminator.unreachable())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        assert fn.instructions[-1].opcode == Opcode.PANIC


class TestDrop:
    """What: Drop terminator lowers to JMP (drop is no-op for now)."""

    def test_drop_emits_jmp(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="x")
        bb0 = body.new_block()
        bb1 = body.new_block()
        body.set_terminator(bb0, Terminator.drop(Place(local=1), bb1))
        body.set_terminator(bb1, Terminator.return_())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.JMP in opcodes


class TestCall:
    """What: Call terminator lowers to CALL + JMP."""

    def test_call_emits_call_opcode(self):
        body = MirBody()
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="arg")

        bb0 = body.new_block()
        bb1 = body.new_block()

        body.set_terminator(bb0, Terminator.call(
            func=Operand.constant(Const.unevaluated("callee")),
            args=[Operand.copy(Place(local=1))],
            destination=Place(local=0),
            target=bb1,
        ))
        body.set_terminator(bb1, Terminator.return_())

        callee_body = MirBody()
        callee_body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT)
        cbb = callee_body.new_block()
        callee_body.set_terminator(cbb, Terminator.return_())
        callee_fn = MirFn(name="callee", body=callee_body,
                          return_type=Ty.mk_int(IntTy.I32))

        crate = MirCrate(items=[
            MirItem.fn_item(_make_fn("test", body)),
            MirItem.fn_item(callee_fn),
        ])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.CALL in opcodes


class TestAssert:
    """What: Assert terminator lowers to conditional JNZ + PANIC."""

    def test_assert_emits_conditional_panic(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_bool(), Mutability.IMMUT, name="cond")

        bb0 = body.new_block()
        bb1 = body.new_block()

        body.set_terminator(bb0, Terminator.assert_(
            cond=Operand.copy(Place(local=1)),
            expected=True,
            target=bb1,
            msg="test assertion",
        ))
        body.set_terminator(bb1, Terminator.return_())

        crate = MirCrate(items=[MirItem.fn_item(_make_fn("test", body))])
        bc = lower_mir_crate(crate)
        fn = bc.modules[0].functions[0]
        opcodes = [i.opcode for i in fn.instructions]
        assert Opcode.PANIC in opcodes
        assert Opcode.JMP in opcodes


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_lower_terminators.py
# test_count: 8
# version: 0.1.0
