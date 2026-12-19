"""
UBELoER v4.0.0 Phase 2.4 -- Bytecode Types Tests
===================================================
What: Verifies Instruction construction, ConstEntry equality/dedup,
      BytecodeFn emit/patch, BytecodeModule const dedup, and
      BytecodeCrate structural equality.
Why:  The bytecode type system is the foundation for all codegen. These
      tests ensure the data structures are correct before lowering and
      serialization tests build on them.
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

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
    Import, Export,
)


class TestOpcode:
    """What: Verify opcode values match loer_self.loer registry."""

    def test_nop_is_zero(self):
        assert Opcode.NOP == 0x00

    def test_add_in_arithmetic_range(self):
        assert 0x10 <= Opcode.ADD <= 0x1F

    def test_jmp_in_control_range(self):
        assert 0x30 <= Opcode.JMP <= 0x3F

    def test_call_in_function_range(self):
        assert 0x40 <= Opcode.CALL <= 0x4F

    def test_eq_in_compare_range(self):
        assert 0x60 <= Opcode.EQ <= 0x6F

    def test_and_in_bitwise_range(self):
        assert 0x90 <= Opcode.AND <= 0x9F

    def test_panic_in_error_range(self):
        assert Opcode.PANIC == 0xD9


class TestInstruction:
    """What: Verify Instruction construction and factory methods."""

    def test_load_const(self):
        instr = Instruction.load_const(0, 5)
        assert instr.opcode == Opcode.LOAD
        assert instr.operands == (0, 5)

    def test_store_local(self):
        instr = Instruction.store_local(3, 1)
        assert instr.opcode == Opcode.STORE
        assert instr.operands == (3, 1)

    def test_binary_op(self):
        instr = Instruction.binary_op(Opcode.ADD, 2, 0, 1)
        assert instr.opcode == Opcode.ADD
        assert instr.operands == (2, 0, 1)

    def test_call(self):
        instr = Instruction.call(0, (1, 2, 3), 4)
        assert instr.opcode == Opcode.CALL
        assert instr.operands == (0, (1, 2, 3), 4)

    def test_jump(self):
        instr = Instruction.jump(10)
        assert instr.opcode == Opcode.JMP
        assert instr.operands == (10,)

    def test_ret(self):
        instr = Instruction.ret(0)
        assert instr.opcode == Opcode.RETURN
        assert instr.operands == (0,)

    def test_equality(self):
        a = Instruction.jump(5)
        b = Instruction.jump(5)
        assert a == b

    def test_inequality(self):
        a = Instruction.jump(5)
        b = Instruction.jump(10)
        assert a != b

    def test_repr(self):
        instr = Instruction.binary_op(Opcode.ADD, 2, 0, 1)
        assert "ADD" in repr(instr)


class TestConstEntry:
    """What: Verify ConstEntry equality and hashing."""

    def test_int_const(self):
        c = ConstEntry(ConstKind.INT, 42, "i32")
        assert c.kind == ConstKind.INT
        assert c.value == 42

    def test_equality(self):
        a = ConstEntry(ConstKind.INT, 42, "i32")
        b = ConstEntry(ConstKind.INT, 42, "i32")
        assert a == b

    def test_inequality_value(self):
        a = ConstEntry(ConstKind.INT, 42, "i32")
        b = ConstEntry(ConstKind.INT, 99, "i32")
        assert a != b

    def test_hash_equal(self):
        a = ConstEntry(ConstKind.INT, 42, "i32")
        b = ConstEntry(ConstKind.INT, 42, "i32")
        assert hash(a) == hash(b)


class TestBytecodeFn:
    """What: Verify BytecodeFn emit and patch."""

    def test_emit_returns_index(self):
        fn = BytecodeFn(name="test")
        idx0 = fn.emit(Instruction.nop())
        idx1 = fn.emit(Instruction.ret(0))
        assert idx0 == 0
        assert idx1 == 1

    def test_instruction_count(self):
        fn = BytecodeFn(name="test")
        fn.emit(Instruction.nop())
        fn.emit(Instruction.nop())
        assert fn.instruction_count() == 2

    def test_patch_jump(self):
        fn = BytecodeFn(name="test")
        idx = fn.emit(Instruction.jump(0))
        fn.emit(Instruction.nop())
        fn.patch_jump_target(idx, 1)
        assert fn.instructions[idx].operands == (1,)

    def test_patch_jz(self):
        fn = BytecodeFn(name="test")
        idx = fn.emit(Instruction.jump_if_zero(3, 0))
        fn.patch_jump_target(idx, 5)
        assert fn.instructions[idx].operands == (3, 5)


class TestBytecodeModule:
    """What: Verify BytecodeModule const dedup and fn indexing."""

    def test_const_dedup(self):
        mod = BytecodeModule(name="test")
        id1 = mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))
        id2 = mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))
        assert id1 == id2

    def test_const_distinct(self):
        mod = BytecodeModule(name="test")
        id1 = mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))
        id2 = mod.add_const(ConstEntry(ConstKind.INT, 99, "i32"))
        assert id1 != id2

    def test_fn_index(self):
        mod = BytecodeModule(name="test")
        fn = BytecodeFn(name="foo")
        idx = mod.add_function(fn)
        assert idx == 0
        assert mod.fn_index_by_name("foo") == 0

    def test_fn_index_missing(self):
        mod = BytecodeModule(name="test")
        assert mod.fn_index_by_name("missing") is None


class TestBytecodeCrate:
    """What: Verify BytecodeCrate structural equality."""

    def test_equality(self):
        a = BytecodeCrate(name="test", version="0.1.0")
        b = BytecodeCrate(name="test", version="0.1.0")
        assert a == b

    def test_inequality_name(self):
        a = BytecodeCrate(name="a")
        b = BytecodeCrate(name="b")
        assert a != b

    def test_total_functions(self):
        mod = BytecodeModule(name="m")
        mod.add_function(BytecodeFn(name="f1"))
        mod.add_function(BytecodeFn(name="f2"))
        crate = BytecodeCrate(name="test", modules=[mod])
        assert crate.total_functions() == 2


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_bytecode_types.py
# test_count: 24
# version: 0.1.0
