"""
UBELoER v4.0.0 Phase 2.4 -- Interpreter Tests
=================================================
What: End-to-end correctness tests that compile small programs through
      MIR -> bytecode -> interpreter and verify output.
Why:  The interpreter is the correctness oracle for the codegen. These
      tests ensure the bytecode actually DOES the right thing.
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
)
from ubeloer_primitives.self_compiler.codegen.interpreter import (
    Interpreter, RuntimeError as InterpRuntimeError,
)


def _make_add_crate(a: int, b: int) -> BytecodeCrate:
    """What: Create a crate that computes a + b and returns the result."""
    mod = BytecodeModule(name="test")
    mod.add_const(ConstEntry(ConstKind.INT, a, "i32"))
    mod.add_const(ConstEntry(ConstKind.INT, b, "i32"))

    fn = BytecodeFn(name="main", locals_count=3, regs_count=8)
    fn.emit(Instruction.load_const(1, 0))     # r1 = a
    fn.emit(Instruction.load_const(2, 1))     # r2 = b
    fn.emit(Instruction.binary_op(Opcode.ADD, 0, 1, 2))  # r0 = r1 + r2
    fn.emit(Instruction.ret(0))
    mod.add_function(fn)

    return BytecodeCrate(name="test", modules=[mod])


class TestAddTwoInts:
    """What: Add two integers and verify the result."""

    def test_add_3_4(self):
        crate = _make_add_crate(3, 4)
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 7

    def test_add_0_0(self):
        crate = _make_add_crate(0, 0)
        interp = Interpreter()
        assert interp.run(crate, "main") == 0

    def test_add_negative(self):
        crate = _make_add_crate(-5, 3)
        interp = Interpreter()
        assert interp.run(crate, "main") == -2


class TestCallFunction:
    """What: Call a function and verify the return value propagates."""

    def test_call_and_return(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))

        # What: Helper function that returns 42.
        helper = BytecodeFn(name="helper", locals_count=1, regs_count=4)
        helper.emit(Instruction.load_const(0, 0))
        helper.emit(Instruction.ret(0))
        mod.add_function(helper)

        # What: Main calls helper and returns the result.
        main = BytecodeFn(name="main", locals_count=1, regs_count=4)
        main.emit(Instruction.call(0, (), 0))
        main.emit(Instruction.ret(0))
        mod.add_function(main)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 42


class TestStructFieldAccess:
    """What: Create an aggregate, store fields, load a field."""

    def test_struct_field(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 10, "i32"))
        mod.add_const(ConstEntry(ConstKind.INT, 20, "i32"))

        fn = BytecodeFn(name="main", locals_count=3, regs_count=8)
        # What: r1 = alloc(2)
        fn.emit(Instruction.alloc(1, 2))
        # What: r2 = 10
        fn.emit(Instruction.load_const(2, 0))
        # What: r3 = 20
        fn.emit(Instruction.load_const(3, 1))
        # What: r1[0] = r2
        fn.emit(Instruction.store_field(1, 0, 2))
        # What: r1[1] = r3
        fn.emit(Instruction.store_field(1, 1, 3))
        # What: r0 = r1[1] (should be 20)
        fn.emit(Instruction.load_field(0, 1, 1))
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 20


class TestBranchOnBool:
    """What: Conditional branch on a boolean value."""

    def test_branch_true(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 1, "i32"))    # true
        mod.add_const(ConstEntry(ConstKind.INT, 100, "i32"))  # then val
        mod.add_const(ConstEntry(ConstKind.INT, 200, "i32"))  # else val

        fn = BytecodeFn(name="main", locals_count=2, regs_count=8)
        fn.emit(Instruction.load_const(1, 0))        # r1 = 1 (true)
        fn.emit(Instruction.jump_if_nonzero(1, 4))    # if r1 goto 4
        fn.emit(Instruction.load_const(0, 2))         # r0 = 200 (else)
        fn.emit(Instruction.jump(5))                   # goto 5
        fn.emit(Instruction.load_const(0, 1))         # r0 = 100 (then)
        fn.emit(Instruction.ret(0))                    # return r0
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 100

    def test_branch_false(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 0, "i32"))    # false
        mod.add_const(ConstEntry(ConstKind.INT, 100, "i32"))  # then val
        mod.add_const(ConstEntry(ConstKind.INT, 200, "i32"))  # else val

        fn = BytecodeFn(name="main", locals_count=2, regs_count=8)
        fn.emit(Instruction.load_const(1, 0))        # r1 = 0 (false)
        fn.emit(Instruction.jump_if_nonzero(1, 4))    # if r1 goto 4
        fn.emit(Instruction.load_const(0, 2))         # r0 = 200 (else)
        fn.emit(Instruction.jump(5))                   # goto 5
        fn.emit(Instruction.load_const(0, 1))         # r0 = 100 (then)
        fn.emit(Instruction.ret(0))                    # return r0
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 200


class TestLoopWithBreak:
    """What: Loop that sums 1..5 using a counter and conditional exit."""

    def test_sum_loop(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 0, "i32"))    # 0: zero
        mod.add_const(ConstEntry(ConstKind.INT, 1, "i32"))    # 1: one
        mod.add_const(ConstEntry(ConstKind.INT, 5, "i32"))    # 2: limit

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        # r0 = sum (return), r1 = counter, r2 = limit, r3 = cmp result, r4 = one
        fn.emit(Instruction.load_const(0, 0))         # 0: sum = 0
        fn.emit(Instruction.load_const(1, 0))         # 1: counter = 0
        fn.emit(Instruction.load_const(2, 2))         # 2: limit = 5
        fn.emit(Instruction.load_const(4, 1))         # 3: one = 1
        # loop top:
        fn.emit(Instruction.binary_op(Opcode.LT, 3, 1, 2))  # 4: r3 = counter < limit
        fn.emit(Instruction.jump_if_zero(3, 9))       # 5: if !r3 goto 9 (exit)
        fn.emit(Instruction.binary_op(Opcode.ADD, 0, 0, 1))  # 6: sum += counter
        fn.emit(Instruction.binary_op(Opcode.ADD, 1, 1, 4))  # 7: counter += 1
        fn.emit(Instruction.jump(4))                   # 8: goto loop top
        fn.emit(Instruction.ret(0))                    # 9: return sum
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        # What: sum of 0+1+2+3+4 = 10
        assert result == 10


class TestPanicTrap:
    """What: Verify that PANIC raises RuntimeError."""

    def test_trap_raises(self):
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.STRING, "boom", "str"))

        fn = BytecodeFn(name="main", locals_count=1, regs_count=4)
        fn.emit(Instruction.trap(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        with pytest.raises(InterpRuntimeError, match="PANIC"):
            interp.run(crate, "main")


class TestMissingEntry:
    """What: Verify error when entry function is not found."""

    def test_missing_entry_raises(self):
        crate = BytecodeCrate(name="test", modules=[BytecodeModule(name="m")])
        interp = Interpreter()
        with pytest.raises(InterpRuntimeError, match="not found"):
            interp.run(crate, "nonexistent")


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_interpreter.py
# test_count: 10
# version: 0.1.0
