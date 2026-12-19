"""
UBELoER v4.0.0 Phase 2.5 -- Test: Oracle Match (Semantics Preservation)
==========================================================================
What: Proves that bytecode_interpreter(crate) == microop_interpreter(lower(crate))
      on a battery of programs. This is the core correctness proof for Pass 2.5.
Why:  If the lowering changes program semantics, the entire compilation pipeline
      is broken. Oracle matching catches semantic drift.
"""

import pytest
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MOM_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_MOM_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
)
from ubeloer_primitives.self_compiler.codegen.interpreter import (
    Interpreter as BytecodeInterpreter,
)
from ubeloer_primitives.self_compiler.mom.adapter import (
    lower_bytecode_to_microops,
)
from ubeloer_primitives.self_compiler.mom.interpreter import (
    MicroopInterpreter,
)


# =============================================================================
# Helpers
# =============================================================================

def _run_both(crate: BytecodeCrate, entry: str = "main",
              args=None):
    """
    What: Run a crate through both interpreters and return (bc_result, mop_result).
    Why:  Centralizes the dual-execution pattern for oracle matching.
    """
    if args is None:
        args = []

    bc_interp = BytecodeInterpreter()
    bc_result = bc_interp.run(crate, entry, args)

    mcrate = lower_bytecode_to_microops(crate)
    mop_interp = MicroopInterpreter()
    mop_result = mop_interp.run(mcrate, entry, args)

    return bc_result, mop_result


# =============================================================================
# SECTION 1 -- Arithmetic Programs
# =============================================================================

class TestOracleArithmetic:
    """What: Oracle match for arithmetic programs."""

    def test_add_constants(self):
        """What: 3 + 4 = 7 in both interpreters."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.ADD, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 3),
                      ConstEntry(ConstKind.INT, 4)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 7

    def test_sub_constants(self):
        """What: 10 - 3 = 7 in both interpreters."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.SUB, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 10),
                      ConstEntry(ConstKind.INT, 3)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 7

    def test_mul_constants(self):
        """What: 6 * 7 = 42 in both interpreters."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.MUL, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 6),
                      ConstEntry(ConstKind.INT, 7)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42

    def test_neg_constant(self):
        """What: neg(5) = -5 in both interpreters."""
        fn = BytecodeFn(name="main", regs_count=3)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.NEG, (2, 1)))
        fn.emit(Instruction(Opcode.RETURN, (2,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 5)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == -5

    def test_return_zero(self):
        """What: Returning 0 matches in both."""
        fn = BytecodeFn(name="main", regs_count=2)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.RETURN, (1,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 0)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 0


# =============================================================================
# SECTION 2 -- Control Flow Programs
# =============================================================================

class TestOracleControlFlow:
    """What: Oracle match for programs with branches."""

    def test_branch_not_taken(self):
        """What: JZ with nonzero register does not branch."""
        fn = BytecodeFn(name="main", regs_count=3)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))     # r1 = 1
        fn.emit(Instruction(Opcode.JZ, (1, 3)))       # if r1==0, goto 3
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))     # r2 = 42
        fn.emit(Instruction(Opcode.RETURN, (2,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 1),
                      ConstEntry(ConstKind.INT, 42)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42

    def test_branch_taken(self):
        """What: JZ with zero register takes the branch."""
        fn = BytecodeFn(name="main", regs_count=3)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))     # r1 = 0
        fn.emit(Instruction(Opcode.JZ, (1, 3)))       # if r1==0, goto 3
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))     # r2 = 99 (skipped)
        fn.emit(Instruction(Opcode.LOAD, (2, 2)))     # r2 = 42
        fn.emit(Instruction(Opcode.RETURN, (2,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 0),
                      ConstEntry(ConstKind.INT, 99),
                      ConstEntry(ConstKind.INT, 42)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42

    def test_unconditional_jump(self):
        """What: JMP skips instructions."""
        fn = BytecodeFn(name="main", regs_count=2)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))     # r1 = 42
        fn.emit(Instruction(Opcode.JMP, (3,)))        # goto 3
        fn.emit(Instruction(Opcode.LOAD, (1, 1)))     # r1 = 99 (skipped)
        fn.emit(Instruction(Opcode.RETURN, (1,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 42),
                      ConstEntry(ConstKind.INT, 99)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42


# =============================================================================
# SECTION 3 -- Function Call Programs
# =============================================================================

class TestOracleCall:
    """What: Oracle match for programs with function calls."""

    def test_simple_call(self):
        """What: Call a function that returns a constant."""
        helper = BytecodeFn(name="get_val", regs_count=2)
        helper.emit(Instruction(Opcode.LOAD, (1, 0)))
        helper.emit(Instruction(Opcode.RETURN, (1,)))

        main_fn = BytecodeFn(name="main", regs_count=3)
        main_fn.emit(Instruction(Opcode.CALL, (0, (), 1)))
        main_fn.emit(Instruction(Opcode.RETURN, (1,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 42)]
        mod.functions = [helper, main_fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42

    def test_call_with_arg(self):
        """What: Call a function that adds 1 to its argument."""
        add_one = BytecodeFn(name="add_one", regs_count=3)
        add_one.emit(Instruction(Opcode.LOAD, (2, 0)))      # r2 = 1
        add_one.emit(Instruction(Opcode.ADD, (0, 1, 2)))    # r0 = arg + 1
        add_one.emit(Instruction(Opcode.RETURN, (0,)))

        main_fn = BytecodeFn(name="main", regs_count=3)
        main_fn.emit(Instruction(Opcode.LOAD, (1, 1)))       # r1 = 41
        main_fn.emit(Instruction(Opcode.CALL, (0, (1,), 2))) # r2 = add_one(41)
        main_fn.emit(Instruction(Opcode.RETURN, (2,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 1),
                      ConstEntry(ConstKind.INT, 41)]
        mod.functions = [add_one, main_fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 42


# =============================================================================
# SECTION 4 -- Comparison Programs
# =============================================================================

class TestOracleComparison:
    """What: Oracle match for comparison operations."""

    def test_eq_true(self):
        """What: 5 == 5 returns 1 (true)."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 0)))
        fn.emit(Instruction(Opcode.EQ, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 5)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 1

    def test_eq_false(self):
        """What: 5 == 3 returns 0 (false)."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.EQ, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 5),
                      ConstEntry(ConstKind.INT, 3)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 0


# =============================================================================
# SECTION 5 -- Bitwise Programs
# =============================================================================

class TestOracleBitwise:
    """What: Oracle match for bitwise operations."""

    def test_and(self):
        """What: 0xFF & 0x0F = 0x0F."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.AND, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 0xFF),
                      ConstEntry(ConstKind.INT, 0x0F)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 0x0F

    def test_or(self):
        """What: 0xF0 | 0x0F = 0xFF."""
        fn = BytecodeFn(name="main", regs_count=4)
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))
        fn.emit(Instruction(Opcode.OR, (3, 1, 2)))
        fn.emit(Instruction(Opcode.RETURN, (3,)))

        mod = BytecodeModule(name="test")
        mod.consts = [ConstEntry(ConstKind.INT, 0xF0),
                      ConstEntry(ConstKind.INT, 0x0F)]
        mod.functions = [fn]
        crate = BytecodeCrate(name="test", modules=[mod])

        bc, mop = _run_both(crate)
        assert bc == mop == 0xFF


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_oracle_match.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# test_count: 12+ oracle matching programs
# version: 0.1.0
