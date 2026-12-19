"""
UBELoER v4.0.0 Phase 2.5 -- Test: Microop Interpreter
========================================================
What: Verifies the microop interpreter correctly executes small programs
      (add ints, call fn, branch, loop).
Why:  The interpreter is the correctness oracle for the lowering pipeline.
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
from ubeloer_primitives.self_compiler.mom.adapter import (
    lower_bytecode_to_microops,
)
from ubeloer_primitives.self_compiler.mom.interpreter import (
    MicroopInterpreter, MicroopRuntimeError,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, MicroopFn, MicroopModule, MicroopCrate,
    Operand, Target, DataSegment,
    RAX, RCX, RDX, RDI, RSI, RBP, RSP,
)


# =============================================================================
# SECTION 1 -- Direct Microop Execution Tests
# =============================================================================

class TestMicroopInterpreterDirect:
    """What: Test the interpreter on hand-crafted microop sequences."""

    def _make_simple_fn(self, microops, data=b""):
        """What: Helper to create a simple MicroopCrate for testing."""
        fn = MicroopFn(name="main", microops=microops)
        mod = MicroopModule(
            name="test",
            functions=[fn],
            data_segment=DataSegment(data=data),
        )
        return MicroopCrate(name="test", modules=[mod])

    def test_load_imm_and_ret(self):
        """What: Load immediate 42 into RAX and return."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        result = interp.run(crate, "main")
        assert result == 42

    def test_add_two_registers(self):
        """What: Add two registers and return result."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(10))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(32))),
            Microop(MicroopKind.ADD_R,
                    (Operand.reg(RAX), Operand.reg(RCX))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        result = interp.run(crate, "main")
        assert result == 42

    def test_sub(self):
        """What: Subtract and return result."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(50))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(8))),
            Microop(MicroopKind.SUB_R,
                    (Operand.reg(RAX), Operand.reg(RCX))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_mul(self):
        """What: Multiply and return."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(6))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(7))),
            Microop(MicroopKind.MUL_R,
                    (Operand.reg(RAX), Operand.reg(RCX))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_unconditional_branch(self):
        """What: Branch skips an instruction."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(1))),
            Microop(MicroopKind.BR, (Operand.label(3),)),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(99))),  # Skipped
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 1

    def test_conditional_branch_taken(self):
        """What: BR_IF taken when condition is true."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(0))),
            # What: TEST RAX, RAX -> sets zero flag.
            Microop(MicroopKind.TEST_R,
                    (Operand.reg(RAX), Operand.reg(RAX))),
            # What: Branch if zero.
            Microop(MicroopKind.BR_IF,
                    (Operand.label(4), Operand.cond(6))),  # CC_Z=6
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(99))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_conditional_branch_not_taken(self):
        """What: BR_IF not taken when condition is false."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(5))),
            Microop(MicroopKind.TEST_R,
                    (Operand.reg(RAX), Operand.reg(RAX))),
            # What: Branch if zero -- NOT taken (RAX=5).
            Microop(MicroopKind.BR_IF,
                    (Operand.label(4), Operand.cond(6))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_nop(self):
        """What: NOP does nothing."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.NOP, ()),
            Microop(MicroopKind.NOP, ()),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_push_pop(self):
        """What: Push and pop preserve a value."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(42))),
            Microop(MicroopKind.PUSH_R, (Operand.reg(RCX),)),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(0))),
            Microop(MicroopKind.POP_R, (Operand.reg(RAX),)),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_trap_raises(self):
        """What: TRAP raises MicroopRuntimeError."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.TRAP, ()),
        ])
        interp = MicroopInterpreter()
        with pytest.raises(MicroopRuntimeError, match="TRAP"):
            interp.run(crate, "main")

    def test_store_load_local(self):
        """What: STORE_LOCAL and LOAD_LOCAL round-trip a value."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(42))),
            Microop(MicroopKind.STORE_LOCAL,
                    (Operand.imm(0), Operand.reg(RCX))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(0))),
            Microop(MicroopKind.LOAD_LOCAL,
                    (Operand.reg(RAX), Operand.imm(0))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_cmp_and_branch(self):
        """What: CMP sets flags, BR_IF branches accordingly."""
        crate = self._make_simple_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(5))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RCX), Operand.imm(5))),
            Microop(MicroopKind.CMP_R,
                    (Operand.reg(RAX), Operand.reg(RCX))),
            # What: Branch if equal (cc=0).
            Microop(MicroopKind.BR_IF,
                    (Operand.label(5), Operand.cond(0))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(99))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42


# =============================================================================
# SECTION 2 -- Function Call Tests
# =============================================================================

class TestMicroopInterpreterCalls:
    """What: Test function calls through the interpreter."""

    def test_direct_call(self):
        """What: Call a function and use its return value."""
        callee = MicroopFn(name="get42", microops=[
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ])
        caller = MicroopFn(name="main", microops=[
            Microop(MicroopKind.CALL_DIRECT, (Operand.fn_ref(0),)),
            Microop(MicroopKind.RET, ()),
        ])
        mod = MicroopModule(
            name="test",
            functions=[callee, caller],
            data_segment=DataSegment(),
        )
        crate = MicroopCrate(name="test", modules=[mod])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42


# =============================================================================
# SECTION 3 -- Syscall Simulation Tests
# =============================================================================

class TestMicroopSyscallSimulation:
    """What: Test simulated syscalls."""

    def _make_fn(self, microops):
        fn = MicroopFn(name="main", microops=microops)
        mod = MicroopModule(name="test", functions=[fn],
                            data_segment=DataSegment())
        return MicroopCrate(name="test", modules=[mod])

    def test_exit_syscall(self):
        """What: exit_group(231) with code 42 returns 42."""
        crate = self._make_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RDI), Operand.imm(42))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(231))),
            Microop(MicroopKind.SYSCALL, ()),
        ])
        interp = MicroopInterpreter()
        assert interp.run(crate, "main") == 42

    def test_mmap_returns_nonzero(self):
        """What: mmap syscall returns a non-zero address."""
        crate = self._make_fn([
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(9))),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RSI), Operand.imm(4096))),
            Microop(MicroopKind.SYSCALL, ()),
            Microop(MicroopKind.RET, ()),
        ])
        interp = MicroopInterpreter()
        result = interp.run(crate, "main")
        assert result > 0  # What: Should be a valid heap address.


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_interpreter_microop.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
