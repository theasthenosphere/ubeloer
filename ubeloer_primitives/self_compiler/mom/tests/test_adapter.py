"""
UBELoER v4.0.0 Phase 2.5 -- Test: End-to-End Adapter
=======================================================
What: Verifies lower_bytecode_to_microops on small bytecode samples,
      producing well-formed MicroopCrate objects.
Why:  The adapter is the top-level integration point. If it breaks,
      the entire MOM pipeline is broken.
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
    lower_bytecode_to_microops, MomError, MomErrorKind,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    MicroopCrate, Target,
)


# =============================================================================
# Fixtures -- Small Bytecode Programs
# =============================================================================

def _make_add_crate() -> BytecodeCrate:
    """What: Minimal crate: main() returns 3 + 4."""
    fn = BytecodeFn(name="main", locals_count=0, regs_count=4)
    fn.emit(Instruction(Opcode.LOAD, (1, 0)))     # r1 = 3
    fn.emit(Instruction(Opcode.LOAD, (2, 1)))     # r2 = 4
    fn.emit(Instruction(Opcode.ADD, (3, 1, 2)))   # r3 = r1 + r2
    fn.emit(Instruction(Opcode.RETURN, (3,)))     # return r3

    mod = BytecodeModule(name="test_add")
    mod.consts = [
        ConstEntry(ConstKind.INT, 3),
        ConstEntry(ConstKind.INT, 4),
    ]
    mod.functions = [fn]

    return BytecodeCrate(name="test_add", modules=[mod])


def _make_branch_crate() -> BytecodeCrate:
    """What: Crate with a conditional branch."""
    fn = BytecodeFn(name="main", locals_count=0, regs_count=4)
    fn.emit(Instruction(Opcode.LOAD, (1, 0)))     # r1 = 1
    fn.emit(Instruction(Opcode.JZ, (1, 3)))       # if r1==0, jump to 3
    fn.emit(Instruction(Opcode.LOAD, (2, 1)))     # r2 = 42
    fn.emit(Instruction(Opcode.RETURN, (2,)))     # return r2
    # What: Instruction 3 is the JZ target (same as instruction 3 above).

    mod = BytecodeModule(name="test_branch")
    mod.consts = [
        ConstEntry(ConstKind.INT, 1),
        ConstEntry(ConstKind.INT, 42),
    ]
    mod.functions = [fn]
    return BytecodeCrate(name="test_branch", modules=[mod])


def _make_call_crate() -> BytecodeCrate:
    """What: Crate with a function call."""
    add_fn = BytecodeFn(name="add_one", locals_count=0, regs_count=3)
    add_fn.emit(Instruction(Opcode.LOAD, (2, 0)))     # r2 = 1
    add_fn.emit(Instruction(Opcode.ADD, (0, 1, 2)))   # r0 = r1 + r2
    add_fn.emit(Instruction(Opcode.RETURN, (0,)))

    main_fn = BytecodeFn(name="main", locals_count=0, regs_count=3)
    main_fn.emit(Instruction(Opcode.LOAD, (1, 1)))     # r1 = 10
    main_fn.emit(Instruction(Opcode.CALL, (0, (1,), 2)))  # r2 = add_one(r1)
    main_fn.emit(Instruction(Opcode.RETURN, (2,)))

    mod = BytecodeModule(name="test_call")
    mod.consts = [
        ConstEntry(ConstKind.INT, 1),
        ConstEntry(ConstKind.INT, 10),
    ]
    mod.functions = [add_fn, main_fn]
    return BytecodeCrate(name="test_call", modules=[mod])


def _make_empty_crate() -> BytecodeCrate:
    """What: Completely empty crate."""
    return BytecodeCrate(name="empty", modules=[])


def _make_multi_module_crate() -> BytecodeCrate:
    """What: Crate with two modules."""
    fn1 = BytecodeFn(name="helper", regs_count=2)
    fn1.emit(Instruction(Opcode.LOAD, (1, 0)))
    fn1.emit(Instruction(Opcode.RETURN, (1,)))

    mod1 = BytecodeModule(name="mod_a")
    mod1.consts = [ConstEntry(ConstKind.INT, 99)]
    mod1.functions = [fn1]

    fn2 = BytecodeFn(name="main", regs_count=2)
    fn2.emit(Instruction(Opcode.LOAD, (1, 0)))
    fn2.emit(Instruction(Opcode.RETURN, (1,)))

    mod2 = BytecodeModule(name="mod_b")
    mod2.consts = [ConstEntry(ConstKind.INT, 0)]
    mod2.functions = [fn2]

    return BytecodeCrate(name="multi", modules=[mod1, mod2])


# =============================================================================
# SECTION 1 -- Basic Lowering Tests
# =============================================================================

class TestAdapterBasic:
    """What: Test basic lowering through the adapter."""

    def test_add_crate_lowers(self):
        """What: Simple add program lowers without error."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert isinstance(mcrate, MicroopCrate)
        assert mcrate.name == "test_add"
        assert len(mcrate.modules) == 1
        assert mcrate.total_functions() == 1
        assert mcrate.total_microops() > 0

    def test_branch_crate_lowers(self):
        """What: Branch program lowers without error."""
        crate = _make_branch_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 1
        assert mcrate.total_microops() > 0

    def test_call_crate_lowers(self):
        """What: Call program lowers with two functions."""
        crate = _make_call_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 2
        assert mcrate.total_microops() > 0

    def test_empty_crate(self):
        """What: Empty crate produces empty MicroopCrate."""
        crate = _make_empty_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 0
        assert mcrate.total_microops() == 0

    def test_multi_module(self):
        """What: Multi-module crate lowers all modules."""
        crate = _make_multi_module_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert len(mcrate.modules) == 2
        assert mcrate.total_functions() == 2


# =============================================================================
# SECTION 2 -- Target Selection Tests
# =============================================================================

class TestAdapterTarget:
    """What: Test target selection."""

    def test_default_x86_64(self):
        """What: Default target is X86_64Linux."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.target == Target.X86_64Linux

    def test_explicit_x86_64(self):
        """What: Explicit target parameter works."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate, Target.X86_64Linux)
        assert mcrate.target == Target.X86_64Linux

    def test_arm64_scaffolded(self):
        """What: ARM64 target is accepted (scaffolded)."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate, Target.ARM64Linux)
        assert mcrate.target == Target.ARM64Linux


# =============================================================================
# SECTION 3 -- Structural Property Tests
# =============================================================================

class TestAdapterStructure:
    """What: Test structural properties of lowered output."""

    def test_microop_count_plausible(self):
        """What: Microop count >= bytecode instruction count (expansion)."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate)
        bc_instrs = crate.total_instructions()
        mop_count = mcrate.total_microops()
        # What: Microops include prologue + epilogue + body expansion.
        assert mop_count > bc_instrs

    def test_every_fn_has_prologue_epilogue(self):
        """What: Every MicroopFn has prologue and epilogue."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate)
        for mod in mcrate.modules:
            for fn in mod.functions:
                assert fn.prologue_len >= 2  # What: At least push RBP + mov RBP RSP.
                assert fn.microop_count() > fn.prologue_len

    def test_data_segment_present(self):
        """What: Modules with constants have non-empty data segments."""
        crate = _make_add_crate()
        mcrate = lower_bytecode_to_microops(crate)
        mod = mcrate.modules[0]
        assert mod.data_segment.total_size() > 0

    def test_version_preserved(self):
        """What: Crate version is preserved through lowering."""
        crate = _make_add_crate()
        crate.version = "1.2.3"
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.version == "1.2.3"

    def test_module_names_preserved(self):
        """What: Module names are preserved through lowering."""
        crate = _make_multi_module_crate()
        mcrate = lower_bytecode_to_microops(crate)
        names = {m.name for m in mcrate.modules}
        assert "mod_a" in names
        assert "mod_b" in names

    def test_function_names_preserved(self):
        """What: Function names are preserved through lowering."""
        crate = _make_call_crate()
        mcrate = lower_bytecode_to_microops(crate)
        fn_names = {fn.name for mod in mcrate.modules for fn in mod.functions}
        assert "add_one" in fn_names
        assert "main" in fn_names


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_adapter.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
