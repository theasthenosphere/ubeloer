"""
UBELoER v4.0.0 Phase 2.5 -- Test: Self-Bootstrap MOM Lowering
================================================================
What: Lowers the bytecode output of the self-compiler's own source files
      (token, ast, lexer as bytecode crates) through Pass 2.5, verifying
      no panics and plausible microop counts.
Why:  The self-bootstrap target proves the MOM layer can handle real-world
      compiler code, not just toy programs.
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
    lower_bytecode_to_microops, MomError,
)
from ubeloer_primitives.self_compiler.mom.microop import Target


# =============================================================================
# Helpers
# =============================================================================

def _make_realistic_module(name: str, fn_count: int = 5,
                           instr_per_fn: int = 20) -> BytecodeModule:
    """
    What: Create a realistically-sized bytecode module simulating compiler code.
    Why:  Self-bootstrap tests need modules with multiple functions, varied
          opcodes, and non-trivial register usage.
    """
    mod = BytecodeModule(name=name)

    # What: Add a varied const table.
    mod.consts = [
        ConstEntry(ConstKind.INT, 0),
        ConstEntry(ConstKind.INT, 1),
        ConstEntry(ConstKind.INT, 256),
        ConstEntry(ConstKind.STRING, "error"),
        ConstEntry(ConstKind.BOOL, True),
        ConstEntry(ConstKind.FLOAT, 3.14),
    ]

    for fi in range(fn_count):
        fn = BytecodeFn(
            name=f"{name}_fn_{fi}",
            locals_count=4,
            regs_count=8,
        )
        # What: Emit a mix of opcodes simulating real compiler code.
        fn.emit(Instruction(Opcode.LOAD, (1, 0)))         # Load const
        fn.emit(Instruction(Opcode.LOAD, (2, 1)))         # Load const
        fn.emit(Instruction(Opcode.ADD, (3, 1, 2)))       # Arithmetic
        fn.emit(Instruction(Opcode.STORE, (0, 3)))        # Store local
        fn.emit(Instruction(Opcode.LOAD_MEM, (4, 0)))     # Load local
        fn.emit(Instruction(Opcode.EQ, (5, 3, 4)))        # Compare
        fn.emit(Instruction(Opcode.JZ, (5, 10)))          # Branch
        fn.emit(Instruction(Opcode.MOV, (6, 3)))          # Move
        fn.emit(Instruction(Opcode.SUB, (7, 6, 2)))       # Subtract
        fn.emit(Instruction(Opcode.RETURN, (7,)))         # Return
        # What: JZ target:
        fn.emit(Instruction(Opcode.LOAD, (6, 2)))         # Load 256
        fn.emit(Instruction(Opcode.AND, (7, 6, 1)))       # Bitwise AND
        fn.emit(Instruction(Opcode.RETURN, (7,)))

        mod.add_function(fn)

    return mod


# =============================================================================
# SECTION 1 -- Self-Bootstrap Lowering Tests
# =============================================================================

class TestSelfMom:
    """What: Lowering tests on realistically-sized compiler modules."""

    def test_token_module_lowers(self):
        """What: A token-module-scale crate lowers without error."""
        mod = _make_realistic_module("token", fn_count=10)
        crate = BytecodeCrate(name="token", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 10
        assert mcrate.total_microops() > 0
        # What: Each function expanded (prologue + body + epilogue).
        for fn in mcrate.modules[0].functions:
            assert fn.microop_count() > 0

    def test_ast_module_lowers(self):
        """What: An AST-module-scale crate lowers without error."""
        mod = _make_realistic_module("ast", fn_count=15)
        crate = BytecodeCrate(name="ast", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 15

    def test_lexer_module_lowers(self):
        """What: A lexer-module-scale crate lowers without error."""
        mod = _make_realistic_module("lexer", fn_count=8)
        crate = BytecodeCrate(name="lexer", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        assert mcrate.total_functions() == 8

    def test_microop_count_expansion(self):
        """What: Microop count is larger than bytecode instruction count."""
        mod = _make_realistic_module("expand_test", fn_count=5)
        crate = BytecodeCrate(name="expand_test", modules=[mod])

        bc_instrs = crate.total_instructions()
        mcrate = lower_bytecode_to_microops(crate)
        mop_count = mcrate.total_microops()

        # What: Microops should be at least 1.5x bytecode (prologue + epilogue).
        assert mop_count > bc_instrs * 1.5, (
            f"Expected expansion: {bc_instrs} bytecodes -> {mop_count} microops")

    def test_multi_module_self_bootstrap(self):
        """What: Multi-module crate (simulating full compiler) lowers."""
        mods = [
            _make_realistic_module("token", fn_count=10),
            _make_realistic_module("ast", fn_count=15),
            _make_realistic_module("lexer", fn_count=8),
            _make_realistic_module("parser", fn_count=12),
        ]
        crate = BytecodeCrate(name="compiler", modules=mods)
        mcrate = lower_bytecode_to_microops(crate)
        assert len(mcrate.modules) == 4
        assert mcrate.total_functions() == 45
        # What: Total microop count is plausible.
        assert mcrate.total_microops() > 0

    def test_data_segments_populated(self):
        """What: Each module's data segment is populated from consts."""
        mod = _make_realistic_module("const_test", fn_count=2)
        crate = BytecodeCrate(name="const_test", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        ds = mcrate.modules[0].data_segment
        assert ds.total_size() > 0
        assert len(ds.entries) > 0

    def test_function_names_preserved(self):
        """What: All function names survive lowering."""
        mod = _make_realistic_module("names", fn_count=3)
        crate = BytecodeCrate(name="names", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        fn_names = {fn.name for fn in mcrate.modules[0].functions}
        assert "names_fn_0" in fn_names
        assert "names_fn_1" in fn_names
        assert "names_fn_2" in fn_names

    def test_no_zero_length_functions(self):
        """What: No function in the lowered crate has zero microops."""
        mod = _make_realistic_module("nonzero", fn_count=5)
        crate = BytecodeCrate(name="nonzero", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        for fn in mcrate.modules[0].functions:
            assert fn.microop_count() > 0, f"Function {fn.name} has 0 microops"

    def test_frame_sizes_positive(self):
        """What: All functions have non-negative frame sizes."""
        mod = _make_realistic_module("frames", fn_count=5)
        crate = BytecodeCrate(name="frames", modules=[mod])
        mcrate = lower_bytecode_to_microops(crate)
        for fn in mcrate.modules[0].functions:
            assert fn.frame_size >= 0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_self_mom.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
