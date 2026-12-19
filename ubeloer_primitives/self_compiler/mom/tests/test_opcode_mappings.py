"""
UBELoER v4.0.0 Phase 2.5 -- Test: Opcode Mapping Coverage
============================================================
What: Verifies that every one of the 56 UBELoER opcodes has a mapping
      function in OPCODE_MAP and that each emits >=0 microops.
Why:  The mapping table is the core of Pass 2.5. Missing or broken mappings
      cause silent semantic loss.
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
    BytecodeFn, BytecodeModule,
)
from ubeloer_primitives.self_compiler.mom.opcode_to_microop import (
    OPCODE_MAP, OpcodeMapContext, map_instruction, ZERO_MICROOP_OPCODES,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, PhysReg, RegClass,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def default_ctx():
    """What: Default mapping context with identity vreg mapping."""
    vreg_map = {i: PhysReg(RegClass.GPR, i % 14) for i in range(256)}
    return OpcodeMapContext(
        vreg_map=vreg_map,
        const_offsets={0: 0, 1: 8, 2: 16, 3: 24},
        label_map={i: i * 3 for i in range(100)},
        fn_names={0: "main", 1: "helper", 2: "other"},
    )


# =============================================================================
# SECTION 1 -- Coverage Tests
# =============================================================================

class TestOpcodeMappingCoverage:
    """What: Ensure mapped opcodes are correct and extension opcodes are tracked."""

    def test_all_base_opcodes_mapped(self):
        """What: Every base Opcode variant (< 0x100) has a mapping entry."""
        base_opcodes = {op for op in Opcode if op.value < 0x100}
        for opcode in base_opcodes:
            assert opcode in OPCODE_MAP, f"Base opcode {opcode.name} not in OPCODE_MAP"

    def test_base_opcode_count(self):
        """What: There are exactly 76 base opcodes (< 0x100) in the enum.
        Why:  Pass 2.24q6 added STORE_EXTERN (0x8A): 75 -> 76."""
        base_count = len([op for op in Opcode if op.value < 0x100])
        assert base_count == 76, f"Expected 76 base opcodes, got {base_count}"

    def test_vec_get_mapped(self):
        """What: VEC_GET (0x112) extension opcode is mapped (Pass 2.22 B4 fix)."""
        assert Opcode.VEC_GET in OPCODE_MAP, "VEC_GET must be in OPCODE_MAP"

    def test_map_covers_base_plus_extensions(self):
        """What: OPCODE_MAP has all base opcodes plus mapped extension opcodes."""
        base_opcodes = {op for op in Opcode if op.value < 0x100}
        # What: Extension opcodes with MOM mappings (added incrementally).
        mapped_extensions = {op for op in OPCODE_MAP if op.value >= 0x100}
        expected = base_opcodes | mapped_extensions
        assert set(OPCODE_MAP.keys()) == expected

    def test_zero_microop_opcodes_documented(self):
        """What: Opcodes that map to zero microops are in ZERO_MICROOP_OPCODES."""
        assert Opcode.NOP in ZERO_MICROOP_OPCODES
        assert Opcode.DEF in ZERO_MICROOP_OPCODES
        assert Opcode.DATA in ZERO_MICROOP_OPCODES
        assert Opcode.STR_DECL in ZERO_MICROOP_OPCODES


# =============================================================================
# SECTION 2 -- Per-Category Mapping Tests
# =============================================================================

class TestDataMovementMapping:
    """What: Test data movement opcodes emit correct microop sequences."""

    def test_nop_emits_zero(self, default_ctx):
        """What: NOP emits zero microops."""
        mops = map_instruction(Instruction(Opcode.NOP, ()), default_ctx)
        assert len(mops) == 0

    def test_load_const(self, default_ctx):
        """What: LOAD emits LOAD_CONST_REF."""
        mops = map_instruction(
            Instruction(Opcode.LOAD, (1, 0)), default_ctx)
        assert len(mops) >= 1
        assert mops[0].kind.name == "LOAD_CONST_REF"

    def test_store_local(self, default_ctx):
        """What: STORE (2-operand) emits STORE_LOCAL."""
        mops = map_instruction(
            Instruction(Opcode.STORE, (0, 1)), default_ctx)
        assert len(mops) >= 1

    def test_store_field(self, default_ctx):
        """What: STORE (3-operand) emits STORE_R with memory addressing."""
        mops = map_instruction(
            Instruction(Opcode.STORE, (2, 1, 3)), default_ctx)
        assert len(mops) >= 1

    def test_load_mem_local(self, default_ctx):
        """What: LOAD_MEM (2-operand) emits LOAD_LOCAL."""
        mops = map_instruction(
            Instruction(Opcode.LOAD_MEM, (1, 0)), default_ctx)
        assert len(mops) >= 1

    def test_load_mem_field(self, default_ctx):
        """What: LOAD_MEM (3-operand) emits LOAD_R with memory offset."""
        mops = map_instruction(
            Instruction(Opcode.LOAD_MEM, (1, 2, 0)), default_ctx)
        assert len(mops) >= 1

    def test_mov(self, default_ctx):
        """What: MOV emits MOV_R."""
        mops = map_instruction(
            Instruction(Opcode.MOV, (1, 2)), default_ctx)
        assert len(mops) >= 1
        assert mops[0].kind.name == "MOV_R"


class TestArithmeticMapping:
    """What: Test arithmetic opcodes emit correct sequences."""

    @pytest.mark.parametrize("opcode,expected_kind", [
        (Opcode.ADD, "ADD_R"),
        (Opcode.SUB, "SUB_R"),
        (Opcode.MUL, "MUL_R"),
    ])
    def test_simple_binary(self, default_ctx, opcode, expected_kind):
        """What: Simple binary ops emit at least the target microop."""
        mops = map_instruction(
            Instruction(opcode, (3, 1, 2)), default_ctx)
        assert len(mops) >= 1
        kinds = [m.kind.name for m in mops]
        assert expected_kind in kinds

    def test_div_emits_multi_microop(self, default_ctx):
        """What: DIV emits multi-microop idiv sequence."""
        mops = map_instruction(
            Instruction(Opcode.DIV, (3, 1, 2)), default_ctx)
        assert len(mops) >= 3  # What: mov RAX, mov RDX, idiv, mov dest

    def test_mod_emits_multi_microop(self, default_ctx):
        """What: MOD emits multi-microop sequence with remainder in RDX."""
        mops = map_instruction(
            Instruction(Opcode.MOD, (3, 1, 2)), default_ctx)
        assert len(mops) >= 3

    def test_neg(self, default_ctx):
        """What: NEG emits NEG_R."""
        mops = map_instruction(
            Instruction(Opcode.NEG, (1, 2)), default_ctx)
        assert len(mops) >= 1
        kinds = [m.kind.name for m in mops]
        assert "NEG_R" in kinds

    def test_inc(self, default_ctx):
        """What: INC emits INC_R."""
        mops = map_instruction(
            Instruction(Opcode.INC, (1, 2)), default_ctx)
        assert len(mops) >= 1

    def test_dec(self, default_ctx):
        """What: DEC emits DEC_R."""
        mops = map_instruction(
            Instruction(Opcode.DEC, (1, 2)), default_ctx)
        assert len(mops) >= 1


class TestControlFlowMapping:
    """What: Test control flow opcodes."""

    def test_jmp(self, default_ctx):
        """What: JMP emits BR."""
        mops = map_instruction(
            Instruction(Opcode.JMP, (5,)), default_ctx)
        assert len(mops) == 1
        assert mops[0].kind.name == "BR"

    def test_jz(self, default_ctx):
        """What: JZ emits TEST_R + BR_IF."""
        mops = map_instruction(
            Instruction(Opcode.JZ, (1, 10)), default_ctx)
        assert len(mops) == 2
        assert mops[0].kind.name == "TEST_R"
        assert mops[1].kind.name == "BR_IF"

    def test_jnz(self, default_ctx):
        """What: JNZ emits TEST_R + BR_IF."""
        mops = map_instruction(
            Instruction(Opcode.JNZ, (1, 10)), default_ctx)
        assert len(mops) == 2

    @pytest.mark.parametrize("opcode", [
        Opcode.JG, Opcode.JL, Opcode.JGE, Opcode.JLE,
    ])
    def test_conditional_jumps(self, default_ctx, opcode):
        """What: Conditional jumps emit BR_IF."""
        mops = map_instruction(
            Instruction(opcode, (1, 10)), default_ctx)
        assert len(mops) >= 1
        assert mops[0].kind.name == "BR_IF"


class TestFunctionMapping:
    """What: Test function call/return opcodes."""

    def test_call_emits_arg_moves_and_call(self, default_ctx):
        """What: CALL emits arg moves + CALL_DIRECT + retval move."""
        mops = map_instruction(
            Instruction(Opcode.CALL, (0, (1, 2), 3)), default_ctx)
        assert len(mops) >= 2
        kinds = [m.kind.name for m in mops]
        assert "CALL_DIRECT" in kinds

    def test_return_emits_ret(self, default_ctx):
        """What: RETURN emits MOV to RAX + RET."""
        mops = map_instruction(
            Instruction(Opcode.RETURN, (1,)), default_ctx)
        assert len(mops) >= 1
        kinds = [m.kind.name for m in mops]
        assert "RET" in kinds

    def test_def_emits_zero(self, default_ctx):
        """What: DEF (function marker) emits zero microops."""
        mops = map_instruction(
            Instruction(Opcode.DEF, ()), default_ctx)
        assert len(mops) == 0

    def test_closure_create(self, default_ctx):
        """What: CLOSURE_CREATE emits ALLOCA."""
        mops = map_instruction(
            Instruction(Opcode.CLOSURE_CREATE, (1,)), default_ctx)
        assert len(mops) >= 1

    def test_closure_invoke(self, default_ctx):
        """What: CLOSURE_INVOKE emits load + call_indirect."""
        mops = map_instruction(
            Instruction(Opcode.CLOSURE_INVOKE, (1, 2, ())), default_ctx)
        assert len(mops) >= 2

    def test_closure_env_load(self, default_ctx):
        """What: CLOSURE_ENV_LOAD emits LOAD_R from env struct."""
        mops = map_instruction(
            Instruction(Opcode.CLOSURE_ENV_LOAD, (1, 0)), default_ctx)
        assert len(mops) >= 1


class TestComparisonMapping:
    """What: Test comparison opcodes."""

    @pytest.mark.parametrize("opcode", [
        Opcode.EQ, Opcode.NE, Opcode.GT, Opcode.LT, Opcode.GE, Opcode.LE,
    ])
    def test_comparison_emits_cmp_and_set(self, default_ctx, opcode):
        """What: Comparison ops emit CMP_R + conditional set."""
        mops = map_instruction(
            Instruction(opcode, (3, 1, 2)), default_ctx)
        assert len(mops) >= 2  # What: At least CMP + set pattern.
        kinds = [m.kind.name for m in mops]
        assert "CMP_R" in kinds


class TestFloatMapping:
    """What: Test float opcodes."""

    @pytest.mark.parametrize("opcode", [
        Opcode.FADD, Opcode.FSUB, Opcode.FMUL, Opcode.FDIV,
    ])
    def test_float_binary(self, default_ctx, opcode):
        """What: Float binary ops emit microops."""
        mops = map_instruction(
            Instruction(opcode, (3, 1, 2)), default_ctx)
        assert len(mops) >= 1

    def test_fneg(self, default_ctx):
        """What: FNEG emits FNEG microop."""
        mops = map_instruction(
            Instruction(Opcode.FNEG, (1, 2)), default_ctx)
        assert len(mops) >= 1

    @pytest.mark.parametrize("opcode", [
        Opcode.FEQ, Opcode.FNE, Opcode.FLT, Opcode.FGT,
        Opcode.FLE, Opcode.FGE,
    ])
    def test_float_comparison(self, default_ctx, opcode):
        """What: Float comparisons emit FCMP + conditional set."""
        mops = map_instruction(
            Instruction(opcode, (3, 1, 2)), default_ctx)
        assert len(mops) >= 2

    def test_fload(self, default_ctx):
        """What: FLOAD emits FLOAD microop."""
        mops = map_instruction(
            Instruction(Opcode.FLOAD, (1, 0)), default_ctx)
        assert len(mops) >= 1

    def test_fstore(self, default_ctx):
        """What: FSTORE emits FSTORE microop."""
        mops = map_instruction(
            Instruction(Opcode.FSTORE, (0, 1)), default_ctx)
        assert len(mops) >= 1


class TestBitwiseMapping:
    """What: Test bitwise opcodes."""

    @pytest.mark.parametrize("opcode,expected", [
        (Opcode.AND, "AND_R"),
        (Opcode.OR, "OR_R"),
        (Opcode.XOR, "XOR_R"),
        (Opcode.SHL, "SHL_R"),
        (Opcode.SHR, "SHR_R"),
    ])
    def test_binary_bitwise(self, default_ctx, opcode, expected):
        """What: Binary bitwise ops emit the target microop."""
        mops = map_instruction(
            Instruction(opcode, (3, 1, 2)), default_ctx)
        assert len(mops) >= 1
        kinds = [m.kind.name for m in mops]
        assert expected in kinds

    def test_not(self, default_ctx):
        """What: NOT emits NOT_R."""
        mops = map_instruction(
            Instruction(Opcode.NOT, (1, 2)), default_ctx)
        assert len(mops) >= 1

    def test_sar(self, default_ctx):
        """What: SAR emits mov to RCX + SAR_R."""
        mops = map_instruction(
            Instruction(Opcode.SAR, (3, 1, 2)), default_ctx)
        assert len(mops) >= 2


class TestMemoryMapping:
    """What: Test memory management opcodes."""

    def test_alloc(self, default_ctx):
        """What: ALLOC emits ALLOCA."""
        mops = map_instruction(
            Instruction(Opcode.ALLOC, (1, 4)), default_ctx)
        assert len(mops) >= 1

    def test_free(self, default_ctx):
        """What: FREE emits NOP (stack alloc freed on frame pop)."""
        mops = map_instruction(
            Instruction(Opcode.FREE, (1,)), default_ctx)
        assert len(mops) >= 1

    def test_alloc_heap(self, default_ctx):
        """What: ALLOC_HEAP emits mmap syscall sequence."""
        mops = map_instruction(
            Instruction(Opcode.ALLOC_HEAP, (1, 4096)), default_ctx)
        assert len(mops) >= 5  # What: Multiple register loads + syscall.

    def test_free_heap(self, default_ctx):
        """What: FREE_HEAP emits munmap syscall."""
        mops = map_instruction(
            Instruction(Opcode.FREE_HEAP, (1, 4096)), default_ctx)
        assert len(mops) >= 3

    def test_realloc_heap(self, default_ctx):
        """What: REALLOC_HEAP emits mremap syscall."""
        mops = map_instruction(
            Instruction(Opcode.REALLOC_HEAP, (0, 1, 4096, 8192)), default_ctx)
        assert len(mops) >= 5


class TestVecMapping:
    """What: Test Vec extension opcodes (Pass 2.13b, 0x110+)."""

    def test_vec_get_emits_5_microops(self, default_ctx):
        """
        What: VEC_GET emits 5-microop sequence: load data_ptr, mov idx to scratch,
              SHL_R imm shift (no RCX), add offset, load element.
        Why:  Pass 2.24 Class A simplification dropped the LOAD_IMM RCX, 3 step in
              favor of immediate shift, reducing 6 microops to 5.
        """
        mops = map_instruction(
            Instruction(Opcode.VEC_GET, (5, 1, 2)), default_ctx)
        assert len(mops) == 5, f"Expected 5 microops, got {len(mops)}"

    def test_vec_get_starts_with_data_ptr_load(self, default_ctx):
        """What: First microop loads buf (data_ptr) from vec header offset 0."""
        mops = map_instruction(
            Instruction(Opcode.VEC_GET, (5, 1, 2)), default_ctx)
        assert mops[0].kind.name == "LOAD_R"
        # What: Operand[1] should be mem(vec_phys, 0).
        # Why:  Pass 2.24e fix -- Vec layout is {buf@0, len@8, cap@16}.
        #       Was incorrectly loading from offset 16 (capacity).
        assert mops[0].operands[1].tag == "mem"
        assert mops[0].operands[1].value[1] == 0

    def test_vec_get_ends_with_element_load(self, default_ctx):
        """What: Last microop loads element into dest register."""
        mops = map_instruction(
            Instruction(Opcode.VEC_GET, (5, 1, 2)), default_ctx)
        # What: Sequence is 5 microops post-Class A; index 4 is the final LOAD_R.
        assert mops[4].kind.name == "LOAD_R"
        # What: Dest operand should be the physical reg for vreg 5.
        assert mops[4].operands[0].tag == "reg"

    def test_vec_get_uses_shl_imm_for_offset(self, default_ctx):
        """
        What: VEC_GET uses SHL_R with immediate 3 for idx*8 computation.
        Why:  Pass 2.24 Class A switched from `LOAD_IMM RCX, 3; SHL_R R10, RCX`
              to a single immediate-shift `SHL_R R10, 3` (no RCX clobber). The
              SHL_R operand is now an imm, not a reg pair.
        """
        mops = map_instruction(
            Instruction(Opcode.VEC_GET, (5, 1, 2)), default_ctx)
        kinds = [m.kind.name for m in mops]
        assert "SHL_R" in kinds
        shl_idx = kinds.index("SHL_R")
        # What: SHL_R's second operand is an immediate with value 3.
        assert mops[shl_idx].operands[1].tag == "imm"
        assert mops[shl_idx].operands[1].value == 3


class TestMiscMapping:
    """What: Test remaining opcodes."""

    def test_syscall(self, default_ctx):
        """What: SYSCALL emits LOAD_IMM + SYSCALL."""
        mops = map_instruction(
            Instruction(Opcode.SYSCALL, (1,)), default_ctx)
        assert len(mops) >= 2

    def test_panic(self, default_ctx):
        """What: PANIC emits TRAP."""
        mops = map_instruction(
            Instruction(Opcode.PANIC, (0,)), default_ctx)
        assert len(mops) >= 1

    def test_exit(self, default_ctx):
        """What: EXIT emits exit_group syscall sequence."""
        mops = map_instruction(
            Instruction(Opcode.EXIT, (0,)), default_ctx)
        assert len(mops) >= 2

    def test_data_emits_zero(self, default_ctx):
        """What: DATA emits zero microops."""
        mops = map_instruction(
            Instruction(Opcode.DATA, ()), default_ctx)
        assert len(mops) == 0

    def test_str_decl_emits_zero(self, default_ctx):
        """What: STR_DECL emits zero microops."""
        mops = map_instruction(
            Instruction(Opcode.STR_DECL, ()), default_ctx)
        assert len(mops) == 0

    def test_push(self, default_ctx):
        """What: PUSH emits PUSH_R."""
        mops = map_instruction(
            Instruction(Opcode.PUSH, (1,)), default_ctx)
        assert len(mops) == 1

    def test_pop(self, default_ctx):
        """What: POP emits POP_R."""
        mops = map_instruction(
            Instruction(Opcode.POP, (1,)), default_ctx)
        assert len(mops) == 1

    def test_print(self, default_ctx):
        """What: PRINT emits NOP (deferred)."""
        mops = map_instruction(
            Instruction(Opcode.PRINT, ()), default_ctx)
        assert len(mops) >= 1

    def test_puts(self, default_ctx):
        """What: PUTS emits NOP (deferred)."""
        mops = map_instruction(
            Instruction(Opcode.PUTS, ()), default_ctx)
        assert len(mops) >= 1

    def test_mod_load(self, default_ctx):
        """What: MOD_LOAD emits NOP (link-time)."""
        mops = map_instruction(
            Instruction(Opcode.MOD_LOAD, ()), default_ctx)
        assert len(mops) >= 1

    def test_mod_resolve(self, default_ctx):
        """What: MOD_RESOLVE emits NOP (link-time)."""
        mops = map_instruction(
            Instruction(Opcode.MOD_RESOLVE, ()), default_ctx)
        assert len(mops) >= 1

    def test_try_question_mark(self, default_ctx):
        """What: TRY_QUESTION_MARK emits conditional return sequence."""
        mops = map_instruction(
            Instruction(Opcode.TRY_QUESTION_MARK, (1, 2)), default_ctx)
        assert len(mops) >= 4

    def test_cmp(self, default_ctx):
        """What: CMP emits CMP_R."""
        mops = map_instruction(
            Instruction(Opcode.CMP, (1, 2)), default_ctx)
        assert len(mops) >= 1

    def test_test(self, default_ctx):
        """What: TEST emits TEST_R."""
        mops = map_instruction(
            Instruction(Opcode.TEST, (1, 2)), default_ctx)
        assert len(mops) >= 1

    def test_tail(self, default_ctx):
        """What: TAIL emits call sequence (tail call optimization deferred)."""
        mops = map_instruction(
            Instruction(Opcode.TAIL, (0, (1,), 2)), default_ctx)
        assert len(mops) >= 1


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_opcode_mappings.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# test_count: 56 opcodes verified
# version: 0.1.0
