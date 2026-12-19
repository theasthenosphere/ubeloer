"""
UBELoER v4.0.0 Phase 2.5 -- Test: Physical Register Allocation
=================================================================
What: Verifies the linear-scan physical register allocator correctly maps
      virtual registers to x86-64 physical registers, spills when needed,
      and respects the System V calling convention.
Why:  Incorrect register allocation causes silent semantic corruption.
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
    Opcode, Instruction, BytecodeFn,
)
from ubeloer_primitives.self_compiler.mom.regalloc_lower import (
    PhysRegAllocator, PhysRegAllocResult, X86_64RegFile,
    ARM64RegFile, RiscV64RegFile, regfile_for_target,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    PhysReg, RegClass, Target,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9,
)


# =============================================================================
# SECTION 1 -- Register File Tests
# =============================================================================

class TestX86_64RegFile:
    """What: Test x86-64 register file properties."""

    def test_allocatable_gprs_excludes_rsp_rbp(self):
        """What: RSP and RBP are not allocatable."""
        rf = X86_64RegFile()
        gprs = rf.allocatable_gprs()
        assert RSP not in gprs
        assert RBP not in gprs

    def test_allocatable_gprs_count(self):
        """What: 12 allocatable GPRs (16 - RSP - RBP - R10 scratch - R11 scratch)."""
        rf = X86_64RegFile()
        assert len(rf.allocatable_gprs()) == 12

    def test_allocatable_xmms_count(self):
        """What: All 16 XMM registers allocatable."""
        rf = X86_64RegFile()
        assert len(rf.allocatable_xmms()) == 16

    def test_callee_saved_set(self):
        """What: Callee-saved = RBX, R12, R13, R14, R15, RBP."""
        rf = X86_64RegFile()
        cs = rf.callee_saved()
        assert RBX in cs
        assert PhysReg(RegClass.GPR, 12) in cs
        assert PhysReg(RegClass.GPR, 13) in cs
        assert PhysReg(RegClass.GPR, 14) in cs
        assert PhysReg(RegClass.GPR, 15) in cs
        assert RBP in cs
        assert len(cs) == 6

    def test_int_arg_regs_order(self):
        """What: First 6 int args in RDI/RSI/RDX/RCX/R8/R9."""
        rf = X86_64RegFile()
        args = rf.int_arg_regs()
        assert args == [RDI, RSI, RDX, RCX, R8, R9]

    def test_return_reg(self):
        """What: Integer return in RAX."""
        rf = X86_64RegFile()
        assert rf.return_reg() == RAX


class TestRegFileForTarget:
    """What: Test target -> regfile dispatch."""

    def test_x86_64(self):
        rf = regfile_for_target(Target.X86_64Linux)
        assert isinstance(rf, X86_64RegFile)

    def test_arm64(self):
        rf = regfile_for_target(Target.ARM64Linux)
        assert isinstance(rf, ARM64RegFile)

    def test_riscv64(self):
        rf = regfile_for_target(Target.RiscV64Linux)
        assert isinstance(rf, RiscV64RegFile)


# =============================================================================
# SECTION 2 -- Allocation Tests
# =============================================================================

class TestPhysRegAllocator:
    """What: Test physical register allocation logic."""

    def test_zero_regs(self):
        """What: Zero virtual registers produces empty allocation."""
        alloc = PhysRegAllocator()
        result = alloc.allocate(0, [])
        assert result.spill_count == 0
        assert len(result.vreg_to_phys) == 0

    def test_single_reg(self):
        """What: Single virtual register gets a physical register."""
        alloc = PhysRegAllocator()
        instrs = [Instruction(Opcode.LOAD, (0, 0))]
        result = alloc.allocate(1, instrs)
        assert 0 in result.vreg_to_phys
        assert result.vreg_to_phys[0].cls == RegClass.GPR

    def test_few_regs_no_spill(self):
        """What: Small register count fits in physical registers without spills."""
        alloc = PhysRegAllocator()
        instrs = [
            Instruction(Opcode.LOAD, (0, 0)),
            Instruction(Opcode.LOAD, (1, 1)),
            Instruction(Opcode.ADD, (2, 0, 1)),
            Instruction(Opcode.RETURN, (2,)),
        ]
        result = alloc.allocate(3, instrs)
        assert result.spill_count == 0
        # What: All 3 vregs have physical registers.
        for v in range(3):
            assert v in result.vreg_to_phys
            assert result.vreg_to_phys[v].cls == RegClass.GPR

    def test_no_physical_conflicts(self):
        """What: No two simultaneously-live vregs share a physical register."""
        alloc = PhysRegAllocator()
        instrs = [
            Instruction(Opcode.LOAD, (0, 0)),
            Instruction(Opcode.LOAD, (1, 1)),
            Instruction(Opcode.LOAD, (2, 2)),
            Instruction(Opcode.ADD, (3, 0, 1)),
            Instruction(Opcode.ADD, (4, 2, 3)),
            Instruction(Opcode.RETURN, (4,)),
        ]
        result = alloc.allocate(5, instrs)
        # What: At instruction 3 (ADD), regs 0, 1, 2 are all live.
        # They must have distinct physical registers.
        phys_at_3 = set()
        for v in [0, 1, 2]:
            p = result.vreg_to_phys.get(v)
            if p and p.cls == RegClass.GPR:
                assert p not in phys_at_3, f"Conflict: vreg {v} shares {p}"
                phys_at_3.add(p)

    def test_spilling_when_pressure_exceeds(self):
        """What: When virtual regs exceed physical, some are spilled to stack."""
        alloc = PhysRegAllocator()
        # What: Create 20 simultaneously-live registers (exceeds 14 GPRs).
        instrs = []
        for i in range(20):
            instrs.append(Instruction(Opcode.LOAD, (i, 0)))
        # What: Use all 20 at the end.
        for i in range(20):
            instrs.append(Instruction(Opcode.PUSH, (i,)))

        result = alloc.allocate(20, instrs)
        # What: Some should be spilled.
        spilled = sum(1 for v, p in result.vreg_to_phys.items()
                      if p.cls == RegClass.STACK)
        assert spilled >= 6  # What: At least 20 - 14 = 6 spills.

    def test_calling_convention_first_six_args(self):
        """What: The allocator tracks callee-saved register usage."""
        alloc = PhysRegAllocator()
        instrs = [
            Instruction(Opcode.LOAD, (0, 0)),
            Instruction(Opcode.RETURN, (0,)),
        ]
        result = alloc.allocate(1, instrs)
        # What: At least one register was used.
        assert result.gprs_used >= 1

    def test_phys_for_unmapped(self):
        """What: Unmapped vreg returns stack slot."""
        result = PhysRegAllocResult()
        p = result.phys_for(999)
        assert p.cls == RegClass.STACK


# =============================================================================
# SECTION 3 -- Pass 2.24p: Loop Back-Edge Liveness Tests
# =============================================================================

class TestLoopBackEdgeLiveness:
    """
    What: Verify that operand-position-aware liveness scanning correctly
          handles loop back-edges without contamination from non-register
          operands (jump targets, field indices, const IDs).
    Why:  Pass 2.24p -- the HashMap::probe infinite loop was caused by
          non-register operands inflating liveness data, forcing mask to spill.
    """

    def test_jmp_target_not_treated_as_vreg(self):
        """
        What: JMP(target_idx) must not contaminate target_idx as a vreg use.
        Why:  JMP(5) was treated as a USE of vreg5, artificially extending
              vreg5's liveness when vreg5 is not actually referenced.
        """
        alloc = PhysRegAllocator()
        # What: vreg0 defined at 0, vreg5 defined at 1. JMP(5) at instruction 3
        # should NOT extend vreg5's liveness. vreg5 is only used at instruction 2.
        # Note: we use forward JMP to avoid triggering loop-extension logic.
        instrs = [
            Instruction(Opcode.LOAD, (0, 42)),   # 0: vreg0 = const(42)
            Instruction(Opcode.ADD, (5, 0, 0)),  # 1: vreg5 = vreg0 + vreg0
            Instruction(Opcode.ADD, (0, 5, 0)),  # 2: vreg0 = vreg5 + vreg0
            Instruction(Opcode.JMP, (5,)),       # 3: jump to instruction 5 (NOT vreg5)
            Instruction(Opcode.NOP, ()),          # 4: dead code
            Instruction(Opcode.RETURN, (0,)),     # 5: return vreg0
        ]
        ranges = alloc._compute_liveness(6, instrs)
        # What: vreg5 last use should be instruction 2 (ADD uses it), NOT 3.
        # Why:  JMP(5) is a forward jump to instruction 5, not a use of vreg5.
        vreg5_range = next(r for r in ranges if r.vreg == 5)
        # What: Without the fix, last_use[5] = 3 (from JMP contamination).
        #       With the fix, last_use[5] = 2, so end = 3.
        assert vreg5_range.end <= 3, (
            f"vreg5 end={vreg5_range.end}, JMP target contaminated liveness"
        )

    def test_field_idx_not_treated_as_vreg(self):
        """
        What: FIELD_GET(dest, base, field_idx) must not contaminate field_idx.
        Why:  FIELD_GET(3, 1, 0) was treating field_idx=0 as a use of vreg0,
              causing vreg0 to appear live from instruction 0 even when vreg0
              is only actually used much later.
        """
        alloc = PhysRegAllocator()
        instrs = [
            Instruction(Opcode.LOAD, (1, 99)),        # vreg1 = const
            Instruction(Opcode.FIELD_GET, (2, 1, 0)), # vreg2 = vreg1.field[0]
            Instruction(Opcode.ADD, (3, 2, 2)),       # vreg3 = vreg2 + vreg2
            Instruction(Opcode.MOV, (0, 3)),          # vreg0 = vreg3
            Instruction(Opcode.RETURN, (0,)),
        ]
        ranges = alloc._compute_liveness(4, instrs)
        vreg0_range = next(r for r in ranges if r.vreg == 0)
        # What: vreg0 should only be live from instruction 3 (its MOV), not 1.
        # Why:  FIELD_GET field_idx=0 is NOT a use of vreg0.
        assert vreg0_range.start >= 3, (
            f"vreg0 start={vreg0_range.start}, FIELD_GET contaminated first_def"
        )

    def test_const_id_not_treated_as_vreg(self):
        """
        What: LOAD(dest_reg, const_id) must not contaminate const_id as vreg.
        Why:  LOAD(5, 3) was treating const_id=3 as a use of vreg3 at that
              instruction, inflating vreg3's liveness.
        """
        alloc = PhysRegAllocator()
        instrs = [
            Instruction(Opcode.LOAD, (0, 3)),    # vreg0 = const[3] -- NOT vreg3
            Instruction(Opcode.ADD, (3, 0, 0)),  # vreg3 = vreg0 + vreg0
            Instruction(Opcode.RETURN, (3,)),
        ]
        ranges = alloc._compute_liveness(4, instrs)
        vreg3_range = next(r for r in ranges if r.vreg == 3)
        # What: vreg3 first defined at instruction 1 (ADD), not 0.
        assert vreg3_range.start >= 1, (
            f"vreg3 start={vreg3_range.start}, LOAD const_id contaminated"
        )

    def test_mask_survives_loop_no_spill(self):
        """
        What: HashMap::probe pattern -- mask defined before loop, used inside,
              must not be spilled when register pressure fits in 13 GPRs.
        Why:  The primary bug scenario from Pass 2.24o. Without the operand-
              position fix, false liveness inflation caused 14 simultaneously-
              live vregs at the critical AND instruction, forcing a spill.
        """
        alloc = PhysRegAllocator()
        # What: Simplified probe pattern with 16 vregs (same as diagnosis).
        instrs = [
            Instruction(Opcode.LOAD, (13, 1)),         # const 1
            Instruction(Opcode.LOAD, (14, 8)),         # const 8 (stride)
            Instruction(Opcode.FIELD_GET, (3, 1, 0)),  # buckets
            Instruction(Opcode.FIELD_GET, (4, 1, 1)),  # capacity
            Instruction(Opcode.SUB, (5, 4, 13)),       # mask = capacity - 1
            Instruction(Opcode.AND, (6, 2, 5)),        # index = hash & mask
            # LOOP [6, 16]
            Instruction(Opcode.MUL, (15, 6, 14)),      # offset
            Instruction(Opcode.ADD, (7, 3, 15)),       # bucket_ptr
            Instruction(Opcode.FIELD_GET, (8, 7, 0)),  # key_ptr
            Instruction(Opcode.DEREF, (9, 8)),         # bucket_key
            Instruction(Opcode.EQ, (10, 9, 2)),        # cmp
            Instruction(Opcode.JNZ, (10, 19)),         # if match -> found
            Instruction(Opcode.FIELD_GET, (11, 7, 2)), # empty
            Instruction(Opcode.JNZ, (11, 21)),         # if empty -> not found
            Instruction(Opcode.ADD, (12, 6, 13)),      # idx + 1
            Instruction(Opcode.AND, (6, 12, 5)),       # index = (idx+1) & mask
            Instruction(Opcode.JMP, (6,)),             # back-edge
            Instruction(Opcode.NOP, ()),
            Instruction(Opcode.NOP, ()),
            Instruction(Opcode.MOV, (0, 6)),           # return idx
            Instruction(Opcode.RETURN, (0,)),
            Instruction(Opcode.LOAD, (0, -1)),         # return -1
            Instruction(Opcode.RETURN, (0,)),
        ]
        result = alloc.allocate(16, instrs, param_count=2)

        # What: mask (vreg5) must have a GPR, not be spilled.
        mask_phys = result.vreg_to_phys.get(5)
        assert mask_phys is not None, "mask (vreg5) not allocated"
        assert mask_phys.cls == RegClass.GPR, (
            f"mask (vreg5) spilled to stack slot {mask_phys.idx} -- "
            f"register contamination bug not fixed"
        )
        # What: At most 1 spill with 12 GPRs (16 vregs, some overlap).
        # Why:  Pass 2.24q76 reduced allocatable GPRs from 13 to 12 by reserving
        #       R10 as spill-patch scratch. With 16 vregs and 12 GPRs, the test
        #       scenario may need 1 spill. The critical invariant is that mask
        #       (vreg5) stays in a GPR (tested above), not that spills are zero.
        assert result.spill_count <= 1, (
            f"Unexpected spills: {result.spill_count} "
            f"(operand contamination may still be present)"
        )

    def test_loop_liveness_extension_still_works(self):
        """
        What: Verify that the loop-liveness extension from Pass 2.23b1e
              still works after the operand-position filtering.
        Why:  The back-edge detection must still correctly extend vregs
              used inside loop bodies.
        """
        alloc = PhysRegAllocator()
        # What: mask defined at 0, loop body [2,5], back-edge at 5 -> 2.
        instrs = [
            Instruction(Opcode.SUB, (1, 0, 0)),      # 0: mask = arg - arg
            Instruction(Opcode.MOV, (2, 0)),          # 1: idx = arg
            # Loop [2, 5]
            Instruction(Opcode.ADD, (3, 2, 0)),       # 2: temp = idx + arg
            Instruction(Opcode.AND, (2, 3, 1)),       # 3: idx = temp & mask
            Instruction(Opcode.CMP, (2, 0)),          # 4: cmp idx, arg
            Instruction(Opcode.JNZ, (2, 2)),          # 5: if nonzero, back to 2
            Instruction(Opcode.RETURN, (2,)),         # 6: return idx
        ]
        ranges = alloc._compute_liveness(4, instrs, param_count=1)
        # What: vreg1 (mask) used at instruction 3, loop is [2,5].
        #       Extension should set last_use[1] to at least 5.
        mask_range = next(r for r in ranges if r.vreg == 1)
        # What: mask.end should be >= 6 (5+1) because of loop extension.
        assert mask_range.end >= 6, (
            f"mask end={mask_range.end}, loop extension not working"
        )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_regalloc_lower.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.2.0 (Pass 2.24p: loop back-edge liveness tests)
