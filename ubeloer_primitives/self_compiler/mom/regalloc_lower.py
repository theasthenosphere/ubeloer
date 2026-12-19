"""
UBELoER v4.0.0 Phase 2.5 -- Physical Register Allocation (Virtual -> x86-64)
===============================================================================
What: Lowers virtual registers from Pass 2.4 bytecode to physical registers
      on the target hardware. For Stage 0, the target is x86-64 Linux with
      System V AMD64 ABI.
Why:  Bytecode uses an unbounded virtual register space. Physical hardware
      has 16 GPR and 16 XMM registers. This pass allocates physicals via
      linear scan, spilling excess to stack frame slots.

Target: x86-64 Linux (System V AMD64 ABI)
    GPR:  16 registers (RAX-R15)
    XMM:  16 registers (XMM0-XMM15)
    Reserved: RSP (stack pointer), RBP (frame pointer)
    Calling convention:
        Int args:   RDI, RSI, RDX, RCX, R8, R9
        Float args: XMM0-XMM7
        Return:     RAX (int), XMM0 (float)
        Callee-saved: RBX, R12, R13, R14, R15, RBP

Design:
    Extensible via target-specific RegFile classes. X86_64RegFile is the
    Stage 0 implementation; ARM64RegFile and RiscV64RegFile are scaffolded
    as empty subclasses for Phase 2 extension.

Owns: RegFile, X86_64RegFile, ARM64RegFile, RiscV64RegFile, regfile_for_target, PhysRegAllocResult, PhysRegAllocator
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import (
    PhysReg, RegClass, Target,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
)


# =============================================================================
# SECTION 1 -- Register File Definitions
# =============================================================================

class RegFile:
    """
    What: Abstract register file definition for a target.
    Why:  Different targets have different register counts, conventions,
          and reserved registers. Subclasses define the concrete set.
    """

    def allocatable_gprs(self) -> List[PhysReg]:
        """What: Return the list of GPRs available for allocation."""
        raise NotImplementedError

    def allocatable_xmms(self) -> List[PhysReg]:
        """What: Return the list of XMM registers available for allocation."""
        raise NotImplementedError

    def callee_saved(self) -> Set[PhysReg]:
        """What: Return the set of callee-saved registers."""
        raise NotImplementedError

    def int_arg_regs(self) -> List[PhysReg]:
        """What: Return the integer argument-passing registers in order."""
        raise NotImplementedError

    def float_arg_regs(self) -> List[PhysReg]:
        """What: Return the float argument-passing registers in order."""
        raise NotImplementedError

    def return_reg(self) -> PhysReg:
        """What: Return the integer return-value register."""
        raise NotImplementedError

    def float_return_reg(self) -> PhysReg:
        """What: Return the float return-value register."""
        raise NotImplementedError


class X86_64RegFile(RegFile):
    """
    What: x86-64 Linux System V AMD64 ABI register file.
    Why:  Stage 0 target. 16 GPR, 16 XMM, standard calling convention.
    """

    def allocatable_gprs(self) -> List[PhysReg]:
        """
        What: GPRs available for allocation (excludes RSP, RBP, R10, R11).
        Why:  RSP is the stack pointer (hardware-managed); RBP is the
              frame pointer (reserved by our calling convention); R11 is
              reserved as primary scratch for spill-slot rewriting in
              builder.py (Pass 2.23c1 fix); R10 is reserved as secondary
              scratch for spill-slot rewriting of dst-stack operands in
              arithmetic/comparison/MOV ops (Pass 2.24q76 fix -- previously
              allocated, causing clobber when a spill-patched TEST_R or
              CMP_R loaded the dst into R10, overwriting a live vreg that
              the allocator had placed there).
        """
        return [
            RAX, RCX, RDX, RBX, RSI, RDI,
            R8, R9, R12, R13, R14, R15,
        ]

    def allocatable_xmms(self) -> List[PhysReg]:
        """What: All 16 XMM registers nominally allocatable.
        Why:  Pass 2.24q-fmovspill -- the float spill-patch (builder.py /
              adapter.ub) reserves XMM15 (value/dst scratch) and XMM14 (src
              scratch) for reloading spilled float operands, the float analogue
              of the reserved R10/R11 GPR scratch. This list stays full (16)
              because allocate() draws ONLY from the GPR pools and never assigns
              an XMM register to a vreg, so XMM14/XMM15 are unconditionally free
              as scratch. If XMM-aware allocation is ever enabled, drop XMM14/15
              here to honor the reservation."""
        return [PhysReg(RegClass.XMM, i) for i in range(16)]

    def callee_saved(self) -> Set[PhysReg]:
        """What: Callee-saved registers per System V ABI."""
        return {RBX, R12, R13, R14, R15, RBP}

    def int_arg_regs(self) -> List[PhysReg]:
        """What: First 6 integer args in RDI/RSI/RDX/RCX/R8/R9."""
        return [RDI, RSI, RDX, RCX, R8, R9]

    def float_arg_regs(self) -> List[PhysReg]:
        """What: First 8 float args in XMM0-XMM7."""
        return [PhysReg(RegClass.XMM, i) for i in range(8)]

    def return_reg(self) -> PhysReg:
        """What: Integer return in RAX."""
        return RAX

    def float_return_reg(self) -> PhysReg:
        """What: Float return in XMM0."""
        return PhysReg(RegClass.XMM, 0)


class ARM64RegFile(RegFile):
    """
    What: ARM64 (AArch64) register file scaffold.
    Why:  Phase 2 extension target. Not implemented for Stage 0.
    """

    def allocatable_gprs(self) -> List[PhysReg]:
        # What: ARM64 has X0-X30 (31 GPRs, X31=SP/ZR).
        return [PhysReg(RegClass.GPR, i) for i in range(30)]

    def allocatable_xmms(self) -> List[PhysReg]:
        # What: ARM64 has V0-V31 (32 SIMD/FP regs).
        return [PhysReg(RegClass.XMM, i) for i in range(32)]

    def callee_saved(self) -> Set[PhysReg]:
        return {PhysReg(RegClass.GPR, i) for i in range(19, 30)}

    def int_arg_regs(self) -> List[PhysReg]:
        return [PhysReg(RegClass.GPR, i) for i in range(8)]

    def float_arg_regs(self) -> List[PhysReg]:
        return [PhysReg(RegClass.XMM, i) for i in range(8)]

    def return_reg(self) -> PhysReg:
        return PhysReg(RegClass.GPR, 0)

    def float_return_reg(self) -> PhysReg:
        return PhysReg(RegClass.XMM, 0)


class RiscV64RegFile(RegFile):
    """
    What: RISC-V 64 register file scaffold.
    Why:  Phase 2 extension target.
    """

    def allocatable_gprs(self) -> List[PhysReg]:
        # What: RISC-V has x0-x31 (x0=zero, x1=ra, x2=sp).
        return [PhysReg(RegClass.GPR, i) for i in range(5, 32)]

    def allocatable_xmms(self) -> List[PhysReg]:
        return [PhysReg(RegClass.XMM, i) for i in range(32)]

    def callee_saved(self) -> Set[PhysReg]:
        return {PhysReg(RegClass.GPR, i) for i in range(8, 16)}

    def int_arg_regs(self) -> List[PhysReg]:
        return [PhysReg(RegClass.GPR, i) for i in range(10, 18)]

    def float_arg_regs(self) -> List[PhysReg]:
        return [PhysReg(RegClass.XMM, i) for i in range(10, 18)]

    def return_reg(self) -> PhysReg:
        return PhysReg(RegClass.GPR, 10)

    def float_return_reg(self) -> PhysReg:
        return PhysReg(RegClass.XMM, 10)


def regfile_for_target(target: Target) -> RegFile:
    """What: Return the register file for a given target."""
    if target == Target.X86_64Linux:
        return X86_64RegFile()
    elif target == Target.ARM64Linux:
        return ARM64RegFile()
    elif target == Target.RiscV64Linux:
        return RiscV64RegFile()
    raise ValueError(f"Unknown target: {target}")


# =============================================================================
# SECTION 2 -- Physical Register Allocation Result
# =============================================================================

@dataclass
class PhysRegAllocResult:
    """
    What: Output of physical register allocation for one function.
    Why:  Maps each virtual register (from bytecode) to a physical register
          or a stack spill slot. Consumed by the opcode mapping context.
    """
    vreg_to_phys: Dict[int, PhysReg] = field(default_factory=dict)
    # What: #386 -- renamed from `spill_slots` to keep the .py oracle in lockstep
    #       with the .ub port, where the FrameLayout.spill_slots@idx0 vs
    #       PhysRegAllocResult.spill_slots@idx1 name collision mis-resolved under
    #       canon-compiling-itself. Pure attribute rename; semantics unchanged.
    spill_count: int = 0
    gprs_used: int = 0
    xmms_used: int = 0
    callee_saved_used: Set[PhysReg] = field(default_factory=set)

    def phys_for(self, vreg: int) -> PhysReg:
        """What: Look up the physical register for a virtual register."""
        if vreg in self.vreg_to_phys:
            return self.vreg_to_phys[vreg]
        # What: Unmapped vreg -> spill slot.
        return PhysReg(RegClass.STACK, vreg)


# =============================================================================
# SECTION 3 -- Physical Register Allocator (Linear Scan)
# =============================================================================

@dataclass
class _LiveRange:
    """What: Liveness range for a virtual register."""
    vreg: int
    start: int  # What: First instruction index where vreg is defined
    end: int    # What: Last instruction index where vreg is used
    live_across_call: bool = False  # What: True if a CALL instruction lies within [start, end)


class PhysRegAllocator:
    """
    What: Linear-scan physical register allocator for bytecode functions.
    Why:  Takes a BytecodeFn's virtual register count and instruction stream,
          computes liveness ranges, and allocates physical registers. Spills
          to stack slots when physical registers are exhausted.

    Algorithm:
        1. Scan instructions to compute liveness ranges for each vreg.
        2. Sort by start point.
        3. Linear scan with spilling (same as Pass 2.4's MIR-level allocator,
           but now at the bytecode -> physical register level).
    """

    def __init__(self, target: Target = Target.X86_64Linux) -> None:
        self.target = target
        self.regfile = regfile_for_target(target)

    def allocate(self, regs_count: int,
                 instructions: list,
                 param_count: int = 0) -> PhysRegAllocResult:
        """
        What: Allocate physical registers for a bytecode function.
        Why:  The main entry point. Takes the function's register count,
              instruction stream, and number of function parameters, then
              returns a PhysRegAllocResult.

        Args:
            regs_count:   Total virtual register count (vreg 0 = return, 1+ = args/temps).
            instructions: Flat bytecode instruction stream.
            param_count:  Number of function parameters. Vregs 1..param_count are
                          parameters that arrive in System V argument registers. Their
                          liveness intervals MUST start at instruction 0 (function entry)
                          to prevent the allocator from assigning their physical registers
                          to temporaries before the arg-receiving MOVs execute.
        """
        from ubeloer_primitives.self_compiler.codegen.bytecode import Instruction

        result = PhysRegAllocResult()

        if regs_count == 0:
            return result

        # What: Compute liveness ranges from instruction operands.
        ranges = self._compute_liveness(regs_count, instructions,
                                        param_count=param_count)

        # What: Sort by start point.
        ranges.sort(key=lambda r: r.start)

        # What: Get allocatable registers, partitioned by ABI class.
        # Why:  Pass 2.23b1e -- vregs live across CALLs MUST use callee-saved
        #       registers (or spill), because caller-saved regs are clobbered.
        #       Vregs NOT live across calls PREFER caller-saved (cheaper: no
        #       save/restore overhead in prologue/epilogue).
        callee_saved = self.regfile.callee_saved()
        all_gprs = self.regfile.allocatable_gprs()

        # What: Partition into two pools.
        # Why:  Separate pools let us pick from the right class based on whether
        #       the vreg is live across a call. Both pools are available as
        #       fallback for the other class (callee-saved can serve non-call
        #       vregs if caller-saved is exhausted, and vice versa for spilling).
        avail_callee_saved: List[PhysReg] = [r for r in all_gprs if r in callee_saved]
        avail_caller_saved: List[PhysReg] = [r for r in all_gprs if r not in callee_saved]

        # What: Active ranges sorted by end point.
        active: List[Tuple[int, _LiveRange]] = []
        next_spill = 0

        for lr in ranges:
            # What: Expire finished intervals.
            new_active: List[Tuple[int, _LiveRange]] = []
            for end, alr in active:
                if end <= lr.start:
                    # What: This interval is done; free its register.
                    phys = result.vreg_to_phys.get(alr.vreg)
                    if phys is not None and phys.cls == RegClass.GPR:
                        # What: Return to the appropriate pool.
                        if phys in callee_saved:
                            avail_callee_saved.append(phys)
                        else:
                            avail_caller_saved.append(phys)
                else:
                    new_active.append((end, alr))
            active = new_active

            # What: Pick a register from the appropriate pool based on whether
            #       this vreg is live across a CALL.
            # Why:  Pass 2.23b1e -- this is the core fix. Live-across-call vregs
            #       get callee-saved registers (RBX, R12-R15) which survive calls.
            #       Non-call vregs get caller-saved (RAX, RCX, RDX, RSI, RDI,
            #       R8-R11) which are cheaper (no prologue/epilogue overhead).
            phys: Optional[PhysReg] = None
            if lr.live_across_call:
                # What: MUST use callee-saved. If exhausted, spill.
                if avail_callee_saved:
                    phys = avail_callee_saved.pop()
                # What: Do NOT fall back to caller-saved for live-across-call
                #       vregs -- that would reproduce the original bug.
            else:
                # What: Prefer caller-saved (cheaper). Fall back to callee-saved.
                if avail_caller_saved:
                    phys = avail_caller_saved.pop()
                elif avail_callee_saved:
                    phys = avail_callee_saved.pop()

            if phys is not None:
                # What: Assign the physical register.
                result.vreg_to_phys[lr.vreg] = phys
                if phys in callee_saved:
                    result.callee_saved_used.add(phys)
                active.append((lr.end, lr))
                active.sort(key=lambda x: x[0])
            else:
                # What: Spill -- no suitable register available.
                # Why:  Either all callee-saved are in use (for live-across-call),
                #       or all registers are in use (for non-call vregs).
                if active and active[-1][0] > lr.end:
                    # What: Spill the longest-lived active range.
                    _, spill_lr = active.pop()
                    spill_phys = result.vreg_to_phys.pop(spill_lr.vreg)
                    result.vreg_to_phys[spill_lr.vreg] = PhysReg(
                        RegClass.STACK, next_spill)
                    next_spill += 1
                    # What: Check if the freed register is suitable for the current vreg.
                    # Why:  If current is live-across-call, the freed register must
                    #       be callee-saved to be useful. Otherwise accept anything.
                    if lr.live_across_call and spill_phys not in callee_saved:
                        # What: Freed register is caller-saved but we need callee-saved.
                        #       Return it to its pool and spill the current vreg instead.
                        avail_caller_saved.append(spill_phys)
                        result.vreg_to_phys[lr.vreg] = PhysReg(
                            RegClass.STACK, next_spill)
                        next_spill += 1
                    else:
                        result.vreg_to_phys[lr.vreg] = spill_phys
                        if spill_phys in callee_saved:
                            result.callee_saved_used.add(spill_phys)
                        active.append((lr.end, lr))
                        active.sort(key=lambda x: x[0])
                else:
                    # What: Current range is longest -- spill it.
                    result.vreg_to_phys[lr.vreg] = PhysReg(
                        RegClass.STACK, next_spill)
                    next_spill += 1

        result.spill_count = next_spill
        total_avail = len(avail_callee_saved) + len(avail_caller_saved)
        result.gprs_used = len(all_gprs) - total_avail
        result.xmms_used = 0  # What: XMM allocation Phase 2 (float-aware).
        return result

    def _compute_liveness(
        self, regs_count: int, instructions: list,
        param_count: int = 0,
    ) -> List[_LiveRange]:
        """
        What: Compute liveness ranges by scanning instruction operands.
        Why:  Each operand that references a virtual register contributes
              to that vreg's liveness interval. Parameter vregs (1..param_count)
              are pinned as live-from-0 to prevent the allocator from reusing
              their physical registers before the arg-receiving MOVs execute.

        Pass 2.23b1e: Also identifies CALL/CALL_INDIRECT instruction sites and
        marks vregs whose live ranges span across them as `live_across_call`.
        These vregs MUST be allocated to callee-saved registers (or spilled)
        because caller-saved registers are clobbered by the callee per System V
        AMD64 ABI.

        Pass 2.24p: Operand-position-aware scanning. Not all integer operands
        in an instruction are virtual register references -- jump targets, field
        indices, constant IDs, and function IDs are non-register immediates that
        happen to be int-typed. Previously, the scanner treated ALL int operands
        in [0, regs_count) as vreg references, which contaminated liveness data:
          - JMP(target_idx) treated target as vreg use, extending a random vreg
          - FIELD_GET(dest, base, field_idx) treated field_idx as vreg use
          - LOAD(reg, const_id) treated const_id as vreg use
          - CALL(fn_id, ...) treated fn_id as vreg use
        This artificial liveness inflation caused false register pressure, forced
        unnecessary spills, and in the HashMap::probe case caused mask's register
        to be spilled then reused by a bucket pointer -- producing an infinite
        loop when (index + 1) & mask always yielded 0.
        """
        from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode

        # What: Map from Opcode to set of operand positions that are NOT vreg
        #       references. Positions not in this set are treated as vregs.
        # Why:  Pass 2.24p -- prevents non-register immediates (jump targets,
        #       field indices, const IDs, fn IDs, sizes) from contaminating
        #       liveness analysis. Default (opcode not in map) = all positions
        #       are vregs (correct for arithmetic ops like ADD, SUB, AND, etc.).
        _NON_REG_POSITIONS: Dict[Opcode, Set[int]] = {
            # What: Data movement -- LOAD(dest_reg, const_id)
            Opcode.LOAD: {1},
            # What: STORE(base_reg, field_idx, src_reg) when 3 operands (field store)
            #       STORE(local_id, reg) when 2 operands -- local_id IS a vreg alias
            # Why:  The store_field variant uses position 1 as field index.
            #       The store_local variant treats both as vregs (local_id maps 1:1).
            #       We handle this with length-dependent logic below.
            # What: LOAD_MEM(dest_reg, base_reg, field_idx) when 3 operands
            #       LOAD_MEM(reg, local_id) when 2 operands
            # Why:  Same length-dependent logic as STORE.

            # What: Control flow -- jump targets are instruction indices
            Opcode.JMP: {0},       # JMP(target)
            Opcode.JZ: {1},        # JZ(cond_reg, target)
            Opcode.JNZ: {1},       # JNZ(cond_reg, target)
            Opcode.JG: {1},        # JG(cond_reg, target)
            Opcode.JL: {1},        # JL(cond_reg, target)
            Opcode.JGE: {1},       # JGE(cond_reg, target)
            Opcode.JLE: {1},       # JLE(cond_reg, target)

            # What: Function call -- fn_id is not a vreg (but arg_regs tuple is)
            Opcode.CALL: {0},      # CALL(fn_id, arg_regs_tuple, dest_reg)
            # Note: CALL_INDIRECT operand 0 IS a vreg (function pointer)

            # What: Memory -- ALLOC(dest_reg, size)
            Opcode.ALLOC: {1},

            # What: Optimizer o1a -- SHL_IMM/SAR_IMM(reg, imm_count). operands[1] is a
            #       COMPILE-TIME LITERAL shift count, not a vreg. (Deliberately NOT in
            #       _CALL_EXPANDING_OPCODES -- the imm shift has no implicit CL clobber.)
            Opcode.SHL_IMM: {1},
            Opcode.SAR_IMM: {1},

            # What: Optimizer C2 -- ADD/SUB/AND/OR/XOR_IMM(dest, lhs, imm_literal).
            #       operands[2] is a COMPILE-TIME LITERAL (signed imm32), not a vreg;
            #       dest + lhs at 0/1 are real vregs. (NOT call-expanding.)
            Opcode.ADD_IMM: {2},
            Opcode.SUB_IMM: {2},
            Opcode.AND_IMM: {2},
            Opcode.OR_IMM: {2},
            Opcode.XOR_IMM: {2},

            # What: Error handling -- PANIC(msg_const_id)
            Opcode.PANIC: {0},

            # What: Aggregate -- field indices and count fields
            Opcode.AGGREGATE_NEW: {1},  # AGGREGATE_NEW(dest, n_fields, field_regs...)
            Opcode.FIELD_GET: {2},   # FIELD_GET(dest, struct_reg, field_idx)
            Opcode.FIELD_SET: {1},   # FIELD_SET(struct_reg, field_idx, val_reg)
            # What: LEA_FIELD(dest, base_reg, field_idx) -- field_idx is literal.
            # Why:  Pass 2.24q3 -- same operand layout as FIELD_GET but computes
            #       address instead of loading value. Position 2 is a literal index.
            Opcode.LEA_FIELD: {2},
            Opcode.ENUM_NEW: {1, 2}, # ENUM_NEW(dest, tag, n_fields, field_regs...)
            Opcode.TAG_GET: set(),   # TAG_GET(dest, enum_reg) -- all regs
            Opcode.ENUM_FIELD_GET: {2},  # ENUM_FIELD_GET(dest, enum_reg, field_idx)
            Opcode.ENUM_FIELD_SET: {1},  # ENUM_FIELD_SET(enum_reg, field_idx, val_reg)

            # What: String/Vec -- ALLOC_STRING(dest_reg, const_id)
            Opcode.ALLOC_STRING: {1},
            # What: VEC_NEW(dest_reg, capacity_reg) -- both are regs
            # What: VEC_GET(dest, vec_reg, idx_reg) -- all regs
            # What: VEC_GET_BYTE(dest, vec_reg, idx_reg) -- all regs (Pass 2.24q5)

            # What: Data/string declarators -- not vreg references
            Opcode.DATA: {0},       # DATA(const_id)
            Opcode.STR_DECL: {0},   # STR_DECL(const_id)

            # What: Module system
            Opcode.MOD_LOAD: {0},   # MOD_LOAD(mod_id)
            Opcode.MOD_RESOLVE: {0, 1},  # MOD_RESOLVE(mod_id, symbol_id)

            # What: EXIT(code) -- immediate, not vreg
            Opcode.EXIT: {0},

            # What: STORE_BYTE_MEM(base_reg, src_reg) -- both regs (2 operands)
            #       but overloaded STORE with 3 operands uses field_idx at pos 1

            # What: SYSCALL(num, ...) -- position 0 is syscall number
            Opcode.SYSCALL: {0},
        }

        first_def: Dict[int, int] = {}
        last_use: Dict[int, int] = {}

        # What: Collect instruction indices that contain CALL/CALL_INDIRECT.
        # Why:  Pass 2.23b1e -- needed to mark vregs live across calls.
        call_sites: List[int] = []

        # What: Opcodes whose microop expansion emits CALL_DIRECT or CALL_INDIRECT.
        # Why:  Pass 2.24q35 -- ALLOC, CLOSURE_INVOKE, STR_SLICE, and TAIL all
        #       expand to sequences containing a call instruction, which clobbers
        #       all caller-saved registers per System V ABI. Any vreg live across
        #       these opcodes must be spilled to a callee-saved register or stack.
        # Q122: extended to VEC_NEW, VEC_PUSH, ALLOC_STRING which all invoke
        #       alloc::alloc internally and thus clobber caller-saved regs. Without
        #       this, vregs holding slice/array pointers can be clobbered across
        #       Vec mutations — root cause of the fixup_symtab_for_exec r11 clobber.
        _CALL_EXPANDING_OPCODES = frozenset((
            Opcode.CALL,
            Opcode.CALL_INDIRECT,
            Opcode.ALLOC,            # -> CALL_DIRECT alloc::alloc
            Opcode.CLOSURE_INVOKE,   # -> CALL_INDIRECT via closure fn_ptr
            Opcode.STR_SLICE,        # -> CALL_DIRECT alloc::alloc (24B struct)
            Opcode.TAIL,             # -> delegates to CALL expansion
            Opcode.VEC_NEW,          # -> CALL_DIRECT alloc::alloc (q122)
            Opcode.VEC_PUSH,         # -> CALL_DIRECT alloc::alloc on grow (q122)
            Opcode.ALLOC_STRING,     # -> CALL_DIRECT alloc::alloc (q122)
            # What: Class A clobber-register fixes (Pass 2.24).
            # Why:  These opcodes' microop expansions hardcode writes to caller-saved
            #       registers (RAX/RDX for DIV/MOD, RCX for SHL/SHR/SAR, RAX/RDI/RSI/
            #       RDX/R10 for ALLOC_HEAP via syscall). Any vreg live across these
            #       must be in callee-saved registers or spilled.
            Opcode.DIV,              # -> idiv clobbers RAX, RDX
            Opcode.MOD,              # -> idiv clobbers RAX, RDX
            Opcode.UDIV,             # -> div clobbers RAX, RDX (BUG 0.1)
            Opcode.UMOD,             # -> div clobbers RAX, RDX (BUG 0.1)
            Opcode.SHL,              # -> implicit CL (RCX) for variable shift
            Opcode.SHR,              # -> implicit CL (RCX) for variable shift
            Opcode.SAR,              # -> implicit CL (RCX) for variable shift
            Opcode.ALLOC_HEAP,       # -> mmap syscall clobbers RAX, RDI, RSI, RDX, R10
            Opcode.FREE_HEAP,        # -> munmap syscall clobbers RAX, RDI, RSI
            Opcode.REALLOC_HEAP,     # -> mremap syscall clobbers RAX, RDI, RSI, RDX, R10
            # What: ORACLE Phase 1/2 -- PUTS/PRINT expand to a write syscall (and,
            #       for PRINT, a CALL to __ubeloer_int_to_str); both clobber the
            #       caller-saved regs. A vreg live across one (e.g. the pending int
            #       across a println! prefix PUTS) must be spilled to callee-saved.
            Opcode.PUTS,
            Opcode.PRINT,
            # What: EPUTS/EPRINT are the stderr (fd=2) twins -- same write syscall
            #       (and, for EPRINT, the __ubeloer_int_to_str CALL) clobbers.
            Opcode.EPUTS,
            Opcode.EPRINT,
        ))

        for idx, instr in enumerate(instructions):
            # What: Detect call-expanding instructions.
            # Why:  These clobber all caller-saved registers per System V ABI.
            if instr.opcode in _CALL_EXPANDING_OPCODES:
                call_sites.append(idx)

            # What: Get the set of non-register operand positions for this opcode.
            # Why:  Pass 2.24p -- only process operands that are actual vreg refs.
            non_reg = _NON_REG_POSITIONS.get(instr.opcode, set())

            # What: Handle STORE/LOAD_MEM length-dependent operand semantics.
            # Why:  STORE with 3 operands = store_field(base, field_idx, src) ->
            #       position 1 is field index. STORE with 2 operands =
            #       store_local(local_id, reg) -> both are vreg aliases.
            #       LOAD_MEM with 3 operands = load_field(dest, base, field_idx) ->
            #       position 2 is field index. LOAD_MEM with 2 operands =
            #       load_local(reg, local_id) -> both are vreg aliases.
            if instr.opcode == Opcode.STORE and len(instr.operands) == 3:
                non_reg = {1}
            elif instr.opcode == Opcode.LOAD_MEM and len(instr.operands) == 3:
                non_reg = {2}

            for pos, op in enumerate(instr.operands):
                # What: Skip operands at non-register positions.
                # Why:  Pass 2.24p -- these are immediates (jump targets, field
                #       indices, const IDs) that happen to be ints.
                if pos in non_reg:
                    continue
                if isinstance(op, int) and 0 <= op < regs_count:
                    if op not in first_def:
                        first_def[op] = idx
                    last_use[op] = idx
                elif isinstance(op, tuple):
                    # What: Tuple operands (e.g., arg_regs in CALL).
                    for sub in op:
                        if isinstance(sub, int) and 0 <= sub < regs_count:
                            if sub not in first_def:
                                first_def[sub] = idx
                            last_use[sub] = idx

        # What: Detect loop back-edges and extend liveness for vregs used in loops.
        # Why:  Pass 2.23b1e -- linear-scan liveness without control-flow analysis
        #       misses the fact that vregs used inside loops are effectively live
        #       for the entire loop duration. A vreg used at instruction X inside a
        #       loop [L_start, L_end] must have its live range extended to cover at
        #       least [L_start, L_end+1]. Without this, a vreg that's used before
        #       a CALL inside a loop gets last_use=X (where X <= call_index), and
        #       the live-across-call check fails -- but the loop will re-execute
        #       the CALL with the vreg still needed.
        #
        # Algorithm: find all backward branches (JMP/JZ/JNZ with target <= source).
        #            Each defines a loop [target, source]. For any vreg with
        #            first_def in [0, source] and last_use in [target, source],
        #            extend last_use to at least source (the loop tail).
        from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode as _Op
        _loop_regions: List[Tuple[int, int]] = []  # (loop_start, loop_end)
        for idx, instr in enumerate(instructions):
            if instr.opcode in (_Op.JMP, _Op.JZ, _Op.JNZ, _Op.JG, _Op.JL,
                                _Op.JGE, _Op.JLE):
                # What: Extract jump target from operands.
                # Why:  JMP has 1 operand (target). JZ/JNZ etc. have 2 (cond, target).
                if instr.opcode == _Op.JMP:
                    target = instr.operands[0] if instr.operands else idx
                else:
                    target = instr.operands[1] if len(instr.operands) > 1 else idx
                if isinstance(target, int) and target <= idx:
                    # What: Backward branch detected -- this is a loop back-edge.
                    _loop_regions.append((target, idx))

        # What: Extend last_use for LOOP-CARRIED vregs across the back-edge.
        # Why:  #357 Round-4 -- a vreg crosses a loop back-edge (and so must stay
        #       live for the whole loop body) ONLY if it is LIVE-IN to the loop
        #       header: defined BEFORE the loop region and used inside it. This is
        #       the rustc NLL / Zig CFG live-range model -- a region (lifetime) is
        #       the set of CFG locations where the value must be valid, and a value
        #       reaches the next iteration only when its definition dominates the
        #       header from outside the loop. Per-iteration temporaries (defined AND
        #       last-used inside one iteration, e.g. a call-argument literal) do NOT
        #       cross the back-edge and MUST NOT be extended.
        #
        #       The prior condition `v_start <= loop_end` extended EVERY vreg merely
        #       used inside the loop, including per-iteration temps. For a push_str/
        #       Vec::push loop that inflated max-concurrent-live from ~7 to ~24 (vs
        #       12 allocatable GPRs), forcing ~12 false spills whose back-edge reload
        #       slots were never stored on the taken path -> the push_str argument
        #       pointer loaded garbage -> str_concat dereferenced it -> SIGSEGV.
        #       The fix (eff_start < loop_start) extends only genuine loop-carried
        #       values (the receiver `s`, the index `i`, parameters), collapsing the
        #       false pressure and eliminating the clobber. Loop-carried receiver of
        #       an intrinsic call (push_str: arg+result+carried) stays live across
        #       the back-edge because it is defined before the loop; its own call
        #       result rebinds it INSIDE the loop without ending its live range.
        #
        #       EFFECTIVE START: a parameter vreg (1..param_count) is live from
        #       function entry (instruction 0) regardless of where its first textual
        #       USE appears -- the args arrive in registers at entry and the param
        #       pinning below sets its range start to 0. So for the carried test we
        #       use eff_start = 0 for params. Without this, a parameter first used
        #       INSIDE the loop (e.g. `fd` in read_loop, whose first appearance is
        #       the sys_read call) would have first_def inside the loop, be misread
        #       as a per-iteration temp, NOT be extended, and get its caller-saved
        #       register reused after the call -> the next iteration reads a clobbered
        #       fd (observed: read(36,...) EBADF, fd overwritten by the byte count).
        if _loop_regions:
            for vreg in range(regs_count):
                if vreg not in first_def:
                    continue
                # What: Params are live from entry; use 0 as their effective start.
                eff_start = 0 if (1 <= vreg <= param_count) else first_def[vreg]
                v_end = last_use.get(vreg, first_def[vreg])
                for loop_start, loop_end in _loop_regions:
                    # What: Extend only LIVE-IN vregs: live before this loop region
                    #       (eff_start < loop_start) and used within it. A value first
                    #       live inside the region is a per-iteration temp -> not carried.
                    if eff_start < loop_start and v_end >= loop_start and v_end <= loop_end:
                        last_use[vreg] = max(last_use.get(vreg, 0), loop_end)
                        # What: Refresh v_end after extension.
                        # Why:  Stale v_end prevents cascading extension into
                        #       overlapping/adjacent loop regions checked later
                        #       in this iteration (q51 fix, preserved).
                        v_end = last_use[vreg]

        ranges: List[_LiveRange] = []
        for vreg in range(regs_count):
            start = first_def.get(vreg, 0)
            end = last_use.get(vreg, start) + 1
            if end <= start:
                end = start + 1

            # What: Pin parameter vregs (1..param_count) as live from instruction 0.
            # Why:  Parameters arrive in System V argument registers at function entry.
            #       The adapter emits arg-receiving MOVs BEFORE the first bytecode
            #       instruction. If the liveness interval starts at first-use instead
            #       of 0, the allocator may assign the parameter's physical register to
            #       a temporary vreg, and the temporary's LOAD_IMM will overwrite the
            #       argument value before the arg-receiving MOV copies it out.
            if 1 <= vreg <= param_count:
                start = 0

            # What: Check if this vreg's live range crosses any CALL instruction.
            # Why:  Pass 2.23b1e -- a vreg that is live across a CALL must be in a
            #       callee-saved register (RBX, R12-R15) or spilled, because the
            #       callee clobbers all caller-saved registers (RAX, RCX, RDX, RSI,
            #       RDI, R8-R11). The condition is: exists a call_site C such that
            #       start <= C < end (the vreg is defined before or at C, and used
            #       after C).
            # Note: We use strict inequality on start (start <= C) because the vreg
            #       is defined at start and needs to survive past the CALL. We exclude
            #       the case where C == end-1 AND the vreg's last use IS the call
            #       instruction itself (as an argument) -- but conservatively marking
            #       it is safe and simpler.
            live_across_call = False
            for c in call_sites:
                if start <= c < end:
                    # What: The vreg is live during a CALL instruction.
                    # Why:  Even if the vreg is used AS an argument of this specific
                    #       CALL (its last_use == c), it might also be used after
                    #       other CALLs. Conservative: mark it live-across-call.
                    #       Refinement: only mark if the vreg has uses AFTER this call.
                    if last_use.get(vreg, start) > c:
                        live_across_call = True
                        break
            ranges.append(_LiveRange(vreg=vreg, start=start, end=end,
                                     live_across_call=live_across_call))

        return ranges


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/regalloc_lower.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: PhysRegAllocator, PhysRegAllocResult, X86_64RegFile,
#          ARM64RegFile, RiscV64RegFile, regfile_for_target
# target: x86-64 Linux (Stage 0), ARM64/RISC-V scaffolded
# version: 0.4.0 (Pass 2.24q76: reserve R10 as spill-patch secondary scratch)
# changelog:
#   0.1.0 -- initial linear-scan allocator (Phase 2.5)
#   0.2.0 -- Pass 2.23b1e: live-across-call analysis + callee-saved preference
#            + loop-aware liveness extension for back-edge detection
#   0.3.0 -- Pass 2.24p: operand-position-aware liveness scan. Non-register
#            operands (jump targets, field indices, const IDs, fn IDs) no longer
#            contaminate vreg liveness. Fixes HashMap::probe infinite loop caused
#            by false register pressure forcing mask spill + register reuse.
#   0.4.0 -- Pass 2.24q76: remove R10 from allocatable GPR pool. R10 is used
#            as secondary scratch by the spill-patch pass in builder.py for
#            dst-stack operands (arithmetic, comparison, MOV). When R10 was
#            allocatable, the linear-scan could assign a vreg to R10 whose live
#            range spanned a spill-patched TEST_R/CMP_R/ADD_R, and the spill
#            patch's scratch load into R10 would clobber the live vreg value.
#            Same class of bug as Pass 2.23c1 (R11 reservation). Reduces
#            allocatable GPRs from 13 to 12; increases spill pressure marginally
#            but eliminates an entire class of correctness bugs.

# [UBELoER] — File Metadata
# Author:     eta235
# Project:    UBELoER — self-hosting native x86-64/ELF compiler for Sigil
# Version:    1.0.0
# Updated:    2026-07-25
# Status:     active
# Role:       Python stage-0 / tooling
# Stability:  stable
# ErrorModel: TODO — refuse-loudly vs propagate; state it explicitly
# Depends:    see 'Depends on' in the top docstring
# Exposes:    see 'Owns' in the top docstring
# Lines:      780
