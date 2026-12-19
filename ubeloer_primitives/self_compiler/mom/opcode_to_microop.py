"""
UBELoER v4.0.0 Phase 2.5 -- Opcode to Microop Mapping Table
==============================================================
What: For each of the 56 UBELoER bytecode opcodes, defines a mapping function
      that emits the appropriate microop sequence. This is the semantic bridge
      between the portable bytecode and the hardware-specific microop layer.
Why:  UBELoER bytecode is abstract (virtual registers, symbolic calls).
      The mapping table resolves each opcode into concrete register-machine
      instructions that the target hardware understands.

Coverage:
    - 57 base opcodes mapped (all opcodes used by Pass 2.4 codegen,
      including CALL_INDIRECT added in Pass 2.22h)
    - NOP maps to zero microops (documented, not an error)
    - Unsupported opcodes raise MomError

Mapping strategy:
    - Simple opcodes (ADD, SUB) -> 1 microop (register-register ALU)
    - Complex opcodes (CALL, CLOSURE_INVOKE) -> multi-microop expansion
      with calling convention adherence
    - Float opcodes -> XMM register operations
    - Memory opcodes -> ALLOCA + LOAD/STORE sequences

Owns: OpcodeMapContext, map_instruction
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, Operand,
    PhysReg, RegClass,
    CC_EQ, CC_NE, CC_LT, CC_GT, CC_LE, CC_GE, CC_Z, CC_NZ,
    CC_UGT, CC_ULT, CC_UGE, CC_ULE, CC_NP,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11,
    XMM0,
)


# What: Well-known sentinel fn_id for heap allocation calls emitted by _map_alloc.
# Why:  Pass 2.24d -- ALLOC must use heap allocation (not stack ALLOCA) because
#       struct values are returned by pointer. Stack-allocated structs become
#       dangling pointers after the callee returns (the frame is destroyed).
#       This sentinel ID is registered as "alloc::alloc" in the builder's encode
#       phase (builder.py _encode_microop_crate).
ALLOC_HEAP_FN_ID = -10000
STR_SLICE_FN_ID = -10001
STR_CONCAT_FN_ID = -10002
# What: ORACLE Phase 2 -- _map_print CALL_DIRECT sentinel, registered as
#       "__ubeloer_int_to_str" in builder.py's fn_names (the own-runtime itoa).
INT_TO_STR_FN_ID = -10003


# =============================================================================
# SECTION 1 -- Mapping Context
# =============================================================================

@dataclass
class OpcodeMapContext:
    """
    What: Context passed to each opcode mapping function.
    Why:  Mapping functions need to know the virtual-to-physical register map,
          the current function's const table, and label offsets for branch
          target resolution.
    """
    # What: Virtual register -> PhysReg mapping (from regalloc_lower).
    vreg_map: Dict[int, PhysReg]
    # What: Const table entry offsets in the data segment.
    const_offsets: Dict[int, int]
    # What: Bytecode instruction index -> microop index mapping (for jumps).
    label_map: Dict[int, int]
    # What: Function ID -> function name mapping.
    fn_names: Dict[int, str]
    # What: Number of microops emitted so far (for label resolution).
    current_microop_idx: int = 0
    # What: Optimizer o1b (compare-branch fusion) -- per-instruction fusion plan,
    #       mirrors the .ub OpcodeMapContext fields. Computed once by
    #       adapter._o1b_compute_fusion and shared by estimation + real passes.
    #         fuse_cmp[i]  == 1  -> compare at i emits only CMP_R (bool fused away)
    #         fuse_br_cc[i] >= 0 -> Jz/Jnz at i emits only BR_IF with this cc (-1 = no)
    #       current_instr_idx = the bytecode instruction index being lowered.
    #       Defaults keep hand-built / test contexts on the safe (unfused) path.
    fuse_cmp: List[int] = field(default_factory=list)
    fuse_br_cc: List[int] = field(default_factory=list)
    current_instr_idx: int = 0

    def is_fused_cmp(self) -> bool:
        """What: o1b -- True iff the compare at the current instr should fuse
        into the following branch (emit only CMP_R). Bounds-guarded -> unfused
        by default when the plan is empty (hand-built / test ctx)."""
        if 0 <= self.current_instr_idx < len(self.fuse_cmp):
            return self.fuse_cmp[self.current_instr_idx] != 0
        return False

    def fused_branch_cc(self) -> int:
        """What: o1b -- fused condition code for the branch at the current instr,
        or -1 if this branch is not fused (lower TEST_R + BR_IF normally)."""
        if 0 <= self.current_instr_idx < len(self.fuse_br_cc):
            return self.fuse_br_cc[self.current_instr_idx]
        return -1

    def phys(self, vreg: int) -> PhysReg:
        """
        What: Look up the physical register for a virtual register.
        Why:  Mapping functions use virtual register IDs from bytecode
              operands; this resolves them to allocated physical registers.
        """
        if vreg in self.vreg_map:
            return self.vreg_map[vreg]
        # What: Fallback for unmapped registers -- use GPR index directly.
        # Why:  During initial lowering, not all vregs may be allocated yet.
        return PhysReg(RegClass.GPR, vreg % 16)

    def const_offset(self, const_id: int) -> int:
        """What: Look up the data segment offset for a constant."""
        return self.const_offsets.get(const_id, 0)


# =============================================================================
# SECTION 2 -- Individual Opcode Mapping Functions
# =============================================================================

def _map_nop(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: NOP maps to zero microops. Why: Intentionally elided."""
    return []


def _map_load(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: LOAD (load const into register) -> LOAD_CONST_REF.
    Why:  Constants live in the data segment; load by offset.
    """
    reg, const_id = instr.operands[0], instr.operands[1]
    dst = ctx.phys(reg)
    offset = ctx.const_offset(const_id)
    return [Microop(
        MicroopKind.LOAD_CONST_REF,
        (Operand.reg(dst), Operand.data_ref(offset)),
        comment=f"load const#{const_id} -> {dst}",
    )]


def _map_store(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: STORE (store register to local or field).
    Why:  Maps to STORE_LOCAL or STORE_R depending on operand count.
    """
    ops = instr.operands
    if len(ops) == 3:
        # What: Store field: base, field_idx, src.
        base_reg, field_idx, src_reg = ops
        base = ctx.phys(base_reg)
        src = ctx.phys(src_reg)
        # What: Guard against base/src register collision.
        # Why:  Pass 2.24g fix -- when regalloc assigns base and src to the same
        #       physical register, the encoder's base-address load clobbers the
        #       source value before the store executes. Moving src to R11 (scratch)
        #       first isolates the value from the base-pointer load.
        #       Example: `self.len = 0` where self_ptr and 0 both in R10 caused
        #       the store to write self_ptr instead of 0, creating an infinite loop
        #       in HashMap::grow.
        if base == src:
            mops = [Microop(
                MicroopKind.MOV_R,
                (Operand.reg(R11), Operand.reg(src)),
                comment=f"store-collision-guard: save src {src} -> R11",
            )]
            mops.append(Microop(
                MicroopKind.STORE_R,
                (Operand.mem(base, field_idx * 8), Operand.reg(R11)),
                comment=f"store field[{field_idx}] <- R11 (was {src}, collision-guarded)",
            ))
            return mops
        return [Microop(
            MicroopKind.STORE_R,
            (Operand.mem(base, field_idx * 8), Operand.reg(src)),
            comment=f"store field[{field_idx}] <- {src}",
        )]
    else:
        # What: Store local: local_id, src.
        local_id, src_reg = ops[0], ops[1]
        src = ctx.phys(src_reg)
        return [Microop(
            MicroopKind.STORE_LOCAL,
            (Operand.imm(local_id), Operand.reg(src)),
            comment=f"store local[{local_id}] <- {src}",
        )]


def _map_load_mem(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: LOAD_MEM (load from local or field) -> LOAD_LOCAL or LOAD_R.
    Why:  Local loads use frame-relative addressing; field loads use base+offset.
    """
    ops = instr.operands
    if len(ops) == 3:
        # What: Load field: dest, base, field_idx.
        dest_reg, base_reg, field_idx = ops
        dst = ctx.phys(dest_reg)
        base = ctx.phys(base_reg)
        return [Microop(
            MicroopKind.LOAD_R,
            (Operand.reg(dst), Operand.mem(base, field_idx * 8)),
            comment=f"load field[{field_idx}] -> {dst}",
        )]
    else:
        # What: Load local: dest, local_id.
        dest_reg, local_id = ops[0], ops[1]
        dst = ctx.phys(dest_reg)
        return [Microop(
            MicroopKind.LOAD_LOCAL,
            (Operand.reg(dst), Operand.imm(local_id)),
            comment=f"load local[{local_id}] -> {dst}",
        )]


def _map_mov(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: MOV -> MOV_R (register to register copy)."""
    dest, src = instr.operands[0], instr.operands[1]
    return [Microop(
        MicroopKind.MOV_R,
        (Operand.reg(ctx.phys(dest)), Operand.reg(ctx.phys(src))),
        comment=f"mov {ctx.phys(dest)} <- {ctx.phys(src)}",
    )]


# What: Binary integer arithmetic mapping.
# Why:  ADD, SUB, MUL all have the same operand pattern: (dest, lhs, rhs).

def _make_binary_int_mapper(
    mkind: MicroopKind,
) -> Callable[[Instruction, OpcodeMapContext], List[Microop]]:
    """What: Factory for binary integer ops. Why: DRY across ADD/SUB/MUL/etc."""
    def mapper(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        r = ctx.phys(rhs)
        result: List[Microop] = []
        # What: x86-64 convention: two-operand form. mov dst, lhs; op dst, rhs.
        if dst != l:
            result.append(Microop(
                MicroopKind.MOV_R,
                (Operand.reg(dst), Operand.reg(l)),
            ))
        result.append(Microop(
            mkind,
            (Operand.reg(dst), Operand.reg(r)),
            comment=f"{mkind.name} {dst}, {r}",
        ))
        return result
    return mapper


def _make_binary_imm_mapper(
    mkind: MicroopKind,
) -> Callable[[Instruction, OpcodeMapContext], List[Microop]]:
    """
    What: Factory for immediate-form ALU ops (optimizer C2). operands = (dest, lhs,
          imm) with imm a COMPILE-TIME LITERAL (signed imm32) in operands[2]. Emits
          `mov dst,lhs` (elided when dst==lhs) then in-place `<op> dst, imm` -- the
          encoder fires emit_add_r_imm / ... / emit_xor_r_imm on the Operand.imm,
          removing the const Load. Add/Sub of +1/-1 route to the shorter in-place
          INC_R/DEC_R (CF-safe: this codegen's branches read flags only from an
          adjacent cmp/test, never an add/sub). Mirrors .ub map_binary_imm.
    """
    def mapper(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, imm = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        result: List[Microop] = []
        if dst != l:
            result.append(Microop(
                MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(l))))
        is_add = mkind == MicroopKind.ADD_R
        is_sub = mkind == MicroopKind.SUB_R
        if (is_add and imm == 1) or (is_sub and imm == -1):
            result.append(Microop(
                MicroopKind.INC_R, (Operand.reg(dst),),
                comment="C2 +/-1 -> inc (in-place, CF-unused)"))
        elif (is_add and imm == -1) or (is_sub and imm == 1):
            result.append(Microop(
                MicroopKind.DEC_R, (Operand.reg(dst),),
                comment="C2 +/-1 -> dec (in-place, CF-unused)"))
        else:
            result.append(Microop(
                mkind, (Operand.reg(dst), Operand.imm(imm)),
                comment=f"C2 {mkind.name} {dst}, imm"))
        return result
    return mapper


def _map_div(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: DIV -> idiv sequence (x86-64: dividend in RDX:RAX, divisor in reg).
    Why:  x86-64 idiv uses implicit RAX/RDX. We emit the full sequence.
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    # What: Save divisor to R10 if it would be clobbered by RAX/RDX setup.
    # Why:  Pass 2.24 Class A fix -- if r is RAX, the MOV RAX,l below clobbers
    #       the divisor before idiv reads it. If r is RDX, the MOV RDX,0
    #       clobbers it. Saving to R10 first breaks the dependency.
    divisor_reg = r
    if r == RAX or r == RDX:
        result.append(Microop(MicroopKind.MOV_R,
                              (Operand.reg(R10), Operand.reg(r)),
                              comment=f"div: save divisor {r} -> R10 (anti-clobber)"))
        divisor_reg = R10
    # What: Move dividend to RAX.
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RAX), Operand.reg(l)),
                          comment="div: dividend -> RAX"))
    # What: NO explicit RDX-clear here (Pass C3 -- dead-RDX-clear elimination).
    # Why:  The DIV_R encoder emits CQO before IDIV; CQO sign-extends RAX into RDX,
    #       overwriting it, so a `MOV RDX, 0` before DIV_R is a dead micro-op. The
    #       divisor is anti-clobbered into R10 above when it lands in RAX/RDX, so
    #       there is no divisor-in-RDX hazard either. (UDIV_R/UMOD_R below RETAIN
    #       their clear -- footprint/spill-schedule stability, not CQO.)
    # What: Divide.
    result.append(Microop(MicroopKind.DIV_R,
                          (Operand.reg(RAX), Operand.reg(divisor_reg)),
                          comment=f"idiv {divisor_reg} (CQO sign-extends RAX->RDX)"))
    # What: Quotient is in RAX; move to dest.
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RAX)),
                          comment=f"div result -> {dst}"))
    return result


def _map_mod(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: MOD -> idiv sequence, but take remainder from RDX.
    Why:  x86-64 idiv puts remainder in RDX.
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    # What: Save divisor to R10 if it would be clobbered by RAX/RDX setup.
    # Why:  Pass 2.24 Class A fix -- same ordering bug as DIV. If r is RAX or
    #       RDX, the setup sequence clobbers it before idiv reads it.
    divisor_reg = r
    if r == RAX or r == RDX:
        result.append(Microop(MicroopKind.MOV_R,
                              (Operand.reg(R10), Operand.reg(r)),
                              comment=f"mod: save divisor {r} -> R10 (anti-clobber)"))
        divisor_reg = R10
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RAX), Operand.reg(l)),
                          comment="mod: dividend -> RAX"))
    # What: NO explicit RDX-clear (Pass C3 -- dead-RDX-clear elimination).
    # Why:  Same as _map_div -- the DIV_R encoder's CQO sign-extends RAX into RDX
    #       before IDIV, so a pre-clear is dead. The remainder in RDX is produced
    #       by the divide itself.
    result.append(Microop(MicroopKind.DIV_R,
                          (Operand.reg(RAX), Operand.reg(divisor_reg)),
                          comment=f"idiv {divisor_reg} (CQO sign-extends RAX->RDX)"))
    # What: Remainder is in RDX; move to dest.
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RDX)),
                          comment=f"mod result -> {dst}"))
    return result


def _map_udiv(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: UDIV -> UNSIGNED divide (BUG 0.1). xor rdx,rdx + DIV /6 (the UDIV_R
          microop emits both). Quotient -> RAX.
    Why:  signed idiv mis-divides unsigned operands with the high bit set
          (e.g. u64::MAX/3). Anti-clobber the divisor through R10 if it lands
          in RAX/RDX (UDIV_R zeroes RDX, RAX gets the dividend).
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    divisor_reg = r
    if r == RAX or r == RDX:
        result.append(Microop(MicroopKind.MOV_R,
                              (Operand.reg(R10), Operand.reg(r)),
                              comment=f"udiv: save divisor {r} -> R10 (anti-clobber)"))
        divisor_reg = R10
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RAX), Operand.reg(l)),
                          comment="udiv: dividend -> RAX"))
    # What: RETAIN the clear-RDX microop (NOT removed by Pass C3, unlike _map_div).
    #       It is functionally redundant (UDIV_R re-zeroes RDX via its own xor
    #       edx,edx), but a shorter unsigned sequence perturbs the brittle
    #       crate_to_elf_* spill schedule (`% 16` on usize) -> encoder failure.
    #       After C3 the unsigned path is one microop longer than the signed path;
    #       that is intentional -- do not drop this clear.
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RDX), Operand.imm(0)),
                          comment="udiv: clear RDX (retained for spill-schedule stability)"))
    result.append(Microop(MicroopKind.UDIV_R,
                          (Operand.reg(RAX), Operand.reg(divisor_reg)),
                          comment=f"div (unsigned) {divisor_reg}"))
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RAX)),
                          comment=f"udiv result -> {dst}"))
    return result


def _map_umod(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: UMOD -> UNSIGNED remainder (BUG 0.1). Like _map_umod, remainder RDX."""
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    divisor_reg = r
    if r == RAX or r == RDX:
        result.append(Microop(MicroopKind.MOV_R,
                              (Operand.reg(R10), Operand.reg(r)),
                              comment=f"umod: save divisor {r} -> R10 (anti-clobber)"))
        divisor_reg = R10
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RAX), Operand.reg(l)),
                          comment="umod: dividend -> RAX"))
    # What: RETAIN clear-RDX for spill-schedule stability (NOT removed by C3; see
    #       _map_udiv). UMOD_R re-zeroes RDX itself, so this is functionally
    #       redundant but deliberately kept.
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RDX), Operand.imm(0)),
                          comment="umod: clear RDX (retained for spill-schedule stability)"))
    result.append(Microop(MicroopKind.UMOD_R,
                          (Operand.reg(RAX), Operand.reg(divisor_reg)),
                          comment=f"div (unsigned) {divisor_reg}"))
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RDX)),
                          comment=f"umod result -> {dst}"))
    return result


def _map_neg(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: NEG (unary negate) -> NEG_R."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.NEG_R, (Operand.reg(dst),),
                          comment=f"neg {dst}"))
    return result


def _map_inc(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: INC -> INC_R."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.INC_R, (Operand.reg(dst),),
                          comment=f"inc {dst}"))
    return result


def _map_dec(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: DEC -> DEC_R."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.DEC_R, (Operand.reg(dst),),
                          comment=f"dec {dst}"))
    return result


# What: Float arithmetic mapping factory.
# Why:  Float ops use XMM registers; operand pattern is the same as int binary.

def _make_binary_float_mapper(
    mkind: MicroopKind,
) -> Callable[[Instruction, OpcodeMapContext], List[Microop]]:
    """What: Factory for binary float ops. Why: DRY across FADD/FSUB/FMUL/FDIV."""
    def mapper(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        r = ctx.phys(rhs)
        result: List[Microop] = []
        if dst != l:
            result.append(Microop(
                MicroopKind.FMOV,
                (Operand.reg(dst), Operand.reg(l)),
            ))
        result.append(Microop(
            mkind,
            (Operand.reg(dst), Operand.reg(r)),
            comment=f"{mkind.name} {dst}, {r}",
        ))
        return result
    return mapper


def _map_fneg(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FNEG -> FNEG microop (negate float in XMM)."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.FMOV, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.FNEG, (Operand.reg(dst),),
                          comment=f"fneg {dst}"))
    return result


def _map_fload(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FLOAD (load float const) -> LOAD_CONST_REF into XMM register."""
    reg, const_id = instr.operands[0], instr.operands[1]
    dst = ctx.phys(reg)
    offset = ctx.const_offset(const_id)
    return [Microop(
        MicroopKind.FLOAD,
        (Operand.reg(dst), Operand.data_ref(offset)),
        comment=f"fload const#{const_id} -> {dst}",
    )]


def _map_fstore(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FSTORE -> FSTORE microop."""
    local_id, src_reg = instr.operands[0], instr.operands[1]
    src = ctx.phys(src_reg)
    return [Microop(
        MicroopKind.FSTORE,
        (Operand.mem(RBP, -(local_id + 1) * 8), Operand.reg(src)),
        comment=f"fstore local[{local_id}] <- {src}",
    )]


def _map_fcvt_i2f(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FcvtI2f (i64 -> f64). Floats are kept as u64 BITS in GPR vregs (no
    XMM-aware regalloc), so: CVTSI2SD XMM0 <- gpr_src; MOVQ gpr_dst <- XMM0."""
    dst = ctx.phys(instr.operands[0])
    src = ctx.phys(instr.operands[1])
    return [
        Microop(MicroopKind.FCVT_I2F, (Operand.reg(XMM0), Operand.reg(src)),
                comment="i2f: CVTSI2SD XMM0 <- gpr"),
        Microop(MicroopKind.MOVQ_FROM_XMM, (Operand.reg(dst), Operand.reg(XMM0)),
                comment="i2f: MOVQ gpr <- XMM0 (f64 bits)"),
    ]


def _map_fcvt_f2i(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FcvtF2i (f64 -> i64). MOVQ XMM0 <- gpr_src (the f64 bits); CVTTSD2SI
    gpr_dst <- XMM0."""
    dst = ctx.phys(instr.operands[0])
    src = ctx.phys(instr.operands[1])
    return [
        Microop(MicroopKind.MOVQ_TO_XMM, (Operand.reg(XMM0), Operand.reg(src)),
                comment="f2i: MOVQ XMM0 <- gpr (f64 bits)"),
        Microop(MicroopKind.FCVT_F2I, (Operand.reg(dst), Operand.reg(XMM0)),
                comment="f2i: CVTTSD2SI gpr <- XMM0"),
    ]


# What: Comparison mapping.
# Why:  Bytecode comparisons store 1/0 into a dest register.
#       On x86-64: CMP + SETcc. We emit CMP_R + BR_IF-style conditional
#       set, or simplified to CMP_R + MOV_R of 0/1.

def _make_cmp_mapper(
    cc: int,
) -> Callable[[Instruction, OpcodeMapContext], List[Microop]]:
    """
    What: Factory for comparison ops.
    Why:  All comparisons have the pattern: CMP lhs, rhs; SETcc dest.
          We emit: CMP_R, then LOAD_IMM 1, BR_IF cc over, LOAD_IMM 0.
          Simplified: CMP_R + MOV_R(dest, 0) + BR_IF cc +2 + MOV_R(dest, 1).
    """
    def mapper(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        r = ctx.phys(rhs)
        base_idx = ctx.current_microop_idx
        return [
            # What: Compare lhs and rhs, setting flags.
            Microop(MicroopKind.CMP_R,
                    (Operand.reg(l), Operand.reg(r)),
                    comment=f"cmp {l}, {r}"),
            # What: Default to 0 (false).
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(0))),
            # What: Conditionally branch past the set-1 if condition FALSE.
            Microop(MicroopKind.BR_IF,
                    (Operand.label(base_idx + 4), Operand.cond(cc)),
                    comment=f"br_if .cc{cc} skip"),
            # What: Set to 1 (true) if condition was TRUE (fell through).
            # NOTE: The BR_IF jumps OVER this when condition is FALSE.
            # We invert: if condition TRUE, we want dest=1.
            # Correction: BR_IF branches when condition IS true.
            # So: set 0, br_if cc to +1 (skip), fall through = 0.
            # Actually: cmp; mov dst,1; br_if cc past_zero; mov dst,0; label:
            # Let me restructure for clarity:
        ]
    # What: Restructured comparison mapping for correctness.
    def mapper_v2(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        r = ctx.phys(rhs)
        # What: Optimizer o1b -- when this comparison's bool is fused into the
        #       following branch (single-use, dead after the branch), emit ONLY the
        #       compare; the flags feed the fused jcc directly. Mirrors .ub map_cmp.
        if ctx.is_fused_cmp():
            return [Microop(MicroopKind.CMP_R,
                            (Operand.reg(l), Operand.reg(r)),
                            comment=f"cmp {l}, {r} (o1b: fused into next branch)")]
        base = ctx.current_microop_idx
        return [
            # What: Compare.
            Microop(MicroopKind.CMP_R,
                    (Operand.reg(l), Operand.reg(r)),
                    comment=f"cmp {l}, {r}"),
            # What: Assume true.
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(1)),
                    comment="assume true"),
            # What: Branch past the false-set if condition holds.
            Microop(MicroopKind.BR_IF,
                    (Operand.label(base + 4), Operand.cond(cc)),
                    comment=f"if cc={cc} skip false-set"),
            # What: Condition failed -- set to 0.
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(0)),
                    comment="condition false"),
            # What: Fall-through target for BR_IF.
        ]
    return mapper_v2


# What: Float comparison mapping (PF-aware).
# Why:  Same pattern as int comparison but uses FCMP (UCOMISD), which sets
#       CF/ZF/PF. NaN bug: UCOMISD sets PF=1 when either operand is NaN
#       (unordered); the base cc ignores PF, so unordered would yield the wrong
#       boolean (NaN==NaN reads ZF=1 -> "true"; NaN<x reads CF=1 -> "true").
#       IEEE requires: unordered `==` FALSE, `!=` TRUE, every ordering FALSE.
#       After the base cc sets dst, `BR_IF CC_NP` skips the override when ORDERED
#       (PF=0, preserving R151); when UNORDERED (PF=1) it forces dst=unord_val.
#       unord_val is 1 only for Fne (!=), 0 for every other op. Lockstep with the
#       .ub map_fcmp; label base+4 = the NP guard, base+6 = after the 6-op group.

def _make_fcmp_mapper(
    cc: int,
    unord_val: int,
) -> Callable[[Instruction, OpcodeMapContext], List[Microop]]:
    """What: Factory for float comparison ops (PF-aware for NaN)."""
    def mapper(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
        dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
        dst = ctx.phys(dest)
        l = ctx.phys(lhs)
        r = ctx.phys(rhs)
        base = ctx.current_microop_idx
        return [
            Microop(MicroopKind.FCMP,
                    (Operand.reg(l), Operand.reg(r)),
                    comment=f"fcmp {l}, {r}"),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(1)),
                    comment="assume true"),
            Microop(MicroopKind.BR_IF,
                    (Operand.label(base + 4), Operand.cond(cc)),
                    comment=f"if cc={cc} skip false-set"),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(0)),
                    comment="condition false"),
            Microop(MicroopKind.BR_IF,
                    (Operand.label(base + 6), Operand.cond(CC_NP)),
                    comment="if ordered (PF=0) skip unordered override"),
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(dst), Operand.imm(unord_val)),
                    comment=f"unordered (NaN) -> {unord_val}"),
        ]
    return mapper


# What: Control flow mapping.

def _map_jmp(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JMP -> BR (unconditional branch)."""
    target = instr.operands[0]
    # What: Resolve bytecode instruction target to microop index.
    mop_target = ctx.label_map.get(target, target)
    return [Microop(
        MicroopKind.BR,
        (Operand.label(mop_target),),
        comment=f"jmp -> instr#{target}",
    )]


def _map_jz(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JZ (jump if zero) -> TEST_R + BR_IF .z."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    cr = ctx.phys(cond_reg)
    mop_target = ctx.label_map.get(target, target)
    # What: Optimizer o1b -- if the preceding compare fused into this branch, emit
    #       ONLY the conditional jump with the fused cc (already NEGATED for Jz =
    #       branch-on-false). The CMP_R set the flags; no TEST_R needed. Mirror .ub.
    fcc = ctx.fused_branch_cc()
    if fcc >= 0:
        return [Microop(MicroopKind.BR_IF,
                        (Operand.label(mop_target), Operand.cond(fcc)),
                        comment=f"jz (o1b fused) -> instr#{target}")]
    return [
        Microop(MicroopKind.TEST_R,
                (Operand.reg(cr), Operand.reg(cr)),
                comment=f"test {cr}, {cr}"),
        Microop(MicroopKind.BR_IF,
                (Operand.label(mop_target), Operand.cond(CC_Z)),
                comment=f"jz -> instr#{target}"),
    ]


def _map_jnz(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JNZ (jump if nonzero) -> TEST_R + BR_IF .nz."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    cr = ctx.phys(cond_reg)
    mop_target = ctx.label_map.get(target, target)
    # What: Optimizer o1b -- fused branch-on-true keeps the compare's cc (passed
    #       through un-negated). Emit just the conditional jump. Mirror .ub map_jnz.
    fcc = ctx.fused_branch_cc()
    if fcc >= 0:
        return [Microop(MicroopKind.BR_IF,
                        (Operand.label(mop_target), Operand.cond(fcc)),
                        comment=f"jnz (o1b fused) -> instr#{target}")]
    return [
        Microop(MicroopKind.TEST_R,
                (Operand.reg(cr), Operand.reg(cr)),
                comment=f"test {cr}, {cr}"),
        Microop(MicroopKind.BR_IF,
                (Operand.label(mop_target), Operand.cond(CC_NZ)),
                comment=f"jnz -> instr#{target}"),
    ]


def _map_jg(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JG (jump if greater) -> BR_IF .gt (assumes flags from prior CMP)."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    mop_target = ctx.label_map.get(target, target)
    return [Microop(MicroopKind.BR_IF,
                    (Operand.label(mop_target), Operand.cond(CC_GT)),
                    comment=f"jg -> instr#{target}")]


def _map_jl(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JL (jump if less) -> BR_IF .lt."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    mop_target = ctx.label_map.get(target, target)
    return [Microop(MicroopKind.BR_IF,
                    (Operand.label(mop_target), Operand.cond(CC_LT)),
                    comment=f"jl -> instr#{target}")]


def _map_jge(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JGE -> BR_IF .ge."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    mop_target = ctx.label_map.get(target, target)
    return [Microop(MicroopKind.BR_IF,
                    (Operand.label(mop_target), Operand.cond(CC_GE)),
                    comment=f"jge -> instr#{target}")]


def _map_jle(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: JLE -> BR_IF .le."""
    cond_reg, target = instr.operands[0], instr.operands[1]
    mop_target = ctx.label_map.get(target, target)
    return [Microop(MicroopKind.BR_IF,
                    (Operand.label(mop_target), Operand.cond(CC_LE)),
                    comment=f"jle -> instr#{target}")]


# What: Function calling.


def _resolve_parallel_moves(
    moves: List[Tuple[PhysReg, PhysReg]],
) -> List[Microop]:
    """
    What: Resolve a set of register-to-register moves that must execute as if
          simultaneous, emitting them in a safe sequential order that avoids
          clobber of source registers.
    Why:  Pass 2.23b1d -- when setting up call arguments, the source registers
          for later arguments may overlap with destination registers of earlier
          arguments. Naive sequential emission clobbers source values before
          they are read. This function topologically orders the moves and
          breaks cycles via the R11 scratch register.

    Algorithm:
        Phase 1: Repeatedly find a move whose source is NOT a destination of
                 any other pending move (safe to emit). Emit it and remove.
        Phase 2: If no progress is possible, all remaining moves form cycles.
                 Break one cycle by saving a source to R11, rewriting
                 references, then continuing Phase 1.

    Args:
        moves: List of (src, dst) tuples. src is the physical register currently
               holding the value; dst is the ABI register it must reach.

    Returns:
        List of MOV_R microops in a safe emission order.
    """
    # What: Filter identity moves (src == dst) -- no instruction needed.
    pending = [(src, dst) for src, dst in moves if src != dst]
    result: List[Microop] = []

    while pending:
        progress = False
        for i, (src, dst) in enumerate(pending):
            # What: Check if our dst is a source of any OTHER pending move.
            # Why:  Emitting `mov dst, src` overwrites dst. If any other pending
            #       move reads from dst as its source, that value would be lost.
            #       A move is safe to emit NOW only if its destination is NOT
            #       needed as a source by any remaining move.
            dst_is_needed_as_source = any(
                s == dst for j, (s, d) in enumerate(pending) if j != i
            )
            if not dst_is_needed_as_source:
                # What: Safe to emit -- no other move reads from our destination.
                result.append(Microop(
                    MicroopKind.MOV_R,
                    (Operand.reg(dst), Operand.reg(src)),
                    comment=f"parallel-move: {src} -> {dst}",
                ))
                pending.pop(i)
                progress = True
                break

        if not progress:
            # What: All remaining moves form cycles. Break one via R11 scratch.
            # Why:  E.g., RSI->RDX, RDX->RSI is a swap cycle. We save one source
            #       to R11, then the cycle unravels in subsequent iterations.
            cycle_src, cycle_dst = pending[0]
            # What: Save the cycle source to scratch register R11.
            result.append(Microop(
                MicroopKind.MOV_R,
                (Operand.reg(R11), Operand.reg(cycle_src)),
                comment=f"parallel-move cycle-break: save {cycle_src} -> R11",
            ))
            # What: Rewrite all pending moves that read from cycle_src to read R11.
            # Why:  The original value is now in R11; cycle_src is free to be
            #       overwritten as a destination.
            new_pending = []
            for s, d in pending:
                if s == cycle_src:
                    new_pending.append((R11, d))
                else:
                    new_pending.append((s, d))
            pending = new_pending
            # What: After rewriting, Phase 1 will find progress (cycle_src is no
            #       longer a source, so moves targeting it are now safe).

    return result


def _emit_call_arg_setup(
    arg_regs: tuple,
    ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: Emit MOV_R microops to place call arguments into System V ABI registers,
          using parallel-move resolution to prevent clobber.
    Why:  Pass 2.23b1d -- fixes the register-clobber bug where naive sequential
          arg setup corrupts values when source and destination registers overlap.
          E.g., __ubeloer_syscall6(SYS_MMAP, addr, len, prot, flags, fd, offset)
          has 7 args whose allocated physical registers can alias ABI registers
          for different positions.

    Args:
        arg_regs: Tuple of virtual register IDs for the call arguments.
        ctx:      Opcode mapping context (provides vreg->phys resolution).

    Returns:
        List of MOV_R and PUSH_R microops for argument setup.
    """
    # What: System V integer argument registers.
    abi_regs = [RDI, RSI, RDX, RCX, R8, R9]
    result: List[Microop] = []

    # What: Collect register-to-register moves for the first 6 args.
    reg_moves: List[Tuple[PhysReg, PhysReg]] = []
    # What: Collect stack pushes for excess args (7+).
    stack_pushes: List[Microop] = []

    for i, areg in enumerate(arg_regs):
        src = ctx.phys(areg)
        if i < 6:
            reg_moves.append((src, abi_regs[i]))
        else:
            # What: Excess arguments pushed onto stack (no clobber concern).
            stack_pushes.append(Microop(
                MicroopKind.PUSH_R,
                (Operand.reg(src),),
                comment=f"arg{i} -> stack",
            ))

    # What: Push stack args in REVERSE order BEFORE resolving register parallel moves.
    # Why:  Pass 2.24q74 -- System V ABI requires caller to push args right-to-left
    #       (last arg first) so that the first stack-passed arg (arg7) ends up at the
    #       lowest address ([RSP] at call time, [RBP+16] after callee prologue).
    #       Before this fix, args were pushed in forward order (arg7 first, arg8 second),
    #       which placed arg7 at the HIGHEST address -- inverting the layout the callee
    #       expects.
    #
    #       Pass 2.23c1 ordering constraint still applies: push BEFORE register parallel
    #       moves, because the vreg's phys reg may be an ABI destination register that
    #       gets overwritten during parallel-move resolution.
    result.extend(reversed(stack_pushes))

    # What: Resolve parallel moves for register args.
    # Why:  The key fix -- instead of emitting moves in argument-index order,
    #       we topologically sort them so no source is overwritten before use.
    result.extend(_resolve_parallel_moves(reg_moves))

    return result


def _map_call(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: CALL -> argument push + CALL_DIRECT + result move.
    Why:  System V AMD64 ABI: first 6 int args in RDI/RSI/RDX/RCX/R8/R9;
          excess on stack. Return value in RAX.

          Pass 2.22h: this handler now ONLY processes direct calls. Indirect
          calls arrive as Opcode.CALL_INDIRECT and are handled by
          _map_call_indirect(). The old safety-net heuristic (fn_id >= 0 and
          fn_id not in ctx.fn_names) is converted to an assertion tripwire --
          it should never fire because codegen now emits CALL_INDIRECT for
          all indirect-call cases.

          Pass 2.23b1d: argument setup now uses parallel-move resolution to
          prevent register clobber when source registers overlap with ABI
          destination registers.
    """
    fn_id, arg_regs, dest_reg = instr.operands
    result: List[Microop] = []

    # What: Move arguments into calling convention registers (parallel-move safe).
    # Why:  Pass 2.23b1d -- resolves the clobber bug where naive sequential MOVs
    #       overwrote source registers before they were read for later arguments.
    result.extend(_emit_call_arg_setup(arg_regs, ctx))

    # What: TRIPWIRE -- assert that no indirect call leaks through CALL opcode.
    # Why:  Pass 2.22h safety net. After codegen emits CALL_INDIRECT for all
    #       indirect cases, a positive fn_id NOT in ctx.fn_names reaching here
    #       means codegen has a bug (missed indirect-call case). We assert
    #       rather than silently misrouting, so the bug surfaces immediately.
    assert not (fn_id >= 0 and fn_id not in ctx.fn_names), (
        f"Pass 2.22h TRIPWIRE: CALL opcode received fn_id={fn_id} which is "
        f"not in ctx.fn_names ({len(ctx.fn_names)} entries). This should be "
        f"CALL_INDIRECT. Codegen has a missed indirect-call case."
    )

    # What: Direct call to a known function by ID.
    result.append(Microop(
        MicroopKind.CALL_DIRECT,
        (Operand.fn_ref(fn_id),),
        comment=f"call fn#{fn_id}",
    ))

    # What: Clean up stack-passed arguments after call returns.
    # Why:  Pass 2.24q74 -- System V ABI: caller owns the stack space for args 7+.
    #       Without cleanup, each call with >6 args leaks 8*(N-6) bytes of stack space.
    #       Accumulated leaks eventually corrupt the stack or exhaust it. The ADD RSP
    #       restores the stack pointer to its pre-push position. This must happen AFTER
    #       the CALL returns but BEFORE any subsequent stack operations.
    stack_arg_count = len(arg_regs) - 6
    if stack_arg_count > 0:
        result.append(Microop(
            MicroopKind.ADD_R,
            (Operand.reg(RSP), Operand.imm(stack_arg_count * 8)),
            comment=f"cleanup {stack_arg_count} stack args ({stack_arg_count * 8} bytes)",
        ))

    # What: Move return value from RAX to dest register.
    dst = ctx.phys(dest_reg)
    if dst != RAX:
        result.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(dst), Operand.reg(RAX)),
            comment=f"retval -> {dst}",
        ))

    return result


def _map_call_indirect(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: CALL_INDIRECT -> argument push + CALL_INDIRECT microop + result move.
    Why:  Pass 2.22h -- handles indirect calls where the callee is a function
          pointer stored in a virtual register. The bytecode CALL_INDIRECT opcode
          explicitly marks these, so the MOM adapter dispatches them without any
          heuristic fn_id-vs-vreg ambiguity.

          Operand format is identical to CALL: (vreg, arg_regs, dest_reg).
          The vreg field holds the virtual register containing the fn pointer.

          Pass 2.23b1d: argument setup now uses parallel-move resolution to
          prevent register clobber when source registers overlap with ABI
          destination registers.
    """
    vreg, arg_regs, dest_reg = instr.operands
    result: List[Microop] = []

    # What: Determine if the fn pointer register will be clobbered by arg setup.
    # Why:  Pass 2.23b1d -- if the fn pointer lives in an ABI arg register (RDI,
    #       RSI, RDX, RCX, R8, R9) that will be overwritten during argument setup,
    #       we must save it to R10 before the arg moves execute. R10 is chosen
    #       because R11 is the parallel-move cycle-breaking scratch.
    abi_regs_set = {RDI, RSI, RDX, RCX, R8, R9}
    fn_ptr_reg = ctx.phys(vreg)
    call_target_reg = fn_ptr_reg  # What: Default -- use fn pointer directly.

    if fn_ptr_reg in abi_regs_set:
        # What: fn pointer is in an ABI register -- save to R10 before arg setup.
        # Why:  Arg setup will overwrite this register. R10 is safe because it is
        #       NOT an ABI arg register and NOT used by _resolve_parallel_moves
        #       (which uses R11 for cycle-breaking).
        result.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(R10), Operand.reg(fn_ptr_reg)),
            comment=f"save fn_ptr {fn_ptr_reg} -> R10 (pre-arg-setup)",
        ))
        call_target_reg = R10

    # What: Move arguments into calling convention registers (parallel-move safe).
    # Why:  Pass 2.23b1d -- resolves the clobber bug where naive sequential MOVs
    #       overwrote source registers before they were read for later arguments.
    result.extend(_emit_call_arg_setup(arg_regs, ctx))

    # What: Indirect call through the (possibly saved) function pointer register.
    result.append(Microop(
        MicroopKind.CALL_INDIRECT,
        (Operand.reg(call_target_reg),),
        comment=f"indirect call via vreg {vreg} (in {call_target_reg})",
    ))

    # What: Clean up stack-passed arguments after indirect call returns.
    # Why:  Pass 2.24q74 -- same as _map_call: caller must restore RSP after
    #       pushing stack args for functions with >6 parameters. Without this,
    #       each indirect call with stack args leaks stack space.
    stack_arg_count = len(arg_regs) - 6
    if stack_arg_count > 0:
        result.append(Microop(
            MicroopKind.ADD_R,
            (Operand.reg(RSP), Operand.imm(stack_arg_count * 8)),
            comment=f"cleanup {stack_arg_count} stack args ({stack_arg_count * 8} bytes)",
        ))

    # What: Move return value from RAX to dest register.
    dst = ctx.phys(dest_reg)
    if dst != RAX:
        result.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(dst), Operand.reg(RAX)),
            comment=f"retval -> {dst}",
        ))

    return result


def _map_return(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: RETURN -> move return value to RAX + RET.
    Why:  System V ABI: integer return in RAX.
    """
    ret_reg = instr.operands[0]
    src = ctx.phys(ret_reg)
    result: List[Microop] = []
    if src != RAX:
        result.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(RAX), Operand.reg(src)),
            comment=f"retval {src} -> RAX",
        ))
    result.append(Microop(MicroopKind.RET, (), comment="return"))
    return result


def _map_def(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: DEF (function definition marker) -> zero microops.
    Why:  DEF is a compile-time marker, not a runtime operation. The function
          is already represented as a MicroopFn container.
    """
    return []


def _map_tail(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: TAIL (tail call) -> argument setup + BR to function start.
    Why:  Tail calls reuse the current frame. For Stage 0, we emit a
          regular call (tail call optimization deferred to Phase 2).
    """
    # What: Treat as regular call for now.
    fn_id, arg_regs, dest_reg = instr.operands
    return _map_call(instr, ctx)


def _map_closure_create(
    instr: Instruction, ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: CLOSURE_CREATE -> alloca for env + store captures + store fn_ptr.
    Why:  A closure is (fn_ptr, env_ptr) pair. We allocate a small struct
          on the heap/stack for the captured environment.
    """
    dest_reg = instr.operands[0]
    dst = ctx.phys(dest_reg)
    # What: Allocate closure struct (16 bytes: fn_ptr + env_ptr).
    return [
        Microop(MicroopKind.ALLOCA,
                (Operand.reg(dst), Operand.imm(16)),
                comment=f"closure alloc -> {dst}"),
    ]


def _map_closure_invoke(
    instr: Instruction, ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: CLOSURE_INVOKE -> load fn_ptr from closure env + arg setup + CALL_INDIRECT.
    Why:  Class A6 (Pass q124). Prior expansion (a) ignored user arg_regs entirely
          and (b) put closure env in RDI as the implicit first arg. Class G's
          _lower_closure produces synthetic top-level fns whose params ARE the
          user-visible closure args (captures deferred). The body therefore
          expects args in standard ABI order (RDI=arg0, RSI=arg1, ...), not env.

          Fix: load fn_ptr into R11 BEFORE _emit_call_arg_setup (so clo's value
          is read before arg moves potentially clobber an ABI source). R10/R11
          are reserved scratch (Pass 2.24q76 / 2.23c1) so they survive arg setup.
          Drop the LEA-env-to-RDI which contradicted the body's calling convention.
    """
    ops = instr.operands
    closure_reg = ops[0] if len(ops) > 0 else 0
    dest_reg = ops[1] if len(ops) > 1 else 0
    arg_regs = ops[2] if len(ops) > 2 else ()

    clo = ctx.phys(closure_reg)
    dst = ctx.phys(dest_reg)

    result: List[Microop] = []
    # What: Load fn_ptr from closure[0] to R11 BEFORE arg setup.
    # Why:  clo may be allocated to an ABI source register (RDI/RSI/...) that
    #       _emit_call_arg_setup will rewrite. Reading [clo + 0] first locks in
    #       the fn_ptr before any ABI register churn. R11 is reserved scratch
    #       so the arg setup's parallel-move resolution (which uses R11 only as
    #       cycle breaker) is safe — R11 will not be overwritten before CALL.
    result.append(Microop(
        MicroopKind.LOAD_R,
        (Operand.reg(R11), Operand.mem(clo, 0)),
        comment=f"load closure fn_ptr from {clo}[0] -> R11",
    ))

    # What: Move user-visible closure args into SysV ABI registers / stack.
    # Why:  Class A6 — previously omitted, causing |x,y|-style closures to
    #       receive whatever happened to be in RDI/RSI rather than the call's
    #       arg vregs.
    result.extend(_emit_call_arg_setup(arg_regs, ctx))

    # What: Indirect call through the closure function pointer.
    result.append(Microop(
        MicroopKind.CALL_INDIRECT,
        (Operand.reg(R11),),
        comment="call_indirect via closure fn_ptr (R11)",
    ))

    # What: Pop stack-passed args (closures with >6 args; rare but consistent
    #       with _map_call_indirect's stack-arg accounting).
    stack_arg_count = len(arg_regs) - 6
    if stack_arg_count > 0:
        result.append(Microop(
            MicroopKind.ADD_R,
            (Operand.reg(RSP), Operand.imm(stack_arg_count * 8)),
            comment=f"reclaim {stack_arg_count} stack arg slots",
        ))

    # What: Move return value.
    if dst != RAX:
        result.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(dst), Operand.reg(RAX)),
            comment=f"closure retval -> {dst}",
        ))
    return result


def _map_closure_env_load(
    instr: Instruction, ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: CLOSURE_ENV_LOAD -> load captured variable from closure env.
    Why:  Inside a closure body, captured variables are loaded from the env
          struct that was passed as the first argument (RDI).
    """
    dest_reg, env_idx = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest_reg)
    return [Microop(
        MicroopKind.LOAD_R,
        (Operand.reg(dst), Operand.mem(RDI, env_idx * 8)),
        comment=f"env_load [{env_idx}] -> {dst}",
    )]


# What: Stack operations.

def _map_push(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: PUSH -> PUSH_R."""
    reg = instr.operands[0]
    return [Microop(MicroopKind.PUSH_R, (Operand.reg(ctx.phys(reg)),),
                    comment=f"push {ctx.phys(reg)}")]


def _map_pop(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: POP -> POP_R."""
    reg = instr.operands[0]
    return [Microop(MicroopKind.POP_R, (Operand.reg(ctx.phys(reg)),),
                    comment=f"pop {ctx.phys(reg)}")]


# What: Compare/test without result storage (sets flags only).

def _map_cmp(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: CMP -> CMP_R (sets flags for subsequent Jcc)."""
    if len(instr.operands) >= 2:
        lhs, rhs = instr.operands[0], instr.operands[1]
        return [Microop(MicroopKind.CMP_R,
                        (Operand.reg(ctx.phys(lhs)), Operand.reg(ctx.phys(rhs))),
                        comment=f"cmp {ctx.phys(lhs)}, {ctx.phys(rhs)}")]
    return []


def _map_test(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: TEST -> TEST_R (bitwise AND test, sets flags)."""
    if len(instr.operands) >= 2:
        lhs, rhs = instr.operands[0], instr.operands[1]
        return [Microop(MicroopKind.TEST_R,
                        (Operand.reg(ctx.phys(lhs)), Operand.reg(ctx.phys(rhs))),
                        comment=f"test {ctx.phys(lhs)}, {ctx.phys(rhs)}")]
    return []


def _map_syscall(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SYSCALL -> SYSCALL microop.
    Why:  Linux syscall convention: number in RAX, args in RDI/RSI/RDX/R10/R8/R9.
          The bytecode carries the syscall number as an operand.
    """
    syscall_num = instr.operands[0] if instr.operands else 0
    return [Microop(
        MicroopKind.LOAD_IMM,
        (Operand.reg(RAX), Operand.imm(syscall_num)),
        comment=f"syscall number {syscall_num} -> RAX",
    ), Microop(
        MicroopKind.SYSCALL,
        (),
        comment=f"syscall #{syscall_num}",
    )]


# What: Bitwise operations mapping.
# Why:  Same pattern as integer binary: (dest, lhs, rhs).

def _map_not(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: BOOLEAN not (`!bool`) -> NOT_R (XOR imm8=1, toggles bit 0)."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.NOT_R, (Operand.reg(dst),),
                          comment=f"not {dst}"))
    return result


def _map_bitnot(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: BITWISE complement (`!int`, ~x) -> BIT_NOT_R (NOT /2, all bits). BUG 0.2."""
    dest, src = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest)
    s = ctx.phys(src)
    result: List[Microop] = []
    if dst != s:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(s))))
    result.append(Microop(MicroopKind.BIT_NOT_R, (Operand.reg(dst),),
                          comment=f"bitnot {dst}"))
    return result


def _map_shl(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SHL (logical left shift) -> SHL_R.
    Why:  Pass 2.23c2 -- x86-64 SHL uses CL for shift count. The generic
          _make_binary_int_mapper doesn't handle this correctly (it emits
          SHL_R dst, rhs without moving rhs to RCX first).
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    if dst != l:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(l))))
    # What: Shift count must be in CL (lower 8 bits of RCX).
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RCX), Operand.reg(r)),
                          comment="shift count -> RCX"))
    result.append(Microop(MicroopKind.SHL_R, (Operand.reg(dst),),
                          comment=f"shl {dst}, CL"))
    return result


def _map_shr(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SHR (logical right shift) -> SHR_R.
    Why:  Pass 2.23c2 -- x86-64 SHR uses CL for shift count. The generic
          _make_binary_int_mapper doesn't handle this correctly.
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    if dst != l:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(l))))
    # What: Shift count must be in CL (lower 8 bits of RCX).
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RCX), Operand.reg(r)),
                          comment="shift count -> RCX"))
    result.append(Microop(MicroopKind.SHR_R, (Operand.reg(dst),),
                          comment=f"shr {dst}, CL"))
    return result


def _map_sar(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SAR (arithmetic right shift) -> SAR_R.
    Why:  x86-64 SAR uses CL for shift count. We emit mov CL, rhs; SAR dst, CL.
    """
    dest, lhs, rhs = instr.operands[0], instr.operands[1], instr.operands[2]
    dst = ctx.phys(dest)
    l = ctx.phys(lhs)
    r = ctx.phys(rhs)
    result: List[Microop] = []
    if dst != l:
        result.append(Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(l))))
    # What: Shift count must be in CL (lower 8 bits of RCX).
    result.append(Microop(MicroopKind.MOV_R, (Operand.reg(RCX), Operand.reg(r)),
                          comment="shift count -> RCX"))
    result.append(Microop(MicroopKind.SAR_R, (Operand.reg(dst),),
                          comment=f"sar {dst}, CL"))
    return result


def _map_shl_imm(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SHIFT-LEFT-BY-IMMEDIATE (optimizer o1a) -> single in-place SHL_R dst, imm8.
    Why:  operands = (reg, imm_count) with imm_count a COMPILE-TIME LITERAL in
          operands[1]. The encoder's SHL_R arm fires emit_shl_r_imm when ops[1] is
          an imm -> `shl r,imm8` (no RCX, not call-expanding). Sidesteps the const
          table and the CL sequence; mirrors the .ub map_shift_imm.
    """
    reg, count = instr.operands[0], instr.operands[1]
    dst = ctx.phys(reg)
    return [Microop(MicroopKind.SHL_R, (Operand.reg(dst), Operand.imm(count)),
                    comment=f"shl {dst}, {count} (o1a imm)")]


def _map_sar_imm(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: SHIFT-ARITH-RIGHT-BY-IMMEDIATE (optimizer o1a) -> single SAR_R dst, imm8.
    Why:  Twin of _map_shl_imm; emit_sar_r_imm fires on the imm operand. Used for
          the second half of the i32 sign-extend (SHL 32; SAR 32).
    """
    reg, count = instr.operands[0], instr.operands[1]
    dst = ctx.phys(reg)
    return [Microop(MicroopKind.SAR_R, (Operand.reg(dst), Operand.imm(count)),
                    comment=f"sar {dst}, {count} (o1a imm)")]


# What: Memory management.

def _map_store_byte_mem(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: STORE_BYTE_MEM -> STORE_BYTE_R (byte-width memory store through pointer).
    Why:  Pass 2.23c2 -- emits a single byte write to memory at the address in
          base_reg. Used by store_byte() for ELF byte-by-byte construction.
    Operands: (base_reg, src_reg)
    """
    base_vreg, src_vreg = instr.operands[0], instr.operands[1]
    base = ctx.phys(base_vreg)
    src = ctx.phys(src_vreg)
    # What: Guard against base/src register collision (same pattern as _map_store).
    # Why:  Pass 2.24g -- if base and src share a physical register, the base-address
    #       dereference clobbers the source value. Move src to R11 scratch first.
    if base == src:
        return [
            Microop(
                MicroopKind.MOV_R,
                (Operand.reg(R11), Operand.reg(src)),
                comment=f"store-byte-collision-guard: save src {src} -> R11",
            ),
            Microop(
                MicroopKind.STORE_BYTE_R,
                (Operand.mem(base, 0), Operand.reg(R11)),
                comment=f"store_byte [{base}], R11 (was {src}, collision-guarded)",
            ),
        ]
    return [Microop(
        MicroopKind.STORE_BYTE_R,
        (Operand.mem(base, 0), Operand.reg(src)),
        comment=f"store_byte [{base}], {src} (low 8 bits)",
    )]


def _map_load_byte_mem(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: LOAD_BYTE_MEM -> LOAD_BYTE_R (byte-width memory load through pointer).
    Why:  Mirror of codegen/bytecode.ub `LoadByteMem = 139`, which lower.ub's
          emit_puts_value uses to read a String's 2-byte length prefix. The Python
          bootstrap had the store half (STORE_BYTE_MEM) but not the load half, so
          lower.py could not render a String format arg -- which silently DROPPED
          the compiler's own String-formatted diagnostics from canon.elf while
          stage2 emitted them (a canon != stage2 compiler-stderr divergence).
          LOAD_BYTE_R zero-extends the single byte into the full 64-bit dest.
    Operands: (dest_reg, base_reg)
    """
    dest_vreg, base_vreg = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest_vreg)
    base = ctx.phys(base_vreg)
    # What: No collision guard needed (unlike _map_store_byte_mem): a single
    #       LOAD_BYTE_R reads [base] and writes dst atomically, so dst == base is
    #       well-defined (read-then-overwrite).
    return [Microop(
        MicroopKind.LOAD_BYTE_R,
        (Operand.reg(dst), Operand.mem(base, 0)),
        comment=f"load_byte {dst}, [{base}] (zero-extended)",
    )]


def _map_store_extern(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: STORE_EXTERN -> STORE_EXTERN microop (RIP-relative global store).
    Why:  Pass 2.24q6 -- same-file `static mut` variables need runtime writes.
          The STORE_EXTERN bytecode instruction carries (const_id, src_reg), where
          const_id points to an EXTERN_REF entry. The opcode mapper does not have
          access to the const table, so it emits a placeholder STORE_EXTERN with the
          const_id encoded as a data operand. The adapter layer (Step 3b) rewrites
          this to the final STORE_EXTERN with the symbol name operand, same as it
          rewrites LOAD_CONST_REF -> LOAD_EXTERN for reads.
    Operands: (const_id, src_reg)
    """
    const_id, src_vreg = instr.operands[0], instr.operands[1]
    src = ctx.phys(src_vreg)
    # What: Emit STORE_EXTERN with a data operand for the const table offset.
    # Why:  The adapter layer resolves const_id -> symbol_name in a post-pass
    #       (same mechanism as LOAD_CONST_REF -> LOAD_EXTERN rewriting).
    #       We use the const_offsets mapping to find the data-segment offset.
    data_off = ctx.const_offsets.get(const_id, const_id * 8)
    return [Microop(
        MicroopKind.STORE_EXTERN,
        (Operand.data_ref(data_off), Operand.reg(src)),
        comment=f"store_extern [rip+sym], {src} (const_id={const_id})",
    )]


def _map_lea_field(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: LEA_FIELD -> LEA (load effective address of struct field).
    Why:  Pass 2.24q3 -- when lowering &mut self.field (or &self.field), the
          codegen must produce the ADDRESS of the field, not load its value.
          LEA_FIELD(dest, base, field_idx) computes dest = base + field_idx * 8,
          which is the memory address of the field within the heap-allocated struct.
          Without this, std::mem::replace receives a data value (the field contents)
          as its pointer argument, causing segfault or silent memory corruption.
    Operands: (dest_reg, base_reg, field_idx)
    """
    dest_vreg, base_vreg, field_idx = (
        instr.operands[0], instr.operands[1], instr.operands[2])
    dst = ctx.phys(dest_vreg)
    base = ctx.phys(base_vreg)
    offset = field_idx * 8  # What: Each field is 8 bytes in the bytecode VM.
    return [Microop(
        MicroopKind.LEA,
        (Operand.reg(dst), Operand.mem(base, offset)),
        comment=f"lea field[{field_idx}] addr: {dst} = {base} + {offset}",
    )]


def _map_alloc(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: ALLOC -> heap allocation via alloc::alloc(size, align).
    Why:  Pass 2.24d fix -- ALLOC was previously mapped to ALLOCA (stack allocation).
          Stack-allocated structs become dangling pointers when returned from functions
          because the callee's frame is destroyed on return (mov rbp, rsp; pop rbp; ret).
          Lexer::new, Parser::new, and every struct-constructing function hit this bug:
          the returned pointer pointed into dead stack memory, causing segfaults in the
          caller when it tried to access struct fields.
          Heap allocation ensures the struct survives function returns.
          Performance cost is acceptable for bootstrap; escape analysis to re-enable
          stack allocation for non-escaping locals is a future optimization pass.
    """
    dest_reg, size = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest_reg)
    size_bytes = size * 8  # What: Each field is 8 bytes in the bytecode VM.
    # What: Emit calling-convention-compliant call to alloc::alloc(size, align=8).
    # Why:  System V AMD64 ABI: RDI = first arg (size), RSI = second arg (align).
    #       Return value in RAX. CALL_DIRECT with sentinel ALLOC_HEAP_FN_ID is
    #       resolved to "alloc::alloc" by the builder's encode phase.
    return [
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(size_bytes)),
                comment=f"alloc size={size_bytes}B ({size} fields * 8)"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RSI), Operand.imm(8)),
                comment="alloc align=8"),
        Microop(MicroopKind.CALL_DIRECT, (Operand.fn_ref(ALLOC_HEAP_FN_ID),),
                comment="call alloc::alloc(size, align)"),
        Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RAX)),
                comment=f"alloc result -> {dst}"),
    ]


def _map_free(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: FREE -> NOP (heap deallocation deferred).
    Why:  The bump allocator used for bootstrap does not actually free memory.
          A real dealloc call would be needed with a proper allocator, but for
          bootstrap closure the bump allocator never reclaims. Keeping as NOP
          avoids adding complexity that provides no benefit at this stage.
    """
    return [Microop(MicroopKind.NOP, (), comment="free (no-op, bump allocator)")]


def _map_alloc_heap(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: ALLOC_HEAP -> SYSCALL (mmap/brk) or call to allocator.
    Why:  For Stage 0, heap allocation is a syscall to mmap.
    """
    dest_reg, size = instr.operands[0], instr.operands[1]
    dst = ctx.phys(dest_reg)
    return [
        # What: mmap syscall (9 on Linux x86-64).
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(9)),
                comment="mmap syscall number"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(0)),
                comment="addr=NULL"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RSI), Operand.imm(size)),
                comment=f"size={size}"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDX), Operand.imm(3)),
                comment="prot=PROT_READ|PROT_WRITE"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(R10), Operand.imm(0x22)),
                comment="flags=MAP_PRIVATE|MAP_ANONYMOUS"),
        Microop(MicroopKind.SYSCALL, (), comment="mmap"),
        Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RAX)),
                comment=f"mmap result -> {dst}"),
    ]


def _map_free_heap(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: FREE_HEAP -> munmap syscall."""
    ptr_reg, size = instr.operands[0], instr.operands[1]
    ptr = ctx.phys(ptr_reg)
    return [
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(11)),
                comment="munmap syscall number"),
        Microop(MicroopKind.MOV_R, (Operand.reg(RDI), Operand.reg(ptr)),
                comment="addr"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RSI), Operand.imm(size)),
                comment=f"size={size}"),
        Microop(MicroopKind.SYSCALL, (), comment="munmap"),
    ]


def _map_realloc_heap(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: REALLOC_HEAP -> mremap syscall."""
    dest, ptr_reg, old_size, new_size = (
        instr.operands[0], instr.operands[1],
        instr.operands[2] if len(instr.operands) > 2 else 0,
        instr.operands[3] if len(instr.operands) > 3 else 0,
    )
    dst = ctx.phys(dest)
    ptr = ctx.phys(ptr_reg)
    return [
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(25)),
                comment="mremap syscall number"),
        Microop(MicroopKind.MOV_R, (Operand.reg(RDI), Operand.reg(ptr)),
                comment="old_addr"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RSI), Operand.imm(old_size)),
                comment=f"old_size={old_size}"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDX), Operand.imm(new_size)),
                comment=f"new_size={new_size}"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(R10), Operand.imm(1)),
                comment="flags=MREMAP_MAYMOVE"),
        Microop(MicroopKind.SYSCALL, (), comment="mremap"),
        Microop(MicroopKind.MOV_R, (Operand.reg(dst), Operand.reg(RAX)),
                comment=f"mremap result -> {dst}"),
    ]


# What: I/O and print.

def _map_print(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: PRINT(int_reg) -> decimal repr of a non-negative integer to stdout.
    Why:  ORACLE Phase 2 -- reuses the own-runtime __ubeloer_int_to_str body
          (CALL_DIRECT via INT_TO_STR_FN_ID sentinel), which returns a *String
          [u32 len][ascii digits][NUL]; then write(1, ptr+4, len). Digit count
          < 256, so the low byte of the u32 length IS the length (LOAD_BYTE_R,
          zero-extended). UNSIGNED (non-negative i32/i64); sign case deferred.
    """
    v = ctx.phys(instr.operands[0])
    return [
        Microop(MicroopKind.MOV_R, (Operand.reg(RDI), Operand.reg(v)),
                comment="PRINT: int arg -> RDI"),
        Microop(MicroopKind.CALL_DIRECT, (Operand.fn_ref(INT_TO_STR_FN_ID),),
                comment="PRINT: n -> *String [u32 len][digits]"),
        Microop(MicroopKind.MOV_R, (Operand.reg(R11), Operand.reg(RAX)),
                comment="PRINT: String ptr -> R11 scratch"),
        Microop(MicroopKind.LOAD_BYTE_R, (Operand.reg(RDX), Operand.mem(R11, 0)),
                comment="PRINT: len = low byte of u32 prefix -> RDX"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(1)),
                comment="PRINT: write syscall number"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(1)),
                comment="PRINT: fd=stdout"),
        Microop(MicroopKind.LEA, (Operand.reg(RSI), Operand.mem(R11, 4)),
                comment="PRINT: digits ptr = String+4 -> RSI"),
        Microop(MicroopKind.SYSCALL, (), comment="PRINT: write(1, digits, len)"),
    ]


def _map_puts(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: PUTS(buf_reg, len_reg) -> write(1, buf+4, len) syscall.
    Why:  ORACLE Phase 1 -- buf_reg holds the .rodata ADDRESS of a length-prefixed
          STRING const (u32 len prefix + UTF-8 bytes + NUL, per ConstEmitter), so
          RSI must skip 4 bytes to point at the content. buf/len are stashed in
          the reserved scratch regs R11/RDX BEFORE the RAX/RDI syscall-number/fd
          immediates are loaded, so a caller-saved allocation of buf or len
          survives (mirrors the _map_exit / _map_alloc_heap syscall pattern).
    """
    buf = ctx.phys(instr.operands[0])
    ln = ctx.phys(instr.operands[1])
    return [
        Microop(MicroopKind.MOV_R, (Operand.reg(R11), Operand.reg(buf)),
                comment="PUTS: buf ptr -> R11 scratch"),
        Microop(MicroopKind.MOV_R, (Operand.reg(RDX), Operand.reg(ln)),
                comment="PUTS: len -> RDX (write arg3)"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(1)),
                comment="PUTS: write syscall number"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(1)),
                comment="PUTS: fd=stdout"),
        Microop(MicroopKind.LEA, (Operand.reg(RSI), Operand.mem(R11, 4)),
                comment="PUTS: buf+4 -> RSI (skip u32 len prefix)"),
        Microop(MicroopKind.SYSCALL, (), comment="PUTS: write(1, buf+4, len)"),
    ]


def _map_eprint(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: EPRINT(int_reg) -> decimal repr of an integer to STDERR (fd=2).
    Why:  eprintln!/eprint! stderr twin of PRINT. Identical microop sequence
          except RDI (the write() fd argument) is loaded with 2 instead of 1;
          RAX stays the write syscall number. Mirrors _map_print.
    """
    v = ctx.phys(instr.operands[0])
    return [
        Microop(MicroopKind.MOV_R, (Operand.reg(RDI), Operand.reg(v)),
                comment="EPRINT: int arg -> RDI"),
        Microop(MicroopKind.CALL_DIRECT, (Operand.fn_ref(INT_TO_STR_FN_ID),),
                comment="EPRINT: n -> *String [u32 len][digits]"),
        Microop(MicroopKind.MOV_R, (Operand.reg(R11), Operand.reg(RAX)),
                comment="EPRINT: String ptr -> R11 scratch"),
        Microop(MicroopKind.LOAD_BYTE_R, (Operand.reg(RDX), Operand.mem(R11, 0)),
                comment="EPRINT: len = low byte of u32 prefix -> RDX"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(1)),
                comment="EPRINT: write syscall number"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(2)),
                comment="EPRINT: fd=stderr"),
        Microop(MicroopKind.LEA, (Operand.reg(RSI), Operand.mem(R11, 4)),
                comment="EPRINT: digits ptr = String+4 -> RSI"),
        Microop(MicroopKind.SYSCALL, (), comment="EPRINT: write(2, digits, len)"),
    ]


def _map_eputs(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: EPUTS(buf_reg, len_reg) -> write(2, buf+4, len) syscall (STDERR).
    Why:  eprintln!/eprint! stderr twin of PUTS. Identical to _map_puts except
          RDI (the fd) is 2 instead of 1.
    """
    buf = ctx.phys(instr.operands[0])
    ln = ctx.phys(instr.operands[1])
    return [
        Microop(MicroopKind.MOV_R, (Operand.reg(R11), Operand.reg(buf)),
                comment="EPUTS: buf ptr -> R11 scratch"),
        Microop(MicroopKind.MOV_R, (Operand.reg(RDX), Operand.reg(ln)),
                comment="EPUTS: len -> RDX (write arg3)"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(1)),
                comment="EPUTS: write syscall number"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(2)),
                comment="EPUTS: fd=stderr"),
        Microop(MicroopKind.LEA, (Operand.reg(RSI), Operand.mem(R11, 4)),
                comment="EPUTS: buf+4 -> RSI (skip u32 len prefix)"),
        Microop(MicroopKind.SYSCALL, (), comment="EPUTS: write(2, buf+4, len)"),
    ]


def _map_exit(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: EXIT -> exit_group syscall (231 on x86-64)."""
    code_reg = instr.operands[0] if instr.operands else 0
    if isinstance(code_reg, int) and code_reg >= 0:
        code = ctx.phys(code_reg)
        return [
            Microop(MicroopKind.MOV_R, (Operand.reg(RDI), Operand.reg(code)),
                    comment="exit code -> RDI"),
            Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(231)),
                    comment="exit_group syscall"),
            Microop(MicroopKind.SYSCALL, (), comment="exit_group"),
        ]
    return [
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RDI), Operand.imm(0)),
                comment="exit code 0"),
        Microop(MicroopKind.LOAD_IMM, (Operand.reg(RAX), Operand.imm(231)),
                comment="exit_group syscall"),
        Microop(MicroopKind.SYSCALL, (), comment="exit_group"),
    ]


# What: Module system.

def _map_mod_load(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: MOD_LOAD -> NOP (module loading resolved at link time)."""
    return [Microop(MicroopKind.NOP, (), comment="mod_load (link-time)")]


def _map_mod_resolve(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: MOD_RESOLVE -> NOP (module resolution at link time)."""
    return [Microop(MicroopKind.NOP, (), comment="mod_resolve (link-time)")]


# What: Error handling.

def _map_panic(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: PANIC -> TRAP (software breakpoint / abort)."""
    return [Microop(MicroopKind.TRAP, (), comment="panic/abort")]


def _map_try_question_mark(
    instr: Instruction, ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: TRY_QUESTION_MARK -> check result tag + conditional return.
    Why:  The ? operator checks if a Result is Err, and if so, returns early.
    """
    ops = instr.operands
    result_reg = ops[0] if len(ops) > 0 else 0
    dest_reg = ops[1] if len(ops) > 1 else 0
    res = ctx.phys(result_reg)
    dst = ctx.phys(dest_reg)
    base = ctx.current_microop_idx
    return [
        # What: Load discriminant (tag at offset 0).
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(R11), Operand.mem(res, 0)),
                comment="load Result tag"),
        # What: Test if Err (tag == 1).
        Microop(MicroopKind.CMP_R,
                (Operand.reg(R11), Operand.imm(0)),
                comment="cmp tag, 0 (Ok)"),
        # What: If Ok (tag == 0), skip the early return.
        Microop(MicroopKind.BR_IF,
                (Operand.label(base + 6), Operand.cond(CC_EQ)),
                comment="if Ok, skip early return"),
        # What: Err path: propagate error.
        Microop(MicroopKind.MOV_R,
                (Operand.reg(RAX), Operand.reg(res)),
                comment="propagate Err"),
        Microop(MicroopKind.RET, (), comment="early return Err"),
        # What: Ok path: extract payload.
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(dst), Operand.mem(res, 8)),
                comment=f"extract Ok payload -> {dst}"),
    ]


# What: Declarators.

def _map_vec_get(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: VEC_GET (element access by index) -> load data_ptr, compute offset, load element.
    Why:  Vec header layout: [buf@0, len@8, capacity@16]. Elements are 8 bytes each.
          Unchecked MVP (no bounds check at MOM layer -- oracle/interpreter does that).
    Operands: (dest_reg, vec_reg, idx_reg)
    Microop sequence:
        LOAD_R   R11, [vec_reg + 0]    ; load buf (data pointer) from vec header
        MOV_R    R10, idx_reg          ; copy index into scratch
        SHL_R    R10, imm(3)           ; R10 = idx * 8 (immediate shift, no RCX clobber)
        ADD_R    R11, R10              ; R11 = data_ptr + byte offset
        LOAD_R   dst, [R11 + 0]        ; load element value
    """
    dest_reg, vec_reg, idx_reg = (
        instr.operands[0], instr.operands[1], instr.operands[2]
    )
    dst = ctx.phys(dest_reg)
    vec = ctx.phys(vec_reg)
    idx = ctx.phys(idx_reg)
    return [
        # What: Load buf (data pointer) from Vec header at offset 0.
        # Why:  Vec layout is {buf: *mut T @0, len: usize @8, capacity: usize @16}.
        #       Pass 2.24e fix: was incorrectly loading from offset 16 (capacity).
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(R11), Operand.mem(vec, 0)),
                comment="vec_get: load buf (data_ptr) from [vec+0]"),
        # What: Copy index register to scratch R10.
        Microop(MicroopKind.MOV_R,
                (Operand.reg(R10), Operand.reg(idx)),
                comment="vec_get: idx -> R10"),
        # What: Multiply index by element size (8 bytes) using immediate shift.
        # Why:  Pass 2.24 Class A fix -- prior code loaded shift count into RCX
        #       (LOAD_IMM RCX, 3 + SHL_R R10, RCX), which clobbered any live vreg
        #       assigned to RCX by regalloc. SHL_R with immediate operand encodes
        #       directly to x86-64 SHL r, imm8 -- no implicit CL dependency.
        Microop(MicroopKind.SHL_R,
                (Operand.reg(R10), Operand.imm(3)),
                comment="vec_get: R10 = idx * 8 (imm shift, no RCX clobber)"),
        # What: Add byte offset to data pointer.
        Microop(MicroopKind.ADD_R,
                (Operand.reg(R11), Operand.reg(R10)),
                comment="vec_get: R11 = data_ptr + offset"),
        # What: Load element from computed address.
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(dst), Operand.mem(R11, 0)),
                comment=f"vec_get: load element -> {dst}"),
    ]


def _map_vec_get_byte(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: VEC_GET_BYTE (byte element access by index) -> load data_ptr, add index, load byte.
    Why:  For u8 byte arrays (e.g., str::as_bytes result), element stride is 1 byte
          (not 8). No shift needed -- index IS the byte offset. Uses LOAD_BYTE_R which
          zero-extends the single byte into the full 64-bit destination register.
          (Bug A.2 fix -- Pass 2.24q5)
    Operands: (dest_reg, vec_reg, idx_reg)
    Microop sequence:
        LOAD_R      R11, [vec_reg + 0]    ; load buf (data pointer) from vec header
        MOV_R       R10, idx_reg          ; copy index into scratch
        ADD_R       R11, R10              ; R11 = data_ptr + byte_index (stride=1)
        LOAD_BYTE_R dst, [R11 + 0]        ; load single byte, zero-extend
    """
    dest_reg, vec_reg, idx_reg = (
        instr.operands[0], instr.operands[1], instr.operands[2]
    )
    dst = ctx.phys(dest_reg)
    vec = ctx.phys(vec_reg)
    idx = ctx.phys(idx_reg)
    return [
        # What: Load buf (data pointer) from Vec header at offset 0.
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(R11), Operand.mem(vec, 0)),
                comment="vec_get_byte: load buf (data_ptr) from [vec+0]"),
        # What: Copy index register to scratch R10.
        Microop(MicroopKind.MOV_R,
                (Operand.reg(R10), Operand.reg(idx)),
                comment="vec_get_byte: idx -> R10"),
        # What: Add index directly to data pointer (stride = 1, no shift).
        Microop(MicroopKind.ADD_R,
                (Operand.reg(R11), Operand.reg(R10)),
                comment="vec_get_byte: R11 = data_ptr + idx (stride=1)"),
        # What: Load single byte from computed address, zero-extend to 64-bit.
        Microop(MicroopKind.LOAD_BYTE_R,
                (Operand.reg(dst), Operand.mem(R11, 0)),
                comment=f"vec_get_byte: load byte -> {dst}"),
    ]


def _map_vec_set(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: VEC_SET (element store by index) -> load data_ptr, compute offset, store element.
    Why:  q169 -- symmetric with VEC_GET. The store half was never implemented, so
          every `v[i] = x` (incl. codegen's forward-branch backpatch
          instructions[i].operands[0]=target) silently dropped. Vec header layout:
          [buf@0, len@8, capacity@16]; 8-byte elements. Unchecked MVP (oracle bounds-checks).
    Operands: (vec_reg, idx_reg, src_reg)
    Microop sequence (address kept in R10, NOT R11):
        LOAD_R   R10, [vec_reg + 0]    ; load buf (data pointer) from vec header
        MOV_R    R11, idx_reg          ; copy index into scratch
        SHL_R    R11, imm(3)           ; R11 = idx * 8 (immediate shift, no RCX clobber)
        ADD_R    R10, R11              ; R10 = data_ptr + byte offset
        STORE_R  [R10 + 0], src_reg    ; store element value

    Reg choice: the STORE's src operand must survive until the store. builder.py
    reloads a SPILLED src into R11 (its primary spill scratch) immediately before
    the store -- so the address must live in R10, not R11, or that reload clobbers
    it (the q169 `mov %r11,(%r11)` crash). VEC_GET dodges this because its R11
    address is consumed BEFORE its dst is spill-stored; VEC_SET's address must
    survive THROUGH the src reload.
    """
    vec_reg, idx_reg, src_reg = (
        instr.operands[0], instr.operands[1], instr.operands[2]
    )
    vec = ctx.phys(vec_reg)
    idx = ctx.phys(idx_reg)
    src = ctx.phys(src_reg)
    return [
        # What: Load buf (data pointer) from Vec header at offset 0 into R10.
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(R10), Operand.mem(vec, 0)),
                comment="vec_set: load buf (data_ptr) from [vec+0] -> R10"),
        # What: Copy index register to scratch R11.
        Microop(MicroopKind.MOV_R,
                (Operand.reg(R11), Operand.reg(idx)),
                comment="vec_set: idx -> R11"),
        # What: Multiply index by element size (8 bytes) using immediate shift.
        # Why:  Immediate SHL avoids the implicit CL dependency that would clobber
        #       a regalloc'd vreg assigned to RCX (mirrors the VEC_GET fix).
        Microop(MicroopKind.SHL_R,
                (Operand.reg(R11), Operand.imm(3)),
                comment="vec_set: R11 = idx * 8 (imm shift, no RCX clobber)"),
        # What: Add byte offset to data pointer (address lives in R10).
        Microop(MicroopKind.ADD_R,
                (Operand.reg(R10), Operand.reg(R11)),
                comment="vec_set: R10 = data_ptr + offset"),
        # What: Store source register to computed address.
        # Why:  base is R10 so a spilled-src reload into R11 cannot clobber it.
        Microop(MicroopKind.STORE_R,
                (Operand.mem(R10, 0), Operand.reg(src)),
                comment=f"vec_set: store {src} -> element"),
    ]


def _map_vec_set_byte(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: VEC_SET_BYTE (byte element store by index) -> load data_ptr, add index,
          store single byte. Stride 1, symmetric with VEC_GET_BYTE.
    Why:  V2a -- the default VEC_SET multiplies the index by 8 and stores 8 bytes,
          so a native `Vec<u8>` index write (`output[i] = byte` in
          ElfWriter::fixup_symtab_for_exec) landed at idx*8 and clobbered 8 bytes
          -> the symtab st_value fixup never persisted (stage2 st_value stayed a
          file offset, breaking gdb breakpoints). No shift here (idx IS the byte
          offset); STORE_BYTE_R writes only the low 8 bits.
    Operands: (vec_reg, idx_reg, src_reg)
    Reg choice: address kept in R10 (mirrors VEC_SET) so a spilled-src reload into
          R11 cannot clobber it.
    """
    vec_reg, idx_reg, src_reg = (
        instr.operands[0], instr.operands[1], instr.operands[2]
    )
    vec = ctx.phys(vec_reg)
    idx = ctx.phys(idx_reg)
    src = ctx.phys(src_reg)
    return [
        # What: Load buf (data pointer) from Vec header at offset 0 into R10.
        Microop(MicroopKind.LOAD_R,
                (Operand.reg(R10), Operand.mem(vec, 0)),
                comment="vec_set_byte: load buf (data_ptr) from [vec+0] -> R10"),
        # What: Copy index register to scratch R11 (stride 1, no shift).
        Microop(MicroopKind.MOV_R,
                (Operand.reg(R11), Operand.reg(idx)),
                comment="vec_set_byte: idx -> R11"),
        # What: Add index directly to data pointer (byte stride = 1).
        Microop(MicroopKind.ADD_R,
                (Operand.reg(R10), Operand.reg(R11)),
                comment="vec_set_byte: R10 = data_ptr + idx"),
        # What: Store the low 8 bits of src to the computed address.
        Microop(MicroopKind.STORE_BYTE_R,
                (Operand.mem(R10, 0), Operand.reg(src)),
                comment=f"vec_set_byte: store byte {src} -> element"),
    ]


def _map_str_slice(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """
    What: STR_SLICE -> call __ubeloer_str_slice(str, lo, hi) assembly intrinsic.
    Why:  Pass 2.24q88 — the old inline microop sequence assumed Vec-style layout
          {data_ptr, len, cap}. Data-segment format strings use [u32_len][bytes].
          The runtime intrinsic handles data-segment format: allocates a new
          [u32_new_len][copied_bytes] string.
    Operands: (dest_reg, str_reg, lo_reg, hi_reg)
    """
    dest_reg, str_reg, lo_reg, hi_reg = (
        instr.operands[0], instr.operands[1],
        instr.operands[2], instr.operands[3],
    )
    dst = ctx.phys(dest_reg)
    # What: Use parallel-move resolver for argument setup.
    # Why:  Pass 2.24 Class A fix -- sequential MOVs to RDI/RSI/RDX can clobber
    #       source registers when they overlap with destination ABI registers.
    #       E.g., if src is in RSI and lo is in RDI, sequential MOVs would
    #       clobber lo before it's moved. _emit_call_arg_setup resolves this.
    result: List[Microop] = _emit_call_arg_setup(
        (str_reg, lo_reg, hi_reg), ctx,
    )
    result.append(Microop(MicroopKind.CALL_DIRECT,
                          (Operand.fn_ref(STR_SLICE_FN_ID),),
                          comment="str_slice: call __ubeloer_str_slice"))
    if dst != RAX:
        result.append(Microop(MicroopKind.MOV_R,
                              (Operand.reg(dst), Operand.reg(RAX)),
                              comment=f"str_slice: result -> {dst}"))
    return result


def _map_data(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: DATA (data declaration) -> zero microops (compile-time only)."""
    return []


def _map_str_decl(instr: Instruction, ctx: OpcodeMapContext) -> List[Microop]:
    """What: STR_DECL (string declaration) -> zero microops (compile-time only)."""
    return []


# =============================================================================
# SECTION 3 -- Master Mapping Table
# =============================================================================

# What: Complete mapping from all 57 UBELoER base opcodes to microop emission functions.
# Why:  The adapter iterates bytecode instructions and dispatches through this table.
OPCODE_MAP: Dict[Opcode, Callable[[Instruction, OpcodeMapContext], List[Microop]]] = {
    # What: Data movement (4 opcodes).
    Opcode.NOP: _map_nop,
    Opcode.LOAD: _map_load,
    Opcode.STORE: _map_store,
    Opcode.LOAD_MEM: _map_load_mem,

    # What: Arithmetic (8 opcodes).
    Opcode.ADD: _make_binary_int_mapper(MicroopKind.ADD_R),
    Opcode.SUB: _make_binary_int_mapper(MicroopKind.SUB_R),
    Opcode.MUL: _make_binary_int_mapper(MicroopKind.MUL_R),
    Opcode.DIV: _map_div,
    Opcode.MOD: _map_mod,
    Opcode.UDIV: _map_udiv,
    Opcode.UMOD: _map_umod,
    Opcode.INC: _map_inc,
    Opcode.DEC: _map_dec,
    Opcode.NEG: _map_neg,

    # What: Control flow (7 opcodes).
    Opcode.JMP: _map_jmp,
    Opcode.JZ: _map_jz,
    Opcode.JNZ: _map_jnz,
    Opcode.JG: _map_jg,
    Opcode.JL: _map_jl,
    Opcode.JGE: _map_jge,
    Opcode.JLE: _map_jle,

    # What: Function (8 opcodes -- CALL_INDIRECT added Pass 2.22h).
    Opcode.CALL: _map_call,
    Opcode.CALL_INDIRECT: _map_call_indirect,
    Opcode.RETURN: _map_return,
    Opcode.DEF: _map_def,
    Opcode.TAIL: _map_tail,
    Opcode.CLOSURE_CREATE: _map_closure_create,
    Opcode.CLOSURE_INVOKE: _map_closure_invoke,
    Opcode.CLOSURE_ENV_LOAD: _map_closure_env_load,

    # What: Stack (2 opcodes).
    Opcode.PUSH: _map_push,
    Opcode.POP: _map_pop,

    # What: Compare / move / syscall (10 opcodes).
    Opcode.CMP: _map_cmp,
    Opcode.MOV: _map_mov,
    Opcode.TEST: _map_test,
    Opcode.EQ: _make_cmp_mapper(CC_EQ),
    Opcode.NE: _make_cmp_mapper(CC_NE),
    Opcode.GT: _make_cmp_mapper(CC_GT),
    Opcode.LT: _make_cmp_mapper(CC_LT),
    Opcode.GE: _make_cmp_mapper(CC_GE),
    Opcode.LE: _make_cmp_mapper(CC_LE),
    # What: BUG A2 -- unsigned ordering compares emit ja/jae/jb/jbe.
    Opcode.UGT: _make_cmp_mapper(CC_UGT),
    Opcode.ULT: _make_cmp_mapper(CC_ULT),
    Opcode.UGE: _make_cmp_mapper(CC_UGE),
    Opcode.ULE: _make_cmp_mapper(CC_ULE),
    Opcode.SYSCALL: _map_syscall,

    # What: Float (13 opcodes).
    Opcode.FLOAD: _map_fload,
    Opcode.FSTORE: _map_fstore,
    Opcode.FADD: _make_binary_float_mapper(MicroopKind.FADD),
    Opcode.FSUB: _make_binary_float_mapper(MicroopKind.FSUB),
    Opcode.FMUL: _make_binary_float_mapper(MicroopKind.FMUL),
    Opcode.FDIV: _make_binary_float_mapper(MicroopKind.FDIV),
    Opcode.FNEG: _map_fneg,
    # What: Class B1 (compare half) -- float compares. UCOMISD sets CF/ZF/PF
    #       (unsigned-style), so ordered float `<`/`>`/`<=`/`>=` MUST use the
    #       UNSIGNED CCs (JB/JA/JBE/JAE), not signed JL/JG -- correct for negatives
    #       (-3.0 < -2.0). Lockstep with the .ub map_fcmp dispatch so canon and
    #       stage2 emit identical bytes. NaN bug: the second arg is unord_val --
    #       the dst value when UNORDERED (PF=1). IEEE: only `!=` is TRUE on NaN,
    #       so FNE passes 1; ordered ops and `==` pass 0.
    Opcode.FLT: _make_fcmp_mapper(CC_ULT, 0),
    Opcode.FGT: _make_fcmp_mapper(CC_UGT, 0),
    Opcode.FLE: _make_fcmp_mapper(CC_ULE, 0),
    Opcode.FGE: _make_fcmp_mapper(CC_UGE, 0),
    Opcode.FEQ: _make_fcmp_mapper(CC_EQ, 0),
    Opcode.FNE: _make_fcmp_mapper(CC_NE, 1),
    Opcode.FCVT_I2F: _map_fcvt_i2f,
    Opcode.FCVT_F2I: _map_fcvt_f2i,

    # What: Memory (7 opcodes -- LEA_FIELD added Pass 2.24q3).
    Opcode.ALLOC: _map_alloc,
    Opcode.FREE: _map_free,
    Opcode.ALLOC_HEAP: _map_alloc_heap,
    Opcode.FREE_HEAP: _map_free_heap,
    Opcode.REALLOC_HEAP: _map_realloc_heap,
    Opcode.STORE_BYTE_MEM: _map_store_byte_mem,
    Opcode.LOAD_BYTE_MEM: _map_load_byte_mem,
    Opcode.LEA_FIELD: _map_lea_field,
    Opcode.STORE_EXTERN: _map_store_extern,

    # What: Bitwise (7 opcodes).
    Opcode.AND: _make_binary_int_mapper(MicroopKind.AND_R),
    Opcode.OR: _make_binary_int_mapper(MicroopKind.OR_R),
    Opcode.XOR: _make_binary_int_mapper(MicroopKind.XOR_R),
    Opcode.NOT: _map_not,
    Opcode.BIT_NOT: _map_bitnot,
    Opcode.SHL: _map_shl,
    Opcode.SHR: _map_shr,
    Opcode.SAR: _map_sar,
    # What: Optimizer o1a -- immediate-count shifts (i32 sign-extend normalize).
    Opcode.SHL_IMM: _map_shl_imm,
    Opcode.SAR_IMM: _map_sar_imm,
    # What: Optimizer C2 -- immediate-form ALU (const-operand arithmetic/bitmask).
    Opcode.ADD_IMM: _make_binary_imm_mapper(MicroopKind.ADD_R),
    Opcode.SUB_IMM: _make_binary_imm_mapper(MicroopKind.SUB_R),
    Opcode.AND_IMM: _make_binary_imm_mapper(MicroopKind.AND_R),
    Opcode.OR_IMM: _make_binary_imm_mapper(MicroopKind.OR_R),
    Opcode.XOR_IMM: _make_binary_imm_mapper(MicroopKind.XOR_R),

    # What: String / print (2 opcodes).
    Opcode.PRINT: _map_print,
    Opcode.PUTS: _map_puts,
    Opcode.EPRINT: _map_eprint,
    Opcode.EPUTS: _map_eputs,

    # What: I/O (1 opcode).
    Opcode.EXIT: _map_exit,

    # What: Module system (2 opcodes).
    Opcode.MOD_LOAD: _map_mod_load,
    Opcode.MOD_RESOLVE: _map_mod_resolve,

    # What: Error handling (2 opcodes).
    Opcode.PANIC: _map_panic,
    Opcode.TRY_QUESTION_MARK: _map_try_question_mark,

    # What: Declarators (2 opcodes).
    Opcode.DATA: _map_data,
    Opcode.STR_DECL: _map_str_decl,

    # What: Extension opcodes -- Vec operations (Pass 2.13b, 0x110+).
    Opcode.VEC_GET: _map_vec_get,
    Opcode.VEC_GET_BYTE: _map_vec_get_byte,
    Opcode.VEC_SET: _map_vec_set,
    Opcode.VEC_SET_BYTE: _map_vec_set_byte,
    Opcode.STR_SLICE: _map_str_slice,
}

# What: Compile-time assertion that all base opcodes (< 0x100) are mapped.
# Why:  Extension opcodes (0x100+, Pass 2.13b) are added incrementally as
#       MOM gains support for them. VEC_GET is the first (Pass 2.22 Bug B4).
_EXPECTED_BASE_OPCODES = {op for op in Opcode if op.value < 0x100}
# What: Extension opcodes with MOM mappings (added incrementally).
_EXPECTED_EXTENSION_OPCODES = {Opcode.VEC_GET, Opcode.VEC_GET_BYTE, Opcode.VEC_SET, Opcode.VEC_SET_BYTE, Opcode.STR_SLICE}
_EXPECTED_MAPPED = _EXPECTED_BASE_OPCODES | _EXPECTED_EXTENSION_OPCODES
_MAPPED_OPCODES = set(OPCODE_MAP.keys())
assert _MAPPED_OPCODES == _EXPECTED_MAPPED, (
    f"Opcode mapping mismatch: "
    f"unmapped={_EXPECTED_MAPPED - _MAPPED_OPCODES}, "
    f"extra={_MAPPED_OPCODES - _EXPECTED_MAPPED}"
)

# What: Opcodes that map to zero microops (documented, not errors).
ZERO_MICROOP_OPCODES = {Opcode.NOP, Opcode.DEF, Opcode.DATA, Opcode.STR_DECL}


# =============================================================================
# SECTION 4 -- Public API
# =============================================================================

def map_instruction(
    instr: Instruction, ctx: OpcodeMapContext,
) -> List[Microop]:
    """
    What: Map a single bytecode instruction to a list of microops.
    Why:  The public entry point for the opcode mapping table. Returns
          an empty list for elided opcodes, raises KeyError for unmapped.
    """
    mapper = OPCODE_MAP.get(instr.opcode)
    if mapper is None:
        raise KeyError(f"No microop mapping for opcode {instr.opcode!r}")
    return mapper(instr, ctx)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/opcode_to_microop.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: OPCODE_MAP, OpcodeMapContext, map_instruction, ZERO_MICROOP_OPCODES
# coverage: 58/58 base opcodes + 3 extensions (VEC_GET, VEC_GET_BYTE, STR_SLICE) = 61 total
# version: 0.5.2 (Pass 2.24q11: STR_SLICE for range-indexed string slicing)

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
# Lines:      2219
