"""
UBELoER v4.0.0 Phase 2.5 -- MOM Adapter (Bytecode -> Microop Crate)
=====================================================================
What: Top-level adapter that orchestrates the full bytecode -> microop
      lowering pipeline. This is THE handoff contract from the self-compiler
      to GEODE.
Why:  Encapsulates the multi-step lowering: register allocation, opcode
      mapping, constant materialization, frame emission, and source map
      preservation into a single stable entry point.

Contract:
    lower_bytecode_to_microops(crate, target) -> Result[MicroopCrate, MomError]

    Stable across UBELoER bytecode versions. Target enum extensible.

Pipeline:
    1. For each module in the crate:
       a. Emit constants -> DataSegment + offset map
       b. For each function:
          i.   Physical register allocation (vreg -> phys)
          ii.  Opcode mapping (bytecode instr -> microop sequence)
          iii. Frame layout computation
          iv.  Prologue/epilogue emission
          v.   Source map recording
    2. Assemble MicroopCrate from all modules.

Owns: MomErrorKind, MomError, LoweringResult, lower_bytecode_to_microops
Depends on: __future__, dataclasses, enum, typing, sys, os, ubeloer_primitives, struct
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple, Union

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    BytecodeCrate, BytecodeModule, BytecodeFn, Instruction, Opcode,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, Operand, MicroopFn, MicroopModule, MicroopCrate,
    DataSegment, Relocation, Target, RegClass,
    CC_EQ, CC_NE, CC_LT, CC_GT, CC_LE, CC_GE, CC_UGT, CC_ULT, CC_UGE, CC_ULE,
)
from ubeloer_primitives.self_compiler.mom.opcode_to_microop import (
    OPCODE_MAP, OpcodeMapContext, map_instruction,
    _resolve_parallel_moves,
)
from ubeloer_primitives.self_compiler.mom.regalloc_lower import (
    PhysRegAllocator, PhysRegAllocResult,
)
from ubeloer_primitives.self_compiler.mom.const_emit import (
    ConstEmitter,
)
from ubeloer_primitives.self_compiler.mom.frame import (
    FrameEmitter, FrameLayout,
)
from ubeloer_primitives.self_compiler.mom.source_map import (
    MicroopSourceMap,
)


# =============================================================================
# SECTION 1 -- Error Types
# =============================================================================

class MomErrorKind(Enum):
    """What: Classification of MOM lowering errors."""
    UNSUPPORTED_OPCODE = "unsupported_opcode"
    REGISTER_PRESSURE_OVERFLOW = "register_pressure_overflow"
    INVALID_TARGET = "invalid_target"
    CONST_EMIT_FAILURE = "const_emit_failure"
    FRAME_LAYOUT_ERROR = "frame_layout_error"
    INTERNAL_ERROR = "internal_error"


@dataclass
class MomError(Exception):
    """
    What: Error during MOM lowering.
    Why:  Typed error with kind and context for diagnostics.
    """
    kind: MomErrorKind
    message: str
    context: str = ""  # What: Function/module name where error occurred.

    def __str__(self) -> str:
        ctx = f" in {self.context}" if self.context else ""
        return f"MomError({self.kind.value}{ctx}): {self.message}"


# =============================================================================
# SECTION 1b -- Spill Expansion
# =============================================================================

_WRITES_OP0 = frozenset({
    MicroopKind.MOV_R, MicroopKind.LOAD_R, MicroopKind.LOAD_IMM,
    MicroopKind.LOAD_BYTE_R, MicroopKind.LOAD_CONST_REF,
    MicroopKind.LOAD_EXTERN, MicroopKind.LOAD_LOCAL, MicroopKind.POP_R,
    MicroopKind.ADD_R, MicroopKind.SUB_R, MicroopKind.MUL_R,
    MicroopKind.DIV_R, MicroopKind.MOD_R,
    MicroopKind.AND_R, MicroopKind.OR_R, MicroopKind.XOR_R,
    MicroopKind.SHL_R, MicroopKind.SHR_R, MicroopKind.SAR_R,
    MicroopKind.NEG_R, MicroopKind.NOT_R, MicroopKind.INC_R,
    MicroopKind.DEC_R, MicroopKind.ALLOCA,
})

_READS_OP0 = frozenset({
    MicroopKind.ADD_R, MicroopKind.SUB_R, MicroopKind.MUL_R,
    MicroopKind.DIV_R, MicroopKind.MOD_R,
    MicroopKind.AND_R, MicroopKind.OR_R, MicroopKind.XOR_R,
    MicroopKind.SHL_R, MicroopKind.SHR_R, MicroopKind.SAR_R,
    MicroopKind.NEG_R, MicroopKind.NOT_R, MicroopKind.INC_R,
    MicroopKind.DEC_R,
    MicroopKind.CMP_R, MicroopKind.TEST_R,
    MicroopKind.PUSH_R, MicroopKind.CALL_INDIRECT,
})

from ubeloer_primitives.self_compiler.mom.microop import (
    R10 as _R10, R11 as _R11,
)


def _expand_spills(mops: list, locals_count: int, _enabled: bool = False) -> list:
    if not _enabled:
        return mops
    MK = MicroopKind
    expanded = []
    for mop in mops:
        stack_indices = []
        for i, op in enumerate(mop.operands):
            if op.tag == "reg" and hasattr(op.value, 'cls') and op.value.cls == RegClass.STACK:
                stack_indices.append(i)
        if not stack_indices:
            expanded.append(mop)
            continue
        scratch_regs = [_R11, _R10]
        new_ops = list(mop.operands)
        pre = []
        post = []
        for si, op_idx in enumerate(stack_indices):
            if si >= 2:
                break
            scratch = scratch_regs[si]
            slot = mop.operands[op_idx].value.idx
            frame_slot = locals_count + slot
            is_read = (op_idx == 0 and mop.kind in _READS_OP0) or (op_idx > 0)
            is_written = (op_idx == 0 and mop.kind in _WRITES_OP0)
            if is_read:
                pre.append(Microop(
                    MK.LOAD_LOCAL,
                    (Operand.reg(scratch), Operand.imm(frame_slot)),
                    comment=f"spill-reload s{slot}",
                ))
            new_ops[op_idx] = Operand.reg(scratch)
            if is_written:
                post.append(Microop(
                    MK.STORE_LOCAL,
                    (Operand.imm(frame_slot), Operand.reg(scratch)),
                    comment=f"spill-store s{slot}",
                ))
        expanded.extend(pre)
        expanded.append(Microop(mop.kind, tuple(new_ops), comment=mop.comment))
        expanded.extend(post)
    return expanded


# =============================================================================
# SECTION 2 -- Lowering Result
# =============================================================================

@dataclass
class LoweringResult:
    """
    What: Result of lowering a single function.
    Why:  Bundles the MicroopFn with its source map for the adapter.
    """
    fn: MicroopFn
    source_map: MicroopSourceMap


# =============================================================================
# SECTION 3 -- Module Lowering
# =============================================================================

def _infer_param_count(bc_fn: BytecodeFn) -> int:
    """
    What: FALLBACK -- Infer the number of function parameters from bytecode analysis.
    Why:  Pass 2.24q75 -- BytecodeFn now carries an explicit param_count field populated
          from MIR arg_count. This heuristic is retained ONLY as fallback for BytecodeFn
          instances that bypass MIR lowering (hand-built wrapper fns in self_compile.py,
          deserialized bytecode without the new field). For MIR-lowered functions, the
          caller uses bc_fn.param_count directly and never calls this function.

          WARNING: This heuristic is KNOWN UNRELIABLE for functions with complex call
          patterns. It returns max(read-before-written vreg indices), which inflates to
          34 for a 2-param function when CALL arg tuples contain high-indexed vregs.
          The structural fix (bc_fn.param_count from MIR) eliminates this failure mode
          for all MIR-lowered functions.

    Returns:
        Number of parameters (0 if the function takes no arguments).
    """
    from ubeloer_primitives.self_compiler.codegen.bytecode import Opcode

    # What: Track which vregs are written (defined) so far during the forward scan.
    written: set = set()
    # What: Track vregs that are read before being written (these are parameters).
    params: set = set()

    # What: Opcodes whose first operand is a destination (write).
    defining_opcodes = {
        Opcode.LOAD_MEM, Opcode.MOV, Opcode.ADD, Opcode.SUB,
        Opcode.MUL, Opcode.DIV, Opcode.MOD, Opcode.UDIV, Opcode.UMOD,
        Opcode.NEG, Opcode.INC,
        Opcode.DEC, Opcode.AND, Opcode.OR, Opcode.XOR, Opcode.NOT,
        Opcode.BIT_NOT,
        Opcode.SHL, Opcode.SHR, Opcode.SAR, Opcode.EQ, Opcode.NE,
        Opcode.GT, Opcode.LT, Opcode.GE, Opcode.LE, Opcode.POP,
        # What: BUG A2 -- unsigned ordering compares write operand 0 (the bool
        #       result), same shape as GT/LT. Must be in the defining set or the
        #       .ub denylist (which treats compare dest as a write by default)
        #       and this allowlist diverge -> param-count miscount.
        Opcode.UGT, Opcode.ULT, Opcode.UGE, Opcode.ULE,
        Opcode.ALLOC, Opcode.LEA_FIELD,
    }

    for instr in bc_fn.instructions:
        ops = instr.operands
        if not ops:
            continue

        # What: For CALL/CALL_INDIRECT instructions, operands are
        #       (fn_id_or_vreg, arg_tuple, dest_reg).
        #       arg_tuple vregs are reads; dest_reg is a write.
        #       For CALL_INDIRECT, first operand (vreg) is also a read.
        if instr.opcode in (Opcode.CALL, Opcode.CALL_INDIRECT) and len(ops) >= 3:
            # What: For CALL_INDIRECT, the first operand is a vreg (read).
            if instr.opcode == Opcode.CALL_INDIRECT:
                vreg = ops[0]
                if isinstance(vreg, int) and 0 < vreg < bc_fn.regs_count:
                    if vreg not in written:
                        params.add(vreg)
            # What: Second operand is a tuple of arg vregs (reads).
            if isinstance(ops[1], tuple):
                for arg_vreg in ops[1]:
                    if isinstance(arg_vreg, int) and 0 < arg_vreg < bc_fn.regs_count:
                        if arg_vreg not in written:
                            params.add(arg_vreg)
            # What: Third operand is dest vreg (write).
            if isinstance(ops[2], int) and 0 <= ops[2] < bc_fn.regs_count:
                written.add(ops[2])
            continue


        # What: LOAD (load constant) -- only writes dest, ops[1] is const_id.
        # Why:  Pass 2.23c1 fix -- LOAD operand[1] is a constant pool index,
        #       NOT a vreg reference. Treating it as a vreg read caused false
        #       param detection (e.g., LOAD(43, 1) falsely flagged vreg 1).
        if instr.opcode == Opcode.LOAD:
            if isinstance(ops[0], int) and 0 <= ops[0] < bc_fn.regs_count:
                written.add(ops[0])
            continue

        # What: Optimizer o1a -- SHL_IMM/SAR_IMM(reg, imm_count). operand 0 = reg
        #       (write, in place), operand 1 = a LITERAL count (NOT a vreg). Same
        #       shape as LOAD: mark ops[0] written, skip ops[1]. Mirrors the .ub
        #       infer_param_count is_shift_imm special-case.
        if instr.opcode in (Opcode.SHL_IMM, Opcode.SAR_IMM):
            if isinstance(ops[0], int) and 0 <= ops[0] < bc_fn.regs_count:
                written.add(ops[0])
            continue

        # What: Optimizer C2 -- ADD/SUB/AND/OR/XOR_IMM(dest, lhs, imm). ops[0] = dest
        #       (write), ops[1] = lhs (read = param if read-before-write), ops[2] = a
        #       LITERAL imm (NOT a vreg -- MUST be skipped, else a positive imm
        #       colliding with a vreg index fabricates a phantom param). Mirrors the
        #       .ub infer_param_count is_alu_imm special-case.
        if instr.opcode in (Opcode.ADD_IMM, Opcode.SUB_IMM, Opcode.AND_IMM,
                            Opcode.OR_IMM, Opcode.XOR_IMM):
            if len(ops) >= 2:
                if isinstance(ops[0], int) and 0 <= ops[0] < bc_fn.regs_count:
                    written.add(ops[0])
                lhs_v = ops[1]
                if isinstance(lhs_v, int) and 0 < lhs_v < bc_fn.regs_count:
                    if lhs_v not in written:
                        params.add(lhs_v)
            continue

        # What: Unconditional jumps -- operands are labels, not vregs.
        # Why:  Pass 2.23c1 fix -- JMP(label) was falling through to the
        #       generic handler which treated the label as a vreg read.
        if instr.opcode in (Opcode.JMP, Opcode.JG, Opcode.JL, Opcode.JGE, Opcode.JLE):
            continue

        # What: LEA_FIELD(dest, base, field_idx) -- field_idx is a literal.
        # Why:  Pass 2.24q3 -- ops[2] is a field index (0, 1, 2, ...) not a vreg.
        #       Must not be confused with a vreg read during param inference.
        if instr.opcode == Opcode.LEA_FIELD:
            if len(ops) >= 3:
                # What: ops[1] (base_reg) is the only read.
                base_vreg = ops[1]
                if isinstance(base_vreg, int) and 0 < base_vreg < bc_fn.regs_count:
                    if base_vreg not in written:
                        params.add(base_vreg)
                # What: ops[0] (dest) is a write.
                if isinstance(ops[0], int) and 0 <= ops[0] < bc_fn.regs_count:
                    written.add(ops[0])
            continue

        # What: For defining opcodes, first operand = dest (write), rest = source (reads).
        if instr.opcode in defining_opcodes:
            # What: Check source operands first (they are reads).
            for op in ops[1:]:
                if isinstance(op, int) and 0 < op < bc_fn.regs_count:
                    if op not in written:
                        params.add(op)
            # What: First operand = dest (write).
            if isinstance(ops[0], int) and 0 <= ops[0] < bc_fn.regs_count:
                written.add(ops[0])
            continue

        # What: For jump/branch opcodes, check condition registers (reads).
        if instr.opcode in (Opcode.JZ, Opcode.JNZ):
            if isinstance(ops[0], int) and 0 < ops[0] < bc_fn.regs_count:
                if ops[0] not in written:
                    params.add(ops[0])
            continue

        # What: CMP/TEST operands are all reads.
        if instr.opcode in (Opcode.CMP, Opcode.TEST):
            for op in ops:
                if isinstance(op, int) and 0 < op < bc_fn.regs_count:
                    if op not in written:
                        params.add(op)
            continue

        # What: RETURN operand is a read.
        if instr.opcode == Opcode.RETURN:
            if isinstance(ops[0], int) and 0 < ops[0] < bc_fn.regs_count:
                if ops[0] not in written:
                    params.add(ops[0])
            continue

        # What: STORE operands: (dest_slot, src_reg) or (base_reg, field, src_reg).
        if instr.opcode == Opcode.STORE:
            for op in ops:
                if isinstance(op, int) and 0 < op < bc_fn.regs_count:
                    if op not in written:
                        params.add(op)
            continue

        # What: For all other opcodes, treat all int operands as reads.
        for op in ops:
            if isinstance(op, int) and 0 < op < bc_fn.regs_count:
                if op not in written:
                    params.add(op)

    if not params:
        return 0

    # What: Parameter vregs must be contiguous starting at 1. The count is the
    #       highest vreg that is a parameter, IF all vregs 1..max are parameters.
    #       If there's a gap, fall back to the max (conservative).
    # Why:  Pass 2.24q74 returned the FULL count here, UNCLAMPED, so that stack-
    #       passed args 7+ would be loaded. That is correct for a TRUSTWORTHY
    #       count -- and this heuristic is not one. It returns max(vreg read
    #       before written) from a forward linear scan with NO loop awareness, so
    #       a vreg assigned at the bottom of a loop body and read at the top is
    #       counted as a parameter. Every loop-carried variable inflates it.
    #
    #       Unclamped, that fed `for arg_idx in range(6, param_count)` below and
    #       emitted stack-arg LOAD_R at [rbp+16+8k] for arguments that do not
    #       exist: a ZERO-parameter probe function inflated to ~674 and read 5.3
    #       KB of the CALLER's frame -- an out-of-bounds read that SIGSEGVs once
    #       the walk crosses an unmapped page (~28% with ASLR, 100% under
    #       `setarch -R`). See bootstrap/tests/mirror_diff/REPRO_large_frame_oob.md.
    #
    #       CLAMP TO 6 -- mirroring adapter.ub's infer_param_count, which has
    #       clamped all along (adapter.ub:1327). The clamp had simply never been
    #       ported here, making this a .py/.ub MIRROR DIVERGENCE: .ub emitted
    #       range(6,6) = no stack-arg loads while .py emitted hundreds. Because
    #       stage2 never emitted them, canon-vs-stage2 parity was structurally
    #       blind to it.
    #
    #       Pass 2.24q74's intent is PRESERVED where it matters: a POPULATED
    #       bc_fn.param_count still reaches the caller unclamped (see the
    #       `param_count > 0` branch), so genuine args 7+ are still loaded. Only
    #       the untrustworthy INFERRED path is bounded.
    #
    #       Trade-off, stated: an unpopulated BytecodeFn with >6 real params will
    #       not load args 7+. That is exactly what .ub has always done, so it is
    #       not a new risk -- but it IS the trade. The deeper fix is to stop
    #       conflating "absent" with "zero" (param_count: int = 0 is both the
    #       default and a zero-arg function's correct value), which needs a
    #       representation change across both producers and the serializer.
    max_param = max(params)
    if max_param > 6:
        return 6
    return max_param


# =============================================================================
# Optimizer o1b -- compare-branch fusion analysis (mirror of adapter.ub)
# =============================================================================

# What: cc for a fusible INTEGER comparison opcode, or -1 otherwise. Float
#       compares are excluded (they carry the PF/NaN guard).
_O1B_CMP_CC = {
    Opcode.EQ: CC_EQ, Opcode.NE: CC_NE,
    Opcode.GT: CC_GT, Opcode.LT: CC_LT, Opcode.GE: CC_GE, Opcode.LE: CC_LE,
    Opcode.UGT: CC_UGT, Opcode.ULT: CC_ULT, Opcode.UGE: CC_UGE, Opcode.ULE: CC_ULE,
}

# What: The NEGATED condition code (Jz = branch-on-false). Signedness preserved.
_O1B_NEGATE_CC = {
    CC_EQ: CC_NE, CC_NE: CC_EQ,
    CC_LT: CC_GE, CC_GE: CC_LT, CC_GT: CC_LE, CC_LE: CC_GT,
    CC_UGT: CC_ULE, CC_ULE: CC_UGT, CC_ULT: CC_UGE, CC_UGE: CC_ULT,
}


def _o1b_operand_is_nonvreg(op: Opcode, k: int) -> bool:
    """What: True iff operand position k of an instr with opcode `op` is CERTAINLY
    not a vreg (a literal / jump target / const-id / fn-id). Only definite non-vreg
    positions are listed so _o1b_reads_vreg never misses a genuine read. Mirror of
    adapter.ub o1b_operand_is_nonvreg (.py has no LOAD_CONST_REF opcode)."""
    if op == Opcode.LOAD:
        return k == 1                 # [dest, IMMEDIATE]
    if op == Opcode.JMP:
        return k == 0                 # [TARGET]
    if op == Opcode.JZ or op == Opcode.JNZ:
        return k == 1                 # [cond, TARGET]
    if op == Opcode.PANIC:
        return k == 0                 # [EXIT_CODE]
    if op == Opcode.SHL_IMM or op == Opcode.SAR_IMM:
        return k == 1                 # [reg, IMMEDIATE_COUNT]
    if op == Opcode.CALL:
        return k == 0 or k == 1       # [FN_ID, PLACEHOLDER, dest, args...]
    if op == Opcode.CALL_INDIRECT:
        return k == 1                 # [fnptr, PLACEHOLDER, dest, args...]
    return False


def _o1b_reads_vreg(instr: Instruction, v: int) -> bool:
    """What: Conservative 'does `instr` read vreg v as a source operand?'.
    A false positive only blocks a fusion (safe); never returns false for a
    genuine read. Mirror of adapter.ub o1b_reads_vreg."""
    for k, opv in enumerate(instr.operands):
        if opv == v and not _o1b_operand_is_nonvreg(instr.opcode, k):
            return True
    return False


def _o1b_compute_fusion(bc_fn: BytecodeFn):
    """What: Optimizer o1b -- per-instruction compare-branch fusion plan.
    Returns (fuse_cmp, fuse_br_cc), each len == len(instructions):
      fuse_cmp[i]  == 1  -> compare at i emits only CMP_R (bool fused away)
      fuse_br_cc[j] >= 0 -> fused cc for the Jz/Jnz at j (-1 = not fused)
    Fuses `Cmp dst,a,b` immediately followed by `Jz/Jnz dst,t` iff ALL hold:
      (1) fusible INTEGER compare AND dst != a,b (no self-read)
      (2) the branch is the very next instr and consumes dst
      (3) dst is single-use: read by no instruction but that branch
      (4) nothing jumps to the branch (flags always live at the branch).
    Conservative: any ambiguity -> not fused. Mirror of adapter.ub
    o1b_compute_fusion."""
    n = len(bc_fn.instructions)
    fuse_cmp = [0] * n
    fuse_br = [-1] * n
    if n < 2:
        return (fuse_cmp, fuse_br)

    # (4) precompute jump-target flags: JMP op0, JZ/JNZ op1.
    is_jump_target = [0] * n
    for ins in bc_fn.instructions:
        if ins.opcode == Opcode.JMP and len(ins.operands) >= 1:
            t = ins.operands[0]
            if 0 <= t < n:
                is_jump_target[t] = 1
        elif (ins.opcode == Opcode.JZ or ins.opcode == Opcode.JNZ) and len(ins.operands) >= 2:
            t = ins.operands[1]
            if 0 <= t < n:
                is_jump_target[t] = 1

    i = 0
    while i + 1 < n:
        ci = bc_fn.instructions[i]
        cc = _O1B_CMP_CC.get(ci.opcode, -1)
        if cc >= 0 and len(ci.operands) >= 3:
            dst, lhs, rhs = ci.operands[0], ci.operands[1], ci.operands[2]
            # (1) compare must not read its own result register.
            if dst != lhs and dst != rhs:
                bi = bc_fn.instructions[i + 1]
                is_jz = bi.opcode == Opcode.JZ
                is_jnz = bi.opcode == Opcode.JNZ
                # (2) next instr is the consuming branch.
                if (is_jz or is_jnz) and len(bi.operands) >= 2 and bi.operands[0] == dst:
                    # (4) the branch instruction is not a jump target.
                    if is_jump_target[i + 1] == 0:
                        # (3) dst read by no instruction other than the branch.
                        other_use = False
                        for j in range(n):
                            if j != i and j != (i + 1) and _o1b_reads_vreg(bc_fn.instructions[j], dst):
                                other_use = True
                                break
                        if not other_use:
                            fcc = cc if is_jnz else _O1B_NEGATE_CC.get(cc, -1)
                            if fcc >= 0:
                                fuse_cmp[i] = 1
                                fuse_br[i + 1] = fcc
        i += 1
    return (fuse_cmp, fuse_br)


def _lower_function(
    bc_fn: BytecodeFn,
    bc_module: BytecodeModule,
    const_offsets: dict,
    target: Target,
) -> LoweringResult:
    """
    What: Lower a single BytecodeFn to a MicroopFn.
    Why:  The per-function lowering pipeline: regalloc -> opcode map -> frame.
    """
    # What: Step 0 -- Get parameter count from BytecodeFn metadata, or infer.
    # Why:  Pass 2.24q75 structural fix -- BytecodeFn now carries param_count
    #       populated from MIR arg_count during codegen lowering. This is the
    #       canonical arity from the function signature. The _infer_param_count
    #       heuristic is retained as fallback for BytecodeFn instances that
    #       bypass MIR lowering (e.g., hand-built wrapper functions in
    #       self_compile.py, deserialized bytecode without the new field).
    #       The heuristic returned inflated counts (e.g., 34 for a 2-param fn)
    #       because high-indexed vregs from CALL arg tuples appeared as
    #       read-before-written, driving 28 spurious stack-arg LOAD_R emissions
    #       that clobbered R10 (holding src_path) before the function body ran.
    # What: gate on the KNOWN flag, not on `param_count > 0`.
    # Why:  ABSENT vs ZERO. `> 0` conflated "takes no arguments" with "nobody told
    #       me", so every genuinely NULLARY function fell through to the inference
    #       heuristic -- a forward linear scan with no loop awareness that
    #       over-reports arity. That is what emitted hundreds of stack-arg loads
    #       reading kilobytes above rbp in a function with no stack args at all.
    #       A zero-argument function now correctly loads ZERO arguments; the 6-arg
    #       clamp added alongside it bounds the damage where inference still runs.
    if bc_fn.param_count_known:
        param_count = bc_fn.param_count
    else:
        param_count = _infer_param_count(bc_fn)

    # What: Optimizer o1b -- compute the compare-branch fusion plan ONCE (depends
    #       only on the bytecode). Shared by the estimation and real passes so the
    #       per-instruction microop counts (and thus labels) stay identical.
    o1b_fuse_cmp, o1b_fuse_br = _o1b_compute_fusion(bc_fn)

    # What: Step 1 -- Physical register allocation.
    allocator = PhysRegAllocator(target)
    alloc_result = allocator.allocate(bc_fn.regs_count, bc_fn.instructions,
                                      param_count=param_count)

    # What: Step 2 -- Build label map (bytecode instr idx -> estimated microop idx).
    # First pass: estimate microop counts per instruction for label resolution.
    label_map = _estimate_label_map(bc_fn, alloc_result, const_offsets, target,
                                     param_count=param_count,
                                     bc_module=bc_module,
                                     o1b_fuse_cmp=o1b_fuse_cmp,
                                     o1b_fuse_br=o1b_fuse_br)

    # What: Build function name table from module.
    fn_names: dict = {}
    for idx, fn in enumerate(bc_module.functions):
        fn_names[idx] = fn.name

    # What: Map negative fn_ids to their actual symbol names from const table.
    # Why:  Pass 2.23b1 -- negative fn_ids come from two sources:
    #       (1) ExternFn declarations (extern_fn_counter: -1, -2, ...)
    #       (2) Unresolved calls (-(const_id + 1))
    #       Without this mapping, the encoder produces generic __fn_-N symbols
    #       that cannot be resolved against the real symbol definitions (e.g.,
    #       __ubeloer_syscall3 in syscall_stubs.o). By populating fn_names with
    #       the actual names, the encoder emits correct relocations that the
    #       linker can resolve against the proper .o files.
    from ubeloer_primitives.self_compiler.codegen.bytecode import ConstKind
    for const_idx, entry in enumerate(bc_module.consts):
        if entry.type_tag in ("fn_ref_unresolved", "fn_ref_extern") and entry.kind == ConstKind.STRING:
            neg_id = -(const_idx + 1)
            fn_names[neg_id] = entry.value

    # What: Step 3 -- Map each bytecode instruction to microops.
    body_microops: list = []
    source_map = MicroopSourceMap()
    current_mop_idx = 0

    # What: Step 3a -- Emit argument-receiving MOVs at function entry.
    # Why:  The bytecode interpreter passes arguments to virtual registers
    #       starting at vreg 1. The microop calling convention passes them
    #       in System V registers (RDI, RSI, RDX, RCX, R8, R9). We need
    #       to copy from the convention registers to the allocated phys regs.
    from ubeloer_primitives.self_compiler.mom.regalloc_lower import regfile_for_target
    regfile = regfile_for_target(target)
    sysv_arg_regs = regfile.int_arg_regs()

    # What: Emit arg-receiving MOVs using parallel-move resolution.
    # Why:  Pass 2.23b1d -- naive sequential arg-receiving MOVs have the same
    #       clobber bug as call-argument setup. If regalloc assigns vreg1(fd) to
    #       RSI, then `mov RSI, RDI` overwrites RSI before vreg2(buf) can be
    #       copied from RSI. Parallel-move resolution prevents this.
    from ubeloer_primitives.self_compiler.mom.microop import PhysReg
    from typing import List, Tuple
    arg_recv_moves: List[Tuple[PhysReg, PhysReg]] = []
    for arg_idx in range(min(6, param_count)):
        vreg = arg_idx + 1  # What: vreg 1 is first arg, vreg 2 is second, etc.
        if vreg >= bc_fn.regs_count:
            break
        dst = alloc_result.vreg_to_phys.get(vreg)
        if dst is None:
            continue
        src = sysv_arg_regs[arg_idx]
        arg_recv_moves.append((src, dst))

    # What: Resolve parallel moves to avoid source clobber at function entry.
    resolved_movs = _resolve_parallel_moves(arg_recv_moves)
    resolved_movs = _expand_spills(resolved_movs, bc_fn.locals_count)
    body_microops.extend(resolved_movs)
    current_mop_idx += len(resolved_movs)

    # What: Step 3a-2 -- Emit LOAD_R for stack-passed arguments (args 7+).
    # Why:  Pass 2.24q74 -- System V ABI passes args 7+ on the stack. After the
    #       callee prologue (push rbp; mov rbp, rsp), stack-passed args live at
    #       positive RBP offsets: [RBP+16] = arg7, [RBP+24] = arg8, etc.
    #       Before this fix, the callee never loaded stack args, leaving the
    #       local slot for arg7+ containing uninitialized stack residue (typically
    #       a code address from a prior call, treated as a Vec pointer -> SIGSEGV).
    #       Per System V ABI: [RBP+0] = saved RBP, [RBP+8] = return address,
    #       [RBP+16] = first stack-passed arg (arg_idx=6, 7th arg, 0-indexed).
    from ubeloer_primitives.self_compiler.mom.microop import Microop, MicroopKind, Operand, RBP as _RBP
    for arg_idx in range(6, param_count):
        vreg = arg_idx + 1  # What: vreg numbering: 1-indexed (vreg 1 = first arg)
        if vreg >= bc_fn.regs_count:
            break
        dst = alloc_result.vreg_to_phys.get(vreg)
        if dst is None:
            continue
        stack_offset = 16 + (arg_idx - 6) * 8
        _stack_arg_mops = _expand_spills([Microop(
            MicroopKind.LOAD_R,
            (Operand.reg(dst), Operand.mem(_RBP, stack_offset)),
            comment=f"load stack arg {arg_idx} from [rbp+{stack_offset}]",
        )], bc_fn.locals_count)
        body_microops.extend(_stack_arg_mops)
        current_mop_idx += len(_stack_arg_mops)

    # What: Second pass with resolved labels.
    for instr_idx, instr in enumerate(bc_fn.instructions):
        # What: Update label map with actual microop index.
        label_map[instr_idx] = current_mop_idx

        ctx = OpcodeMapContext(
            vreg_map=alloc_result.vreg_to_phys,
            const_offsets=const_offsets,
            label_map=label_map,
            fn_names=fn_names,
            current_microop_idx=current_mop_idx,
            fuse_cmp=o1b_fuse_cmp,
            fuse_br_cc=o1b_fuse_br,
            current_instr_idx=instr_idx,
        )

        mops = map_instruction(instr, ctx)
        mops = _expand_spills(mops, bc_fn.locals_count)
        for mop in mops:
            source_map.record(current_mop_idx, instr_idx)
            body_microops.append(mop)
            current_mop_idx += 1

    # What: Note -- _fixup_branch_targets is NOT called here.
    # Why:  The estimation pass produces a label_map that the mapping pass
    #       uses directly via ctx.label_map. Forward branch targets are
    #       already resolved to correct body-relative microop indices.
    #       Applying _fixup_branch_targets would double-resolve targets
    #       that happen to coincide with bytecode instruction indices.

    # What: Step 3b -- Substitute LOAD_CONST_REF for known integer constants.
    # Why:  The opcode mapper emits LOAD_CONST_REF for ALL bytecode LOAD
    #       instructions (const -> register). For integer/bool/unit constants,
    #       the data segment holds the raw value and the encoder would emit
    #       movabs + relocation to load the ADDRESS of that value -- not the
    #       value itself. We replace LOAD_CONST_REF with LOAD_IMM for integer
    #       constants so the encoder emits a direct mov reg, imm64 with no
    #       relocation. This fix is done here (adapter layer) rather than in
    #       the encoder because the adapter has access to the const table.
    from ubeloer_primitives.self_compiler.codegen.bytecode import ConstKind
    import struct as _struct

    # What: Build reverse map: data_offset -> (const_kind, const_value).
    _offset_to_const: dict = {}
    for const_id, data_off in const_offsets.items():
        if const_id < len(bc_module.consts):
            entry = bc_module.consts[const_id]
            if entry.kind in (ConstKind.INT, ConstKind.BOOL, ConstKind.UNIT):
                if entry.kind == ConstKind.INT:
                    # What: Clamp to signed 64-bit.
                    val = entry.value & 0xFFFFFFFFFFFFFFFF
                    if val >= 0x8000000000000000:
                        val -= 0x10000000000000000
                    _offset_to_const[data_off] = val
                elif entry.kind == ConstKind.BOOL:
                    _offset_to_const[data_off] = 1 if entry.value else 0
                elif entry.kind == ConstKind.UNIT:
                    _offset_to_const[data_off] = 0

    # What: Build reverse map for extern statics: data_offset -> symbol_name.
    # Why:  Pass 2.23a4 -- extern static references are stored as EXTERN_REF
    #       const entries. The opcode mapper emits LOAD_CONST_REF for them;
    #       we rewrite to LOAD_EXTERN with the symbol name so the encoder
    #       produces a RIP-relative load with a linker relocation.
    _offset_to_extern: dict = {}
    for const_id, data_off in const_offsets.items():
        if const_id < len(bc_module.consts):
            entry = bc_module.consts[const_id]
            if entry.kind == ConstKind.EXTERN_REF:
                _offset_to_extern[data_off] = entry.value  # symbol name

    # What: Closure Stage 0 -- build reverse map for fn-as-value consts:
    #       data_offset -> fn name. codegen lower_const tags a fn-as-value's
    #       ConstEntry "fnaddr" (kind String, value=fn name) and emits
    #       LOAD_CONST_REF; we rewrite it to LEA_SYM below so the encoder emits
    #       lea+PC32 against the fn symbol (the fn's real .text code address).
    _offset_to_fnaddr: dict = {}
    for const_id, data_off in const_offsets.items():
        if const_id < len(bc_module.consts):
            entry = bc_module.consts[const_id]
            if entry.kind == ConstKind.STRING and entry.type_tag == "fnaddr":
                _offset_to_fnaddr[data_off] = entry.value  # fn name

    for i, mop in enumerate(body_microops):
        if (mop.kind == MicroopKind.LOAD_CONST_REF
                and len(mop.operands) >= 2
                and mop.operands[1].tag == "data"):
            data_off = mop.operands[1].value
            # What: Closure Stage 0 -- fn-as-value rewrite (highest priority): a
            #       LOAD_CONST_REF of an "fnaddr" const becomes LEA_SYM(fn name).
            if data_off in _offset_to_fnaddr:
                fn_sym = _offset_to_fnaddr[data_off]
                body_microops[i] = Microop(
                    MicroopKind.LEA_SYM,
                    (mop.operands[0], Operand.sym_ref(fn_sym)),
                    comment=f"fn-as-value address: {fn_sym}",
                )
            # What: Check extern static substitution next (higher priority than int).
            elif data_off in _offset_to_extern:
                sym_name = _offset_to_extern[data_off]
                body_microops[i] = Microop(
                    MicroopKind.LOAD_EXTERN,
                    (mop.operands[0], Operand.sym_ref(sym_name)),
                    comment=f"extern-static load: {sym_name}",
                )
            elif data_off in _offset_to_const:
                val = _offset_to_const[data_off]
                body_microops[i] = Microop(
                    MicroopKind.LOAD_IMM,
                    (mop.operands[0], Operand.imm(val)),
                    comment=f"int-const subst: value {val} (was data@{data_off})",
                )
        # What: Pass 2.24q6 -- rewrite STORE_EXTERN placeholder to final form.
        # Why:  The opcode mapper emits STORE_EXTERN with a data-offset operand
        #       (same pattern as LOAD_CONST_REF). We resolve the data offset to
        #       the symbol name so the encoder can emit a RIP-relative store with
        #       a linker relocation.
        elif (mop.kind == MicroopKind.STORE_EXTERN
                and len(mop.operands) >= 2
                and mop.operands[0].tag == "data"):
            data_off = mop.operands[0].value
            if data_off in _offset_to_extern:
                sym_name = _offset_to_extern[data_off]
                body_microops[i] = Microop(
                    MicroopKind.STORE_EXTERN,
                    (Operand.sym_ref(sym_name), mop.operands[1]),
                    comment=f"extern-static store: {sym_name}",
                )

    # What: Step 4 -- Frame layout computation.
    layout = FrameLayout(
        spill_slots=alloc_result.spill_count,
        locals_size=bc_fn.locals_count * 8,
        callee_saved=sorted(alloc_result.callee_saved_used,
                            key=lambda r: r.idx),
    )
    layout.compute_frame_size()

    # What: Step 5 -- Wrap with prologue/epilogue (shift is now inside wrap).
    # Why:  wrap_function now handles BOTH the branch-target shift by
    #       prologue_len AND the RET->BR(epilogue) replacement in one pass.
    #       This eliminates the dependency on the separate _shift_branch_targets
    #       function, whose compiled enum-match for Br/BrIf was silently failing
    #       in the Stage-1 .ub compiled code, leaving branch targets unshifted.
    frame_emitter = FrameEmitter()
    prologue_len = len(frame_emitter.emit_prologue(layout))

    wrapped = frame_emitter.wrap_function(body_microops, layout)
    epilogue_start = prologue_len + len(body_microops)

    # What: Shift source map indices to account for prologue.
    shifted_map = MicroopSourceMap()
    for mop_idx in range(len(body_microops)):
        orig_instr = source_map._mop_to_instr.get(mop_idx)
        if orig_instr is not None:
            shifted_map.record(mop_idx + prologue_len, orig_instr)

    # What: Resolve the source map against the bytecode source map.
    shifted_map.resolve(bc_fn.source_map, file=bc_fn.name)

    # What: Build MicroopFn.
    mop_fn = MicroopFn(
        name=bc_fn.name,
        microops=wrapped,
        register_count=alloc_result.gprs_used + alloc_result.xmms_used,
        const_refs=list(const_offsets.values()),
        frame_size=layout.frame_size,
        locals_count=bc_fn.locals_count,
        prologue_len=prologue_len,
        epilogue_start=epilogue_start,
    )

    return LoweringResult(fn=mop_fn, source_map=shifted_map)


def _estimate_label_map(
    bc_fn: BytecodeFn,
    alloc_result: PhysRegAllocResult,
    const_offsets: dict,
    target: Target = Target.X86_64Linux,
    param_count: int = 0,
    bc_module: Optional[BytecodeModule] = None,
    o1b_fuse_cmp: Optional[List[int]] = None,
    o1b_fuse_br: Optional[List[int]] = None,
) -> dict:
    """
    What: Estimate the microop index for each bytecode instruction index.
    Why:  Branch targets need to be resolved before mapping. We do a fast
          estimation pass counting microops per instruction.
    """
    label_map: dict = {}

    # What: Account for argument-receiving MOVs at body start (parallel-move count).
    # Why:  Pass 2.23b1d -- must match the real pass's _resolve_parallel_moves output
    #       count exactly. Cycle-breaking adds extra scratch-save MOVs beyond the
    #       simple non-identity count. Running the resolver on the same inputs ensures
    #       estimation and real pass produce identical microop counts.
    from ubeloer_primitives.self_compiler.mom.regalloc_lower import regfile_for_target
    from ubeloer_primitives.self_compiler.mom.microop import PhysReg as _PhysReg
    regfile = regfile_for_target(target)
    sysv_arg_regs = regfile.int_arg_regs()
    _est_arg_moves = []
    for arg_idx in range(min(6, param_count)):
        vreg = arg_idx + 1
        if vreg >= bc_fn.regs_count:
            break
        dst = alloc_result.vreg_to_phys.get(vreg)
        if dst is not None:
            _est_arg_moves.append((sysv_arg_regs[arg_idx], dst))
    arg_mov_count = len(_expand_spills(
        _resolve_parallel_moves(_est_arg_moves), bc_fn.locals_count))

    # What: Count stack-arg LOAD_R microops for args 7+ at function entry.
    # Why:  Pass 2.24q74 -- the real pass emits LOAD_R for each stack-passed param.
    #       The estimation MUST count these or label_map entries shift by 1 per
    #       stack arg, corrupting forward branch targets.
    stack_arg_load_count = 0
    for arg_idx in range(6, param_count):
        vreg = arg_idx + 1
        if vreg >= bc_fn.regs_count:
            break
        dst = alloc_result.vreg_to_phys.get(vreg)
        if dst is not None:
            from ubeloer_primitives.self_compiler.mom.microop import RBP as _est_RBP
            _est_stack_offset = 16 + (arg_idx - 6) * 8
            _est_mops = _expand_spills([Microop(
                MicroopKind.LOAD_R,
                (Operand.reg(dst), Operand.mem(_est_RBP, _est_stack_offset)),
            )], bc_fn.locals_count)
            stack_arg_load_count += len(_est_mops)

    estimated_idx = arg_mov_count + stack_arg_load_count

    # What: Populate fn_names from bc_module so CALL_DIRECT estimation matches
    #       real-pass semantics. Without this, the Pass 2.22h tripwire assertion
    #       in _map_call fires for every CALL_DIRECT (fn_id not in empty dict),
    #       causing the except fallback to undercount microops by 1+ per call,
    #       which shifts all subsequent label_map entries and corrupts forward jumps.
    # Why:  Estimation MUST produce the same microop count as the real pass for
    #       each instruction, or label resolution yields wrong target indices.
    fn_names: dict = {}
    if bc_module is not None:
        for idx, fn in enumerate(bc_module.functions):
            fn_names[idx] = fn.name
        # What: Map negative fn_ids to actual symbol names (Pass 2.23b1).
        # Why:  Must match the real-pass fn_names population for consistent
        #       estimation. See the extended fn_names in _lower_function().
        from ubeloer_primitives.self_compiler.codegen.bytecode import ConstKind
        for const_idx, entry in enumerate(bc_module.consts):
            if entry.type_tag in ("fn_ref_unresolved", "fn_ref_extern") and entry.kind == ConstKind.STRING:
                neg_id = -(const_idx + 1)
                fn_names[neg_id] = entry.value

    # o1b: use the same fusion plan the real pass will use, so estimated per-instr
    #      microop counts match the real emission (a fused compare is 1 microop).
    ctx = OpcodeMapContext(
        vreg_map=alloc_result.vreg_to_phys,
        const_offsets=const_offsets,
        label_map={},
        fn_names=fn_names,
        current_microop_idx=0,
        fuse_cmp=o1b_fuse_cmp if o1b_fuse_cmp is not None else [],
        fuse_br_cc=o1b_fuse_br if o1b_fuse_br is not None else [],
    )

    for instr_idx, instr in enumerate(bc_fn.instructions):
        label_map[instr_idx] = estimated_idx
        ctx.current_microop_idx = estimated_idx
        ctx.current_instr_idx = instr_idx
        ctx.label_map = label_map
        try:
            mops = map_instruction(instr, ctx)
            mops = _expand_spills(mops, bc_fn.locals_count)
            estimated_idx += len(mops)
        except AssertionError:
            # What: Re-raise assertion errors (e.g., Pass 2.22h tripwire).
            # Why:  These indicate real bugs (codegen routing errors), NOT
            #       benign estimation failures. Silently swallowing them here
            #       was the root cause of the label-corruption bug (Pass 2.22h1b).
            raise
        except Exception:
            # What: Fallback estimate for genuinely non-critical estimation errors
            #       (e.g., missing label in forward-branch resolution during estimation).
            # HAZARD: This fallback undercounts if the real pass produces >1 microop.
            #         After fn_names fix, the only expected case is forward-branch
            #         label_map misses (which are benign: they resolve in pass 2).
            estimated_idx += 1

    return label_map


def _fixup_branch_targets(
    microops: list, label_map: dict,
) -> None:
    """
    What: Fix up branch targets in the microop stream using the final label map.
    Why:  Forward branches may reference instruction indices that weren't yet
          known during the initial mapping pass.
    """
    for i, mop in enumerate(microops):
        if mop.kind in (MicroopKind.BR, MicroopKind.BR_IF):
            for j, op in enumerate(mop.operands):
                if op.tag == "label":
                    # What: If the label value looks like a bytecode instruction
                    # index, resolve it to the microop index.
                    if op.value in label_map:
                        new_ops = list(mop.operands)
                        from ubeloer_primitives.self_compiler.mom.microop import Operand as MopOp
                        new_ops[j] = MopOp.label(label_map[op.value])
                        microops[i] = Microop(mop.kind, tuple(new_ops), mop.comment)


def _shift_branch_targets(
    microops: list, offset: int,
) -> None:
    """
    What: Shift ALL Label operands in EVERY microop by a fixed offset.
    Why:  When a prologue is prepended, all body-relative branch targets
          must shift up by prologue_len to remain correct. The prior code
          matched MicroopKind.BR / MicroopKind.BR_IF to find labels, but
          that enum-discriminant match FAILS in Stage-1 compiled .ub code.
          The fix: iterate ALL microops and shift ANY Label operand found,
          regardless of mop.kind. Only Br/BrIf carry Label operands, so
          this is semantically identical but sidesteps the failing enum match.
          Mirrors adapter.ub.
    """
    if offset == 0:
        return
    for i, mop in enumerate(microops):
        # What: Scan ALL operands for Label and shift by offset.
        # Why:  No kind-match needed; only Br/BrIf carry Labels.
        has_label = any(op.tag == "label" for op in mop.operands)
        if has_label:
            new_ops = list(mop.operands)
            for j, op in enumerate(new_ops):
                if op.tag == "label":
                    from ubeloer_primitives.self_compiler.mom.microop import Operand as MopOp
                    new_ops[j] = MopOp.label(op.value + offset)
            microops[i] = Microop(mop.kind, tuple(new_ops), mop.comment)


def _lower_module(
    bc_module: BytecodeModule,
    target: Target,
) -> Tuple[MicroopModule, List[MicroopSourceMap]]:
    """
    What: Lower an entire BytecodeModule to a MicroopModule.
    Why:  Orchestrates constant emission + per-function lowering.
    """
    # What: Step 1 -- Emit constants.
    emitter = ConstEmitter()
    data_segment, data_entries, const_offsets = emitter.emit(bc_module.consts)

    # What: Step 2 -- Lower each function.
    mop_fns: List[MicroopFn] = []
    source_maps: List[MicroopSourceMap] = []
    relocations: List[Relocation] = []

    for fn_idx, bc_fn in enumerate(bc_module.functions):
        if bc_fn.is_generic:
            continue  # What: Skip uninstantiated generic templates.

        result = _lower_function(bc_fn, bc_module, const_offsets, target)
        mop_fns.append(result.fn)
        source_maps.append(result.source_map)

        # What: Record relocations for CALL_DIRECT instructions.
        for mop_idx, mop in enumerate(result.fn.microops):
            if mop.kind == MicroopKind.CALL_DIRECT:
                for op in mop.operands:
                    if op.tag == "fn":
                        fn_name = ""
                        fn_id = op.value
                        if 0 <= fn_id < len(bc_module.functions):
                            fn_name = bc_module.functions[fn_id].name
                        relocations.append(Relocation(
                            microop_fn_idx=fn_idx,
                            microop_idx=mop_idx,
                            operand_idx=0,
                            target_fn_name=fn_name,
                            kind="fn_addr",
                        ))

    # What: Pass 2.24q6 -- collect same-file static mut symbols for .bss emission.
    # Why:  Same-file statics (registered with type_tag "static_mut") need defined
    #       .bss symbols in the output .o file. Without this, they'd be treated as
    #       undefined externals and the linker would error (or the self-linker would
    #       leave them unresolved, producing reads that return 0 and writes that no-op).
    from ubeloer_primitives.self_compiler.codegen.bytecode import ConstKind
    # NOTE the tag test is a PREFIX match, not `== "static_mut"`. codegen now
    # appends the initializer as "static_mut:<int>", so an equality test would
    # silently skip every static that HAS an initializer -- i.e. exactly the ones
    # this change exists to support -- and they would vanish from .bss entirely.
    # A bare "static_mut" still means "no initializer" and maps to 0.
    bss_syms: List[str] = []
    bss_inits: List[int] = []
    for entry in bc_module.consts:
        if entry.kind != ConstKind.EXTERN_REF:
            continue
        tag = entry.type_tag or ""
        if tag != "static_mut" and not tag.startswith("static_mut:"):
            continue
        init = 0
        if tag.startswith("static_mut:"):
            try:
                init = int(tag[len("static_mut:"):])
            except ValueError:
                init = 0
        if entry.value not in bss_syms:
            bss_syms.append(entry.value)
            # Index-aligned with bss_syms, pushed in the SAME branch so the two can
            # never drift; a skew would write one static's initializer into
            # another's slot, which is silent and total.
            bss_inits.append(init)
        elif init != 0:
            # Duplicate name carrying a real value: a non-zero initializer wins over
            # the zero default regardless of which entry was seen first.
            bss_inits[bss_syms.index(entry.value)] = init

    mop_module = MicroopModule(
        name=bc_module.name,
        functions=mop_fns,
        data_segment=data_segment,
        relocations=relocations,
        bss_symbols=bss_syms,
        bss_inits=bss_inits,
    )

    return mop_module, source_maps


# =============================================================================
# SECTION 4 -- Top-Level Adapter API
# =============================================================================

def lower_bytecode_to_microops(
    crate: BytecodeCrate,
    target: Target = Target.X86_64Linux,
) -> MicroopCrate:
    """
    What: Lower an entire BytecodeCrate to a MicroopCrate.
    Why:  THE handoff contract from self-compiler to GEODE. Stable across
          UBELoER bytecode versions. Raises MomError on failure.

    Args:
        crate: The compiled bytecode crate (output of Pass 2.4).
        target: Hardware target for microop materialization.

    Returns:
        A MicroopCrate ready for GEODE's microop materializer.

    Raises:
        MomError: On unsupported opcode, register pressure overflow, etc.
    """
    # What: Validate target.
    if target not in Target:
        raise MomError(
            MomErrorKind.INVALID_TARGET,
            f"Unknown target: {target}",
        )

    mop_modules: List[MicroopModule] = []

    for bc_module in crate.modules:
        try:
            mop_module, _ = _lower_module(bc_module, target)
            mop_modules.append(mop_module)
        except KeyError as e:
            raise MomError(
                MomErrorKind.UNSUPPORTED_OPCODE,
                str(e),
                context=bc_module.name,
            )
        except Exception as e:
            raise MomError(
                MomErrorKind.INTERNAL_ERROR,
                str(e),
                context=bc_module.name,
            )

    return MicroopCrate(
        name=crate.name,
        modules=mop_modules,
        target=target,
        version=crate.version,
    )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/adapter.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: lower_bytecode_to_microops, MomError, MomErrorKind
# contract: BytecodeCrate + Target -> MicroopCrate
# version: 0.1.0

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
# Lines:      1117
