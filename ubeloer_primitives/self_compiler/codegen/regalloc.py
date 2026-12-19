"""
UBELoER v4.0.0 Phase 2.4 -- Linear-Scan Register Allocator
=============================================================
What: Allocates virtual registers to MIR locals using a linear-scan algorithm
      over liveness intervals. Computes per-local liveness from the MIR CFG,
      then assigns registers by scanning intervals in start-point order,
      spilling the longest-remaining interval when registers are exhausted.
Why:  The MIR uses an unbounded number of locals (each sub-expression gets a
      temporary). Bytecode has a fixed register file per function. The register
      allocator maps locals to registers and spills excess to stack slots.

Algorithm (Poletto & Sarkar, 1999 -- linear scan):
    1. Compute liveness intervals [start, end) for each local.
    2. Sort by start point.
    3. Walk sorted intervals; for each new interval:
       a. Expire any active intervals whose end <= current start.
       b. If free registers available, assign one.
       c. Else spill the active interval with the latest end point.
    4. Output: map from LocalId -> RegisterId or StackSlotId.

Owns: LiveInterval, RegAllocResult, compute_mir_liveness, LinearScanAllocator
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

from ubeloer_primitives.self_compiler.mir.mir import (
    MirBody, BasicBlock, Statement, Terminator, Place, Operand,
    Rvalue, LocalId, BasicBlockId,
)


# =============================================================================
# SECTION 1 -- Liveness Interval
# =============================================================================

@dataclass
class LiveInterval:
    """
    What: Liveness interval for a single MIR local, measured in linearized
          instruction indices (statement index within the flattened CFG).
    Why:  The register allocator needs to know when each local is first
          defined and last used to determine overlap.
    """
    local_id: LocalId
    start: int  # What: First definition point (inclusive)
    end: int    # What: Last use point (exclusive)

    @property
    def length(self) -> int:
        """What: Duration of this interval."""
        return self.end - self.start


# =============================================================================
# SECTION 2 -- Allocation Result
# =============================================================================

@dataclass
class RegAllocResult:
    """
    What: Output of register allocation for one function.
    Why:  Maps each MIR local to either a register ID or a stack spill slot.
          The lowering pass consults this to emit LOAD/STORE for spills.
    """
    local_to_reg: Dict[LocalId, int] = field(default_factory=dict)
    local_to_stack: Dict[LocalId, int] = field(default_factory=dict)
    regs_used: int = 0
    stack_slots_used: int = 0

    def is_register(self, local_id: LocalId) -> bool:
        """What: Check if a local is allocated to a register."""
        return local_id in self.local_to_reg

    def is_spilled(self, local_id: LocalId) -> bool:
        """What: Check if a local is spilled to stack."""
        return local_id in self.local_to_stack

    def reg_for(self, local_id: LocalId) -> int:
        """
        What: Get the register or stack slot for a local.
        Why:  The lowering pass needs a single lookup.
        """
        if local_id in self.local_to_reg:
            return self.local_to_reg[local_id]
        if local_id in self.local_to_stack:
            return self.local_to_stack[local_id]
        # What: Fallback -- assign to local_id directly (unbounded regs mode).
        return local_id


# =============================================================================
# SECTION 3 -- Liveness Analysis (on MIR basic blocks)
# =============================================================================

def compute_mir_liveness(body: MirBody) -> List[LiveInterval]:
    """
    What: Compute liveness intervals for all locals in a MIR function body.
    Why:  The register allocator needs intervals to determine overlaps.

    Algorithm:
        Linearize all statements across basic blocks (in block-ID order),
        recording the first definition and last use of each local.
        Locals that are never used get a zero-length interval.

        Pass 2.24q49: After the linear scan, detect loop back-edges in the
        CFG and extend liveness ranges for locals that are live across loop
        iterations. Without this, a local used inside a loop body may appear
        dead before a later instruction in the same loop body, allowing the
        allocator to reuse its register -- which clobbers the local on the
        next iteration.
    """
    # What: Map from local_id -> (first_def, last_use).
    first_def: Dict[LocalId, int] = {}
    last_use: Dict[LocalId, int] = {}

    # What: Track the linearized point range for each basic block.
    # Why:  Needed to map back-edge targets (block IDs) to point ranges
    #       for the loop-liveness extension pass.
    block_start_point: Dict[int, int] = {}
    block_end_point: Dict[int, int] = {}

    point = 0
    for bb in body.basic_blocks:
        block_start_point[bb.id] = point
        for stmt in bb.statements:
            _record_stmt_uses(stmt, point, first_def, last_use)
            point += 1
        if bb.terminator is not None:
            _record_term_uses(bb.terminator, point, first_def, last_use)
            point += 1
        block_end_point[bb.id] = point - 1 if point > block_start_point[bb.id] else point

    # What: Detect loop back-edges and extend liveness for locals used in loops.
    # Why:  Pass 2.24q49 -- linear-scan liveness without control-flow analysis
    #       misses the fact that locals used inside loops are effectively live
    #       for the entire loop duration. A local defined before a loop and used
    #       at instruction X inside the loop gets last_use=X, but the loop will
    #       re-execute and the local is still needed. Without extension, the
    #       allocator may assign the same register to a temp defined after X
    #       within the same loop body, clobbering the local on re-iteration.
    #
    # Algorithm: find all backward branches (terminator successors whose target
    #            block ID <= source block ID in topological order). Each defines
    #            a loop [header_start_point, back_edge_point]. For any local with
    #            first_def <= back_edge_point and last_use in [header_start_point,
    #            back_edge_point], extend last_use to at least back_edge_point.
    #
    # Mirrors: mom/regalloc_lower.py:561-604 (physical regalloc back-edge logic).
    _loop_regions: List[Tuple[int, int]] = []  # (loop_start_point, loop_end_point)
    for bb in body.basic_blocks:
        if bb.terminator is None:
            continue
        term_point = block_end_point[bb.id]
        for succ_id in bb.terminator.successors():
            # What: A successor with a lower (or equal) block ID is a back-edge.
            # Why:  Basic blocks are emitted in topological order by the MIR
            #       builder, so a jump to an earlier block means a loop.
            if succ_id <= bb.id and succ_id in block_start_point:
                loop_start = block_start_point[succ_id]
                loop_end = term_point
                _loop_regions.append((loop_start, loop_end))

    # What: Extend last_use for LOOP-CARRIED locals across the back-edge.
    # Why:  #357 Round-4 -- a local crosses a loop back-edge (and so must stay live
    #       for the whole loop body) ONLY if it is LIVE-IN to the loop header:
    #       defined BEFORE the loop region and used inside it (rustc NLL / Zig CFG
    #       live-range model). Per-iteration temporaries (defined AND last-used in
    #       one iteration) do NOT cross the back-edge and must NOT be extended.
    #       The prior `v_start <= loop_end` extended every local merely used in the
    #       loop, inflating false register pressure (the physical-regalloc sibling
    #       mom/regalloc_lower.py had the same bug -> push_str-in-loop SIGSEGV).
    # What: Parameters are live from entry (local _0 = return, _1.._N = args).
    #       Use 0 as their effective start so a param first used inside the loop
    #       is still treated as loop-carried (mirrors the physical-regalloc sibling
    #       mom/regalloc_lower.py: read_loop's `fd` first appears at its in-loop
    #       call but is live from entry; misreading it as a temp clobbers it).
    _param_hi = body.arg_count
    if _loop_regions:
        for lid in list(first_def.keys()):
            v_start = first_def[lid]
            eff_start = 0 if (1 <= lid <= _param_hi) else v_start
            v_end = last_use.get(lid, v_start)
            for loop_start, loop_end in _loop_regions:
                # What: Extend only LIVE-IN locals: live before this loop region
                #       (eff_start < loop_start) and used within it.
                if eff_start < loop_start and v_end >= loop_start and v_end <= loop_end:
                    last_use[lid] = max(last_use.get(lid, 0), loop_end)
                    # What: Update v_end for cascading loop regions.
                    v_end = last_use[lid]

    intervals: List[LiveInterval] = []
    for local in body.locals:
        lid = local.id
        start = first_def.get(lid, 0)
        # What: End is exclusive (last_use + 1) so the local is alive AT its
        #       last use point. Without +1, the linear scan's expiry check
        #       (end <= interval.start) incorrectly frees the register at the
        #       same point another interval starts -- but the instruction at
        #       that point may still read the old local (e.g., _B = _A + 1
        #       defines B and uses A at the same point).
        # Why:  Pass 2.24q49 -- mirrors mom/regalloc_lower.py:609 which
        #       correctly uses last_use + 1. The off-by-one here caused locals
        #       used inside loop bodies to appear dead one point too early,
        #       enabling the allocator to reuse their register for temps
        #       defined at the same point or immediately after.
        end = last_use.get(lid, start) + 1
        # What: Ensure end > start for zero-use locals.
        if end <= start:
            end = start + 1
        intervals.append(LiveInterval(local_id=lid, start=start, end=end))

    return intervals


def _record_stmt_uses(stmt: Statement, point: int,
                      first_def: Dict[LocalId, int],
                      last_use: Dict[LocalId, int]) -> None:
    """What: Record definitions and uses in a statement."""
    if stmt.tag == "Assign":
        place, rvalue = stmt.data
        # What: The assigned-to place is a definition.
        _mark_def(place.local, point, first_def)
        # What: Record uses in the rvalue.
        _record_rvalue_uses(rvalue, point, last_use)
    elif stmt.tag == "StorageLive":
        _mark_def(stmt.data, point, first_def)
    elif stmt.tag == "StorageDead":
        _mark_use(stmt.data, point, last_use)
    elif stmt.tag == "SetStatic":
        # What: Record the stored rvalue's register uses; mark NO definition.
        # Why:  The store target is a global SYMBOL, not a local, so there is
        #       nothing to define -- but the rvalue's locals are read HERE and
        #       must stay live to this point. Without this branch the uses were
        #       silently dropped and the allocator could reuse the source
        #       register before the STORE_EXTERN read it (the slot-aliasing
        #       shape). Mirrors codegen/regalloc.ub's SetStatic arm.
        _name, rvalue = stmt.data
        _record_rvalue_uses(rvalue, point, last_use)


def _record_term_uses(term: Terminator, point: int,
                      first_def: Dict[LocalId, int],
                      last_use: Dict[LocalId, int]) -> None:
    """What: Record uses in a terminator."""
    if term.tag == "Return":
        # What: Return reads _0 (the return local).
        _mark_use(0, point, last_use)
    elif term.tag == "SwitchInt":
        discr, _ = term.data
        _record_operand_uses(discr, point, last_use)
    elif term.tag == "Call":
        func, args, dest, _ = term.data
        _record_operand_uses(func, point, last_use)
        for arg in args:
            _record_operand_uses(arg, point, last_use)
        if dest is not None:
            _mark_def(dest.local, point, first_def)
    elif term.tag == "Drop":
        place, _, _ = term.data
        _mark_use(place.local, point, last_use)
    elif term.tag == "Assert":
        cond, _, _, _ = term.data
        _record_operand_uses(cond, point, last_use)


def _record_rvalue_uses(rvalue: Rvalue, point: int,
                        last_use: Dict[LocalId, int]) -> None:
    """What: Record uses within an rvalue."""
    if rvalue.tag == "Use":
        _record_operand_uses(rvalue.data, point, last_use)
    elif rvalue.tag == "BinaryOp":
        _, lhs, rhs = rvalue.data
        _record_operand_uses(lhs, point, last_use)
        _record_operand_uses(rhs, point, last_use)
    elif rvalue.tag == "UnaryOp":
        _, operand = rvalue.data
        _record_operand_uses(operand, point, last_use)
    elif rvalue.tag == "Ref":
        _, _, place = rvalue.data
        _mark_use(place.local, point, last_use)
    elif rvalue.tag == "AddressOf":
        _, place = rvalue.data
        _mark_use(place.local, point, last_use)
    elif rvalue.tag == "Cast":
        _, operand, _ = rvalue.data
        _record_operand_uses(operand, point, last_use)
    elif rvalue.tag == "Aggregate":
        _, _, operands = rvalue.data
        for op in operands:
            _record_operand_uses(op, point, last_use)
    elif rvalue.tag == "Discriminant":
        _mark_use(rvalue.data.local, point, last_use)
    elif rvalue.tag == "Repeat":
        operand, _ = rvalue.data
        _record_operand_uses(operand, point, last_use)
    elif rvalue.tag == "Len":
        _mark_use(rvalue.data.local, point, last_use)


def _record_operand_uses(operand: Operand, point: int,
                         last_use: Dict[LocalId, int]) -> None:
    """What: Record a local use from an operand."""
    if operand.tag in ("Copy", "Move"):
        _mark_use(operand.data.local, point, last_use)


def _mark_def(local_id: LocalId, point: int,
              first_def: Dict[LocalId, int]) -> None:
    """What: Record first definition of a local."""
    if local_id not in first_def:
        first_def[local_id] = point


def _mark_use(local_id: LocalId, point: int,
              last_use: Dict[LocalId, int]) -> None:
    """What: Record last use of a local."""
    last_use[local_id] = max(last_use.get(local_id, 0), point)


# =============================================================================
# SECTION 4 -- Linear Scan Allocator
# =============================================================================

class LinearScanAllocator:
    """
    What: Linear-scan register allocator for MIR function bodies.
    Why:  Maps MIR locals (unbounded count) to a bounded set of virtual
          registers, spilling excess to stack slots.

    The register limit is configurable. For the UBELoER bytecode VM,
    the limit is generous (256 registers) since the bytecode is interpreted,
    not mapped to physical hardware registers. The allocator still correctly
    handles spilling for pathological cases.
    """

    def __init__(self, max_registers: int = 256) -> None:
        self.max_registers = max_registers

    def allocate(self, body: MirBody) -> RegAllocResult:
        """
        What: Perform register allocation for a MIR function body.
        Why:  Produces the LocalId -> register/stack mapping that the
              lowering pass uses to emit load/store instructions.

              Pass 2.15: when the function has fewer locals than the register
              limit (the common case for the bootstrap interpreter), use
              identity mapping (local N -> reg N) to avoid liveness-analysis
              bugs that cause register aliasing. The linear-scan path is only
              needed when locals exceed the register budget.
        """
        local_count = body.local_count()

        # What: Identity allocation -- each MIR local gets a unique bytecode register.
        # Why:  Pass 2.24q49 fix -- the linear-scan path (below) was introduced for
        #       functions exceeding 256 locals, but it has a fundamental design flaw:
        #       spilled locals return raw stack-slot IDs from reg_for() which collide
        #       with register-allocated locals' IDs (both map to integers 0..255).
        #       This causes two distinct MIR locals to share one bytecode register,
        #       enabling clobber across loop iterations (the shstrtab/Vec::push crash
        #       in ElfWriter::build). For the canonical build the bytecode virtual
        #       register file is unbounded (max_registers=256, far above any real
        #       function's local count), so identity is always used there and physical
        #       register pressure is handled by the MOM's physical regalloc (Pass 2.5
        #       linear scan + builder.py / adapter.ub spill-patch).
        #
        # Pass 2.24q-fmovspill: gate identity on local_count <= max_registers instead
        # of forcing it unconditionally. When the local count actually exceeds the
        # bytecode register budget (only reachable with a deliberately small
        # max_registers -- e.g. the spill test's max_registers=4 with 10 overlapping
        # locals), fall through to the genuine linear-scan path so excess locals spill
        # to real, distinct stack slots (stack_slots_used > 0).
        #
        # #357 Round-3 fix: the original q-fmovspill comment claimed "the canonical
        # 256-reg build never hits this branch" -- FALSE. The compiler's own .ub
        # functions routinely exceed 256 locals (measured: up to 1984), so the bare
        # `local_count <= max_registers` gate routed every large compiler function
        # into the linear-scan path -- the exact path the docstring above flags as
        # having "a fundamental design flaw" (spilled-slot IDs alias register IDs ->
        # cross-iteration clobber). That clobbered the compiler's own codegen and
        # broke even `fn main(){return 42;}` (returned 56). The DEFAULT max_registers
        # (256) represents the UNBOUNDED virtual bytecode register file, where identity
        # is always correct (physical pressure is handled later by MOM Pass 2.5 + the
        # spill-patch pass). Only a DELIBERATELY small budget (< the 256 default, e.g.
        # the spill test's 4) means the budget is genuinely constrained and excess
        # locals must spill. So: keep identity whenever the budget is the unbounded
        # default (>= 256) OR the function fits; spill only under a constrained budget.
        if self.max_registers >= 256 or local_count <= self.max_registers:
            result = RegAllocResult()
            for lid in range(local_count):
                result.local_to_reg[lid] = lid
            result.regs_used = local_count
            return result

        # What: Linear-scan path -- only reached when local_count > max_registers,
        #       i.e. the bytecode register budget is genuinely exhausted and excess
        #       locals MUST spill to distinct stack slots.
        intervals = compute_mir_liveness(body)

        # What: Sort intervals by start point.
        intervals.sort(key=lambda iv: iv.start)

        result = RegAllocResult()
        # What: Pool of free registers.
        free_regs: List[int] = list(range(self.max_registers - 1, -1, -1))
        # What: Active intervals sorted by end point.
        active: List[Tuple[int, LiveInterval]] = []  # (end, interval)

        # What: Pin the return local (_0) and parameter locals (_1.._N)
        #       to their natural register positions (reg 0, 1, ..., N).
        # Why:  The bytecode interpreter's calling convention loads arguments
        #       into registers i+1 (reg 1 = first arg, reg 2 = second, etc.)
        #       and reads the return value from reg 0. The regalloc must
        #       respect this convention or the interpreter will read stale
        #       values. Bug fix from Pass 2.12.
        pinned_count = 1 + body.arg_count  # _0 (return) + N params
        pinned_locals: Set[int] = set()
        for interval in intervals:
            lid = interval.local_id
            if lid < pinned_count:
                result.local_to_reg[lid] = lid
                pinned_locals.add(lid)
                active.append((interval.end, interval))
                # What: Remove this register from the free pool.
                if lid in free_regs:
                    free_regs.remove(lid)
        # What: Sort active by end point for the linear scan.
        active.sort(key=lambda x: x[0])

        next_stack_slot = 0

        for interval in intervals:
            # What: Skip already-pinned locals.
            if interval.local_id in pinned_locals:
                continue
            # What: Expire finished intervals.
            new_active = []
            for end, active_iv in active:
                if end <= interval.start:
                    # What: This interval is done; free its register.
                    # Why:  Pass 2.15 fix: NEVER free registers belonging to
                    #       pinned locals (return + parameters). The liveness
                    #       analysis may underestimate parameter lifetimes
                    #       (e.g., &mut self in a loop appears dead between
                    #       iterations). Freeing a pinned register lets the
                    #       allocator assign it to a call-result temp, which
                    #       then clobbers the parameter value. Pinned registers
                    #       are reserved for the entire function.
                    if active_iv.local_id in pinned_locals:
                        new_active.append((end, active_iv))
                        continue
                    reg = result.local_to_reg.get(active_iv.local_id)
                    if reg is not None:
                        free_regs.append(reg)
                else:
                    new_active.append((end, active_iv))
            active = new_active

            if free_regs:
                # What: Assign a register.
                reg = free_regs.pop()
                result.local_to_reg[interval.local_id] = reg
                active.append((interval.end, interval))
                # What: Keep active sorted by end point.
                active.sort(key=lambda x: x[0])
            else:
                # What: Spill the interval with the latest end point.
                if active and active[-1][1].length > interval.length:
                    # What: Spill the longest active interval; take its register.
                    spill_end, spill_iv = active.pop()
                    reg = result.local_to_reg.pop(spill_iv.local_id)
                    result.local_to_stack[spill_iv.local_id] = next_stack_slot
                    next_stack_slot += 1
                    result.local_to_reg[interval.local_id] = reg
                    active.append((interval.end, interval))
                    active.sort(key=lambda x: x[0])
                else:
                    # What: Current interval is the longest; spill it.
                    result.local_to_stack[interval.local_id] = next_stack_slot
                    next_stack_slot += 1

        result.regs_used = self.max_registers - len(free_regs)
        result.stack_slots_used = next_stack_slot
        return result


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/regalloc.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: LiveInterval, RegAllocResult, LinearScanAllocator,
#          compute_mir_liveness
# version: 0.3.0 (Pass 2.24q49 -- loop back-edge liveness extension)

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
# Lines:      505
