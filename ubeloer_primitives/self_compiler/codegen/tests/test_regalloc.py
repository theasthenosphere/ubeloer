"""
UBELoER v4.0.0 Phase 2.4 -- Register Allocator Tests
=======================================================
What: Verifies liveness interval computation and register allocation
      correctness (no conflicts, spilling when needed).
Why:  Register allocation is the bridge between the unbounded MIR locals
      and the bounded bytecode register file.
"""

import sys
import os
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODEGEN_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_CODEGEN_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mir.mir import (
    MirBody, Statement, Terminator, Place, Operand, Rvalue, Const,
    Ty, IntTy, Mutability, BinOp as MirBinOp,
)
from ubeloer_primitives.self_compiler.codegen.regalloc import (
    LinearScanAllocator, RegAllocResult, compute_mir_liveness, LiveInterval,
)


def _make_three_local_body() -> MirBody:
    """What: Body with _0, _1, _2 -- _2 = _1 + _1; _0 = _2; return."""
    body = MirBody()
    body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="_return")
    body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="a")
    body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name="b")
    body.arg_count = 1

    bb = body.new_block()
    body.push_stmt(bb, Statement.assign(
        Place(local=2),
        Rvalue.binary_op(
            MirBinOp.ADD,
            Operand.copy(Place(local=1)),
            Operand.copy(Place(local=1)),
        ),
    ))
    body.push_stmt(bb, Statement.assign(
        Place(local=0),
        Rvalue.use(Operand.copy(Place(local=2))),
    ))
    body.set_terminator(bb, Terminator.return_())
    return body


class TestLiveness:
    """What: Verify liveness interval computation."""

    def test_intervals_for_three_locals(self):
        body = _make_three_local_body()
        intervals = compute_mir_liveness(body)
        assert len(intervals) == 3

    def test_interval_start_before_end(self):
        body = _make_three_local_body()
        intervals = compute_mir_liveness(body)
        for iv in intervals:
            assert iv.start < iv.end

    def test_return_local_has_interval(self):
        body = _make_three_local_body()
        intervals = compute_mir_liveness(body)
        return_iv = [iv for iv in intervals if iv.local_id == 0]
        assert len(return_iv) == 1


class TestLinearScanAllocator:
    """What: Verify register allocation produces valid mappings."""

    def test_all_locals_allocated(self):
        body = _make_three_local_body()
        alloc = LinearScanAllocator(max_registers=256)
        result = alloc.allocate(body)
        for local in body.locals:
            assert result.is_register(local.id) or result.is_spilled(local.id)

    def test_no_register_conflicts(self):
        body = _make_three_local_body()
        alloc = LinearScanAllocator(max_registers=256)
        result = alloc.allocate(body)
        intervals = compute_mir_liveness(body)

        # What: Check that no two overlapping intervals share a register.
        reg_locals = [(result.local_to_reg[iv.local_id], iv)
                      for iv in intervals
                      if iv.local_id in result.local_to_reg]
        for i, (r1, iv1) in enumerate(reg_locals):
            for r2, iv2 in reg_locals[i+1:]:
                if r1 == r2:
                    # What: Same register -- intervals must not overlap.
                    assert iv1.end <= iv2.start or iv2.end <= iv1.start, \
                        f"Register {r1} conflict: local {iv1.local_id} [{iv1.start},{iv1.end}) vs local {iv2.local_id} [{iv2.start},{iv2.end})"

    def test_spilling_with_few_registers(self):
        """What: Force spilling by creating overlapping liveness intervals."""
        body = MirBody()
        # What: 10 locals, all defined early and used together at the end.
        for i in range(10):
            body.new_local(Ty.mk_int(IntTy.I32), Mutability.IMMUT, name=f"l{i}")
        body.arg_count = 0

        bb = body.new_block()
        # What: Define locals 1-9 sequentially.
        for i in range(1, 10):
            body.push_stmt(bb, Statement.assign(
                Place(local=i),
                Rvalue.use(Operand.constant(Const.scalar(i, Ty.mk_int(IntTy.I32)))),
            ))
        # What: Use all locals together in a chain to force overlapping intervals.
        # _0 = _1 + _2 + _3 + ... + _9  (as sequential binary adds)
        body.push_stmt(bb, Statement.assign(
            Place(local=0),
            Rvalue.binary_op(MirBinOp.ADD,
                             Operand.copy(Place(local=1)),
                             Operand.copy(Place(local=2))),
        ))
        for i in range(3, 10):
            body.push_stmt(bb, Statement.assign(
                Place(local=0),
                Rvalue.binary_op(MirBinOp.ADD,
                                 Operand.copy(Place(local=0)),
                                 Operand.copy(Place(local=i))),
            ))
        body.set_terminator(bb, Terminator.return_())

        alloc = LinearScanAllocator(max_registers=4)
        result = alloc.allocate(body)
        # What: 10 locals with overlapping intervals and only 4 registers
        #       should require spilling.
        assert result.stack_slots_used > 0

    def test_reg_for_returns_valid(self):
        body = _make_three_local_body()
        alloc = LinearScanAllocator(max_registers=256)
        result = alloc.allocate(body)
        for local in body.locals:
            reg = result.reg_for(local.id)
            assert isinstance(reg, int)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_regalloc.py
# test_count: 7
# version: 0.1.0
