"""
UBELoER v4.0.0 Phase 2.5 -- Test: Call Frame Materialization
===============================================================
What: Verifies prologue/epilogue emission preserves 16-byte alignment at
      call boundaries and correctly saves/restores callee-saved registers.
Why:  ABI violations cause crashes or silent corruption on real hardware.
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

from ubeloer_primitives.self_compiler.mom.frame import (
    FrameLayout, FrameEmitter,
)
from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, Operand,
    PhysReg, RegClass,
    RAX, RBX, RBP, RSP, R12, R13,
)


# =============================================================================
# SECTION 1 -- Frame Layout Tests
# =============================================================================

class TestFrameLayout:
    """What: Test frame size computation."""

    def test_empty_frame(self):
        """What: Zero locals and spills produces zero frame size."""
        layout = FrameLayout()
        assert layout.compute_frame_size() == 0

    def test_alignment_16(self):
        """What: Frame size is always a multiple of 16."""
        layout = FrameLayout(spill_slots=1, locals_size=0)
        size = layout.compute_frame_size()
        assert size % 16 == 0

    def test_locals_aligned(self):
        """What: Frame with locals is 16-byte aligned."""
        layout = FrameLayout(locals_size=24)
        size = layout.compute_frame_size()
        assert size % 16 == 0
        assert size >= 24

    def test_callee_saved_included(self):
        """What: Callee-saved registers are accounted for in frame size."""
        layout = FrameLayout(
            callee_saved=[RBX, R12, R13],
            locals_size=8,
        )
        size = layout.compute_frame_size()
        # What: 3 callee-saved * 8 + 8 locals = 32 bytes, aligned to 32.
        assert size >= 32
        assert size % 16 == 0

    def test_spills_plus_locals(self):
        """What: Spills + locals combined and aligned."""
        layout = FrameLayout(spill_slots=3, locals_size=16)
        size = layout.compute_frame_size()
        assert size >= 3 * 8 + 16
        assert size % 16 == 0


# =============================================================================
# SECTION 2 -- Prologue/Epilogue Tests
# =============================================================================

class TestFrameEmitter:
    """What: Test prologue and epilogue microop emission."""

    def test_prologue_starts_with_push_rbp(self):
        """What: Prologue always starts with push RBP."""
        emitter = FrameEmitter()
        layout = FrameLayout()
        layout.compute_frame_size()
        prologue = emitter.emit_prologue(layout)
        assert len(prologue) >= 2
        assert prologue[0].kind == MicroopKind.PUSH_R
        assert prologue[0].operands[0].value == RBP

    def test_prologue_establishes_frame_pointer(self):
        """What: Second instruction is mov RBP, RSP."""
        emitter = FrameEmitter()
        layout = FrameLayout()
        layout.compute_frame_size()
        prologue = emitter.emit_prologue(layout)
        assert prologue[1].kind == MicroopKind.MOV_R
        assert prologue[1].operands[0].value == RBP
        assert prologue[1].operands[1].value == RSP

    def test_prologue_allocates_frame(self):
        """What: Non-zero frame size emits sub RSP, frame_size."""
        emitter = FrameEmitter()
        layout = FrameLayout(locals_size=32)
        layout.compute_frame_size()
        prologue = emitter.emit_prologue(layout)
        # What: Should have push RBP, mov RBP RSP, sub RSP frame_size.
        assert len(prologue) >= 3
        assert prologue[2].kind == MicroopKind.SUB_R
        assert prologue[2].operands[0].value == RSP

    def test_prologue_saves_callee_saved(self):
        """What: Callee-saved registers are pushed in prologue."""
        emitter = FrameEmitter()
        layout = FrameLayout(callee_saved=[RBX, R12])
        layout.compute_frame_size()
        prologue = emitter.emit_prologue(layout)
        # What: q127 — prologue PUSH_R count is exactly 1 (just RBP). Callee-saved
        #       are now saved via STORE_LOCAL at bottom-of-frame slots, not pushes.
        # Why:  Old post-sub-rsp pushes consumed N*8 bytes beyond frame_size and
        #       broke 16B alignment for odd N — see frame.py q127 comment.
        pushes = [m for m in prologue if m.kind == MicroopKind.PUSH_R]
        assert len(pushes) == 1, "only RBP should be pushed; callee-saved use STORE_LOCAL"
        # What: 2 callee_saved → 2 STORE_LOCAL microops.
        stores = [m for m in prologue if m.kind == MicroopKind.STORE_LOCAL]
        assert len(stores) == 2

    def test_epilogue_restores_callee_saved(self):
        """What: q127 — callee-saved registers are restored via LOAD_LOCAL from
                  bottom-of-frame slots; only RBP is popped."""
        emitter = FrameEmitter()
        layout = FrameLayout(callee_saved=[RBX, R12])
        layout.compute_frame_size()
        epilogue = emitter.emit_epilogue(layout)
        pops = [m for m in epilogue if m.kind == MicroopKind.POP_R]
        assert len(pops) == 1, "only RBP should be popped; callee-saved use LOAD_LOCAL"
        assert pops[0].operands[0].value == RBP
        loads = [m for m in epilogue if m.kind == MicroopKind.LOAD_LOCAL]
        assert len(loads) == 2

    def test_epilogue_restores_rsp(self):
        """What: Epilogue restores RSP from RBP."""
        emitter = FrameEmitter()
        layout = FrameLayout(locals_size=16)
        layout.compute_frame_size()
        epilogue = emitter.emit_epilogue(layout)
        # What: Should contain mov RSP, RBP.
        mov_found = any(
            m.kind == MicroopKind.MOV_R
            and m.operands[0].value == RSP
            and m.operands[1].value == RBP
            for m in epilogue
        )
        assert mov_found

    def test_epilogue_ends_with_ret(self):
        """What: Epilogue ends with RET."""
        emitter = FrameEmitter()
        layout = FrameLayout()
        layout.compute_frame_size()
        epilogue = emitter.emit_epilogue(layout)
        assert epilogue[-1].kind == MicroopKind.RET

    def test_wrap_function_replaces_ret(self):
        """What: wrap_function replaces body RET with BR to epilogue."""
        emitter = FrameEmitter()
        layout = FrameLayout()
        layout.compute_frame_size()
        body = [
            Microop(MicroopKind.LOAD_IMM,
                    (Operand.reg(RAX), Operand.imm(42))),
            Microop(MicroopKind.RET, ()),
        ]
        wrapped = emitter.wrap_function(body, layout)
        # What: The body RET should become BR to epilogue.
        prologue_len = len(emitter.emit_prologue(layout))
        # What: Check that the instruction at prologue_len + 1 is BR, not RET.
        body_ret_idx = prologue_len + 1
        assert wrapped[body_ret_idx].kind == MicroopKind.BR

    def test_16_byte_alignment_invariant(self):
        """What: Frame size maintains 16-byte alignment for call boundaries."""
        for spills in range(0, 10):
            for locals_bytes in [0, 8, 16, 24, 32, 48, 64]:
                layout = FrameLayout(spill_slots=spills, locals_size=locals_bytes)
                size = layout.compute_frame_size()
                assert size % 16 == 0, (
                    f"Alignment violation: spills={spills}, locals={locals_bytes}, "
                    f"frame_size={size}")


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_frame.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
