"""
UBELoER v4.0.0 Phase 2.5 -- Call Frame Materialization
=========================================================
What: Computes call frame layouts and emits prologue/epilogue microops for
      each MicroopFn. Handles stack frame allocation, callee-saved register
      preservation, and 16-byte alignment at call boundaries.
Why:  The System V AMD64 ABI requires:
      1. RSP aligned to 16 bytes at every CALL instruction
      2. Callee-saved registers (RBX, R12-R15, RBP) saved on function entry
      3. Stack frame allocated for local variables and spill slots
      4. Frame pointer (RBP) established for debugging

Frame layout (x86-64, growing downward):
    [higher addresses]
    +---------------------------+
    | caller's return address   | <- RSP on entry (before prologue)
    +---------------------------+
    | saved RBP                 | <- RBP after prologue
    +---------------------------+
    | callee-saved registers    |
    +---------------------------+
    | spill slots               |
    +---------------------------+
    | local variables           |
    +---------------------------+
    | alignment padding         | <- RSP after prologue (16-byte aligned)
    [lower addresses]

Owns: FrameLayout, FrameEmitter
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Set

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, Operand,
    PhysReg, RegClass,
    RAX, RBP, RSP,
)


# =============================================================================
# SECTION 1 -- Frame Layout
# =============================================================================

@dataclass
class FrameLayout:
    """
    What: Computed layout of a function's stack frame.
    Why:  The frame emitter needs to know exactly how much stack to allocate,
          where callee-saved registers go, and the frame pointer offset.

    Fields:
        spill_slots: Number of 8-byte spill slots for register pressure overflow
        locals_size: Total size of local variable area in bytes
        callee_saved: Ordered list of callee-saved registers to preserve
        frame_size: Total frame size in bytes (including alignment padding)
        alignment: Stack alignment requirement (16 bytes for System V ABI)
    """
    spill_slots: int = 0
    locals_size: int = 0
    callee_saved: List[PhysReg] = field(default_factory=list)
    frame_size: int = 0
    alignment: int = 16

    def compute_frame_size(self) -> int:
        """
        What: Compute total frame size with 16-byte alignment.
        Why:  RSP must be 16-byte aligned at every CALL. The frame includes:
              - callee-saved register slots (8 bytes each)
              - spill slots (8 bytes each)
              - local variable area
              All rounded up to the next 16-byte boundary.
        """
        # What: Saved RBP is implicit (PUSH RBP already adjusts RSP by 8).
        callee_save_size = len(self.callee_saved) * 8
        spill_size = self.spill_slots * 8
        raw_size = callee_save_size + spill_size + self.locals_size

        # What: Round up to 16-byte boundary.
        # The return address (8 bytes) + saved RBP (8 bytes) = 16 bytes already
        # on the stack. So we need frame_size such that
        # (16 + frame_size) % 16 == 0, i.e., frame_size % 16 == 0.
        self.frame_size = ((raw_size + 15) // 16) * 16
        if self.frame_size == 0:
            self.frame_size = 0  # What: Leaf function with no locals.
        return self.frame_size


# =============================================================================
# SECTION 2 -- Frame Emitter
# =============================================================================

class FrameEmitter:
    """
    What: Emits prologue and epilogue microops for a function.
    Why:  Every non-leaf function needs:
          - Prologue: save RBP, establish frame pointer, allocate stack,
            save callee-saved registers
          - Epilogue: restore callee-saved registers, tear down frame,
            restore RBP, return

    Usage:
        emitter = FrameEmitter()
        layout = FrameLayout(spill_slots=2, locals_size=24,
                             callee_saved=[RBX, R12])
        layout.compute_frame_size()
        prologue = emitter.emit_prologue(layout)
        epilogue = emitter.emit_epilogue(layout)
    """

    def emit_prologue(self, layout: FrameLayout) -> List[Microop]:
        """
        What: Emit function prologue microops.
        Why:  Establishes the stack frame per System V ABI.

        Sequence (q127 — Class B3 fix):
            1. push RBP                      ; save old frame pointer
            2. mov RBP, RSP                  ; establish new frame pointer
            3. sub RSP, frame_size           ; allocate stack space (frame_size
                                               INCLUDES room for callee-saved)
            4. mov [RBP - frame_size + i*8], callee_saved[i]
                                             ; save callee-saved to bottom-of-frame
                                               slots (NOT push-after-sub — that
                                               would corrupt alignment for odd N
                                               and waste reserved space inside frame)
        """
        prologue: List[Microop] = []

        # What: Save the old frame pointer.
        prologue.append(Microop(
            MicroopKind.PUSH_R,
            (Operand.reg(RBP),),
            comment="prologue: save old RBP",
        ))

        # What: Establish new frame pointer.
        prologue.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(RBP), Operand.reg(RSP)),
            comment="prologue: RBP = RSP",
        ))

        # What: Allocate stack space (if needed). frame_size already includes
        #       the callee_save_size area (see FrameLayout.compute_frame_size).
        if layout.frame_size > 0:
            prologue.append(Microop(
                MicroopKind.SUB_R,
                (Operand.reg(RSP), Operand.imm(layout.frame_size)),
                comment=f"prologue: alloc {layout.frame_size}B frame",
            ))

        # What: q127 Class B3 — save callee-saved at bottom-of-frame slots.
        # Why:  Old code emitted PUSH_R after the sub-rsp, consuming N*8 extra
        #       bytes beyond frame_size and breaking 16-byte alignment for odd
        #       N. New approach: callee_saved[i] lives in slot
        #       `frame_size_in_slots - 1 - i`, which maps to disp
        #       `-frame_size + i*8` (bottom-of-frame, no overlap with the
        #       top-of-frame spill area).
        if layout.frame_size > 0 and layout.callee_saved:
            frame_size_in_slots = layout.frame_size // 8
            for i, reg in enumerate(layout.callee_saved):
                slot = frame_size_in_slots - 1 - i
                prologue.append(Microop(
                    MicroopKind.STORE_LOCAL,
                    (Operand.imm(slot), Operand.reg(reg)),
                    comment=f"prologue: save {reg} at bottom slot {slot}",
                ))

        return prologue

    def emit_epilogue(self, layout: FrameLayout) -> List[Microop]:
        """
        What: Emit function epilogue microops.
        Why:  Tears down the stack frame and returns to caller.

        Sequence (q127 — Class B3 fix):
            1. mov callee_saved[i], [RBP - frame_size + i*8]
                                            ; restore callee-saved from bottom slots
            2. mov RSP, RBP                 ; tear down frame
            3. pop RBP                      ; restore old frame pointer
            4. ret                          ; return to caller
        """
        epilogue: List[Microop] = []

        # What: q127 — restore callee-saved from bottom-of-frame slots (reverse
        #       order to mirror prologue ordering convention).
        if layout.frame_size > 0 and layout.callee_saved:
            frame_size_in_slots = layout.frame_size // 8
            for i, reg in enumerate(reversed(layout.callee_saved)):
                # What: Reverse-order index — restore in reverse of save order.
                orig_i = len(layout.callee_saved) - 1 - i
                slot = frame_size_in_slots - 1 - orig_i
                epilogue.append(Microop(
                    MicroopKind.LOAD_LOCAL,
                    (Operand.reg(reg), Operand.imm(slot)),
                    comment=f"epilogue: restore {reg} from bottom slot {slot}",
                ))

        # What: Tear down the stack frame.
        epilogue.append(Microop(
            MicroopKind.MOV_R,
            (Operand.reg(RSP), Operand.reg(RBP)),
            comment="epilogue: RSP = RBP",
        ))

        # What: Restore old frame pointer.
        epilogue.append(Microop(
            MicroopKind.POP_R,
            (Operand.reg(RBP),),
            comment="epilogue: restore RBP",
        ))

        # What: Return.
        epilogue.append(Microop(
            MicroopKind.RET,
            (),
            comment="epilogue: ret",
        ))

        return epilogue

    def wrap_function(
        self,
        body_microops: List[Microop],
        layout: FrameLayout,
    ) -> List[Microop]:
        """
        What: Wrap a function body with prologue and epilogue.
        Why:  Concatenates prologue + body + epilogue. Simultaneously shifts
              all branch label targets by prologue_len and replaces any RET
              in the body with a jump to the epilogue. Both transformations
              happen in a single pass to mirror the .ub implementation and
              ensure correctness regardless of whether a separate
              _shift_branch_targets call was applied beforehand.

        Returns the combined microop list.
        """
        prologue = self.emit_prologue(layout)
        epilogue = self.emit_epilogue(layout)

        prologue_len = len(prologue)
        body_len = len(body_microops)
        epilogue_start = prologue_len + body_len

        # What: Replace RET with BR(epilogue) AND shift Br/BrIf label
        #       targets by prologue_len, matching on MicroopKind (not
        #       MopOperand) to mirror frame.ub and avoid the MopOperand
        #       enum discriminant codegen bug in Stage-1 compiled code.
        # Why:  The body was compiled with body-relative indices (0-based).
        #       After prepending the prologue, all label targets must shift
        #       up by prologue_len. Matching on kind then positionally
        #       reconstructing the label operand avoids all MopOperand
        #       enum matching.
        #       Br: ops[0] = Label.
        #       BrIf: ops[0] = Label, ops[1] = Cond.
        adjusted_body: List[Microop] = []
        for mop in body_microops:
            if mop.kind == MicroopKind.RET:
                adjusted_body.append(Microop(
                    MicroopKind.BR,
                    (Operand.label(epilogue_start),),
                    comment="return -> epilogue",
                ))
            elif mop.kind == MicroopKind.BR:
                # What: Br has exactly one operand: Label(target).
                old_target = mop.operands[0].value
                adjusted_body.append(Microop(
                    MicroopKind.BR,
                    (Operand.label(old_target + prologue_len),),
                    comment=mop.comment,
                ))
            elif mop.kind == MicroopKind.BR_IF:
                # What: BrIf has ops[0]=Label(target), ops[1]=Cond(cc).
                old_target = mop.operands[0].value
                adjusted_body.append(Microop(
                    MicroopKind.BR_IF,
                    (Operand.label(old_target + prologue_len),
                     mop.operands[1]),
                    comment=mop.comment,
                ))
            else:
                adjusted_body.append(mop)

        result = prologue + adjusted_body + epilogue
        return result


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/frame.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: FrameLayout, FrameEmitter
# abi: System V AMD64 (16-byte alignment, callee-saved: RBX/R12-R15/RBP)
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
# Lines:      307
