"""
UBELoER v4.0.0 Phase 2.17 -- REX Prefix Encoder
=================================================
What: Encodes the REX prefix byte (0x40-0x4F) for x86-64 instructions.
Why:  The REX prefix is required for:
      - 64-bit operand size (REX.W = 1)
      - Accessing extended registers R8-R15, XMM8-XMM15 (REX.R, REX.X, REX.B)
      - Certain byte-register encodings (SPL, BPL, SIL, DIL)
      Without REX, x86-64 defaults to 32-bit operand size for most instructions.

Reference: Intel SDM Vol. 2, Section 2.2.1 (REX Prefixes).

Owns: encode_rex, needs_rex, rex_for_reg_rm, rex_for_opext_rm, rex_for_plus_rd, rex_for_mem
Depends on: __future__, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import PhysReg
from ubeloer_primitives.self_compiler.emit.x86_64.modrm import reg_ext


# =============================================================================
# SECTION 1 -- REX Byte Encoder
# =============================================================================

def encode_rex(w: bool, r: bool, x: bool, b: bool) -> int:
    """
    What: Produce the REX prefix byte from the four bit fields.
    Why:  REX byte layout is: 0100 W R X B (bits 7-0).
          W = 64-bit operand size override.
          R = extension of ModR/M reg field (to access R8-R15).
          X = extension of SIB index field.
          B = extension of ModR/M r/m field or opcode reg field.

    Returns: Integer 0x40-0x4F. The caller emits this as one byte before
             the opcode.
    """
    return (0x40
            | (int(w) << 3)
            | (int(r) << 2)
            | (int(x) << 1)
            | int(b))


# =============================================================================
# SECTION 2 -- REX Necessity Check
# =============================================================================

def needs_rex(w: bool = False,
              reg: PhysReg | None = None,
              rm: PhysReg | None = None,
              index: PhysReg | None = None) -> bool:
    """
    What: Determine whether a REX prefix is needed for a given instruction.
    Why:  REX is mandatory when W=1 (64-bit operand size) or when any operand
          uses an extended register (index >= 8). Emitting an unnecessary REX
          wastes 1 byte but is not incorrect; omitting a required REX produces
          wrong code. We emit REX only when needed.

    Args:
        w:     True if 64-bit operand size is required.
        reg:   Register in ModR/M reg field (triggers REX.R).
        rm:    Register in ModR/M r/m field (triggers REX.B).
        index: Register in SIB index field (triggers REX.X).
    """
    if w:
        return True
    if reg is not None and reg_ext(reg):
        return True
    if rm is not None and reg_ext(rm):
        return True
    if index is not None and reg_ext(index):
        return True
    return False


# =============================================================================
# SECTION 3 -- Convenience Builders
# =============================================================================

def rex_for_reg_rm(w: bool, reg: PhysReg, rm: PhysReg) -> int:
    """
    What: Build the REX byte for a two-register instruction (reg, r/m).
    Why:  The most common pattern. REX.R extends the reg field, REX.B extends
          the r/m field. REX.X is 0 (no SIB index).
    """
    return encode_rex(
        w=w,
        r=reg_ext(reg),
        x=False,
        b=reg_ext(rm),
    )


def rex_for_opext_rm(w: bool, rm: PhysReg) -> int:
    """
    What: Build the REX byte for a single-operand instruction with opcode extension.
    Why:  Instructions like NEG, NOT, DIV use the reg field as an opcode extension
          (/digit). REX.R is unused; REX.B extends the r/m register.
    """
    return encode_rex(
        w=w,
        r=False,
        x=False,
        b=reg_ext(rm),
    )


def rex_for_plus_rd(w: bool, reg: PhysReg) -> int:
    """
    What: Build the REX byte for opcode+rd instructions (PUSH, POP, MOV imm).
    Why:  These instructions encode the register in the low 3 bits of the opcode
          byte itself. REX.B extends this field for R8-R15.
    """
    return encode_rex(
        w=w,
        r=False,
        x=False,
        b=reg_ext(reg),
    )


def rex_for_mem(w: bool, reg: PhysReg, base: PhysReg,
                index: PhysReg | None = None) -> int:
    """
    What: Build the REX byte for a register-memory instruction.
    Why:  REX.R extends the reg field, REX.B extends the base (r/m) field,
          REX.X extends the SIB index field if present.
    """
    return encode_rex(
        w=w,
        r=reg_ext(reg),
        x=(index is not None and reg_ext(index)),
        b=reg_ext(base),
    )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/rex.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# exports: encode_rex, needs_rex, rex_for_reg_rm, rex_for_opext_rm,
#          rex_for_plus_rd, rex_for_mem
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
# Lines:      156
