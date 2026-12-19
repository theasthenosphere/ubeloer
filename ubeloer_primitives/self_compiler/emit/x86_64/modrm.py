"""
UBELoER v4.0.0 Phase 2.17 -- ModR/M and SIB Byte Encoders
==========================================================
What: Encodes the ModR/M byte (mod + reg + r/m fields) and SIB byte
      (scale + index + base) used in x86-64 instruction encoding.
      Also provides the canonical PhysReg -> 3-bit register index mapping.
Why:  Nearly every x86-64 instruction that references registers or memory
      uses a ModR/M byte. The SIB byte extends memory addressing when the
      base register is RSP (index 4) or when scale-index-base addressing
      is needed. These are the lowest-level encoding primitives.

Reference: Intel SDM Vol. 2, Section 2.1 (Instruction Format),
           Table 2-1 (ModR/M byte) and Table 2-3 (SIB byte).

Owns: reg_index, reg_low3, reg_ext, encode_modrm, encode_sib, modrm_reg_direct, modrm_reg_opext, modrm_mem_disp0, modrm_mem_disp8, modrm_mem_disp32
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

from ubeloer_primitives.self_compiler.mom.microop import PhysReg, RegClass


# =============================================================================
# SECTION 1 -- Register Index Mapping
# =============================================================================

def reg_index(reg: PhysReg) -> int:
    """
    What: Map a PhysReg to its 3-bit register encoding (0-7) plus extension bit.
    Why:  x86-64 encodes registers as 3-bit fields in ModR/M and opcode bytes.
          Registers R8-R15 and XMM8-XMM15 require REX.B/REX.R prefix bits to
          extend the 3-bit field to 4 bits.

    Returns: Full 4-bit index (0-15). Caller extracts low 3 bits for ModR/M
             and uses bit 3 as the REX extension bit.
    """
    # What: GPR and XMM both use the same 0-15 indexing.
    if reg.cls in (RegClass.GPR, RegClass.XMM):
        return reg.idx
    # What: Stack slots are not real registers -- should not reach encoder.
    raise ValueError(f"Cannot encode non-register operand: {reg}")


def reg_low3(reg: PhysReg) -> int:
    """
    What: Extract the low 3 bits of a register index for ModR/M encoding.
    Why:  ModR/M reg and r/m fields are 3 bits wide. The 4th bit is encoded
          in the REX prefix.
    """
    return reg_index(reg) & 0x07


def reg_ext(reg: PhysReg) -> bool:
    """
    What: Check whether a register requires REX extension (index >= 8).
    Why:  R8-R15 and XMM8-XMM15 cannot be addressed by 3 bits alone.
    """
    return reg_index(reg) >= 8


# =============================================================================
# SECTION 2 -- ModR/M Byte Encoder
# =============================================================================

def encode_modrm(mod: int, reg: int, rm: int) -> int:
    """
    What: Pack mod (2 bits), reg (3 bits), and r/m (3 bits) into one byte.
    Why:  The ModR/M byte is the primary operand-encoding byte in x86-64.
          mod selects register/memory mode (0b11 = register-direct).
          reg identifies the register operand or opcode extension.
          r/m identifies the second operand or memory base.

    Args:
        mod: 2-bit addressing mode (0-3).
        reg: 3-bit register/opcode field (0-7, already masked to low 3).
        rm:  3-bit r/m field (0-7, already masked to low 3).

    Returns: Single byte (0x00-0xFF).
    """
    # What: Validate field widths to catch caller bugs early.
    assert 0 <= mod <= 3, f"mod must be 2 bits, got {mod}"
    assert 0 <= reg <= 7, f"reg must be 3 bits, got {reg}"
    assert 0 <= rm <= 7, f"rm must be 3 bits, got {rm}"
    return ((mod & 0x03) << 6) | ((reg & 0x07) << 3) | (rm & 0x07)


# =============================================================================
# SECTION 3 -- SIB Byte Encoder
# =============================================================================

def encode_sib(scale: int, index: int, base: int) -> int:
    """
    What: Pack scale (2 bits), index (3 bits), base (3 bits) into one byte.
    Why:  The SIB byte provides scale-index-base memory addressing:
          effective_address = base + (index * 2^scale) + displacement.
          Required when ModR/M r/m field is 0b100 (RSP encoding), or when
          using scaled-index addressing.

    Args:
        scale: 2-bit scale factor exponent (0=1x, 1=2x, 2=4x, 3=8x).
        index: 3-bit index register (0-7). Index=4 means "no index" (RSP).
        base:  3-bit base register (0-7). Base=5 with mod=0 means disp32-only.

    Returns: Single byte (0x00-0xFF).
    """
    assert 0 <= scale <= 3, f"scale must be 2 bits, got {scale}"
    assert 0 <= index <= 7, f"index must be 3 bits, got {index}"
    assert 0 <= base <= 7, f"base must be 3 bits, got {base}"
    return ((scale & 0x03) << 6) | ((index & 0x07) << 3) | (base & 0x07)


# =============================================================================
# SECTION 4 -- ModR/M Helper for Register-Direct Mode
# =============================================================================

def modrm_reg_direct(reg_operand: PhysReg, rm_operand: PhysReg) -> int:
    """
    What: Encode ModR/M for register-to-register (mod=0b11) addressing.
    Why:  The most common encoding in the microop layer -- two register operands,
          no memory access. mod=0b11 means both fields are register-direct.
    """
    return encode_modrm(0b11, reg_low3(reg_operand), reg_low3(rm_operand))


def modrm_reg_opext(opext: int, rm_operand: PhysReg) -> int:
    """
    What: Encode ModR/M for single-operand instructions with opcode extension.
    Why:  Instructions like NOT, NEG, INC, DEC, DIV encode the specific
          operation in the reg field (opcode extension /digit) while the
          r/m field holds the operand register.
    """
    return encode_modrm(0b11, opext & 0x07, reg_low3(rm_operand))


def modrm_mem_disp0(reg_operand: PhysReg, base: PhysReg) -> int:
    """
    What: Encode ModR/M for memory access [base] with no displacement (mod=0b00).
    Why:  Used for load/store with zero offset from base register.

    Note: If base is RBP (index 5), mod=0b00 encodes [RIP+disp32] instead.
          Use modrm_mem_disp8 with disp=0 for [RBP].
          If base is RSP (index 4), a SIB byte follows.
    """
    return encode_modrm(0b00, reg_low3(reg_operand), reg_low3(base))


def modrm_mem_disp8(reg_operand: PhysReg, base: PhysReg) -> int:
    """
    What: Encode ModR/M for memory access [base+disp8] (mod=0b01).
    Why:  Compact encoding when displacement fits in signed 8-bit.
    """
    return encode_modrm(0b01, reg_low3(reg_operand), reg_low3(base))


def modrm_mem_disp32(reg_operand: PhysReg, base: PhysReg) -> int:
    """
    What: Encode ModR/M for memory access [base+disp32] (mod=0b10).
    Why:  When displacement exceeds signed 8-bit range.
    """
    return encode_modrm(0b10, reg_low3(reg_operand), reg_low3(base))


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/modrm.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# exports: encode_modrm, encode_sib, reg_index, reg_low3, reg_ext,
#          modrm_reg_direct, modrm_reg_opext, modrm_mem_disp0,
#          modrm_mem_disp8, modrm_mem_disp32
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
# Lines:      182
