"""
UBELoER v4.0.0 Phase 2.17 -- x86-64 Instruction Emitters
==========================================================
What: Per-instruction byte emitters for the x86-64 instruction set. Each
      function takes typed operands (PhysReg, immediates) and returns the
      exact machine code bytes for that instruction.
Why:  The encoder (encoder.py) dispatches on MicroopKind and calls one of
      these emitters to produce the .text bytes. Every emitter is independently
      testable against objdump.

Encoding conventions:
    - All integer operations default to 64-bit (REX.W = 1).
    - Register-to-register uses mod=0b11 (register-direct) ModR/M.
    - Memory operands use [base+disp8] or [base+disp32] as needed.
    - SIMD (float) operations use scalar double-precision (F2 0F prefix).

Reference: Intel SDM Vol. 2, opcode maps; https://www.felixcloutier.com/x86/

Owns: emit_mov_r_r, emit_mov_r_imm, emit_lea, emit_add_r_r, emit_sub_r_r, emit_mul_r_r, emit_div_r, emit_udiv_r, emit_xor_edx_edx, emit_neg_r, emit_inc_r, emit_dec_r, … (+49 more)
Depends on: __future__, struct, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import struct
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
from ubeloer_primitives.self_compiler.emit.x86_64.modrm import (
    encode_modrm, encode_sib, reg_low3, reg_ext,
    modrm_reg_direct, modrm_reg_opext,
)
from ubeloer_primitives.self_compiler.emit.x86_64.rex import (
    encode_rex, needs_rex, rex_for_reg_rm, rex_for_opext_rm,
    rex_for_plus_rd, rex_for_mem,
)


# =============================================================================
# SECTION 1 -- Internal Helpers
# =============================================================================

def _pack_i8(val: int) -> bytes:
    """What: Pack a signed 8-bit immediate. Why: disp8 and imm8 fields."""
    return struct.pack("<b", val)


def _pack_i32(val: int) -> bytes:
    """What: Pack a signed 32-bit immediate. Why: disp32 and rel32 fields."""
    return struct.pack("<i", val)


def _pack_u32(val: int) -> bytes:
    """What: Pack an unsigned 32-bit immediate. Why: imm32 fields."""
    return struct.pack("<I", val & 0xFFFFFFFF)


def _pack_i64(val: int) -> bytes:
    """What: Pack a signed 64-bit immediate. Why: movabs imm64."""
    return struct.pack("<q", val)


def _mem_encoding(reg: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: Encode the ModR/M (+ optional SIB + displacement) bytes for a
          memory operand [base + disp].
    Why:  Memory encoding has special cases:
          - RSP/R12 as base requires a SIB byte (base low3 = 4).
          - RBP/R13 with disp=0 requires disp8=0 (base low3 = 5 with mod=0
            means [RIP+disp32], not [RBP]).
          - Displacement size selects mod=0b00 (none), 0b01 (disp8), 0b10 (disp32).
    """
    base_lo = reg_low3(base)
    reg_lo = reg_low3(reg)

    # What: Determine displacement size and mod field.
    if disp == 0 and base_lo != 5:
        # What: No displacement needed (and base is not RBP/R13).
        mod = 0b00
        disp_bytes = b""
    elif -128 <= disp <= 127:
        # What: Fits in signed 8-bit displacement.
        mod = 0b01
        disp_bytes = _pack_i8(disp)
    else:
        # What: Requires 32-bit displacement.
        mod = 0b10
        disp_bytes = _pack_i32(disp)

    if base_lo == 4:
        # What: RSP/R12 as base -- must emit SIB byte.
        # Why:  r/m=0b100 signals "SIB follows". We use SIB with no index
        #       (index=4=RSP means "no index") and the actual base.
        modrm = encode_modrm(mod, reg_lo, 0b100)
        sib = encode_sib(0, 0b100, base_lo)  # What: scale=1, no index, base=RSP
        return bytes([modrm, sib]) + disp_bytes
    elif base_lo == 5 and disp == 0:
        # What: RBP/R13 with zero displacement -- encode as disp8=0.
        modrm = encode_modrm(0b01, reg_lo, base_lo)
        return bytes([modrm, 0x00])
    else:
        modrm = encode_modrm(mod, reg_lo, base_lo)
        return bytes([modrm]) + disp_bytes


# =============================================================================
# SECTION 2 -- Data Movement Instructions
# =============================================================================

def emit_mov_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: MOV dst, src (64-bit register-to-register move).
    Why:  Opcode 89 /r -- MOV r/m64, r64. REX.W for 64-bit.
          ModR/M: mod=11, reg=src, r/m=dst.
    Encoding: REX.W + 89 + ModR/M
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x89, modrm])


def emit_mov_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: MOV dst, imm64 (load 64-bit immediate into register).
    Why:  Opcode B8+rd -- MOV r64, imm64 (movabs). The register is encoded
          in the low 3 bits of the opcode byte; REX.B extends to R8-R15.
          This is the only x86-64 instruction that takes a full 64-bit immediate.
    Encoding: REX.W + (B8 + rd) + imm64

    Optimization: If the immediate fits in 32-bit unsigned, use the shorter
                  MOV r/m64, imm32 (sign-extended) form. But for correctness
                  and simplicity, we always emit the full 64-bit form.
    """
    # What: Check if we can use the shorter 32-bit sign-extended form.
    if 0 <= imm <= 0x7FFFFFFF:
        # What: MOV r/m64, imm32 (opcode C7 /0) -- sign-extends to 64 bits.
        rex = rex_for_opext_rm(w=True, rm=dst)
        modrm = modrm_reg_opext(0, dst)
        return bytes([rex, 0xC7, modrm]) + _pack_i32(imm)
    elif -0x80000000 <= imm <= -1:
        # What: Negative values that fit in 32 bits -- use sign-extended form.
        rex = rex_for_opext_rm(w=True, rm=dst)
        modrm = modrm_reg_opext(0, dst)
        return bytes([rex, 0xC7, modrm]) + _pack_i32(imm)
    else:
        # What: Full 64-bit immediate (movabs).
        rex = rex_for_plus_rd(w=True, reg=dst)
        opcode = 0xB8 + reg_low3(dst)
        return bytes([rex, opcode]) + _pack_i64(imm)


def emit_lea(dst: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: LEA dst, [base + disp] (load effective address).
    Why:  Opcode 8D /r. Computes address without dereferencing.
    Encoding: REX.W + 8D + ModR/M(+SIB+disp)
    """
    rex = rex_for_mem(w=True, reg=dst, base=base)
    mem = _mem_encoding(dst, base, disp)
    return bytes([rex, 0x8D]) + mem


# =============================================================================
# SECTION 3 -- Integer Arithmetic Instructions
# =============================================================================

def emit_add_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: ADD dst, src (64-bit register-register addition).
    Why:  Opcode 01 /r -- ADD r/m64, r64. dst += src.
    Encoding: REX.W + 01 + ModR/M(reg=src, r/m=dst)
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x01, modrm])


def emit_sub_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: SUB dst, src (64-bit register-register subtraction).
    Why:  Opcode 29 /r -- SUB r/m64, r64. dst -= src.
    Encoding: REX.W + 29 + ModR/M(reg=src, r/m=dst)
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x29, modrm])


def emit_mul_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: IMUL dst, src (64-bit signed multiply, two-operand form).
    Why:  Opcode 0F AF /r -- IMUL r64, r/m64. dst *= src.
          Two-operand IMUL stores result only in dst (no RDX:RAX).
    Encoding: REX.W + 0F AF + ModR/M(reg=dst, r/m=src)
    """
    rex = rex_for_reg_rm(w=True, reg=dst, rm=src)
    modrm = modrm_reg_direct(dst, src)
    return bytes([rex, 0x0F, 0xAF, modrm])


def emit_div_r(divisor: PhysReg) -> bytes:
    """
    What: IDIV divisor (signed divide RDX:RAX by divisor).
    Why:  Opcode F7 /7 -- IDIV r/m64. Quotient -> RAX, remainder -> RDX.
          The dividend is implicitly RDX:RAX (caller must set up).
    Encoding: REX.W + F7 + ModR/M(/7, divisor)
    """
    rex = rex_for_opext_rm(w=True, rm=divisor)
    modrm = modrm_reg_opext(7, divisor)
    return bytes([rex, 0xF7, modrm])


def emit_udiv_r(divisor: PhysReg) -> bytes:
    """
    What: DIV divisor (UNSIGNED divide RDX:RAX by divisor). BUG 0.1.
    Why:  Opcode F7 /6 -- DIV r/m64. Quotient -> RAX, remainder -> RDX. The
          dividend is implicitly RDX:RAX; for unsigned division RDX must be
          ZEROED (xor rdx,rdx) by the caller, NOT sign-extended via cqo.
    Encoding: REX.W + F7 + ModR/M(/6, divisor)
    """
    rex = rex_for_opext_rm(w=True, rm=divisor)
    modrm = modrm_reg_opext(6, divisor)
    return bytes([rex, 0xF7, modrm])


def emit_xor_edx_edx() -> bytes:
    """
    What: XOR EDX, EDX -- zero RDX in 2 bytes (writing EDX clears upper 32 bits).
    Why:  BUG 0.1 -- the unsigned-div RDX zeroing must be 2 bytes (31 D2) so the
          UDIV_R/UMOD_R encoding is the SAME LENGTH as signed DIV_R/MOD_R (cqo =
          2 bytes). A 3-byte `48 31 D2` shifted byte offsets in crate_to_elf_*
          and broke the encoder. Same length keeps the spill-byte layout stable.
    Encoding: 31 D2
    """
    return bytes([0x31, 0xD2])


def emit_neg_r(reg: PhysReg) -> bytes:
    """
    What: NEG reg (two's complement negate).
    Why:  Opcode F7 /3 -- NEG r/m64.
    Encoding: REX.W + F7 + ModR/M(/3, reg)
    """
    rex = rex_for_opext_rm(w=True, rm=reg)
    modrm = modrm_reg_opext(3, reg)
    return bytes([rex, 0xF7, modrm])


def emit_inc_r(reg: PhysReg) -> bytes:
    """
    What: INC reg (increment by 1).
    Why:  Opcode FF /0 -- INC r/m64.
    Encoding: REX.W + FF + ModR/M(/0, reg)
    """
    rex = rex_for_opext_rm(w=True, rm=reg)
    modrm = modrm_reg_opext(0, reg)
    return bytes([rex, 0xFF, modrm])


def emit_dec_r(reg: PhysReg) -> bytes:
    """
    What: DEC reg (decrement by 1).
    Why:  Opcode FF /1 -- DEC r/m64.
    Encoding: REX.W + FF + ModR/M(/1, reg)
    """
    rex = rex_for_opext_rm(w=True, rm=reg)
    modrm = modrm_reg_opext(1, reg)
    return bytes([rex, 0xFF, modrm])


# =============================================================================
# SECTION 4 -- Bitwise Instructions
# =============================================================================

def emit_and_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: AND dst, src (bitwise AND).
    Why:  Opcode 21 /r -- AND r/m64, r64.
    Encoding: REX.W + 21 + ModR/M(reg=src, r/m=dst)
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x21, modrm])


def emit_or_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: OR dst, src (bitwise OR).
    Why:  Opcode 09 /r -- OR r/m64, r64.
    Encoding: REX.W + 09 + ModR/M(reg=src, r/m=dst)
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x09, modrm])


def emit_xor_r_r(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: XOR dst, src (bitwise XOR).
    Why:  Opcode 31 /r -- XOR r/m64, r64.
    Encoding: REX.W + 31 + ModR/M(reg=src, r/m=dst)
    """
    rex = rex_for_reg_rm(w=True, reg=src, rm=dst)
    modrm = modrm_reg_direct(src, dst)
    return bytes([rex, 0x31, modrm])


def emit_and_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: AND dst, imm32 (optimizer C2 -- bitwise AND with sign-extended immediate).
    Why:  Opcode 81 /4 id -- AND r/m64, imm32. The /4 ModRM extension selects AND.
    Encoding: REX.W + 81 + ModR/M(/4, dst) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(4, dst)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


def emit_or_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: OR dst, imm32 (optimizer C2 -- bitwise OR with sign-extended immediate).
    Why:  Opcode 81 /1 id -- OR r/m64, imm32. The /1 ModRM extension selects OR.
    Encoding: REX.W + 81 + ModR/M(/1, dst) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(1, dst)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


def emit_xor_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: XOR dst, imm32 (optimizer C2 -- bitwise XOR with sign-extended immediate).
    Why:  Opcode 81 /6 id -- XOR r/m64, imm32. The /6 ModRM extension selects XOR.
    Encoding: REX.W + 81 + ModR/M(/6, dst) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(6, dst)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


def emit_not_r(reg: PhysReg) -> bytes:
    """
    What: Logical NOT reg (boolean inversion: 0→1, 1→0).
    Why:  Pass 2.24q19: UBELoER's `!` operator is used exclusively on booleans
          in the self-compiler. The prior encoding (F7 /2, bitwise complement)
          turned `!false` (0) into 0xFFFFFFFFFFFFFFFF, breaking every `while !c`
          and `if !c` pattern in the compiled binary. Emit XOR r/m64, imm8=1
          (toggles bit 0) — correct for booleans stored as 0/1.
    Encoding: REX.W + 83 + ModR/M(/6, reg) + 0x01
    """
    rex = rex_for_opext_rm(w=True, rm=reg)
    modrm = modrm_reg_opext(6, reg)
    return bytes([rex, 0x83, modrm, 0x01])


def emit_bitnot_r(reg: PhysReg) -> bytes:
    """
    What: BITWISE complement (~reg, flips ALL bits). BUG 0.2 -- the true NOT for
          `!int` (emit_not_r is the BOOLEAN bit-0 toggle for `!bool`).
    Why:  Opcode F7 /2 -- NOT r/m64.
    Encoding: REX.W + F7 + ModR/M(/2, reg)
    """
    rex = rex_for_opext_rm(w=True, rm=reg)
    modrm = modrm_reg_opext(2, reg)
    return bytes([rex, 0xF7, modrm])


def emit_shl_r_imm(dst: PhysReg, count: int) -> bytes:
    """
    What: SHL dst, imm8 (logical left shift by immediate).
    Why:  Opcode C1 /4 ib -- SHL r/m64, imm8.
    Encoding: REX.W + C1 + ModR/M(/4, dst) + imm8
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(4, dst)
    return bytes([rex, 0xC1, modrm, count & 0x3F])


def emit_shr_r_imm(dst: PhysReg, count: int) -> bytes:
    """
    What: SHR dst, imm8 (logical right shift by immediate).
    Why:  Opcode C1 /5 ib -- SHR r/m64, imm8.
    Encoding: REX.W + C1 + ModR/M(/5, dst) + imm8
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(5, dst)
    return bytes([rex, 0xC1, modrm, count & 0x3F])


def emit_sar_r_imm(dst: PhysReg, count: int) -> bytes:
    """
    What: SAR dst, imm8 (arithmetic right shift by immediate, sign-extending).
    Why:  Opcode C1 /7 ib -- SAR r/m64, imm8.
    Encoding: REX.W + C1 + ModR/M(/7, dst) + imm8
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(7, dst)
    return bytes([rex, 0xC1, modrm, count & 0x3F])


def emit_shl_r_cl(dst: PhysReg) -> bytes:
    """
    What: SHL dst, CL (logical left shift by CL register).
    Why:  Opcode D3 /4 -- SHL r/m64, CL. Used when shift count is in a register
          (the opcode_to_microop layer moves the count into RCX).
    Encoding: REX.W + D3 + ModR/M(/4, dst)
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(4, dst)
    return bytes([rex, 0xD3, modrm])


def emit_shr_r_cl(dst: PhysReg) -> bytes:
    """
    What: SHR dst, CL (logical right shift by CL register).
    Why:  Opcode D3 /5.
    Encoding: REX.W + D3 + ModR/M(/5, dst)
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(5, dst)
    return bytes([rex, 0xD3, modrm])


def emit_sar_r_cl(dst: PhysReg) -> bytes:
    """
    What: SAR dst, CL (arithmetic right shift by CL register).
    Why:  Opcode D3 /7.
    Encoding: REX.W + D3 + ModR/M(/7, dst)
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(7, dst)
    return bytes([rex, 0xD3, modrm])


# =============================================================================
# SECTION 5 -- Comparison and Test Instructions
# =============================================================================

def emit_cmp_r_r(lhs: PhysReg, rhs: PhysReg) -> bytes:
    """
    What: CMP lhs, rhs (compare, set flags: lhs - rhs discarded).
    Why:  Opcode 39 /r -- CMP r/m64, r64.
    Encoding: REX.W + 39 + ModR/M(reg=rhs, r/m=lhs)
    """
    rex = rex_for_reg_rm(w=True, reg=rhs, rm=lhs)
    modrm = modrm_reg_direct(rhs, lhs)
    return bytes([rex, 0x39, modrm])


def emit_cmp_r_imm(lhs: PhysReg, imm: int) -> bytes:
    """
    What: CMP lhs, imm32 (compare register with sign-extended immediate).
    Why:  Opcode 81 /7 id -- CMP r/m64, imm32.
    Encoding: REX.W + 81 + ModR/M(/7, lhs) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=lhs)
    modrm = modrm_reg_opext(7, lhs)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


def emit_test_r_r(lhs: PhysReg, rhs: PhysReg) -> bytes:
    """
    What: TEST lhs, rhs (bitwise AND test, set flags, result discarded).
    Why:  Opcode 85 /r -- TEST r/m64, r64.
    Encoding: REX.W + 85 + ModR/M(reg=rhs, r/m=lhs)
    """
    rex = rex_for_reg_rm(w=True, reg=rhs, rm=lhs)
    modrm = modrm_reg_direct(rhs, lhs)
    return bytes([rex, 0x85, modrm])


# =============================================================================
# SECTION 6 -- Branch and Control Flow Instructions
# =============================================================================

def emit_br(target_offset: int) -> bytes:
    """
    What: JMP rel32 (unconditional near jump).
    Why:  Opcode E9 cd -- JMP rel32. The displacement is relative to the
          instruction FOLLOWING the jump (IP after decoding the 5-byte jmp).
    Encoding: E9 + rel32
    """
    return bytes([0xE9]) + _pack_i32(target_offset)


# What: Condition code to x86-64 Jcc opcode byte mapping.
# Why:  The microop layer uses abstract CC_EQ..CC_NZ (0-7). x86-64 uses
#       specific opcode bytes: 0F 84 (JE), 0F 85 (JNE), etc.
#       This table maps microop condition codes to the second byte of the
#       two-byte Jcc opcode (0F 8x).
#
# Microop CC values (from microop.py):
#   CC_EQ=0, CC_NE=1, CC_LT=2, CC_GT=3, CC_LE=4, CC_GE=5, CC_Z=6, CC_NZ=7
#
# x86-64 Jcc second bytes (for near jump 0F 8x):
#   JE=84, JNE=85, JL=8C, JG=8F, JLE=8E, JGE=8D, JZ=84, JNZ=85

CC_TO_JCC: dict[int, int] = {
    0: 0x84,   # What: CC_EQ -> JE/JZ
    1: 0x85,   # What: CC_NE -> JNE/JNZ
    2: 0x8C,   # What: CC_LT -> JL (signed less)
    3: 0x8F,   # What: CC_GT -> JG (signed greater)
    4: 0x8E,   # What: CC_LE -> JLE (signed less-or-equal)
    5: 0x8D,   # What: CC_GE -> JGE (signed greater-or-equal)
    6: 0x84,   # What: CC_Z  -> JZ (same opcode as JE)
    7: 0x85,   # What: CC_NZ -> JNZ (same opcode as JNE)
    8: 0x87,   # What: CC_UGT -> JA  (unsigned above)        BUG A2
    9: 0x82,   # What: CC_ULT -> JB  (unsigned below)        BUG A2
    10: 0x83,  # What: CC_UGE -> JAE (unsigned above-equal)  BUG A2
    11: 0x86,  # What: CC_ULE -> JBE (unsigned below-equal)  BUG A2
    12: 0x8A,  # What: CC_P  -> JP  (jump if parity/unordered)  NaN bug
    13: 0x8B,  # What: CC_NP -> JNP (jump if not parity/ordered) NaN bug
}


def emit_br_if(cc: int, target_offset: int) -> bytes:
    """
    What: J<cc> rel32 (conditional near jump).
    Why:  Opcode 0F 8x cd -- Jcc rel32. Displacement is relative to the
          instruction FOLLOWING the 6-byte conditional jump.

    Args:
        cc: Microop condition code (CC_EQ=0 through CC_NZ=7).
        target_offset: Signed 32-bit displacement from end of this instruction.

    Encoding: 0F + cc_byte + rel32
    """
    cc_byte = CC_TO_JCC.get(cc)
    if cc_byte is None:
        raise ValueError(f"Unknown condition code: {cc}")
    return bytes([0x0F, cc_byte]) + _pack_i32(target_offset)


def emit_call_direct(target_offset: int) -> bytes:
    """
    What: CALL rel32 (direct near call).
    Why:  Opcode E8 cd. Pushes return address, jumps to target.
    Encoding: E8 + rel32
    """
    return bytes([0xE8]) + _pack_i32(target_offset)


def emit_call_indirect(reg: PhysReg) -> bytes:
    """
    What: CALL reg (indirect call through register).
    Why:  Opcode FF /2 -- CALL r/m64. Calls the address stored in reg.
          Note: No REX.W needed -- CALL r/m64 defaults to 64-bit in long mode.
          However, REX.B is needed if reg is R8-R15.
    Encoding: [REX] + FF + ModR/M(/2, reg)
    """
    modrm = modrm_reg_opext(2, reg)
    if reg_ext(reg):
        rex = rex_for_opext_rm(w=False, rm=reg)
        return bytes([rex, 0xFF, modrm])
    return bytes([0xFF, modrm])


def emit_ret() -> bytes:
    """
    What: RET (near return).
    Why:  Opcode C3. Pops return address from stack, jumps to it.
    Encoding: C3
    """
    return bytes([0xC3])


# =============================================================================
# SECTION 7 -- Stack Instructions
# =============================================================================

def emit_push_r(reg: PhysReg) -> bytes:
    """
    What: PUSH reg (push 64-bit register onto stack).
    Why:  Opcode 50+rd. In 64-bit mode, PUSH always pushes 8 bytes.
          REX.B extends the register for R8-R15.
    Encoding: [REX] + (50 + rd)
    """
    opcode = 0x50 + reg_low3(reg)
    if reg_ext(reg):
        rex = rex_for_plus_rd(w=False, reg=reg)
        return bytes([rex, opcode])
    return bytes([opcode])


def emit_pop_r(reg: PhysReg) -> bytes:
    """
    What: POP reg (pop 64-bit value from stack into register).
    Why:  Opcode 58+rd.
    Encoding: [REX] + (58 + rd)
    """
    opcode = 0x58 + reg_low3(reg)
    if reg_ext(reg):
        rex = rex_for_plus_rd(w=False, reg=reg)
        return bytes([rex, opcode])
    return bytes([opcode])


def emit_sub_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: SUB dst, imm32 (subtract immediate from register).
    Why:  Opcode 81 /5 id -- SUB r/m64, imm32. Used for ALLOCA (sub rsp, N).
    Encoding: REX.W + 81 + ModR/M(/5, dst) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(5, dst)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


def emit_add_r_imm(dst: PhysReg, imm: int) -> bytes:
    """
    What: ADD dst, imm32 (add immediate to register).
    Why:  Opcode 81 /0 id -- ADD r/m64, imm32. Complement of sub_r_imm.
    Encoding: REX.W + 81 + ModR/M(/0, dst) + imm32
    """
    rex = rex_for_opext_rm(w=True, rm=dst)
    modrm = modrm_reg_opext(0, dst)
    return bytes([rex, 0x81, modrm]) + _pack_i32(imm)


# =============================================================================
# SECTION 8 -- Memory Load/Store Instructions
# =============================================================================

def emit_load_r_mem(dst: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOV dst, [base + disp] (load 64-bit value from memory).
    Why:  Opcode 8B /r -- MOV r64, r/m64.
    Encoding: REX.W + 8B + ModR/M(+SIB+disp)
    """
    rex = rex_for_mem(w=True, reg=dst, base=base)
    mem = _mem_encoding(dst, base, disp)
    return bytes([rex, 0x8B]) + mem


def emit_store_r_mem(src: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOV [base + disp], src (store 64-bit register to memory).
    Why:  Opcode 89 /r -- MOV r/m64, r64. Note: src goes in reg field.
    Encoding: REX.W + 89 + ModR/M(+SIB+disp)
    """
    rex = rex_for_mem(w=True, reg=src, base=base)
    mem = _mem_encoding(src, base, disp)
    return bytes([rex, 0x89]) + mem


def emit_load_byte_mem(dst: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOVZX dst, BYTE PTR [base + disp] (load byte, zero-extend to 64-bit).
    Why:  Pass 2.24q5 -- byte-width memory load for u8 array element access.
          Opcode 0F B6 /r -- MOVZX r64, r/m8. Reads 1 byte, zero-extends into
          the full 64-bit destination register.

          REX.W is set to get a 64-bit destination (r64). REX.R for dst extension,
          REX.B for base extension.

    Encoding: REX.W + 0F B6 + ModR/M(+SIB+disp)
    """
    rex = rex_for_mem(w=True, reg=dst, base=base)
    mem = _mem_encoding(dst, base, disp)
    return bytes([rex, 0x0F, 0xB6]) + mem


def emit_store_byte_mem(src: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOV [base + disp], src_low8 (store byte -- low 8 bits of register).
    Why:  Pass 2.23c2 -- byte-width memory store for ELF byte-by-byte emission.
          Opcode 88 /r -- MOV r/m8, r8. Writes exactly 1 byte.

          REX prefix handling for byte registers:
          - Without REX, registers 0-3 map to AL/CL/DL/BL; 4-7 map to AH/CH/DH/BH.
          - WITH any REX prefix (even 0x40), registers 0-7 map to AL/CL/DL/BL/SPL/BPL/SIL/DIL
            and R8-R15 extend normally.
          - We ALWAYS emit a REX prefix (at minimum 0x40) to get uniform low-byte access
            and to handle R8-R15 in both src and base positions.

    Encoding: REX + 88 + ModR/M(+SIB+disp)
              REX.B set if base is R8-R15, REX.R set if src is R8-R15.
              REX.W is NOT set (byte operation, not 64-bit).
    """
    # What: Build REX byte with W=0 (byte width), R for src extension, B for base extension.
    # Why:  We always emit REX to ensure uniform low-byte register encoding (SPL/BPL/SIL/DIL).
    rex = 0x40
    if reg_ext(src):
        rex |= 0x04  # What: REX.R -- src register in R8-R15
    if reg_ext(base):
        rex |= 0x01  # What: REX.B -- base register in R8-R15
    mem = _mem_encoding(src, base, disp)
    return bytes([rex, 0x88]) + mem


# =============================================================================
# SECTION 9 -- Packed f64x2 ops (SSE2). Mirror of instructions.ub's emit_vpd_op.
# -----------------------------------------------------------------------------
# Encodes [66][REX?] 0F <op> modrm, dst=reg, src=rm (Intel SDM packed-op shape).
# =============================================================================

def emit_vpd_op(op: int, dst: PhysReg, src: PhysReg) -> bytes:
    """What: Packed f64x2 (SSE2) two-register op for opcode byte `op`
    Why:  Shared helper for addpd 0x58/subpd 0x5C/mulpd 0x59/divpd 0x5E/
          minpd 0x5F/maxpd 0x5F... correction: max 0x5F/min 0x5D/xor 0x57.
    Encoding: 66, [REX if either operand has idx >= 8], 0F, op, ModRM.
    """
    rex_bytes: list[int] = []
    if reg_ext(dst) or reg_ext(src):
        rex_bytes = [encode_rex(False, reg_ext(dst), False, reg_ext(src))]
    modrm = 0xC0 | ((dst.idx & 7) << 3) | (src.idx & 7)
    return bytes([0x66] + rex_bytes + [0x0F, op, modrm])


def emit_vaddpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x58, dst, src)

def emit_vsubpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x5C, dst, src)

def emit_vmulpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x59, dst, src)

def emit_vdivpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x5E, dst, src)

def emit_vminpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x5D, dst, src)

def emit_vmaxpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x5F, dst, src)

def emit_vxorpd(dst: PhysReg, src: PhysReg) -> bytes:
    return emit_vpd_op(0x57, dst, src)


# =============================================================================
# SECTION 9 -- System Instructions
# =============================================================================

def emit_syscall() -> bytes:
    """
    What: SYSCALL (invoke Linux system call).
    Why:  Opcode 0F 05. Convention: syscall number in RAX, args in
          RDI/RSI/RDX/R10/R8/R9. Return in RAX. Clobbers RCX, R11.
    Encoding: 0F 05
    """
    return bytes([0x0F, 0x05])


def emit_trap() -> bytes:
    """
    What: UD2 (undefined instruction -- trap to debugger/kernel).
    Why:  Opcode 0F 0B. Used for panic/unreachable code paths.
    Encoding: 0F 0B
    """
    return bytes([0x0F, 0x0B])


def emit_brk() -> bytes:
    """
    What: INT 3 (software breakpoint).
    Why:  Opcode CC. Used for debugger breakpoints.
    Encoding: CC
    """
    return bytes([0xCC])


def emit_nop() -> bytes:
    """
    What: NOP (no operation).
    Why:  Opcode 90. Single-byte NOP for padding/alignment.
    Encoding: 90
    """
    return bytes([0x90])


def emit_cqo() -> bytes:
    """
    What: CQO (sign-extend RAX into RDX:RAX for 64-bit division).
    Why:  Opcode 48 99. Must precede IDIV when dividend is in RAX only.
          REX.W is part of the opcode (48 = REX.W prefix for 64-bit CQO).
    Encoding: 48 99
    """
    return bytes([0x48, 0x99])


# =============================================================================
# SECTION 10 -- SIMD / Floating-Point Instructions (Scalar Double-Precision)
# =============================================================================
# What: All scalar double-precision (SD) instructions use the F2 0F prefix.
# Why:  The microop layer's FADD/FSUB/FMUL/FDIV operate on XMM registers
#       holding 64-bit doubles. SSE2 scalar-double instructions are the
#       standard encoding on x86-64.

def _xmm_rex(reg: PhysReg, rm: PhysReg) -> bytes:
    """
    What: Build optional REX byte for XMM register pair.
    Why:  XMM8-XMM15 need REX.R/REX.B extension bits.
    """
    r = reg_ext(reg)
    b = reg_ext(rm)
    if r or b:
        return bytes([encode_rex(w=False, r=r, x=False, b=b)])
    return b""


def emit_fadd(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: ADDSD dst, src (add scalar double-precision).
    Why:  F2 0F 58 /r. dst.sd += src.sd.
    Encoding: F2 [REX] 0F 58 ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x58, modrm])


def emit_fsub(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: SUBSD dst, src (subtract scalar double-precision).
    Why:  F2 0F 5C /r.
    Encoding: F2 [REX] 0F 5C ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x5C, modrm])


def emit_fmul(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: MULSD dst, src (multiply scalar double-precision).
    Why:  F2 0F 59 /r.
    Encoding: F2 [REX] 0F 59 ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x59, modrm])


def emit_fdiv(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: DIVSD dst, src (divide scalar double-precision).
    Why:  F2 0F 5E /r.
    Encoding: F2 [REX] 0F 5E ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x5E, modrm])


def emit_fmov(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: MOVSD dst, src (move scalar double between XMM registers).
    Why:  F2 0F 10 /r -- MOVSD xmm1, xmm2/m64.
    Encoding: F2 [REX] 0F 10 ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x10, modrm])


def emit_fcmp(lhs: PhysReg, rhs: PhysReg) -> bytes:
    """
    What: UCOMISD lhs, rhs (unordered compare scalar double, set EFLAGS).
    Why:  66 0F 2E /r. Sets ZF/PF/CF for subsequent Jcc.
    Encoding: 66 [REX] 0F 2E ModR/M
    """
    rex = _xmm_rex(lhs, rhs)
    modrm = modrm_reg_direct(lhs, rhs)
    return b"\x66" + rex + bytes([0x0F, 0x2E, modrm])


def emit_fload(dst: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOVSD dst, [base + disp] (load scalar double from memory).
    Why:  F2 0F 10 /r (memory form).
    Encoding: F2 [REX] 0F 10 ModR/M(+SIB+disp)
    """
    r = reg_ext(dst)
    b = reg_ext(base)
    rex = bytes([encode_rex(w=False, r=r, x=False, b=b)]) if (r or b) else b""
    mem = _mem_encoding(dst, base, disp)
    return b"\xF2" + rex + bytes([0x0F, 0x10]) + mem


def emit_fstore(src: PhysReg, base: PhysReg, disp: int) -> bytes:
    """
    What: MOVSD [base + disp], src (store scalar double to memory).
    Why:  F2 0F 11 /r (memory form).
    Encoding: F2 [REX] 0F 11 ModR/M(+SIB+disp)
    """
    r = reg_ext(src)
    b = reg_ext(base)
    rex = bytes([encode_rex(w=False, r=r, x=False, b=b)]) if (r or b) else b""
    mem = _mem_encoding(src, base, disp)
    return b"\xF2" + rex + bytes([0x0F, 0x11]) + mem


def emit_cvtsi2sd(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: CVTSI2SD dst, src (convert signed int64 to scalar double).
    Why:  F2 REX.W 0F 2A /r. int -> double conversion.
    Encoding: F2 REX.W 0F 2A ModR/M(reg=dst, r/m=src)
    """
    rex = encode_rex(w=True, r=reg_ext(dst), x=False, b=reg_ext(src))
    modrm = modrm_reg_direct(dst, src)
    return bytes([0xF2, rex, 0x0F, 0x2A, modrm])


def emit_cvttsd2si(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: CVTTSD2SI dst, src (convert scalar double to signed int64, truncate).
    Why:  F2 REX.W 0F 2C /r. double -> int conversion with truncation.
    Encoding: F2 REX.W 0F 2C ModR/M(reg=dst, r/m=src)
    """
    rex = encode_rex(w=True, r=reg_ext(dst), x=False, b=reg_ext(src))
    modrm = modrm_reg_direct(dst, src)
    return bytes([0xF2, rex, 0x0F, 0x2C, modrm])


def emit_movq_to_xmm(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: MOVQ dst(xmm), src(r64) -- move 64 bits GPR -> XMM. 66 REX.W 0F 6E /r.
    Why:  f64 bits live in a GPR; bridge into a fixed XMM for SSE ops. reg=dst(xmm),
          r/m=src(gpr) -- same modrm layout as CVTSI2SD.
    """
    rex = encode_rex(w=True, r=reg_ext(dst), x=False, b=reg_ext(src))
    modrm = modrm_reg_direct(dst, src)
    return bytes([0x66, rex, 0x0F, 0x6E, modrm])


def emit_movq_from_xmm(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: MOVQ dst(r64), src(xmm) -- move 64 bits XMM -> GPR. 66 REX.W 0F 7E /r.
    Why:  store an SSE float result's bits into a GPR vreg. For 7E the XMM is the reg
          field and the GPR is r/m, so reg=src(xmm), r/m=dst(gpr).
    """
    rex = encode_rex(w=True, r=reg_ext(src), x=False, b=reg_ext(dst))
    modrm = modrm_reg_direct(src, dst)
    return bytes([0x66, rex, 0x0F, 0x7E, modrm])


def emit_xorpd(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: XORPD dst, src (bitwise XOR of packed doubles).
    Why:  66 0F 57 /r. Used to negate a float: XORPD xmm, [sign_mask].
          Also used to zero an XMM register: XORPD xmm, xmm.
    Encoding: 66 [REX] 0F 57 ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\x66" + rex + bytes([0x0F, 0x57, modrm])


def emit_sqrtsd(dst: PhysReg, src: PhysReg) -> bytes:
    """
    What: SQRTSD dst, src (square root of scalar double).
    Why:  F2 0F 51 /r.
    Encoding: F2 [REX] 0F 51 ModR/M
    """
    rex = _xmm_rex(dst, src)
    modrm = modrm_reg_direct(dst, src)
    return b"\xF2" + rex + bytes([0x0F, 0x51, modrm])


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/instructions.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# exports: all emit_* functions + CC_TO_JCC
# coverage: data movement (4), integer arithmetic (7), bitwise (9),
#           comparison (3), branch/control (5), stack (4), memory (3),
#           system (4), SIMD/float (12) = 51 emitters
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
# Lines:      938
