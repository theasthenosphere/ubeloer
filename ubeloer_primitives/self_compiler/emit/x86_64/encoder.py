"""
UBELoER v4.0.0 Phase 2.17 -- Microop-to-Machine-Code Encoder
==============================================================
What: Dispatches each Microop (from MicroopFn) to the correct x86-64
      instruction emitter and produces a flat byte stream for the .text
      section. Handles label resolution via a two-pass algorithm.
Why:  This is the bridge between the abstract microop representation
      (Phase 2.5) and the raw machine code that the ELF writer (Phase 2.16)
      embeds in the .text section. The encoder resolves branch targets,
      call displacements, and emits relocations for external references
      that need linker resolution.

Interface contract with ELF writer (Phase 2.16):
    encode_fn() returns:
        - text_bytes: bytes  -- raw .text content for this function
        - relocations: List[TextRelocation] -- positions needing linker fixup
    The ELF writer drops text_bytes into .text at the function's offset and
    converts TextRelocations into Elf64Rela entries in .rela.text.

Interface contract with linker (Phase 2.18):
    TextRelocation contains:
        - offset: byte offset within text_bytes
        - kind: RelocationKind (R_X86_64_PC32 or R_X86_64_PLT32)
        - symbol: target function name
        - addend: relocation addend (typically -4 for PC-relative)

Owns: RelocationKind, TextRelocation, encode_microop, encode_fn
Depends on: __future__, struct, dataclasses, enum, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, MicroopFn, Operand,
    PhysReg, RegClass,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    CC_EQ, CC_NE, CC_LT, CC_GT, CC_LE, CC_GE, CC_Z, CC_NZ,
)
from ubeloer_primitives.self_compiler.emit.x86_64 import instructions as I


# =============================================================================
# SECTION 1 -- Relocation Types
# =============================================================================

class RelocationKind(Enum):
    """
    What: Relocation types produced by the encoder for the linker.
    Why:  R_X86_64_PC32 = 32-bit PC-relative (for call/jmp to known symbols).
          R_X86_64_PLT32 = 32-bit PC-relative via PLT (for external/shared).
          R_X86_64_64 = absolute 64-bit (for data references in movabs).
    """
    R_X86_64_PC32 = 2      # What: 32-bit PC-relative relocation
    R_X86_64_PLT32 = 4     # What: 32-bit PLT-relative relocation
    R_X86_64_64 = 1        # What: 64-bit absolute relocation


@dataclass
class TextRelocation:
    """
    What: A relocation entry within the .text bytes produced by encode_fn.
    Why:  When a CALL_DIRECT targets a function not yet placed in the final
          binary, we emit a placeholder displacement and record a relocation.
          The ELF writer / linker patches the actual displacement at link time.

    Fields:
        offset:  Byte offset within the function's .text bytes where the
                 32-bit displacement field begins.
        kind:    Which relocation type (PC32, PLT32, or absolute).
        symbol:  Target symbol name (function name for calls).
        addend:  Relocation addend. For PC-relative calls: -4 (because the
                 displacement is measured from the END of the 4-byte field,
                 which is the IP at execution time).
    """
    offset: int
    kind: RelocationKind
    symbol: str
    addend: int = -4


# =============================================================================
# SECTION 2 -- Operand Extraction Helpers
# =============================================================================

def _get_reg(op: Operand) -> PhysReg:
    """What: Extract PhysReg from a register operand. Why: Type safety."""
    assert op.tag == "reg", f"Expected reg operand, got {op.tag}"
    return op.value


def _get_imm(op: Operand) -> int:
    """What: Extract immediate value. Why: Type safety."""
    assert op.tag == "imm", f"Expected imm operand, got {op.tag}"
    return op.value


def _get_label(op: Operand) -> int:
    """What: Extract label (microop index) from a label operand."""
    assert op.tag == "label", f"Expected label operand, got {op.tag}"
    return op.value


def _get_cond(op: Operand) -> int:
    """What: Extract condition code from a cond operand."""
    assert op.tag == "cond", f"Expected cond operand, got {op.tag}"
    return op.value


def _get_fn_ref(op: Operand) -> int:
    """What: Extract function ID from a fn operand."""
    assert op.tag == "fn", f"Expected fn operand, got {op.tag}"
    return op.value


def _get_mem(op: Operand) -> Tuple[PhysReg, int]:
    """What: Extract (base_reg, offset) from a mem operand."""
    assert op.tag == "mem", f"Expected mem operand, got {op.tag}"
    return op.value


def _get_data(op: Operand) -> int:
    """What: Extract data segment offset from a data operand."""
    assert op.tag == "data", f"Expected data operand, got {op.tag}"
    return op.value


def _get_sym(op: Operand) -> str:
    """What: Extract symbol name from a sym operand."""
    assert op.tag == "sym", f"Expected sym operand, got {op.tag}"
    return op.value


# =============================================================================
# SECTION 3 -- Single Microop Encoder
# =============================================================================

def encode_microop(
    mop: Microop,
    label_offsets: Dict[int, int],
    current_offset: int,
    fn_names: Optional[Dict[int, str]] = None,
) -> Tuple[bytes, Optional[TextRelocation]]:
    """
    What: Encode a single microop into x86-64 machine code bytes.
    Why:  The core dispatch function. Maps each MicroopKind to the
          appropriate instruction emitter from instructions.py.

    Args:
        mop:            The microop to encode.
        label_offsets:  Map of microop index -> byte offset within function
                        (for branch target resolution).
        current_offset: Byte offset of THIS instruction within the function
                        (for computing relative displacements).
        fn_names:       Map of function ID -> symbol name (for CALL_DIRECT
                        relocations). None if not applicable.

    Returns:
        (encoded_bytes, optional_relocation)
    """
    ops = mop.operands
    kind = mop.kind
    reloc: Optional[TextRelocation] = None

    # -- Data movement --
    if kind == MicroopKind.MOV_R:
        # What: Register-to-register move, or register-to-immediate move.
        # Why:  The opcode_to_microop layer sometimes emits MOV_R with an imm
        #       operand (e.g., clear RDX to 0 for division setup).
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            return I.emit_mov_r_imm(dst, _get_imm(ops[1])), None
        else:
            src = _get_reg(ops[1])
            return I.emit_mov_r_r(dst, src), None

    elif kind == MicroopKind.LOAD_IMM:
        dst = _get_reg(ops[0])
        imm = _get_imm(ops[1])
        return I.emit_mov_r_imm(dst, imm), None

    elif kind == MicroopKind.LOAD_R:
        # What: Load from memory [base + offset] into register.
        dst = _get_reg(ops[0])
        base, disp = _get_mem(ops[1])
        return I.emit_load_r_mem(dst, base, disp), None

    elif kind == MicroopKind.STORE_R:
        # What: Store register to memory [base + offset].
        base, disp = _get_mem(ops[0])
        src = _get_reg(ops[1])
        return I.emit_store_r_mem(src, base, disp), None

    elif kind == MicroopKind.STORE_BYTE_R:
        # What: Store low byte of register to memory [base + offset].
        # Why:  Pass 2.23c2 -- byte-width store for ELF buffer construction.
        base, disp = _get_mem(ops[0])
        src = _get_reg(ops[1])
        return I.emit_store_byte_mem(src, base, disp), None

    elif kind == MicroopKind.LOAD_BYTE_R:
        # What: Load single byte from memory [base + offset], zero-extend to 64-bit register.
        # Why:  Pass 2.24q5 -- byte-width load for u8 array element access (VEC_GET_BYTE).
        dst = _get_reg(ops[0])
        base, disp = _get_mem(ops[1])
        return I.emit_load_byte_mem(dst, base, disp), None

    elif kind == MicroopKind.LOAD_CONST_REF:
        # What: Load a constant address referenced by data segment offset.
        # Why:  The MOM adapter may emit LOAD_CONST_REF with either:
        #       (a) A data_ref operand -> address-based load needing relocation
        #       (b) After adapter-level int-const substitution, this case only
        #           fires for non-integer constants (strings, structs) that
        #           genuinely need address-based loading via relocation.
        #
        #       For integer constants, the adapter SHOULD substitute LOAD_IMM
        #       before the encoder sees them (see _lower_function in adapter.py).
        #       If one slips through, we still emit movabs + relocation as a
        #       fallback (the linker will patch the address).
        #
        #       Pass 2.23b2 FIX: MUST always use the movabs (B8+rd + imm64) form.
        #       The R_X86_64_64 relocation writes a full 8-byte absolute address
        #       at offset+2. The shorter C7/0 form (MOV r/m64, imm32) only has a
        #       4-byte field at offset+3, causing:
        #         (a) ModR/M byte corruption (relocation overwrites it)
        #         (b) SIGILL at runtime from invalid opcode extension bits
        #       This was the root cause of the Pass 2.23a build_keyword_table crash.
        dst = _get_reg(ops[0])
        data_offset = _get_data(ops[1])
        # What: Emit movabs (REX.W + B8+rd + imm64) unconditionally.
        # Why:  The linker patches the full 8-byte immediate field with the
        #       resolved absolute address of the data segment symbol.
        from ubeloer_primitives.self_compiler.emit.x86_64.rex import rex_for_plus_rd
        from ubeloer_primitives.self_compiler.emit.x86_64.modrm import reg_low3
        rex = rex_for_plus_rd(w=True, reg=dst)
        opcode = 0xB8 + reg_low3(dst)
        encoded = bytes([rex, opcode]) + struct.pack("<q", data_offset)
        reloc = TextRelocation(
            offset=current_offset + 2,  # What: imm64 field starts after REX+opcode
            kind=RelocationKind.R_X86_64_64,
            symbol=f"__data_segment+{data_offset}",
            addend=0,
        )
        return encoded, reloc

    elif kind == MicroopKind.LOAD_EXTERN:
        # What: Load a value from an extern static variable via RIP-relative addressing.
        # Why:  Extern statics (e.g., __ubeloer_argc) are resolved at link time.
        #       We emit: mov reg, [rip + 0x00000000] with a PC32 relocation.
        #       The linker patches the 32-bit displacement to point to the symbol.
        #       At runtime, this loads the VALUE at the symbol's address, not the address.
        #
        # Encoding: REX.W + 0x8B + ModRM(00, reg, 101b) + disp32
        #   ModRM = 0b00_reg_101 (RIP-relative addressing mode)
        dst = _get_reg(ops[0])
        sym_name = _get_sym(ops[1])
        # What: Encode a mov reg, [rip + disp32] instruction.
        # Why:  REX.W (0x48 | (reg>>3)<<2) + opcode 0x8B + ModRM.
        rex = 0x48 | ((dst.idx >> 3) << 2)
        modrm = 0x00 | ((dst.idx & 7) << 3) | 0x05  # mod=00, rm=101 (RIP-rel)
        encoded = bytes([rex, 0x8B, modrm, 0x00, 0x00, 0x00, 0x00])
        # What: Relocation points at the disp32 field (offset 3 within the instruction).
        reloc = TextRelocation(
            offset=current_offset + 3,
            kind=RelocationKind.R_X86_64_PC32,
            symbol=sym_name,
            addend=-4,  # What: Standard PC32 addend -- displacement measured from end of field.
        )
        return encoded, reloc

    elif kind == MicroopKind.LEA_SYM:
        # What: Load the ADDRESS of a symbol (a fn name) into a register via
        #       RIP-relative LEA. Closure Stage 0 -- a named-fn-as-value reifies to
        #       its real .text code address here. The linker patches the 32-bit
        #       displacement to point AT the symbol, so the register holds the
        #       symbol's address (NOT the value at it -- that is LOAD_EXTERN's 0x8B).
        #       Only difference from LOAD_EXTERN: opcode 0x8D (LEA) vs 0x8B (MOV).
        #
        # Encoding: REX.W + 0x8D + ModRM(00, reg, 101b) + disp32
        #   ModRM = 0b00_reg_101 (RIP-relative addressing mode)
        dst = _get_reg(ops[0])
        sym_name = _get_sym(ops[1])
        rex = 0x48 | ((dst.idx >> 3) << 2)
        modrm = 0x00 | ((dst.idx & 7) << 3) | 0x05  # mod=00, rm=101 (RIP-rel)
        encoded = bytes([rex, 0x8D, modrm, 0x00, 0x00, 0x00, 0x00])
        # What: Relocation points at the disp32 field (offset 3 within the instruction).
        reloc = TextRelocation(
            offset=current_offset + 3,
            kind=RelocationKind.R_X86_64_PC32,
            symbol=sym_name,
            addend=-4,  # What: Standard PC32 addend -- displacement measured from end of field.
        )
        return encoded, reloc

    elif kind == MicroopKind.STORE_EXTERN:
        # What: Store a register value to a static/extern variable via RIP-relative addressing.
        # Why:  Pass 2.24q6 -- same-file `static mut` variables need runtime writes.
        #       We emit: mov [rip + 0x00000000], reg with a PC32 relocation.
        #       The linker patches the 32-bit displacement to point to the symbol.
        #       At runtime, this stores the VALUE from the register to the symbol's address.
        #
        # Encoding: REX.W + 0x89 + ModRM(00, reg, 101b) + disp32
        #   ModRM = 0b00_reg_101 (RIP-relative addressing mode)
        #   0x89 is MOV r/m64, r64 (reverse direction of 0x8B which is MOV r64, r/m64)
        sym_name = _get_sym(ops[0])
        src = _get_reg(ops[1])
        rex = 0x48 | ((src.idx >> 3) << 2)
        modrm = 0x00 | ((src.idx & 7) << 3) | 0x05  # mod=00, rm=101 (RIP-rel)
        encoded = bytes([rex, 0x89, modrm, 0x00, 0x00, 0x00, 0x00])
        # What: Relocation points at the disp32 field (offset 3 within the instruction).
        reloc = TextRelocation(
            offset=current_offset + 3,
            kind=RelocationKind.R_X86_64_PC32,
            symbol=sym_name,
            addend=-4,  # What: Standard PC32 addend -- displacement measured from end of field.
        )
        return encoded, reloc

    elif kind == MicroopKind.LEA:
        dst = _get_reg(ops[0])
        base, disp = _get_mem(ops[1])
        return I.emit_lea(dst, base, disp), None

    # -- Integer arithmetic --
    elif kind == MicroopKind.ADD_R:
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            # What: ADD with immediate operand (e.g., epilogue: add rsp, N).
            return I.emit_add_r_imm(dst, _get_imm(ops[1])), None
        src = _get_reg(ops[1])
        return I.emit_add_r_r(dst, src), None

    elif kind == MicroopKind.SUB_R:
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            # What: SUB with immediate operand (e.g., prologue: sub rsp, frame_size).
            return I.emit_sub_r_imm(dst, _get_imm(ops[1])), None
        src = _get_reg(ops[1])
        return I.emit_sub_r_r(dst, src), None

    elif kind == MicroopKind.MUL_R:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_mul_r_r(dst, src), None

    elif kind == MicroopKind.DIV_R:
        # What: IDIV uses implicit RDX:RAX. Emit CQO + IDIV.
        # Why:  The opcode_to_microop layer sets up RAX with the dividend
        #       but may not sign-extend. We emit CQO to be safe, then IDIV.
        divisor = _get_reg(ops[1]) if len(ops) > 1 else _get_reg(ops[0])
        return I.emit_cqo() + I.emit_div_r(divisor), None

    elif kind == MicroopKind.MOD_R:
        # What: Same as DIV_R -- remainder is in RDX after IDIV.
        # Why:  The opcode_to_microop layer handles moving RDX to dest.
        divisor = _get_reg(ops[1]) if len(ops) > 1 else _get_reg(ops[0])
        return I.emit_cqo() + I.emit_div_r(divisor), None

    elif kind == MicroopKind.UDIV_R:
        # What: UNSIGNED divide. BUG 0.1 -- xor edx,edx then DIV /6. cqo would
        #       sign-extend (wrong for high-bit-set unsigned operands). The 2-byte
        #       xor edx,edx keeps this the SAME LENGTH as DIV_R (cqo+idiv).
        divisor = _get_reg(ops[1]) if len(ops) > 1 else _get_reg(ops[0])
        return I.emit_xor_edx_edx() + I.emit_udiv_r(divisor), None

    elif kind == MicroopKind.UMOD_R:
        # What: UNSIGNED remainder. BUG 0.1 -- xor edx,edx then DIV /6.
        divisor = _get_reg(ops[1]) if len(ops) > 1 else _get_reg(ops[0])
        return I.emit_xor_edx_edx() + I.emit_udiv_r(divisor), None

    elif kind == MicroopKind.NEG_R:
        reg = _get_reg(ops[0])
        return I.emit_neg_r(reg), None

    elif kind == MicroopKind.INC_R:
        reg = _get_reg(ops[0])
        return I.emit_inc_r(reg), None

    elif kind == MicroopKind.DEC_R:
        reg = _get_reg(ops[0])
        return I.emit_dec_r(reg), None

    # -- Float arithmetic --
    elif kind == MicroopKind.FADD:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fadd(dst, src), None

    elif kind == MicroopKind.FSUB:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fsub(dst, src), None

    elif kind == MicroopKind.FMUL:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fmul(dst, src), None

    elif kind == MicroopKind.FDIV:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fdiv(dst, src), None

    elif kind == MicroopKind.FNEG:
        # What: Negate float -- XOR with sign mask.
        # Why:  No single FNEG instruction in SSE. Use XORPD with self as
        #       placeholder -- the real implementation XORs with a sign mask
        #       loaded from the data segment. For stage 0, emit XORPD xmm, xmm
        #       as a zero-clear placeholder (full implementation in Phase 2).
        reg = _get_reg(ops[0])
        return I.emit_xorpd(reg, reg), None

    elif kind == MicroopKind.FSQRT:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1]) if len(ops) > 1 else dst
        return I.emit_sqrtsd(dst, src), None

    elif kind == MicroopKind.FCMP:
        lhs = _get_reg(ops[0])
        rhs = _get_reg(ops[1])
        return I.emit_fcmp(lhs, rhs), None

    elif kind == MicroopKind.FMOV:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fmov(dst, src), None

    elif kind == MicroopKind.FLOAD:
        dst = _get_reg(ops[0])
        if ops[1].tag == "mem":
            base, disp = _get_mem(ops[1])
            return I.emit_fload(dst, base, disp), None
        elif ops[1].tag == "data":
            # What: Load float from data segment via RIP-relative MOVSD.
            # Why:  Must emit MOVSD xmm, [rip + disp32] directly rather than
            #       calling emit_fload(dst, RBP, 0), because emit_fload with
            #       RBP/disp=0 produces a disp8 encoding (mod=01, 1-byte displacement).
            #       The PC32 relocation writes 4 bytes at the displacement field,
            #       which would overwrite the next 3 bytes of the following instruction.
            #       RIP-relative form uses mod=00, rm=101 with an explicit 4-byte
            #       displacement field that the linker can safely patch.
            #
            # Encoding: F2 [REX?] 0F 10 ModRM(00, dst, 101) disp32
            #   ModRM mod=00, rm=101 = RIP-relative addressing mode
            data_offset = _get_data(ops[1])
            r = dst.idx >= 8
            encoded = bytearray([0xF2])
            if r:
                from ubeloer_primitives.self_compiler.emit.x86_64.rex import encode_rex
                encoded.append(encode_rex(w=False, r=True, x=False, b=False))
            encoded.extend([0x0F, 0x10])
            modrm = 0x00 | ((dst.idx & 7) << 3) | 0x05  # mod=00, rm=101 (RIP-rel)
            encoded.append(modrm)
            encoded.extend([0x00, 0x00, 0x00, 0x00])  # disp32 placeholder
            # What: Relocation points at the disp32 field.
            # Why:  The disp32 starts at byte 4 (F2 0F 10 ModRM) without REX,
            #       or byte 5 (F2 REX 0F 10 ModRM) with REX.
            reloc_offset = current_offset + (5 if r else 4)
            return bytes(encoded), TextRelocation(
                offset=reloc_offset,
                kind=RelocationKind.R_X86_64_PC32,
                symbol=f"__data_segment+{data_offset}",
                addend=-4,
            )
        return I.emit_fload(dst, RBP, 0), None

    elif kind == MicroopKind.FSTORE:
        base, disp = _get_mem(ops[0])
        src = _get_reg(ops[1])
        return I.emit_fstore(src, base, disp), None

    elif kind == MicroopKind.FCVT_I2F:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_cvtsi2sd(dst, src), None

    elif kind == MicroopKind.FCVT_F2I:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_cvttsd2si(dst, src), None

    elif kind == MicroopKind.MOVQ_TO_XMM:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_movq_to_xmm(dst, src), None

    elif kind == MicroopKind.MOVQ_FROM_XMM:
        dst = _get_reg(ops[0])
        src = _get_reg(ops[1])
        return I.emit_movq_from_xmm(dst, src), None

    # -- Bitwise --
    elif kind == MicroopKind.AND_R:
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            # What: AND with immediate operand (optimizer C2 -- `x & 0xFF` masks).
            return I.emit_and_r_imm(dst, _get_imm(ops[1])), None
        src = _get_reg(ops[1])
        return I.emit_and_r_r(dst, src), None

    elif kind == MicroopKind.OR_R:
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            # What: OR with immediate operand (optimizer C2).
            return I.emit_or_r_imm(dst, _get_imm(ops[1])), None
        src = _get_reg(ops[1])
        return I.emit_or_r_r(dst, src), None

    elif kind == MicroopKind.XOR_R:
        dst = _get_reg(ops[0])
        if ops[1].tag == "imm":
            # What: XOR with immediate operand (optimizer C2).
            return I.emit_xor_r_imm(dst, _get_imm(ops[1])), None
        src = _get_reg(ops[1])
        return I.emit_xor_r_r(dst, src), None

    elif kind == MicroopKind.NOT_R:
        reg = _get_reg(ops[0])
        return I.emit_not_r(reg), None

    elif kind == MicroopKind.BIT_NOT_R:
        # What: BITWISE complement (~x) for `!int`. BUG 0.2 -- NOT_R is the
        #       boolean toggle (XOR 1); BIT_NOT_R flips all bits (NOT /2).
        reg = _get_reg(ops[0])
        return I.emit_bitnot_r(reg), None

    elif kind == MicroopKind.SHL_R:
        dst = _get_reg(ops[0])
        if len(ops) > 1 and ops[1].tag == "imm":
            return I.emit_shl_r_imm(dst, _get_imm(ops[1])), None
        # What: Shift by CL register.
        return I.emit_shl_r_cl(dst), None

    elif kind == MicroopKind.SHR_R:
        dst = _get_reg(ops[0])
        if len(ops) > 1 and ops[1].tag == "imm":
            return I.emit_shr_r_imm(dst, _get_imm(ops[1])), None
        return I.emit_shr_r_cl(dst), None

    elif kind == MicroopKind.SAR_R:
        dst = _get_reg(ops[0])
        if len(ops) > 1 and ops[1].tag == "imm":
            return I.emit_sar_r_imm(dst, _get_imm(ops[1])), None
        return I.emit_sar_r_cl(dst), None

    # -- Branch / control flow --
    elif kind == MicroopKind.CMP_R:
        lhs = _get_reg(ops[0])
        if ops[1].tag == "imm":
            return I.emit_cmp_r_imm(lhs, _get_imm(ops[1])), None
        rhs = _get_reg(ops[1])
        return I.emit_cmp_r_r(lhs, rhs), None

    elif kind == MicroopKind.TEST_R:
        lhs = _get_reg(ops[0])
        rhs = _get_reg(ops[1])
        return I.emit_test_r_r(lhs, rhs), None

    elif kind == MicroopKind.BR:
        target_mop_idx = _get_label(ops[0])
        target_byte = label_offsets.get(target_mop_idx, 0)
        # What: JMP rel32. Displacement from end of this 5-byte instruction.
        instr_end = current_offset + 5
        disp = target_byte - instr_end
        return I.emit_br(disp), None

    elif kind == MicroopKind.BR_IF:
        target_mop_idx = _get_label(ops[0])
        cc = _get_cond(ops[1])
        target_byte = label_offsets.get(target_mop_idx, 0)
        # What: Jcc rel32. Displacement from end of this 6-byte instruction.
        instr_end = current_offset + 6
        disp = target_byte - instr_end
        return I.emit_br_if(cc, disp), None

    elif kind == MicroopKind.BR_TABLE:
        # What: Jump-table lowering is NOT implemented -- refuse at COMPILE time.
        # Why:  this previously emitted I.emit_trap(), which is byte-identical to the
        #       DELIBERATE MicroopKind.TRAP arm below. That made "unimplemented"
        #       indistinguishable from "intentional" in the emitted binary, so nothing
        #       downstream -- ELF invariants, differential parity, the oracle -- could
        #       tell them apart, and valid code SIGILL'd at runtime with no diagnostic.
        #       A missing capability must fail where it can be diagnosed, not where it
        #       has already shipped. Measured safe: no front-end path constructs this
        #       microop today (zero construction sites outside the adapter's numeric
        #       dispatch table), so this refusal is unreachable until jump-table
        #       lowering is actually built -- at which point it fires loudly instead of
        #       silently emitting UD2.
        raise NotImplementedError(
            "x86-64 encoder: BrTable (jump table) lowering is not implemented; "
            "refusing to emit a trap that would be indistinguishable from an "
            "intentional one")

    # -- Call / return --
    elif kind == MicroopKind.CALL_DIRECT:
        fn_id = _get_fn_ref(ops[0])
        fn_name = (fn_names or {}).get(fn_id, f"__fn_{fn_id}")
        # What: CALL rel32 with zero displacement (linker patches).
        encoded = I.emit_call_direct(0)
        reloc = TextRelocation(
            offset=current_offset + 1,  # What: rel32 starts after E8 opcode byte
            kind=RelocationKind.R_X86_64_PLT32,
            symbol=fn_name,
            addend=-4,
        )
        return encoded, reloc

    elif kind == MicroopKind.CALL_INDIRECT:
        reg = _get_reg(ops[0])
        return I.emit_call_indirect(reg), None

    elif kind == MicroopKind.RET:
        return I.emit_ret(), None

    # -- Stack --
    elif kind == MicroopKind.PUSH_R:
        reg = _get_reg(ops[0])
        return I.emit_push_r(reg), None

    elif kind == MicroopKind.POP_R:
        reg = _get_reg(ops[0])
        return I.emit_pop_r(reg), None

    elif kind == MicroopKind.ALLOCA:
        # What: ALLOCA -> sub rsp, size; mov dst, rsp.
        # Why:  Stack allocation: decrement RSP, then store new RSP in dst.
        dst = _get_reg(ops[0])
        size = _get_imm(ops[1])
        encoded = I.emit_sub_r_imm(RSP, size) + I.emit_mov_r_r(dst, RSP)
        return encoded, None

    elif kind == MicroopKind.STORE_LOCAL:
        # What: Store to frame-local slot [RBP - (slot+1)*8].
        slot = _get_imm(ops[0])
        src = _get_reg(ops[1])
        disp = -(slot + 1) * 8
        return I.emit_store_r_mem(src, RBP, disp), None

    elif kind == MicroopKind.LOAD_LOCAL:
        # What: Load from frame-local slot [RBP - (slot+1)*8].
        dst = _get_reg(ops[0])
        slot = _get_imm(ops[1])
        disp = -(slot + 1) * 8
        return I.emit_load_r_mem(dst, RBP, disp), None

    # -- Atomic operations (scaffolded) --
    elif kind in (MicroopKind.ATOMIC_LOAD, MicroopKind.ATOMIC_STORE,
                  MicroopKind.ATOMIC_CAS, MicroopKind.ATOMIC_FADD):
        # What: Atomics are NOT implemented -- refuse at COMPILE time.
        # Why:  same reasoning as BR_TABLE above; a placeholder trap is byte-identical
        #       to a deliberate one. Atomics failing silently is worse than most, since
        #       the failure mode of a missing atomic is a data race, not a crash.
        raise NotImplementedError(
            f"x86-64 encoder: atomic operation {kind} is not implemented; refusing "
            f"to emit a trap that would be indistinguishable from an intentional one")

    # -- SIMD operations (scaffolded) --
    elif kind in (MicroopKind.VLOAD, MicroopKind.VSTORE, MicroopKind.VADD,
                  MicroopKind.VSUB, MicroopKind.VMUL, MicroopKind.VFMA,
                  MicroopKind.VREDUCE):
        # What: Packed SIMD is NOT implemented -- refuse at COMPILE time.
        # Why:  same reasoning as BR_TABLE above. This is also the arm most likely to
        #       be reached first by future work: the inference-engine goal needs SIMD,
        #       and a lifter meeting a foreign binary encounters it immediately. A loud
        #       refusal here turns that into a visible build failure rather than a
        #       shipped binary that SIGILLs on the first vector instruction.
        raise NotImplementedError(
            f"x86-64 encoder: SIMD operation {kind} is not implemented; refusing to "
            f"emit a trap that would be indistinguishable from an intentional one")

    # -- System --
    elif kind == MicroopKind.SYSCALL:
        return I.emit_syscall(), None

    elif kind == MicroopKind.TRAP:
        return I.emit_trap(), None

    elif kind == MicroopKind.BRK:
        return I.emit_brk(), None

    elif kind == MicroopKind.NOP:
        return I.emit_nop(), None

    else:
        raise ValueError(f"Unhandled MicroopKind: {kind!r}")


# =============================================================================
# SECTION 4 -- Function Encoder (Two-Pass)
# =============================================================================

def encode_fn(
    fn: MicroopFn,
    fn_names: Optional[Dict[int, str]] = None,
) -> Tuple[bytes, List[TextRelocation]]:
    """
    What: Encode an entire MicroopFn into a .text byte stream.
    Why:  Branch targets (labels) reference microop indices, but the actual
          byte offset of each microop is unknown until all preceding microops
          are encoded. This requires a two-pass approach:

          Pass 1: Encode all microops with placeholder branch displacements
                  to compute per-microop byte offsets (label_offsets map).
          Pass 2: Re-encode with correct branch displacements using the
                  label_offsets computed in Pass 1.

    Returns:
        (text_bytes, relocations) where:
            text_bytes: Complete .text bytes for this function.
            relocations: List of TextRelocation entries for external references
                         (CALL_DIRECT to other functions, data segment refs).
    """
    microops = fn.microops
    if not microops:
        return b"", []

    # -- Pass 1: compute label offsets --
    # What: Encode each microop to measure its byte length. Branch displacements
    #       are wrong in this pass, but instruction LENGTHS are correct because
    #       all branches use fixed-size rel32 encoding.
    label_offsets: Dict[int, int] = {}
    offset = 0
    for i, mop in enumerate(microops):
        label_offsets[i] = offset
        encoded, _ = encode_microop(mop, label_offsets, offset, fn_names)
        offset += len(encoded)
    # What: Sentinel label for one-past-end (used by BR_IF targets past last mop).
    label_offsets[len(microops)] = offset

    # -- Pass 2: encode with resolved labels --
    result = bytearray()
    relocations: List[TextRelocation] = []
    for i, mop in enumerate(microops):
        cur_offset = label_offsets[i]
        encoded, reloc = encode_microop(mop, label_offsets, cur_offset, fn_names)
        result.extend(encoded)
        if reloc is not None:
            relocations.append(reloc)

    return bytes(result), relocations


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/encoder.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# exports: encode_microop, encode_fn, TextRelocation, RelocationKind
# coverage: 53/53 MicroopKind variants handled (11 scaffolded as trap)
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
# Lines:      764
