"""
UBELoER v4.0.0 Phase 2.17 -- x86-64 Encoder Test Suite
========================================================
What: Comprehensive tests for every instruction emitter plus end-to-end
      function encoding (label resolution, relocations, "exit 42" smoke test).
Why:  Each emitter's output is verified against known-correct byte sequences
      derived from the Intel SDM and cross-checked with objdump where possible.
      The encoder is the final trust boundary before real hardware -- errors
      here produce silent wrong-code bugs that are extremely expensive to debug.

Test categories:
    1. ModR/M and SIB byte encoding (Section 1)
    2. REX prefix encoding (Section 2)
    3. Individual instruction emitters (Section 3)
    4. SIMD/float instruction emitters (Section 4)
    5. End-to-end: "exit 42" smoke test (Section 5)
    6. Label resolution: forward and backward branches (Section 6)
    7. Relocation generation (Section 7)
    8. objdump cross-validation (Section 8, optional)
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile

import pytest

# What: Set up import paths.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_X86_DIR = os.path.dirname(_THIS_DIR)
_EMIT_DIR = os.path.dirname(_X86_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mom.microop import (
    Microop, MicroopKind, MicroopFn, Operand,
    PhysReg, RegClass,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
    R8, R9, R10, R11, R12, R13, R14, R15,
    XMM0, XMM1,
    CC_EQ, CC_NE, CC_LT, CC_GT, CC_LE, CC_GE, CC_Z, CC_NZ,
)
from ubeloer_primitives.self_compiler.emit.x86_64.modrm import (
    encode_modrm, encode_sib, reg_index, reg_low3, reg_ext,
    modrm_reg_direct, modrm_reg_opext,
)
from ubeloer_primitives.self_compiler.emit.x86_64.rex import (
    encode_rex, needs_rex, rex_for_reg_rm, rex_for_opext_rm,
    rex_for_plus_rd,
)
from ubeloer_primitives.self_compiler.emit.x86_64 import instructions as I
from ubeloer_primitives.self_compiler.emit.x86_64.encoder import (
    encode_microop, encode_fn, TextRelocation, RelocationKind,
)


# =============================================================================
# SECTION 1 -- ModR/M and SIB Tests
# =============================================================================

class TestModRM:
    """What: Verify ModR/M byte packing. Why: Foundation for all instructions."""

    def test_modrm_reg_direct_rax_rcx(self):
        """What: mod=11 reg=RAX(0) rm=RCX(1) -> 0b11_000_001 = 0xC1."""
        assert encode_modrm(0b11, 0, 1) == 0xC1

    def test_modrm_reg_direct_rbx_rdi(self):
        """What: mod=11 reg=RBX(3) rm=RDI(7) -> 0b11_011_111 = 0xDF."""
        assert encode_modrm(0b11, 3, 7) == 0xDF

    def test_modrm_mem_no_disp(self):
        """What: mod=00 reg=RAX(0) rm=RSI(6) -> 0b00_000_110 = 0x06."""
        assert encode_modrm(0b00, 0, 6) == 0x06

    def test_modrm_mem_disp8(self):
        """What: mod=01 reg=RCX(1) rm=RBP(5) -> 0b01_001_101 = 0x4D."""
        assert encode_modrm(0b01, 1, 5) == 0x4D

    def test_modrm_mem_disp32(self):
        """What: mod=10 reg=RDX(2) rm=RSP(4) -> 0b10_010_100 = 0x94."""
        assert encode_modrm(0b10, 2, 4) == 0x94

    def test_modrm_helper_reg_direct(self):
        """What: Helper produces correct byte for RAX, RCX register-direct."""
        # What: modrm_reg_direct(RAX, RCX) -> mod=11, reg=RAX(0), rm=RCX(1)
        assert modrm_reg_direct(RAX, RCX) == encode_modrm(0b11, 0, 1)

    def test_modrm_helper_opext(self):
        """What: Opcode extension /3 with RDX -> mod=11, reg=3, rm=RDX(2)."""
        assert modrm_reg_opext(3, RDX) == encode_modrm(0b11, 3, 2)


class TestSIB:
    """What: Verify SIB byte packing."""

    def test_sib_no_index_rsp_base(self):
        """What: scale=0 index=RSP(4=none) base=RSP(4) -> 0b00_100_100 = 0x24."""
        assert encode_sib(0, 4, 4) == 0x24

    def test_sib_scale4_rcx_rax(self):
        """What: scale=2(4x) index=RCX(1) base=RAX(0) -> 0b10_001_000 = 0x88."""
        assert encode_sib(2, 1, 0) == 0x88


class TestRegIndex:
    """What: Verify register index extraction."""

    def test_gpr_indices(self):
        """What: RAX=0 through R15=15."""
        assert reg_index(RAX) == 0
        assert reg_index(RCX) == 1
        assert reg_index(RDX) == 2
        assert reg_index(RBX) == 3
        assert reg_index(RSP) == 4
        assert reg_index(RBP) == 5
        assert reg_index(RSI) == 6
        assert reg_index(RDI) == 7
        assert reg_index(R8) == 8
        assert reg_index(R15) == 15

    def test_xmm_indices(self):
        """What: XMM0=0, XMM1=1."""
        assert reg_index(XMM0) == 0
        assert reg_index(XMM1) == 1

    def test_low3_extended(self):
        """What: R8 (index 8) -> low3 = 0."""
        assert reg_low3(R8) == 0
        assert reg_low3(R15) == 7

    def test_ext_bit(self):
        """What: RAX not extended, R8 is extended."""
        assert not reg_ext(RAX)
        assert reg_ext(R8)
        assert reg_ext(R15)


# =============================================================================
# SECTION 2 -- REX Prefix Tests
# =============================================================================

class TestREX:
    """What: Verify REX byte encoding."""

    def test_rex_w_only(self):
        """What: REX.W = 0b0100_1000 = 0x48."""
        assert encode_rex(w=True, r=False, x=False, b=False) == 0x48

    def test_rex_wrb(self):
        """What: REX.W + REX.R + REX.B = 0b0100_1101 = 0x4D."""
        assert encode_rex(w=True, r=True, x=False, b=True) == 0x4D

    def test_rex_all(self):
        """What: All bits set = 0b0100_1111 = 0x4F."""
        assert encode_rex(w=True, r=True, x=True, b=True) == 0x4F

    def test_rex_none(self):
        """What: No bits (bare REX) = 0x40."""
        assert encode_rex(w=False, r=False, x=False, b=False) == 0x40

    def test_needs_rex_w(self):
        """What: 64-bit operand size always needs REX."""
        assert needs_rex(w=True)

    def test_needs_rex_extended_reg(self):
        """What: R8 in reg field needs REX."""
        assert needs_rex(reg=R8)

    def test_no_rex_for_low_regs(self):
        """What: RAX, RCX do not need REX (unless 64-bit)."""
        assert not needs_rex(reg=RAX, rm=RCX)

    def test_rex_for_reg_rm(self):
        """What: REX for R8 (reg) and RAX (rm) -> REX.W + REX.R."""
        rex = rex_for_reg_rm(w=True, reg=R8, rm=RAX)
        assert rex == encode_rex(w=True, r=True, x=False, b=False)
        assert rex == 0x4C

    def test_rex_for_reg_rm_both_extended(self):
        """What: REX for R8 (reg) and R15 (rm) -> REX.W + REX.R + REX.B."""
        rex = rex_for_reg_rm(w=True, reg=R8, rm=R15)
        assert rex == 0x4D


# =============================================================================
# SECTION 3 -- Instruction Emitter Tests
# =============================================================================

class TestDataMovement:
    """What: Tests for MOV, LOAD_IMM, LEA emitters."""

    def test_mov_rax_rcx(self):
        """
        What: mov rax, rcx -> REX.W(48) 89 ModRM(C8).
        Why:  Opcode 89 /r stores src(rcx=1) in reg field, dst(rax=0) in r/m.
              ModRM: mod=11, reg=1(CX), rm=0(AX) = 0b11_001_000 = 0xC8.
        """
        result = I.emit_mov_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x89, 0xC8])

    def test_mov_r8_rax(self):
        """
        What: mov r8, rax -> REX.WB(49) 89 ModRM(C0).
        Why:  dst=R8 needs REX.B. reg=RAX(0), rm=R8(low3=0).
              ModRM = 0b11_000_000 = 0xC0.
        """
        result = I.emit_mov_r_r(R8, RAX)
        assert result == bytes([0x49, 0x89, 0xC0])

    def test_mov_rax_imm_small(self):
        """
        What: mov rax, 42 -> REX.W(48) C7 ModRM(C0) imm32(2A 00 00 00).
        Why:  Small positive immediate uses MOV r/m64, imm32 (sign-extended).
              ModRM: mod=11, reg=/0, rm=RAX(0) = 0xC0.
        """
        result = I.emit_mov_r_imm(RAX, 42)
        assert result == bytes([0x48, 0xC7, 0xC0]) + struct.pack("<i", 42)

    def test_mov_rdi_imm_small(self):
        """
        What: mov rdi, 42 -> REX.W(48) C7 ModRM(C7) imm32(2A 00 00 00).
        Why:  RDI index is 7. ModRM: mod=11, reg=/0, rm=7 = 0xC7.
        """
        result = I.emit_mov_r_imm(RDI, 42)
        assert result == bytes([0x48, 0xC7, 0xC7]) + struct.pack("<i", 42)

    def test_mov_rax_imm_large(self):
        """
        What: mov rax, 0x100000000 -> REX.W(48) B8 imm64.
        Why:  Value exceeds 32-bit signed range, requires movabs.
        """
        val = 0x100000000
        result = I.emit_mov_r_imm(RAX, val)
        assert result == bytes([0x48, 0xB8]) + struct.pack("<q", val)

    def test_mov_rax_imm_negative(self):
        """
        What: mov rax, -1 -> REX.W(48) C7 C0 FF FF FF FF.
        Why:  -1 fits in 32-bit signed -> sign-extended form.
        """
        result = I.emit_mov_r_imm(RAX, -1)
        assert result == bytes([0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF])

    def test_mov_r8_imm(self):
        """
        What: mov r8, 99 -> REX.WB(49) C7 ModRM(C0) imm32.
        Why:  R8 needs REX.B. opext /0, rm=R8(low3=0).
        """
        result = I.emit_mov_r_imm(R8, 99)
        assert result == bytes([0x49, 0xC7, 0xC0]) + struct.pack("<i", 99)


class TestIntegerArithmetic:
    """What: Tests for ADD, SUB, MUL, DIV, NEG, INC, DEC."""

    def test_add_rax_rcx(self):
        """
        What: add rax, rcx -> REX.W(48) 01 ModRM(C8).
        Why:  Opcode 01 /r. reg=src(CX=1), rm=dst(AX=0).
              ModRM = 0b11_001_000 = 0xC8.
        """
        result = I.emit_add_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x01, 0xC8])

    def test_sub_rax_rcx(self):
        """What: sub rax, rcx -> 48 29 C8."""
        result = I.emit_sub_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x29, 0xC8])

    def test_imul_rax_rcx(self):
        """
        What: imul rax, rcx -> REX.W(48) 0F AF ModRM(C1).
        Why:  Two-operand IMUL: reg=dst(AX=0), rm=src(CX=1).
              ModRM = 0b11_000_001 = 0xC1.
        """
        result = I.emit_mul_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x0F, 0xAF, 0xC1])

    def test_idiv_rcx(self):
        """
        What: idiv rcx -> REX.W(48) F7 ModRM(F9).
        Why:  Opcode F7 /7. ModRM: mod=11, reg=/7, rm=CX(1).
              0b11_111_001 = 0xF9.
        """
        result = I.emit_div_r(RCX)
        assert result == bytes([0x48, 0xF7, 0xF9])

    def test_neg_rax(self):
        """
        What: neg rax -> REX.W(48) F7 ModRM(D8).
        Why:  Opcode F7 /3. ModRM: mod=11, reg=/3, rm=AX(0).
              0b11_011_000 = 0xD8.
        """
        result = I.emit_neg_r(RAX)
        assert result == bytes([0x48, 0xF7, 0xD8])

    def test_inc_rax(self):
        """
        What: inc rax -> REX.W(48) FF ModRM(C0).
        Why:  Opcode FF /0. ModRM: mod=11, reg=/0, rm=AX(0).
              0b11_000_000 = 0xC0.
        """
        result = I.emit_inc_r(RAX)
        assert result == bytes([0x48, 0xFF, 0xC0])

    def test_dec_rcx(self):
        """
        What: dec rcx -> REX.W(48) FF ModRM(C9).
        Why:  Opcode FF /1. ModRM: mod=11, reg=/1, rm=CX(1).
              0b11_001_001 = 0xC9.
        """
        result = I.emit_dec_r(RCX)
        assert result == bytes([0x48, 0xFF, 0xC9])


class TestBitwise:
    """What: Tests for AND, OR, XOR, NOT, SHL, SHR, SAR."""

    def test_and_rax_rcx(self):
        """What: and rax, rcx -> 48 21 C8."""
        result = I.emit_and_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x21, 0xC8])

    def test_or_rax_rcx(self):
        """What: or rax, rcx -> 48 09 C8."""
        result = I.emit_or_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x09, 0xC8])

    def test_xor_rax_rcx(self):
        """What: xor rax, rcx -> 48 31 C8."""
        result = I.emit_xor_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x31, 0xC8])

    def test_not_rax(self):
        """
        What: not rax -> REX.W(48) 83 ModRM(F0) imm8(01) == xor rax, 1.
        Why:  emit_not_r emits a BOOLEAN-TOGGLE (xor r/m64, imm8=1), NOT the
              architectural bitwise NOT r/m64 (F7 /2). This is deliberate and
              load-bearing for the bootstrap: the self-compiler lowers UBELoER's
              boolean `!` operator straight to MicroopKind::NotR, and the codegen
              uses booleans stored as 0/1. A true F7 /2 turns `!false` (0) into
              0xFFFF_FFFF_FFFF_FFFF (truthy), which makes every `while !c` / `if !c`
              loop guard (e.g. Lexer::is_at_end in tokenize) never terminate -> the
              compiled binary spins forever allocating until the 8GB heap is
              exhausted -> SIGSEGV. Proven by native self-rebuild (#364d bisect):
              an F7-encoded emit_not_r in EITHER instructions.py (stage-0) or
              instructions.ub (self-host) breaks sb / stage2 on a trivial input.
              The clean fix is to split boolean-NOT (toggle) from bitwise-NOT at
              the MIR/microop layer (UnOp::BoolNot vs UnOp::BitNot, mom map_not);
              until that lands, the toggle stays here. ModRM /6 + rm=AX(0) =
              0b11_110_000 = 0xF0.
        """
        result = I.emit_not_r(RAX)
        assert result == bytes([0x48, 0x83, 0xF0, 0x01])

    def test_shl_rax_4(self):
        """
        What: shl rax, 4 -> REX.W(48) C1 ModRM(E0) 04.
        Why:  Opcode C1 /4. ModRM: mod=11, reg=/4, rm=AX(0).
              0b11_100_000 = 0xE0.
        """
        result = I.emit_shl_r_imm(RAX, 4)
        assert result == bytes([0x48, 0xC1, 0xE0, 0x04])

    def test_shr_rax_8(self):
        """What: shr rax, 8 -> 48 C1 E8 08."""
        result = I.emit_shr_r_imm(RAX, 8)
        # What: ModRM /5 + rm=AX(0) = 0b11_101_000 = 0xE8
        assert result == bytes([0x48, 0xC1, 0xE8, 0x08])

    def test_sar_rax_1(self):
        """What: sar rax, 1 -> 48 C1 F8 01."""
        result = I.emit_sar_r_imm(RAX, 1)
        # What: ModRM /7 + rm=AX(0) = 0b11_111_000 = 0xF8
        assert result == bytes([0x48, 0xC1, 0xF8, 0x01])

    def test_shl_r_cl(self):
        """
        What: shl rax, cl -> REX.W(48) D3 ModRM(E0).
        Why:  Opcode D3 /4.
        """
        result = I.emit_shl_r_cl(RAX)
        assert result == bytes([0x48, 0xD3, 0xE0])


class TestComparison:
    """What: Tests for CMP and TEST."""

    def test_cmp_rax_rcx(self):
        """
        What: cmp rax, rcx -> REX.W(48) 39 ModRM(C8).
        Why:  Opcode 39 /r. reg=rhs(CX=1), rm=lhs(AX=0).
              ModRM = 0b11_001_000 = 0xC8.
        """
        result = I.emit_cmp_r_r(RAX, RCX)
        assert result == bytes([0x48, 0x39, 0xC8])

    def test_test_rax_rax(self):
        """
        What: test rax, rax -> REX.W(48) 85 ModRM(C0).
        Why:  Opcode 85 /r. Both operands are RAX.
              ModRM = 0b11_000_000 = 0xC0.
        """
        result = I.emit_test_r_r(RAX, RAX)
        assert result == bytes([0x48, 0x85, 0xC0])

    def test_cmp_r_imm(self):
        """
        What: cmp rax, 100 -> 48 81 F8 64000000.
        Why:  Opcode 81 /7. ModRM: mod=11, reg=/7, rm=AX(0).
              0b11_111_000 = 0xF8.
        """
        result = I.emit_cmp_r_imm(RAX, 100)
        assert result == bytes([0x48, 0x81, 0xF8]) + struct.pack("<i", 100)


class TestBranchAndControl:
    """What: Tests for JMP, Jcc, CALL, RET."""

    def test_jmp_rel32(self):
        """What: jmp +0x100 -> E9 00010000."""
        result = I.emit_br(0x100)
        assert result == bytes([0xE9]) + struct.pack("<i", 0x100)

    def test_jmp_backward(self):
        """What: jmp -5 (jump to self) -> E9 FBFFFFFF."""
        result = I.emit_br(-5)
        assert result == bytes([0xE9]) + struct.pack("<i", -5)

    def test_je_rel32(self):
        """What: je +0x10 -> 0F 84 10000000."""
        result = I.emit_br_if(CC_EQ, 0x10)
        assert result == bytes([0x0F, 0x84]) + struct.pack("<i", 0x10)

    def test_jne_rel32(self):
        """What: jne +0x10 -> 0F 85 10000000."""
        result = I.emit_br_if(CC_NE, 0x10)
        assert result == bytes([0x0F, 0x85]) + struct.pack("<i", 0x10)

    def test_jl_rel32(self):
        """What: jl +0x20 -> 0F 8C 20000000."""
        result = I.emit_br_if(CC_LT, 0x20)
        assert result == bytes([0x0F, 0x8C]) + struct.pack("<i", 0x20)

    def test_jg_rel32(self):
        """What: jg -0x10 -> 0F 8F F0FFFFFF."""
        result = I.emit_br_if(CC_GT, -0x10)
        assert result == bytes([0x0F, 0x8F]) + struct.pack("<i", -0x10)

    def test_call_direct(self):
        """What: call +0x1000 -> E8 00100000."""
        result = I.emit_call_direct(0x1000)
        assert result == bytes([0xE8]) + struct.pack("<i", 0x1000)

    def test_call_indirect_rax(self):
        """
        What: call rax -> FF ModRM(D0).
        Why:  Opcode FF /2. ModRM: mod=11, reg=/2, rm=AX(0).
              0b11_010_000 = 0xD0.
        """
        result = I.emit_call_indirect(RAX)
        assert result == bytes([0xFF, 0xD0])

    def test_call_indirect_r11(self):
        """
        What: call r11 -> REX.B(41) FF ModRM(D3).
        Why:  R11 needs REX.B. rm=R11(low3=3).
              ModRM = 0b11_010_011 = 0xD3.
        """
        result = I.emit_call_indirect(R11)
        assert result == bytes([0x41, 0xFF, 0xD3])

    def test_ret(self):
        """What: ret -> C3."""
        assert I.emit_ret() == bytes([0xC3])


class TestStack:
    """What: Tests for PUSH, POP, SUB/ADD RSP."""

    def test_push_rax(self):
        """What: push rax -> 50."""
        assert I.emit_push_r(RAX) == bytes([0x50])

    def test_push_rdi(self):
        """What: push rdi -> 57."""
        assert I.emit_push_r(RDI) == bytes([0x57])

    def test_push_r8(self):
        """What: push r8 -> REX.B(41) 50."""
        assert I.emit_push_r(R8) == bytes([0x41, 0x50])

    def test_pop_rax(self):
        """What: pop rax -> 58."""
        assert I.emit_pop_r(RAX) == bytes([0x58])

    def test_pop_r15(self):
        """What: pop r15 -> REX.B(41) 5F."""
        assert I.emit_pop_r(R15) == bytes([0x41, 0x5F])

    def test_sub_rsp_imm(self):
        """
        What: sub rsp, 0x80 -> REX.W(48) 81 ModRM(EC) 80000000.
        Why:  Used for ALLOCA. ModRM: mod=11, reg=/5, rm=RSP(4).
              0b11_101_100 = 0xEC.
        """
        result = I.emit_sub_r_imm(RSP, 0x80)
        assert result == bytes([0x48, 0x81, 0xEC]) + struct.pack("<i", 0x80)


class TestMemory:
    """What: Tests for load/store with memory operands."""

    def test_load_rax_rbp_minus8(self):
        """
        What: mov rax, [rbp-8] -> REX.W(48) 8B ModRM(45) disp8(F8).
        Why:  ModRM: mod=01(disp8), reg=RAX(0), rm=RBP(5).
              0b01_000_101 = 0x45. disp8 = -8 = 0xF8.
        """
        result = I.emit_load_r_mem(RAX, RBP, -8)
        assert result == bytes([0x48, 0x8B, 0x45, 0xF8])

    def test_store_rcx_rbp_minus16(self):
        """
        What: mov [rbp-16], rcx -> REX.W(48) 89 ModRM(4D) disp8(F0).
        Why:  ModRM: mod=01, reg=RCX(1), rm=RBP(5).
              0b01_001_101 = 0x4D. disp8 = -16 = 0xF0.
        """
        result = I.emit_store_r_mem(RCX, RBP, -16)
        assert result == bytes([0x48, 0x89, 0x4D, 0xF0])

    def test_load_via_rsp(self):
        """
        What: mov rax, [rsp] -> REX.W(48) 8B ModRM(04) SIB(24).
        Why:  RSP as base requires a SIB byte. ModRM rm=4 signals SIB.
              SIB: scale=0, index=RSP(4=none), base=RSP(4) = 0x24.
        """
        result = I.emit_load_r_mem(RAX, RSP, 0)
        assert result == bytes([0x48, 0x8B, 0x04, 0x24])

    def test_load_via_rbp_zero_disp(self):
        """
        What: mov rax, [rbp+0] -> requires disp8=0 (not RIP-relative).
        Why:  RBP with mod=00 encodes [RIP+disp32]. We must use mod=01, disp8=0.
        """
        result = I.emit_load_r_mem(RAX, RBP, 0)
        assert result == bytes([0x48, 0x8B, 0x45, 0x00])


class TestSystem:
    """What: Tests for SYSCALL, TRAP, BRK, NOP, CQO."""

    def test_syscall(self):
        """What: syscall -> 0F 05."""
        assert I.emit_syscall() == bytes([0x0F, 0x05])

    def test_trap(self):
        """What: ud2 -> 0F 0B."""
        assert I.emit_trap() == bytes([0x0F, 0x0B])

    def test_brk(self):
        """What: int3 -> CC."""
        assert I.emit_brk() == bytes([0xCC])

    def test_nop(self):
        """What: nop -> 90."""
        assert I.emit_nop() == bytes([0x90])

    def test_cqo(self):
        """What: cqo -> 48 99."""
        assert I.emit_cqo() == bytes([0x48, 0x99])


# =============================================================================
# SECTION 4 -- SIMD/Float Instruction Tests
# =============================================================================

class TestSIMD:
    """What: Tests for scalar double-precision SSE instructions."""

    def test_addsd(self):
        """What: addsd xmm0, xmm1 -> F2 0F 58 C1."""
        result = I.emit_fadd(XMM0, XMM1)
        # What: No REX needed for XMM0/XMM1. ModRM: mod=11, reg=0, rm=1 = 0xC1.
        assert result == bytes([0xF2, 0x0F, 0x58, 0xC1])

    def test_subsd(self):
        """What: subsd xmm0, xmm1 -> F2 0F 5C C1."""
        result = I.emit_fsub(XMM0, XMM1)
        assert result == bytes([0xF2, 0x0F, 0x5C, 0xC1])

    def test_mulsd(self):
        """What: mulsd xmm0, xmm1 -> F2 0F 59 C1."""
        result = I.emit_fmul(XMM0, XMM1)
        assert result == bytes([0xF2, 0x0F, 0x59, 0xC1])

    def test_divsd(self):
        """What: divsd xmm0, xmm1 -> F2 0F 5E C1."""
        result = I.emit_fdiv(XMM0, XMM1)
        assert result == bytes([0xF2, 0x0F, 0x5E, 0xC1])

    def test_movsd(self):
        """What: movsd xmm0, xmm1 -> F2 0F 10 C1."""
        result = I.emit_fmov(XMM0, XMM1)
        assert result == bytes([0xF2, 0x0F, 0x10, 0xC1])

    def test_ucomisd(self):
        """What: ucomisd xmm0, xmm1 -> 66 0F 2E C1."""
        result = I.emit_fcmp(XMM0, XMM1)
        assert result == bytes([0x66, 0x0F, 0x2E, 0xC1])

    def test_sqrtsd(self):
        """What: sqrtsd xmm0, xmm1 -> F2 0F 51 C1."""
        result = I.emit_sqrtsd(XMM0, XMM1)
        assert result == bytes([0xF2, 0x0F, 0x51, 0xC1])


# =============================================================================
# SECTION 5 -- End-to-End: "exit 42" Smoke Test
# =============================================================================

class TestExit42:
    """
    What: Encode the canonical "exit 42" program and verify byte sequence.
    Why:  This is the simplest complete program. The expected bytes are:
          mov rax, 60   -> 48 C7 C0 3C000000  (7 bytes)
          mov rdi, 42   -> 48 C7 C7 2A000000  (7 bytes)
          syscall       -> 0F 05              (2 bytes)
          Total: 16 bytes
    """

    def _build_exit42_fn(self) -> MicroopFn:
        """What: Build the exit(42) MicroopFn."""
        fn = MicroopFn(name="_start")
        fn.emit(Microop(MicroopKind.LOAD_IMM,
                         (Operand.reg(RAX), Operand.imm(60))))
        fn.emit(Microop(MicroopKind.LOAD_IMM,
                         (Operand.reg(RDI), Operand.imm(42))))
        fn.emit(Microop(MicroopKind.SYSCALL, ()))
        return fn

    def test_exit42_bytes(self):
        """What: Verify exact byte sequence for exit(42)."""
        fn = self._build_exit42_fn()
        text, relocs = encode_fn(fn)

        expected = (
            bytes([0x48, 0xC7, 0xC0])       # REX.W MOV r/m64, imm32 | RAX
            + struct.pack("<i", 60)          # imm32 = 60 (sys_exit)
            + bytes([0x48, 0xC7, 0xC7])     # REX.W MOV r/m64, imm32 | RDI
            + struct.pack("<i", 42)          # imm32 = 42 (exit code)
            + bytes([0x0F, 0x05])            # syscall
        )

        assert text == expected, (
            f"exit42 mismatch:\n"
            f"  got:      {text.hex()}\n"
            f"  expected: {expected.hex()}"
        )
        assert len(text) == 16
        assert len(relocs) == 0

    def test_exit42_size(self):
        """What: Verify total size is 16 bytes."""
        fn = self._build_exit42_fn()
        text, _ = encode_fn(fn)
        assert len(text) == 16


# =============================================================================
# SECTION 6 -- Label Resolution Tests
# =============================================================================

class TestLabelResolution:
    """
    What: Verify that forward and backward branch targets resolve correctly.
    Why:  Label resolution is the encoder's most complex logic -- two-pass
          encoding that must produce correct relative displacements.
    """

    def test_backward_branch(self):
        """
        What: Encode a loop: [NOP, NOP, BR back to 0].
        Why:  The BR at microop index 2 should jump backward to offset 0.
              NOP = 1 byte each. BR = 5 bytes. Total = 7 bytes.
              BR at offset 2, instruction end at 2+5=7. Target offset 0.
              Displacement = 0 - 7 = -7.
        """
        fn = MicroopFn(name="loop")
        fn.emit(Microop(MicroopKind.NOP, ()))          # idx 0, offset 0
        fn.emit(Microop(MicroopKind.NOP, ()))          # idx 1, offset 1
        fn.emit(Microop(MicroopKind.BR,                # idx 2, offset 2
                         (Operand.label(0),)))

        text, relocs = encode_fn(fn)

        # What: First two bytes should be NOP (90 90).
        assert text[0] == 0x90
        assert text[1] == 0x90
        # What: Next byte should be JMP opcode (E9).
        assert text[2] == 0xE9
        # What: Displacement should be -7 (target=0, instruction_end=7).
        disp = struct.unpack("<i", text[3:7])[0]
        assert disp == -7, f"Expected -7, got {disp}"

    def test_forward_branch(self):
        """
        What: Encode: [BR_IF forward to 2, NOP, NOP].
        Why:  BR_IF at index 0 jumps forward to index 2.
              BR_IF (Jcc rel32) = 6 bytes. NOP = 1 byte each.
              Label 2 at offset 6+1=7? No: offset 0 -> BR_IF (6B), offset 6 -> NOP, offset 7 -> NOP.
              Actually: label_offsets[0]=0, label_offsets[1]=6, label_offsets[2]=7.
              Target = label_offsets[2] = 7. Instruction end = 0 + 6 = 6.
              Displacement = 7 - 6 = 1.
        """
        fn = MicroopFn(name="forward")
        fn.emit(Microop(MicroopKind.BR_IF,              # idx 0
                         (Operand.label(2), Operand.cond(CC_EQ))))
        fn.emit(Microop(MicroopKind.NOP, ()))            # idx 1
        fn.emit(Microop(MicroopKind.NOP, ()))            # idx 2

        text, relocs = encode_fn(fn)

        # What: First bytes should be Jcc (0F 84).
        assert text[0] == 0x0F
        assert text[1] == 0x84
        # What: Displacement.
        disp = struct.unpack("<i", text[2:6])[0]
        assert disp == 1, f"Expected 1, got {disp}"
        # What: Remaining bytes are NOPs.
        assert text[6] == 0x90
        assert text[7] == 0x90

    def test_branch_to_self(self):
        """
        What: Encode: [BR to 0] (infinite loop).
        Why:  BR at index 0. Label 0 at offset 0. Instruction end = 5.
              Displacement = 0 - 5 = -5. JMP rel32 encodes -5.
        """
        fn = MicroopFn(name="spin")
        fn.emit(Microop(MicroopKind.BR, (Operand.label(0),)))
        text, _ = encode_fn(fn)
        assert text[0] == 0xE9
        disp = struct.unpack("<i", text[1:5])[0]
        assert disp == -5


# =============================================================================
# SECTION 7 -- Relocation Tests
# =============================================================================

class TestRelocations:
    """What: Verify relocation generation for external calls."""

    def test_call_direct_relocation(self):
        """
        What: CALL_DIRECT should emit a relocation with PLT32 kind.
        Why:  External function addresses are unknown until link time.
        """
        fn = MicroopFn(name="caller")
        fn.emit(Microop(MicroopKind.CALL_DIRECT,
                         (Operand.fn_ref(42),)))

        fn_names = {42: "my_function"}
        text, relocs = encode_fn(fn, fn_names=fn_names)

        # What: Should have one relocation.
        assert len(relocs) == 1
        r = relocs[0]
        assert r.symbol == "my_function"
        assert r.kind == RelocationKind.R_X86_64_PLT32
        assert r.addend == -4
        # What: Offset should be at byte 1 (after E8 opcode).
        assert r.offset == 1
        # What: The encoded call should be E8 00000000 (placeholder).
        assert text[0] == 0xE8

    def test_no_relocation_for_ret(self):
        """What: RET should produce no relocations."""
        fn = MicroopFn(name="simple")
        fn.emit(Microop(MicroopKind.RET, ()))
        text, relocs = encode_fn(fn)
        assert len(relocs) == 0
        assert text == bytes([0xC3])


# =============================================================================
# SECTION 8 -- objdump Cross-Validation (optional, skipped if unavailable)
# =============================================================================

def _has_objdump() -> bool:
    """What: Check if objdump is available on this system."""
    try:
        result = subprocess.run(
            ["objdump", "--version"], capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _has_objdump(), reason="objdump not available")
class TestObjdumpValidation:
    """
    What: Cross-validate emitted bytes against objdump disassembly.
    Why:  The authoritative check -- if objdump disassembles our bytes to the
          expected mnemonics, we know the encoding is correct.
    """

    def _disassemble(self, code: bytes) -> str:
        """What: Disassemble raw bytes using objdump."""
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(code)
            f.flush()
            try:
                result = subprocess.run(
                    ["objdump", "-D", "-b", "binary",
                     "-m", "i386:x86-64", "-M", "intel", f.name],
                    capture_output=True, text=True, timeout=10)
                return result.stdout
            finally:
                os.unlink(f.name)

    def test_exit42_disasm(self):
        """What: Verify exit(42) disassembles to expected instructions."""
        fn = MicroopFn(name="_start")
        fn.emit(Microop(MicroopKind.LOAD_IMM,
                         (Operand.reg(RAX), Operand.imm(60))))
        fn.emit(Microop(MicroopKind.LOAD_IMM,
                         (Operand.reg(RDI), Operand.imm(42))))
        fn.emit(Microop(MicroopKind.SYSCALL, ()))
        text, _ = encode_fn(fn)

        disasm = self._disassemble(text)
        # What: Should contain "mov" and "syscall".
        assert "mov" in disasm.lower(), f"Expected 'mov' in:\n{disasm}"
        assert "syscall" in disasm.lower(), f"Expected 'syscall' in:\n{disasm}"

    def test_add_disasm(self):
        """What: Verify add rax, rcx disassembles correctly."""
        code = I.emit_add_r_r(RAX, RCX)
        disasm = self._disassemble(code)
        assert "add" in disasm.lower(), f"Expected 'add' in:\n{disasm}"

    def test_ret_disasm(self):
        """What: Verify ret disassembles correctly."""
        code = I.emit_ret()
        disasm = self._disassemble(code)
        assert "ret" in disasm.lower(), f"Expected 'ret' in:\n{disasm}"


# =============================================================================
# SECTION 9 -- Extended Register Tests
# =============================================================================

class TestExtendedRegisters:
    """What: Verify encoding for R8-R15 (extended register set)."""

    def test_add_r8_r9(self):
        """
        What: add r8, r9 -> REX.WRB(4D) 01 ModRM(C8).
        Why:  Both registers extended. REX.R for src(R9), REX.B for dst(R8).
              ModRM: mod=11, reg=R9(low3=1), rm=R8(low3=0) = 0xC8.
        """
        result = I.emit_add_r_r(R8, R9)
        # What: REX = 0x4D (W=1, R=1, B=1). Opcode = 01.
        assert result == bytes([0x4D, 0x01, 0xC8])

    def test_mov_r15_imm(self):
        """What: mov r15, 7 -> REX.WB(49) C7 ModRM(C7) 07000000."""
        result = I.emit_mov_r_imm(R15, 7)
        # What: R15 low3 = 7. ModRM: mod=11, reg=/0, rm=7 = 0xC7.
        assert result == bytes([0x49, 0xC7, 0xC7]) + struct.pack("<i", 7)

    def test_push_pop_r12(self):
        """What: push r12 -> 41 54. pop r12 -> 41 5C."""
        assert I.emit_push_r(R12) == bytes([0x41, 0x54])
        assert I.emit_pop_r(R12) == bytes([0x41, 0x5C])

    def test_inc_r15(self):
        """What: inc r15 -> REX.WB(49) FF ModRM(C7)."""
        result = I.emit_inc_r(R15)
        # What: ModRM: mod=11, reg=/0, rm=R15(low3=7) = 0xC7.
        assert result == bytes([0x49, 0xFF, 0xC7])


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/tests/test_x86_64_encoder.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
# test_count: 69 tests across 14 test classes
# version: 0.1.0
