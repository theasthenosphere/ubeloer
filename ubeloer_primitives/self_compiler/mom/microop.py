"""
UBELoER v4.0.0 Phase 2.5 -- Microop ABI Types
================================================
What: Hardware-level microop instruction types, register classes, target
      triple definitions, and container types (MicroopFn, MicroopModule,
      MicroopCrate). These are closer to RISC machine code than UBELoER
      bytecode -- each microop maps roughly 1:1 to a native instruction.
Why:  The microop layer is the handoff boundary to GEODE. GEODE's microop
      materializer takes a MicroopCrate and either interprets it (testing)
      or emits native machine code (production). The ABI is stable across
      UBELoER bytecode versions.

Design:
    - MicroopKind enum covers: memory, arithmetic, float, bitwise, branch,
      call, stack, atomic, SIMD, and system categories.
    - Each Microop has a kind + up to 4 operands (registers, immediates,
      or label references).
    - PhysReg identifies a physical register by class (GPR, XMM, stack)
      and index.
    - Target enum selects the hardware target (x86-64, ARM64, RISC-V).

Owns: Target, RegClass, PhysReg, MicroopKind, Operand, Microop, MicroopFn, DataSegment, Relocation, MicroopModule, MicroopCrate
Depends on: __future__, dataclasses, typing, enum, sys, os
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from enum import IntEnum, Enum

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)


# =============================================================================
# SECTION 1 -- Target Triple
# =============================================================================

class Target(Enum):
    """
    What: Hardware target for microop materialization.
    Why:  Register files, calling conventions, and instruction encodings differ
          per target. Stage 0 emits X86_64Linux; others scaffold for Phase 2.
    """
    X86_64Linux = "x86_64-linux"
    ARM64Linux = "aarch64-linux"
    RiscV64Linux = "riscv64-linux"


# =============================================================================
# SECTION 2 -- Register Classes
# =============================================================================

class RegClass(IntEnum):
    """
    What: Physical register class.
    Why:  GPR (general-purpose) and XMM (float/SIMD) have separate files on
          x86-64. Stack slots are a pseudo-class for spilled values.
    """
    GPR = 0       # What: General-purpose registers (RAX, RBX, ... R15)
    XMM = 1       # What: SSE/AVX float + SIMD registers (XMM0-XMM15)
    STACK = 2     # What: Stack spill slots (not real registers)
    FLAGS = 3     # What: Condition flags register (implicit, not directly addressed)


@dataclass(frozen=True)
class PhysReg:
    """
    What: A physical register identified by class and index.
    Why:  After register allocation, every operand refers to a PhysReg.
          The (cls, idx) pair uniquely identifies a register on the target.

    Convention (x86-64):
        GPR  0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI,
             8=R8, 9=R9, 10=R10, 11=R11, 12=R12, 13=R13, 14=R14, 15=R15
        XMM  0-15 = XMM0-XMM15
        STACK idx = frame offset in 8-byte slots
    """
    cls: RegClass
    idx: int

    def __repr__(self) -> str:
        if self.cls == RegClass.GPR:
            names = [
                "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
                "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15",
            ]
            name = names[self.idx] if 0 <= self.idx < len(names) else f"GPR{self.idx}"
            return name
        elif self.cls == RegClass.XMM:
            return f"XMM{self.idx}"
        elif self.cls == RegClass.STACK:
            return f"[RSP-{(self.idx + 1) * 8}]"
        return f"Reg({self.cls.name},{self.idx})"


# What: Named constants for common x86-64 registers.
# Why:  Readability in mapping code and tests.
RAX = PhysReg(RegClass.GPR, 0)
RCX = PhysReg(RegClass.GPR, 1)
RDX = PhysReg(RegClass.GPR, 2)
RBX = PhysReg(RegClass.GPR, 3)
RSP = PhysReg(RegClass.GPR, 4)
RBP = PhysReg(RegClass.GPR, 5)
RSI = PhysReg(RegClass.GPR, 6)
RDI = PhysReg(RegClass.GPR, 7)
R8 = PhysReg(RegClass.GPR, 8)
R9 = PhysReg(RegClass.GPR, 9)
R10 = PhysReg(RegClass.GPR, 10)
R11 = PhysReg(RegClass.GPR, 11)
R12 = PhysReg(RegClass.GPR, 12)
R13 = PhysReg(RegClass.GPR, 13)
R14 = PhysReg(RegClass.GPR, 14)
R15 = PhysReg(RegClass.GPR, 15)
XMM0 = PhysReg(RegClass.XMM, 0)
XMM1 = PhysReg(RegClass.XMM, 1)


# =============================================================================
# SECTION 3 -- Microop Kind Enum
# =============================================================================

class MicroopKind(IntEnum):
    """
    What: Hardware-level microop opcodes. Each maps approximately 1:1 to a
          native instruction on the target hardware.
    Why:  Unlike UBELoER bytecode (which is semantic), microops are
          mechanical -- they specify exactly which registers, addressing
          modes, and operations the hardware performs.

    Encoding: u16 opcode. Categories grouped by high nibble.
    """
    # What: Memory operations (0x00-0x0F)
    LOAD_R = 0x00        # load reg, [base + offset]
    STORE_R = 0x01       # store [base + offset], reg
    LOAD_IMM = 0x02      # load reg, immediate
    LOAD_CONST_REF = 0x03  # load reg, [data_segment + offset]
    LEA = 0x04           # load effective address
    LOAD_EXTERN = 0x05   # load reg, [rip + extern_symbol] -- RIP-relative global load
    STORE_BYTE_R = 0x06  # store byte [base + offset], reg (low 8 bits only)
    LOAD_BYTE_R = 0x07   # load byte [base + offset] -> reg (zero-extend). Pass 2.24q5.
    STORE_EXTERN = 0x08  # store reg, [rip + extern_symbol] -- RIP-relative global store. Pass 2.24q6.

    # What: Integer arithmetic (0x10-0x1F)
    ADD_R = 0x10
    SUB_R = 0x11
    MUL_R = 0x12         # What: imul (signed multiply)
    DIV_R = 0x13         # What: idiv (signed divide, uses RDX:RAX convention)
    MOD_R = 0x14         # What: remainder from idiv
    UDIV_R = 0x19        # What: div (UNSIGNED divide, xor rdx,rdx + /6). BUG 0.1.
    UMOD_R = 0x1A        # What: remainder from unsigned div. BUG 0.1.
    NEG_R = 0x15         # What: two's complement negate
    INC_R = 0x16
    DEC_R = 0x17
    MOV_R = 0x18         # What: register-to-register move

    # What: Float arithmetic (0x20-0x2F)
    FADD = 0x20
    FSUB = 0x21
    FMUL = 0x22
    FDIV = 0x23
    FNEG = 0x24
    FSQRT = 0x25
    FCMP = 0x26          # What: compare two floats, set flags
    FMOV = 0x27          # What: XMM-to-XMM or mem-to-XMM move
    FLOAD = 0x28         # What: load float from memory to XMM
    FSTORE = 0x29        # What: store XMM to memory
    FCVT_I2F = 0x2A      # What: convert int register to float XMM
    FCVT_F2I = 0x2B      # What: convert float XMM to int register
    MOVQ_TO_XMM = 0x2C   # What: MOVQ xmm, r64 (66 REX.W 0F 6E) -- GPR bits -> XMM
    MOVQ_FROM_XMM = 0x2D # What: MOVQ r64, xmm (66 REX.W 0F 7E) -- XMM -> GPR bits

    # What: Bitwise operations (0x30-0x3F)
    AND_R = 0x30
    OR_R = 0x31
    XOR_R = 0x32
    NOT_R = 0x33         # What: BOOLEAN not (XOR imm8=1, toggles bit 0). `!bool`.
    SHL_R = 0x34
    SHR_R = 0x35
    SAR_R = 0x36         # What: arithmetic right shift (sign-extending)
    BIT_NOT_R = 0x37     # What: BITWISE complement (~x, NOT r/m64). `!int`. BUG 0.2.

    # What: Branch / control flow (0x40-0x4F)
    BR = 0x40            # What: unconditional branch
    BR_IF = 0x41         # What: conditional branch (on flags)
    BR_TABLE = 0x42      # What: computed jump table
    CMP_R = 0x43         # What: compare two GPRs, set flags
    TEST_R = 0x44        # What: bitwise AND test, set flags (like x86 TEST)

    # What: Condition codes for BR_IF operand[1]
    # (stored as immediate in the instruction, not separate opcodes)
    # 0=EQ, 1=NE, 2=LT, 3=GT, 4=LE, 5=GE, 6=Z, 7=NZ

    # What: Call / return (0x50-0x5F)
    CALL_DIRECT = 0x50   # What: call to known function by ID
    CALL_INDIRECT = 0x51 # What: call via function pointer in register
    RET = 0x52           # What: return from function

    # What: Stack operations (0x60-0x6F)
    PUSH_R = 0x60
    POP_R = 0x61
    ALLOCA = 0x62        # What: allocate N bytes on stack, return pointer
    STORE_LOCAL = 0x63   # What: store to stack-frame local slot
    LOAD_LOCAL = 0x64    # What: load from stack-frame local slot

    # What: Atomic operations (0x70-0x7F) -- scaffolded for future
    ATOMIC_LOAD = 0x70
    ATOMIC_STORE = 0x71
    ATOMIC_CAS = 0x72
    ATOMIC_FADD = 0x73

    # What: SIMD operations (0x80-0x8F) -- scaffolded for future
    VLOAD = 0x80
    VSTORE = 0x81
    VADD = 0x82
    VSUB = 0x83
    VMUL = 0x84
    VFMA = 0x85
    VREDUCE = 0x86

    # What: System operations (0x90-0x9F)
    SYSCALL = 0x90
    TRAP = 0x91
    BRK = 0x92           # What: software breakpoint
    NOP = 0x93

    # What: Address-of-symbol (0x94) -- Closure Stage 0 fn-as-value reification.
    # Why:  LEA_SYM = `lea dst, [rip+disp32]` + R_X86_64_PC32 reloc against the
    #       symbol (a fn name). Near-clone of LOAD_EXTERN (which LOADS the value AT
    #       the symbol, opcode 0x8B); LEA_SYM takes the ADDRESS itself (opcode 0x8D),
    #       so a named-fn-as-value lands its real .text code address in a GPR vreg
    #       for an indirect call. Appended at the end to keep prior discriminants stable.
    LEA_SYM = 0x94


# =============================================================================
# SECTION 4 -- Microop Operand
# =============================================================================

@dataclass
class Operand:
    """
    What: A single operand for a microop instruction.
    Why:  Operands can be registers, immediates, memory references, or
          label/function references. The tag distinguishes them.

    Tags:
        "reg"   -> PhysReg
        "imm"   -> int (immediate value)
        "label" -> int (microop index for branch targets)
        "fn"    -> int (function ID for CALL_DIRECT)
        "mem"   -> (PhysReg base, int offset) for memory addressing
        "cond"  -> int (condition code for BR_IF)
        "data"  -> int (data segment offset for LOAD_CONST_REF)
        "sym"   -> str (linker symbol name for LOAD_EXTERN)
    """
    tag: str
    value: Any

    def __repr__(self) -> str:
        if self.tag == "reg":
            return str(self.value)
        elif self.tag == "imm":
            return f"#{self.value}"
        elif self.tag == "label":
            return f"@{self.value}"
        elif self.tag == "fn":
            return f"fn#{self.value}"
        elif self.tag == "mem":
            base, offset = self.value
            return f"[{base}+{offset}]"
        elif self.tag == "cond":
            names = ["eq", "ne", "lt", "gt", "le", "ge", "z", "nz"]
            idx = self.value if 0 <= self.value < len(names) else self.value
            return f".{names[idx]}" if isinstance(idx, int) and idx < len(names) else f".cc{idx}"
        elif self.tag == "data":
            return f"data@{self.value}"
        elif self.tag == "sym":
            return f"sym({self.value})"
        return f"{self.tag}({self.value})"

    @staticmethod
    def reg(r: PhysReg) -> Operand:
        """What: Register operand."""
        return Operand("reg", r)

    @staticmethod
    def imm(val: int) -> Operand:
        """What: Immediate operand."""
        return Operand("imm", val)

    @staticmethod
    def label(idx: int) -> Operand:
        """What: Label (branch target) operand."""
        return Operand("label", idx)

    @staticmethod
    def fn_ref(fn_id: int) -> Operand:
        """What: Function reference operand."""
        return Operand("fn", fn_id)

    @staticmethod
    def mem(base: PhysReg, offset: int) -> Operand:
        """What: Memory operand (base + offset)."""
        return Operand("mem", (base, offset))

    @staticmethod
    def cond(cc: int) -> Operand:
        """What: Condition code operand for BR_IF."""
        return Operand("cond", cc)

    @staticmethod
    def data_ref(offset: int) -> Operand:
        """What: Data segment reference operand."""
        return Operand("data", offset)

    @staticmethod
    def sym_ref(name: str) -> Operand:
        """
        What: Linker symbol reference operand.
        Why:  Used by LOAD_EXTERN to reference an extern static variable by name.
              The encoder emits a RIP-relative load with a relocation for the symbol.
        """
        return Operand("sym", name)


# What: Condition code constants for BR_IF.
CC_EQ = 0
CC_NE = 1
CC_LT = 2
CC_GT = 3
CC_LE = 4
CC_GE = 5
CC_Z = 6
CC_NZ = 7
# What: Unsigned ordering condition codes. BUG A2 -- u64/usize compares need
#       ja/jae/jb/jbe (CF/ZF), not the signed jg/jl/jge/jle (SF/OF).
CC_UGT = 8
CC_ULT = 9
CC_UGE = 10
CC_ULE = 11
# What: Parity (unordered) condition codes. NaN bug -- UCOMISD sets PF=1 when
#       either operand is NaN (unordered). CC_P -> JP (0F 8A), CC_NP -> JNP
#       (0F 8B). Used by the PF-aware float-compare lowering so NaN compares
#       follow IEEE semantics (== false, != true, all ordering false on NaN).
CC_P = 12
CC_NP = 13


# =============================================================================
# SECTION 5 -- Microop Instruction
# =============================================================================

@dataclass
class Microop:
    """
    What: A single hardware-level microop instruction.
    Why:  The fundamental unit of the microop instruction stream. Each
          microop has a kind (opcode), up to 4 operands, and an optional
          comment for debug output.
    """
    kind: MicroopKind
    operands: Tuple[Operand, ...] = ()
    comment: str = ""

    def __repr__(self) -> str:
        ops = ", ".join(str(o) for o in self.operands)
        c = f"  ; {self.comment}" if self.comment else ""
        return f"{self.kind.name} {ops}{c}"


# =============================================================================
# SECTION 6 -- MicroopFn
# =============================================================================

@dataclass
class MicroopFn:
    """
    What: A compiled function in microop form.
    Why:  Each BytecodeFn is lowered to a MicroopFn with physical registers,
          a concrete frame layout, and prologue/epilogue microops.

    Fields:
        name: Mangled function name
        microops: Flat microop instruction stream
        register_count: Number of physical registers used (GPR + XMM)
        const_refs: Data segment offsets used by this function
        frame_size: Stack frame size in bytes (including alignment padding)
        prologue_len: Number of microops in the prologue
        epilogue_start: Index of first epilogue microop
    """
    name: str = ""
    microops: List[Microop] = field(default_factory=list)
    register_count: int = 0
    const_refs: List[int] = field(default_factory=list)
    frame_size: int = 0
    locals_count: int = 0
    prologue_len: int = 0
    epilogue_start: int = 0

    def microop_count(self) -> int:
        """What: Number of microops in this function."""
        return len(self.microops)

    def emit(self, mop: Microop) -> int:
        """What: Append a microop and return its index."""
        idx = len(self.microops)
        self.microops.append(mop)
        return idx

    def __repr__(self) -> str:
        return (f"MicroopFn({self.name!r}, "
                f"{self.microop_count()} mops, "
                f"frame={self.frame_size}B)")


# =============================================================================
# SECTION 7 -- MicroopModule
# =============================================================================

@dataclass
class DataSegment:
    """
    What: A materialized data segment (constants, string literals, etc.).
    Why:  Constants from the bytecode const table become read-only data
          that microops reference by offset.
    """
    data: bytes = b""
    entries: List[Tuple[int, int]] = field(default_factory=list)
    # What: List of (offset, size) pairs for each entry
    string_offsets: set = field(default_factory=set)
    # What: Offsets of STRING const entries — must not be treated as integer immediates

    def total_size(self) -> int:
        """What: Total size of the data segment in bytes."""
        return len(self.data)


@dataclass
class Relocation:
    """
    What: A relocation entry for cross-function/cross-module references.
    Why:  Function addresses are not known until link time. Relocations
          mark positions in the microop stream that need patching.
    """
    microop_fn_idx: int     # What: Which function contains the relocation
    microop_idx: int        # What: Which microop within the function
    operand_idx: int        # What: Which operand to patch
    target_fn_name: str     # What: Name of the target function
    kind: str = "fn_addr"   # What: "fn_addr" or "data_offset"


@dataclass
class MicroopModule:
    """
    What: A compiled module containing microop functions and data segments.
    Why:  Parallel to BytecodeModule, but at the hardware level.
    """
    name: str = ""
    functions: List[MicroopFn] = field(default_factory=list)
    data_segment: DataSegment = field(default_factory=DataSegment)
    relocations: List[Relocation] = field(default_factory=list)
    # What: Pass 2.24q6 -- names of same-file static mut variables that need .bss allocation.
    # Why:  The ELF writer must emit defined .bss symbols for these so the linker can
    #       resolve LOAD_EXTERN/STORE_EXTERN relocations against them. Without this,
    #       same-file statics are treated as undefined externals (like __ubeloer_argc)
    #       which only works if another .o file defines them.
    bss_symbols: List[str] = field(default_factory=list)
    # What: Initializer VALUES for the statics named in bss_symbols, index-aligned.
    # Why:  A `static mut X: i64 = 9;` used to reach the emitter as a bare NAME, so
    #       its slot was zero-filled and X read 0 -- the initializer was silently
    #       dropped. Kept as a PARALLEL list rather than widening bss_symbols to
    #       pairs because every consumer indexes bss_symbols as a list of names.
    #       DEFAULTED, so the several kwargs constructors elsewhere (emit/elf tests,
    #       mom tests, emit/elf/__main__.py) need no edit; a module that supplies no
    #       inits behaves exactly as before.
    bss_inits: List[int] = field(default_factory=list)

    def function_count(self) -> int:
        """What: Number of functions in this module."""
        return len(self.functions)

    def total_microop_count(self) -> int:
        """What: Total microops across all functions."""
        return sum(fn.microop_count() for fn in self.functions)

    def __repr__(self) -> str:
        return (f"MicroopModule({self.name!r}, "
                f"{self.function_count()} fns, "
                f"{self.total_microop_count()} mops)")


# =============================================================================
# SECTION 8 -- MicroopCrate
# =============================================================================

@dataclass
class MicroopCrate:
    """
    What: Top-level microop compilation unit (output of Pass 2.5).
    Why:  Aggregates all modules with target metadata. This is the input
          to GEODE's microop materializer.
    """
    name: str = ""
    modules: List[MicroopModule] = field(default_factory=list)
    target: Target = Target.X86_64Linux
    version: str = "0.1.0"

    def total_functions(self) -> int:
        """What: Total functions across all modules."""
        return sum(m.function_count() for m in self.modules)

    def total_microops(self) -> int:
        """What: Total microops across all modules."""
        return sum(m.total_microop_count() for m in self.modules)

    def module_by_name(self, name: str) -> Optional[MicroopModule]:
        """What: Look up a module by name."""
        for m in self.modules:
            if m.name == name:
                return m
        return None

    def __repr__(self) -> str:
        return (f"MicroopCrate({self.name!r}, "
                f"target={self.target.value}, "
                f"{len(self.modules)} modules, "
                f"{self.total_functions()} fns, "
                f"{self.total_microops()} mops)")


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/microop.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: MicroopKind, Microop, Operand, PhysReg, RegClass, Target,
#          MicroopFn, MicroopModule, MicroopCrate, DataSegment, Relocation,
#          CC_EQ-CC_NZ, RAX-R15, XMM0-XMM1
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
# Lines:      546
