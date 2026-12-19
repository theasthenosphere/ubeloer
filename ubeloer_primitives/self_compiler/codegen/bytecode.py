"""
UBELoER v4.0.0 Phase 2.4 -- Bytecode Types
=============================================
What: All bytecode IR node types for the UBELoER self-compiler. Defines
      the Instruction enum (one variant per opcode), constant table entries,
      BytecodeFn (per-function instruction stream), BytecodeModule (per-module
      function collection), and BytecodeCrate (top-level compilation unit).
Why:  The bytecode is the portable compilation target between MIR (Pass 2.3)
      and MOM microop materialization (Pass 2.5). It is a flat, register-based
      instruction stream indexed by opcode numbers from loer_self.loer.

Opcode numbering:
    All opcode values come from the canonical opcode registry in
    opencode_harness/loer_self.loer. This file does NOT invent new opcodes
    for arithmetic or control flow -- it maps MIR operations to existing
    opcodes in the registry's defined ranges.

Owns: Opcode, Instruction, ConstKind, ConstEntry, Import, Export, BytecodeFn, BytecodeModule, BytecodeCrate
Depends on: __future__, dataclasses, typing, enum, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from enum import IntEnum

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span


# =============================================================================
# SECTION 1 -- Opcode Enum (from loer_self.loer registry)
# =============================================================================

class Opcode(IntEnum):
    """
    What: UBELoER bytecode opcodes mapped from the loer_self.loer registry.
    Why:  Each opcode has a canonical numeric value. The codegen emits these
          values; the interpreter and serializer consume them. No invented
          opcodes -- only those in the registry.

    Categories (per loer_self.loer):
        0x00-0x0F  Data movement    0x10-0x1F  Arithmetic
        0x30-0x3F  Control flow     0x40-0x4F  Function
        0x50-0x5F  Stack            0x60-0x6F  Compare/move/syscall
        0x70-0x82  Float/SSE        0x83-0x8F  Memory
        0x90-0x9F  Bitwise          0xB0-0xBE  Thread/string/print
        0xC0-0xCF  I/O              0xD0-0xD3  Module
        0xD9-0xDB  Error handling   0xE0-0xE1  Declarators
    """
    # What: Data movement (0x00-0x0F)
    NOP = 0x00
    LOAD = 0x01
    STORE = 0x02
    LOAD_MEM = 0x03

    # What: Arithmetic (0x10-0x1F)
    ADD = 0x10
    SUB = 0x11
    MUL = 0x12
    DIV = 0x13
    MOD = 0x14
    INC = 0x15
    DEC = 0x16
    NEG = 0x17
    # What: Unsigned divide / remainder (BUG 0.1). See bytecode.ub.
    UDIV = 0x18
    UMOD = 0x19
    # What: ADD/SUB-BY-IMMEDIATE (optimizer C2). operands = (dest, lhs, imm) with
    #       imm a COMPILE-TIME LITERAL (signed imm32) in operands[2]. dest = lhs OP
    #       imm. Emitted by _lower_binary_op when a scalar-int-constant RHS fits a
    #       sign-extended imm32 -> lowers to `add r,imm32` / `sub r,imm32` (encoder
    #       emit_add_r_imm / emit_sub_r_imm), eliminating the const Load. +1/-1 route
    #       to the shorter in-place INC_R/DEC_R. Mirrors bytecode.ub ADD_IMM/SUB_IMM.
    ADD_IMM = 0x1A
    SUB_IMM = 0x1B

    # What: Control flow (0x30-0x3F)
    JMP = 0x30
    JZ = 0x31
    JNZ = 0x32
    JG = 0x33
    JL = 0x34
    JGE = 0x35
    JLE = 0x36

    # What: Function (0x40-0x4F)
    CALL = 0x40
    RETURN = 0x41
    DEF = 0x42
    TAIL = 0x43
    CLOSURE_CREATE = 0x44
    CLOSURE_INVOKE = 0x45
    CLOSURE_ENV_LOAD = 0x46
    # What: Indirect function call through a register holding a function pointer.
    # Why:  Pass 2.22h fix -- distinguishes indirect calls (callee in vreg) from
    #       direct calls (callee by fn_id) at the bytecode level. Without this,
    #       a vreg number that happens to equal a valid fn_id silently misroutes
    #       to the wrong function at runtime.
    CALL_INDIRECT = 0x47

    # What: Stack (0x50-0x5F)
    PUSH = 0x50
    POP = 0x51

    # What: Compare / move (0x60-0x6F)
    CMP = 0x60
    MOV = 0x61
    TEST = 0x62
    EQ = 0x63
    NE = 0x64
    GT = 0x65
    LT = 0x66
    GE = 0x67
    LE = 0x68
    # What: Unsigned ordering compares. BUG A2 -- signed GT/LT/GE/LE emit JG/JL/
    #       JGE/JLE (SF/OF), wrong for u64/usize with the high bit set
    #       (u64::MAX > 1 returned 0). These map to _map_cmp with the UNSIGNED
    #       condition codes (ja/jae/jb/jbe). ==/!= are sign-agnostic so EQ/NE stay.
    UGT = 0x69
    ULT = 0x6A
    UGE = 0x6B
    ULE = 0x6C
    SYSCALL = 0x6F

    # What: Float (0x70-0x82)
    FLOAD = 0x70
    FSTORE = 0x71
    FADD = 0x72
    FSUB = 0x73
    FMUL = 0x74
    FDIV = 0x75
    FNEG = 0x76
    FLT = 0x77
    FGT = 0x78
    FLE = 0x79
    FGE = 0x7A
    FEQ = 0x7B
    FNE = 0x7C
    # What: Float<->int conversions (R149). FCVT_I2F = CVTSI2SD; FCVT_F2I = CVTTSD2SI.
    FCVT_I2F = 0x7D
    FCVT_F2I = 0x7E

    # What: Memory (0x83-0x8F)
    ALLOC = 0x83
    FREE = 0x84
    ALLOC_HEAP = 0x85
    FREE_HEAP = 0x86
    REALLOC_HEAP = 0x87
    STORE_BYTE_MEM = 0x88  # What: Store low byte of src to address in base_reg. Pass 2.23c2.
    LEA_FIELD = 0x89       # What: Compute address of field: dest = base + field_idx*8. Pass 2.24q3.
    STORE_EXTERN = 0x8A    # What: Store register to extern/static symbol. Operands: const_id, src_reg. Pass 2.24q6.
    LOAD_BYTE_MEM = 0x8B   # What: Load ONE zero-extended byte from address in base_reg. Operands: dest_reg, base_reg.
    #                        Why:  Mirror of codegen/bytecode.ub `LoadByteMem = 139`; the .ub backend has had
    #                              this opcode all along, the Python bootstrap did not. Needed by
    #                              _emit_puts_value (String length prefix read) so the compiler's own
    #                              String-formatted diagnostics survive into canon.elf.

    # What: Bitwise (0x90-0x9F)
    AND = 0x90
    OR = 0x91
    XOR = 0x92
    NOT = 0x93        # What: BOOLEAN not (XOR imm8=1). `!bool`.
    SHL = 0x94
    SHR = 0x95
    SAR = 0x96
    BIT_NOT = 0x97    # What: BITWISE complement (~x, NOT r/m64). `!int`. BUG 0.2.
    # What: SHIFT-BY-IMMEDIATE (optimizer o1a). operands = (reg, imm_count) where
    #       imm_count is a COMPILE-TIME LITERAL staged directly in operands[1] (not
    #       a vreg/const_id). Emitted by _emit_normalize_width for the i32 sign-
    #       extend (SHL 32; SAR 32) so the encoder fires the `shl r,imm8` form
    #       (one in-place microop, no RCX, not call-expanding) instead of the CL
    #       sequence. SHR_IMM unneeded (unsigned normalize masks via AND).
    SHL_IMM = 0x98
    SAR_IMM = 0x99
    # What: AND/OR/XOR-BY-IMMEDIATE (optimizer C2). operands = (dest, lhs, imm),
    #       imm a COMPILE-TIME LITERAL (signed imm32) in operands[2]. Twin of
    #       ADD_IMM/SUB_IMM for the bitwise ops (`x & 0xFF` masks). Lowers to
    #       `and r,imm32` / `or r,imm32` / `xor r,imm32`. Only when the constant
    #       equals the sign-extension of its low 32 bits. Mirrors bytecode.ub.
    AND_IMM = 0x9A
    OR_IMM = 0x9B
    XOR_IMM = 0x9C

    # What: String / print (0xB4-0xBE)
    PRINT = 0xBB
    PUTS = 0xBC
    EPRINT = 0xBD
    EPUTS = 0xBE

    # What: I/O (0xC0-0xCF)
    EXIT = 0xC0

    # What: Module system (0xD0-0xD3)
    MOD_LOAD = 0xD0
    MOD_RESOLVE = 0xD1

    # What: Error handling (0xD9-0xDB)
    PANIC = 0xD9
    TRY_QUESTION_MARK = 0xDB

    # What: Declarators (0xE0-0xE1)
    DATA = 0xE0
    STR_DECL = 0xE1

    # What: Runtime extension opcodes (0x100+ via 0xFF extension escape).
    # Why:  Non-primitive type operations for self-compilation. These use
    #       the 0xFF escape prefix in serialized form; in-memory they are
    #       plain IntEnum values > 0xFF.
    #
    # String operations (0x100-0x10F)
    ALLOC_STRING = 0x100    # What: Allocate string on heap. Operands: dest_reg, const_id.
    FREE_STRING = 0x101     # What: Free string from heap. Operands: src_reg.
    STRING_LEN = 0x102      # What: Get string byte length. Operands: dest_reg, src_reg.
    STRING_CONCAT = 0x103   # What: Concatenate two strings. Operands: dest_reg, lhs_reg, rhs_reg.
    STRING_PUSH_STR = 0x104 # What: Append to string. Operands: dest_reg, str_reg, append_reg.

    # Vec operations (0x110-0x11F)
    VEC_NEW = 0x110         # What: Create new Vec. Operands: dest_reg, capacity_reg.
    VEC_PUSH = 0x111        # What: Push element. Operands: vec_reg, element_reg.
    VEC_GET = 0x112         # What: Get element by index. Operands: dest_reg, vec_reg, idx_reg.
    VEC_SET = 0x113         # What: Set element by index. Operands: vec_reg, idx_reg, val_reg.
    VEC_LEN = 0x114         # What: Get Vec length. Operands: dest_reg, vec_reg.
    VEC_FREE = 0x115        # What: Free Vec. Operands: vec_reg.
    VEC_GET_BYTE = 0x116    # What: Get byte element by index (stride 1, zero-extend). Pass 2.24q5.
    VEC_SET_BYTE = 0x118    # What: Set byte element by index (stride 1, single-byte store). V2a.
                            #       Symmetric byte-stride store for VEC_GET_BYTE. Default VEC_SET
                            #       is stride-8, so a native Vec<u8> index write landed 8x off and
                            #       wrote 8 bytes -- broke the symtab st_value fixup (gdb).
    STR_SLICE = 0x117       # What: Slice string by range. Operands: dest_reg, str_reg, lo_reg, hi_reg. Pass 2.24q11.

    # Aggregate (struct/enum) operations (0x120-0x12F)
    AGGREGATE_NEW = 0x120   # What: Construct struct. Operands: dest_reg, n_fields, field_regs...
    FIELD_GET = 0x121       # What: Get struct field. Operands: dest_reg, struct_reg, field_idx.
    FIELD_SET = 0x122       # What: Set struct field. Operands: struct_reg, field_idx, val_reg.
    ENUM_NEW = 0x123        # What: Construct enum. Operands: dest_reg, tag, n_fields, field_regs...
    TAG_GET = 0x124         # What: Get enum discriminant. Operands: dest_reg, enum_reg.
    ENUM_FIELD_GET = 0x125  # What: Get enum payload field. Operands: dest_reg, enum_reg, field_idx.
    ENUM_FIELD_SET = 0x126  # What: Set enum payload field. Operands: enum_reg, field_idx, val_reg.

    # Reference/deref operations (0x130-0x13F)
    REF = 0x130             # What: Take reference (address-of). Operands: dest_reg, src_reg.
    DEREF = 0x131           # What: Dereference pointer. Operands: dest_reg, ptr_reg.


# =============================================================================
# SECTION 2 -- Instruction
# =============================================================================

@dataclass
class Instruction:
    """
    What: A single bytecode instruction with opcode and operands.
    Why:  The fundamental unit of the bytecode instruction stream. Each
          instruction has an opcode (from the Opcode enum) and a variable
          number of operands stored as a tuple. The operand format varies
          by opcode.

    Operand conventions:
        Register IDs: int (0-based virtual register)
        Const IDs: int (index into the module's const table)
        Label/target: int (instruction index within the function)
        Fn IDs: int (index into the module's function table, or resolved ID)
    """
    opcode: Opcode
    operands: Tuple[Any, ...] = ()
    source_span: Optional[Span] = None

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Instruction):
            return NotImplemented
        return self.opcode == other.opcode and self.operands == other.operands

    def __repr__(self) -> str:
        ops = ", ".join(str(o) for o in self.operands)
        return f"{self.opcode.name}({ops})"

    @staticmethod
    def load_const(reg: int, const_id: int,
                   span: Optional[Span] = None) -> Instruction:
        """What: Load a constant from the const table into a register."""
        return Instruction(Opcode.LOAD, (reg, const_id), span)

    @staticmethod
    def load_local(reg: int, local_id: int,
                   span: Optional[Span] = None) -> Instruction:
        """What: Load a local variable into a register."""
        return Instruction(Opcode.LOAD_MEM, (reg, local_id), span)

    @staticmethod
    def store_local(local_id: int, reg: int,
                    span: Optional[Span] = None) -> Instruction:
        """What: Store a register value into a local variable slot."""
        return Instruction(Opcode.STORE, (local_id, reg), span)

    @staticmethod
    def mov(dest: int, src: int,
            span: Optional[Span] = None) -> Instruction:
        """What: Copy value from src register to dest register."""
        return Instruction(Opcode.MOV, (dest, src), span)

    @staticmethod
    def binary_op(opcode: Opcode, dest: int, lhs: int, rhs: int,
                  span: Optional[Span] = None) -> Instruction:
        """What: Binary arithmetic/comparison operation."""
        return Instruction(opcode, (dest, lhs, rhs), span)

    @staticmethod
    def unary_op(opcode: Opcode, dest: int, src: int,
                 span: Optional[Span] = None) -> Instruction:
        """What: Unary operation (neg, not)."""
        return Instruction(opcode, (dest, src), span)

    @staticmethod
    def call(fn_id: int, arg_regs: Tuple[int, ...], dest_reg: int,
             span: Optional[Span] = None) -> Instruction:
        """What: Call a function by direct fn_id, passing arguments and receiving result."""
        return Instruction(Opcode.CALL, (fn_id, arg_regs, dest_reg), span)

    @staticmethod
    def call_indirect(vreg: int, arg_regs: Tuple[int, ...], dest_reg: int,
                      span: Optional[Span] = None) -> Instruction:
        """
        What: Indirect call through a function pointer held in a virtual register.
        Why:  Pass 2.22h -- when the callee is obtained by Copy/Move of a local
              (i.e., a function pointer in a vreg), encoding it as CALL_INDIRECT
              prevents the MOM adapter from confusing the vreg number with a
              direct fn_id. This eliminates 6 silent misrouting bugs where
              vreg < module function count caused wrong-function dispatch.
        """
        return Instruction(Opcode.CALL_INDIRECT, (vreg, arg_regs, dest_reg), span)

    @staticmethod
    def jump(target: int, span: Optional[Span] = None) -> Instruction:
        """What: Unconditional jump to instruction index."""
        return Instruction(Opcode.JMP, (target,), span)

    @staticmethod
    def jump_if_zero(cond_reg: int, target: int,
                     span: Optional[Span] = None) -> Instruction:
        """What: Jump if register is zero (false)."""
        return Instruction(Opcode.JZ, (cond_reg, target), span)

    @staticmethod
    def jump_if_nonzero(cond_reg: int, target: int,
                        span: Optional[Span] = None) -> Instruction:
        """What: Jump if register is nonzero (true)."""
        return Instruction(Opcode.JNZ, (cond_reg, target), span)

    @staticmethod
    def ret(reg: int, span: Optional[Span] = None) -> Instruction:
        """What: Return from function with value in register."""
        return Instruction(Opcode.RETURN, (reg,), span)

    @staticmethod
    def trap(msg_const_id: int,
             span: Optional[Span] = None) -> Instruction:
        """What: Panic/trap with message from const table."""
        return Instruction(Opcode.PANIC, (msg_const_id,), span)

    @staticmethod
    def nop(span: Optional[Span] = None) -> Instruction:
        """What: No operation."""
        return Instruction(Opcode.NOP, (), span)

    @staticmethod
    def alloc(dest_reg: int, size: int,
              span: Optional[Span] = None) -> Instruction:
        """What: Allocate memory for aggregate types."""
        return Instruction(Opcode.ALLOC, (dest_reg, size), span)

    @staticmethod
    def store_field(base_reg: int, field_idx: int, src_reg: int,
                    span: Optional[Span] = None) -> Instruction:
        """What: Store a register into a field of an aggregate at base_reg."""
        return Instruction(Opcode.STORE, (base_reg, field_idx, src_reg), span)

    @staticmethod
    def load_field(dest_reg: int, base_reg: int, field_idx: int,
                   span: Optional[Span] = None) -> Instruction:
        """What: Load a field from an aggregate at base_reg."""
        return Instruction(Opcode.LOAD_MEM, (dest_reg, base_reg, field_idx), span)

    @staticmethod
    def cmp_eq(dest: int, lhs: int, rhs: int,
               span: Optional[Span] = None) -> Instruction:
        """What: Compare equal, store bool result in dest."""
        return Instruction(Opcode.EQ, (dest, lhs, rhs), span)

    @staticmethod
    def push(reg: int, span: Optional[Span] = None) -> Instruction:
        """What: Push register onto stack."""
        return Instruction(Opcode.PUSH, (reg,), span)

    @staticmethod
    def pop(reg: int, span: Optional[Span] = None) -> Instruction:
        """What: Pop from stack into register."""
        return Instruction(Opcode.POP, (reg,), span)

    # -----------------------------------------------------------------
    # What: Runtime extension instruction constructors (Pass 2.13b)
    # -----------------------------------------------------------------

    @staticmethod
    def alloc_string(dest_reg: int, const_id: int,
                     span: Optional[Span] = None) -> Instruction:
        """What: Allocate/intern a string from const table onto the heap."""
        return Instruction(Opcode.ALLOC_STRING, (dest_reg, const_id), span)

    @staticmethod
    def free_string(src_reg: int,
                    span: Optional[Span] = None) -> Instruction:
        """What: Free a heap-allocated string."""
        return Instruction(Opcode.FREE_STRING, (src_reg,), span)

    @staticmethod
    def string_len(dest_reg: int, src_reg: int,
                   span: Optional[Span] = None) -> Instruction:
        """What: Get byte length of a heap string."""
        return Instruction(Opcode.STRING_LEN, (dest_reg, src_reg), span)

    @staticmethod
    def string_concat(dest_reg: int, lhs_reg: int, rhs_reg: int,
                      span: Optional[Span] = None) -> Instruction:
        """What: Concatenate two heap strings into a new one."""
        return Instruction(Opcode.STRING_CONCAT, (dest_reg, lhs_reg, rhs_reg), span)

    @staticmethod
    def vec_new(dest_reg: int, capacity_reg: int,
                span: Optional[Span] = None) -> Instruction:
        """What: Create a new Vec on the heap."""
        return Instruction(Opcode.VEC_NEW, (dest_reg, capacity_reg), span)

    @staticmethod
    def vec_push(vec_reg: int, element_reg: int,
                 span: Optional[Span] = None) -> Instruction:
        """What: Push an element onto a heap Vec."""
        return Instruction(Opcode.VEC_PUSH, (vec_reg, element_reg), span)

    @staticmethod
    def vec_get(dest_reg: int, vec_reg: int, idx_reg: int,
                span: Optional[Span] = None, trusted: bool = False) -> Instruction:
        """What: Get element from heap Vec by index (stride 8, qword load).
        Stage 2 bounds-check: trusted=True (a counted-loop read) appends a 4th
        operand (1) so MOM elides the bounds check; default 0 -> CHECKED VEC_GET."""
        ops = (dest_reg, vec_reg, idx_reg, 1) if trusted else (dest_reg, vec_reg, idx_reg)
        return Instruction(Opcode.VEC_GET, ops, span)

    @staticmethod
    def vec_get_byte(dest_reg: int, vec_reg: int, idx_reg: int,
                     span: Optional[Span] = None, trusted: bool = False) -> Instruction:
        """
        What: Get byte element from heap Vec by index (stride 1, zero-extending byte load).
        Why:  For u8 byte arrays (e.g., as_bytes() result), element size is 1 byte,
              not 8. Loads a single byte and zero-extends to register width.
              (Bug A.2 -- Pass 2.24q5)
        Stage 2 bounds-check: trusted=True appends a 4th operand (1) -> MOM elides
        the check; default 0 -> CHECKED VEC_GET_BYTE.
        """
        ops = (dest_reg, vec_reg, idx_reg, 1) if trusted else (dest_reg, vec_reg, idx_reg)
        return Instruction(Opcode.VEC_GET_BYTE, ops, span)

    @staticmethod
    def str_slice(dest_reg: int, str_reg: int, lo_reg: int, hi_reg: int,
                  span: Optional[Span] = None) -> Instruction:
        """
        What: Slice a string by range bounds [lo..hi].
        Why:  Range-indexed str slicing (`&str[start..end]`) must NOT go through
              VEC_GET, which treats the index as a scalar. STR_SLICE takes lo/hi
              as separate registers and produces a new substring heap pointer.
              (Pass 2.24q11 -- SIGSEGV fix for native codegen.)
        """
        return Instruction(Opcode.STR_SLICE, (dest_reg, str_reg, lo_reg, hi_reg), span)

    @staticmethod
    def vec_set(vec_reg: int, idx_reg: int, val_reg: int,
                span: Optional[Span] = None) -> Instruction:
        """What: Set element in heap Vec/array by index."""
        return Instruction(Opcode.VEC_SET, (vec_reg, idx_reg, val_reg), span)

    @staticmethod
    def vec_set_byte(vec_reg: int, idx_reg: int, val_reg: int,
                     span: Optional[Span] = None) -> Instruction:
        """
        What: Set byte element in heap Vec<u8> by index (stride 1, single-byte store).
        Why:  V2a -- the default VEC_SET multiplies the index by 8 and stores 8 bytes,
              so a `Vec<u8>` index write (`output[i] = byte` in
              ElfWriter._fixup_symtab_for_exec, compiled into the native canon) landed
              at idx*8 and clobbered 8 bytes -- the symtab st_value fixup never persisted
              in canon's emitted ELFs (stage2 st_value stayed a file offset, breaking
              gdb). Symmetric byte-stride store for VEC_GET_BYTE.
        """
        return Instruction(Opcode.VEC_SET_BYTE, (vec_reg, idx_reg, val_reg), span)

    @staticmethod
    def vec_len(dest_reg: int, vec_reg: int,
                span: Optional[Span] = None) -> Instruction:
        """What: Get length of a heap Vec."""
        return Instruction(Opcode.VEC_LEN, (dest_reg, vec_reg), span)

    @staticmethod
    def aggregate_new(dest_reg: int, n_fields: int,
                      field_regs: Tuple[int, ...] = (),
                      span: Optional[Span] = None) -> Instruction:
        """What: Construct a struct on the heap with given field values."""
        return Instruction(Opcode.AGGREGATE_NEW,
                           (dest_reg, n_fields) + field_regs, span)

    @staticmethod
    def field_get_ext(dest_reg: int, struct_reg: int, field_idx: int,
                      span: Optional[Span] = None) -> Instruction:
        """What: Get a field from a heap-allocated struct."""
        return Instruction(Opcode.FIELD_GET, (dest_reg, struct_reg, field_idx), span)

    @staticmethod
    def field_set_ext(struct_reg: int, field_idx: int, val_reg: int,
                      span: Optional[Span] = None) -> Instruction:
        """What: Set a field on a heap-allocated struct."""
        return Instruction(Opcode.FIELD_SET, (struct_reg, field_idx, val_reg), span)

    @staticmethod
    def enum_new(dest_reg: int, tag: int, n_fields: int,
                 field_regs: Tuple[int, ...] = (),
                 span: Optional[Span] = None) -> Instruction:
        """What: Construct an enum variant on the heap."""
        return Instruction(Opcode.ENUM_NEW,
                           (dest_reg, tag, n_fields) + field_regs, span)

    @staticmethod
    def tag_get(dest_reg: int, enum_reg: int,
                span: Optional[Span] = None) -> Instruction:
        """What: Get the discriminant tag from a heap enum."""
        return Instruction(Opcode.TAG_GET, (dest_reg, enum_reg), span)

    @staticmethod
    def ref_op(dest_reg: int, src_reg: int,
               span: Optional[Span] = None) -> Instruction:
        """What: Take reference (address-of) a value."""
        return Instruction(Opcode.REF, (dest_reg, src_reg), span)

    @staticmethod
    def deref_op(dest_reg: int, ptr_reg: int,
                 span: Optional[Span] = None) -> Instruction:
        """What: Dereference a pointer, loading the pointed-to value."""
        return Instruction(Opcode.DEREF, (dest_reg, ptr_reg), span)

    @staticmethod
    def store_byte_mem(base_reg: int, src_reg: int,
                       span: Optional[Span] = None) -> Instruction:
        """
        What: Store low byte of src_reg to memory address in base_reg.
        Why:  Pass 2.23c2 -- byte-width memory store for *ptr = val where
              ptr: &mut u8. Without this, store_byte writes 8 bytes (STORE_R)
              which corrupts adjacent bytes in the ELF buffer.
        """
        return Instruction(Opcode.STORE_BYTE_MEM, (base_reg, src_reg), span)

    @staticmethod
    def store_deref(base_reg: int, src_reg: int,
                    span: Optional[Span] = None) -> Instruction:
        """
        What: Store qword through a pointer: *ptr = val (64-bit write).
        Why:  Pass 2.23c2 -- generic deref-assign for pointer types where
              the pointee is 8 bytes (i64, usize, &T, etc). Uses STORE with
              field_idx=0 which maps to STORE_R [base + 0] in MOM.
        """
        return Instruction(Opcode.STORE, (base_reg, 0, src_reg), span)

    @staticmethod
    def lea_field(dest_reg: int, base_reg: int, field_idx: int,
                  span: Optional[Span] = None) -> Instruction:
        """
        What: Compute the address of a field in a heap-allocated aggregate.
        Why:  Pass 2.24q3 -- &mut self.field must produce the ADDRESS of the
              field (base + field_idx * 8), not the VALUE at that field. Without
              this, std::mem::replace receives the field's value as its pointer
              argument, causing a dereference of a data value as an address
              (segfault / wrong write target). This is the LEA analogue of
              load_field: same operand shape but produces address instead of value.
        """
        return Instruction(Opcode.LEA_FIELD, (dest_reg, base_reg, field_idx), span)

    @staticmethod
    def store_extern(const_id: int, src_reg: int,
                     span: Optional[Span] = None) -> Instruction:
        """
        What: Store a register value to an extern/static global symbol.
        Why:  Pass 2.24q6 -- same-file `static mut` variables need runtime writes.
              The const_id points to a ConstKind.EXTERN_REF entry whose value is
              the symbol name. The MOM adapter translates this to a STORE_EXTERN
              microop, and the x86_64 encoder emits mov [rip + disp32], reg with
              a PC32 relocation for the symbol.
        """
        return Instruction(Opcode.STORE_EXTERN, (const_id, src_reg), span)


# =============================================================================
# SECTION 3 -- Const Table Entry
# =============================================================================

class ConstKind(IntEnum):
    """What: Classification of constant table entries."""
    INT = 0
    FLOAT = 1
    BOOL = 2
    STRING = 3
    UNIT = 4
    CHAR = 5
    EXTERN_REF = 6  # What: Reference to an extern static symbol (linker-resolved)


@dataclass
class ConstEntry:
    """
    What: An entry in the module-level constant table.
    Why:  Constants (integers, floats, strings, booleans) are stored out-of-line
          in a shared table. Instructions reference constants by index.
    """
    kind: ConstKind
    value: Any  # What: int, float, bool, str, or None for unit
    type_tag: str = ""  # What: MIR type tag for type-aware interpretation

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, ConstEntry):
            return NotImplemented
        return (self.kind == other.kind and self.value == other.value
                and self.type_tag == other.type_tag)

    def __hash__(self) -> int:
        try:
            return hash((self.kind, self.value, self.type_tag))
        except TypeError:
            return hash((self.kind, str(self.value), self.type_tag))

    def __repr__(self) -> str:
        return f"Const({self.kind.name}, {self.value!r})"


# =============================================================================
# SECTION 4 -- Import / Export
# =============================================================================

@dataclass
class Import:
    """
    What: A cross-module import reference.
    Why:  Links are resolved at link time by matching imports to exports.
    """
    module_name: str
    item_name: str
    kind: str = "fn"  # What: "fn", "type", "const"

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Import):
            return NotImplemented
        return (self.module_name == other.module_name
                and self.item_name == other.item_name
                and self.kind == other.kind)


@dataclass
class Export:
    """
    What: A module-level exported symbol.
    Why:  Other modules import these symbols by name.
    """
    item_name: str
    kind: str = "fn"  # What: "fn", "type", "const"
    fn_id: Optional[int] = None  # What: Index into module's function table

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Export):
            return NotImplemented
        return (self.item_name == other.item_name
                and self.kind == other.kind)


# =============================================================================
# SECTION 5 -- BytecodeFn
# =============================================================================

@dataclass
class BytecodeFn:
    """
    What: A compiled function in bytecode form.
    Why:  Each MIR function body is compiled into a flat instruction stream
          with a known register count and local count. The source_map maps
          instruction indices back to MIR source spans for debugging.

    Fields:
        name: Mangled function name (includes monomorphization suffix)
        locals_count: Number of local variable slots
        regs_count: Number of virtual registers used
        instructions: Flat instruction stream
        source_map: instruction-index -> source Span
        is_generic: True if this is an uninstantiated template
    """
    name: str = ""
    locals_count: int = 0
    regs_count: int = 0
    param_count: int = 0  # What: Number of function parameters (from MIR arg_count).
                          # Why:  Pass 2.24q75 -- carries arity from MIR through bytecode
                          #       to MOM adapter, replacing _infer_param_count heuristic
                          #       which returned inflated counts (e.g., 34 for a 2-param fn)
                          #       due to high-indexed vregs read-before-written from CALL
                          #       argument tuples.
    param_count_known: bool = False
    # What: whether `param_count` above is a REAL answer or just its zero default.
    # Why:  ABSENT MUST BE DISTINGUISHABLE FROM ZERO. The old comment on
    #       param_count read "0 = unset (fallback to inference)" -- which made a
    #       genuinely NULLARY function indistinguishable from an unpopulated one.
    #       The adapter's `if param_count > 0` test then sent every zero-argument
    #       function into the inference heuristic, whose forward linear scan has no
    #       loop awareness and over-reports. That is the direct cause of the startup
    #       OOB (a zero-arg function emitting hundreds of stack-arg loads reading
    #       kilobytes above rbp). The 6-arg clamp bounded the damage; this removes
    #       the cause. Set ONLY by the MIR->bytecode lowerer, which knows arg_count.
    instructions: List[Instruction] = field(default_factory=list)
    source_map: Dict[int, Optional[Span]] = field(default_factory=dict)
    is_generic: bool = False

    def instruction_count(self) -> int:
        """What: Number of instructions in this function."""
        return len(self.instructions)

    def emit(self, instr: Instruction) -> int:
        """
        What: Append an instruction and return its index.
        Why:  Codegen emits instructions sequentially; the index is used
              for backpatching jump targets.
        """
        idx = len(self.instructions)
        self.instructions.append(instr)
        if instr.source_span is not None:
            self.source_map[idx] = instr.source_span
        return idx

    def patch_jump_target(self, instr_idx: int, new_target: int) -> None:
        """
        What: Backpatch a jump instruction's target.
        Why:  Forward jumps emit a placeholder target; once the target
              instruction is emitted, we patch the real offset.
        """
        instr = self.instructions[instr_idx]
        if instr.opcode == Opcode.JMP:
            self.instructions[instr_idx] = Instruction(
                Opcode.JMP, (new_target,), instr.source_span)
        elif instr.opcode == Opcode.JZ:
            self.instructions[instr_idx] = Instruction(
                Opcode.JZ, (instr.operands[0], new_target), instr.source_span)
        elif instr.opcode == Opcode.JNZ:
            self.instructions[instr_idx] = Instruction(
                Opcode.JNZ, (instr.operands[0], new_target), instr.source_span)

    def __repr__(self) -> str:
        return (f"BytecodeFn({self.name!r}, "
                f"{self.instruction_count()} instrs, "
                f"{self.regs_count} regs, "
                f"{self.locals_count} locals)")


# =============================================================================
# SECTION 6 -- BytecodeModule
# =============================================================================

@dataclass
class BytecodeModule:
    """
    What: A compiled module containing functions, constants, and linkage info.
    Why:  Modules are the unit of compilation and linking. Each source file
          compiles to one BytecodeModule.
    """
    name: str = ""
    functions: List[BytecodeFn] = field(default_factory=list)
    consts: List[ConstEntry] = field(default_factory=list)
    imports: List[Import] = field(default_factory=list)
    exports: List[Export] = field(default_factory=list)

    def add_const(self, entry: ConstEntry) -> int:
        """
        What: Add a constant to the table, returning its index.
        Why:  Deduplicates identical constants.
        """
        # What: Check for existing identical constant.
        for i, existing in enumerate(self.consts):
            if existing == entry:
                return i
        idx = len(self.consts)
        self.consts.append(entry)
        return idx

    def add_function(self, fn: BytecodeFn) -> int:
        """
        What: Add a function and return its index.
        Why:  Call instructions reference functions by index within the module.
        """
        idx = len(self.functions)
        self.functions.append(fn)
        return idx

    def fn_index_by_name(self, name: str) -> Optional[int]:
        """What: Look up a function index by name."""
        for i, fn in enumerate(self.functions):
            if fn.name == name:
                return i
        return None

    def function_count(self) -> int:
        """What: Number of functions in this module."""
        return len(self.functions)

    def total_instruction_count(self) -> int:
        """What: Total instructions across all functions."""
        return sum(fn.instruction_count() for fn in self.functions)

    def __repr__(self) -> str:
        return (f"BytecodeModule({self.name!r}, "
                f"{self.function_count()} fns, "
                f"{len(self.consts)} consts)")


# =============================================================================
# SECTION 7 -- BytecodeCrate
# =============================================================================

@dataclass
class BytecodeCrate:
    """
    What: The top-level bytecode compilation unit.
    Why:  Aggregates all modules in a crate with version and target metadata.
          This is the output of Pass 2.4 and the input to Pass 2.5 (MOM).
    """
    name: str = ""
    modules: List[BytecodeModule] = field(default_factory=list)
    version: str = "0.1.0"
    target_triple: str = "ubeloer-unknown-loer"

    def total_functions(self) -> int:
        """What: Total functions across all modules."""
        return sum(m.function_count() for m in self.modules)

    def total_instructions(self) -> int:
        """What: Total instructions across all modules."""
        return sum(m.total_instruction_count() for m in self.modules)

    def total_consts(self) -> int:
        """What: Total constants across all modules."""
        return sum(len(m.consts) for m in self.modules)

    def module_by_name(self, name: str) -> Optional[BytecodeModule]:
        """What: Look up a module by name."""
        for m in self.modules:
            if m.name == name:
                return m
        return None

    def __repr__(self) -> str:
        return (f"BytecodeCrate({self.name!r}, "
                f"{len(self.modules)} modules, "
                f"{self.total_functions()} fns, "
                f"{self.total_instructions()} instrs)")

    def __eq__(self, other: Any) -> bool:
        """What: Structural equality for round-trip testing."""
        if not isinstance(other, BytecodeCrate):
            return NotImplemented
        return (self.name == other.name
                and self.version == other.version
                and self.target_triple == other.target_triple
                and len(self.modules) == len(other.modules)
                and all(
                    m1.name == m2.name
                    and len(m1.functions) == len(m2.functions)
                    and len(m1.consts) == len(m2.consts)
                    for m1, m2 in zip(self.modules, other.modules)
                ))


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/bytecode.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: Opcode, Instruction, ConstKind, ConstEntry, Import, Export,
#          BytecodeFn, BytecodeModule, BytecodeCrate
# opcode_count: 57 base opcodes + 19 extension opcodes (0x100+) = 76 total
# version: 0.3.0 (Pass 2.22h: CALL_INDIRECT opcode for direct/indirect call disambiguation)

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
# Lines:      884
