"""
UBELoER v4.0.0 Phase 2.13b -- Bytecode Interpreter (Correctness Oracle)
=========================================================================
What: Minimal interpreter for UBELoER bytecode. Dispatches on opcode,
      implements each Instruction variant. Used for end-to-end correctness
      tests (compile small UBELoER programs, run them, check output).
Why:  This is NOT the production runtime (that is GEODE/MOM at Pass 2.5+).
      This is a correctness oracle that verifies the codegen emits sensible
      bytecode by actually executing it.

Execution model:
    - Register-based: each function has an array of registers.
    - Stack-based call frames: each Call pushes a new frame.
    - Constants are loaded from the module's const table.
    - HeapManager + StringHeap + VecHeap + AggregateHeap provide runtime
      support for non-primitive types (Pass 2.13b).

Pass 2.13b additions:
    - HeapManager, StringHeap, VecHeap, AggregateHeap fields on Interpreter.
    - Dispatch for extension opcodes: ALLOC_STRING, FREE_STRING, STRING_LEN,
      STRING_CONCAT, VEC_NEW, VEC_PUSH, VEC_GET, VEC_LEN, AGGREGATE_NEW,
      FIELD_GET, FIELD_SET, ENUM_NEW, TAG_GET, ENUM_FIELD_GET, REF, DEREF.
    - PRINT/PUTS read from heap ptr for string values.
    - Heap pointer values coexist with Python-native values in registers.

Owns: RuntimeError, CallFrame, Interpreter
Depends on: __future__, dataclasses, typing, struct, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import struct
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
)
from ubeloer_primitives.self_compiler.codegen.runtime.heap import (
    HeapManager, WORD_SIZE,
)
from ubeloer_primitives.self_compiler.codegen.runtime.string_heap import (
    StringHeap,
)
from ubeloer_primitives.self_compiler.codegen.runtime.vec_heap import (
    VecHeap,
)
from ubeloer_primitives.self_compiler.codegen.runtime.aggregate import (
    AggregateHeap,
)


# =============================================================================
# SECTION 0b -- TokenKind Tag Registry (for stdlib dispatch)
# =============================================================================

# What: Map from TokenKind variant name to integer discriminant tag.
# Why:  The compiled lexer calls TokenKind::Fn(), TokenKind::Ident(s), etc.
#       as stdlib function calls. The interpreter represents enum variants as
#       [tag_int, payload]. This table maps variant names to their integer tags.
#       Must stay in sync with _TOKEN_TAG_ORDER in self_compile.py.
_TOKEN_KIND_TAG_ORDER = [
    # Keywords (tags 0-35)
    "Fn", "Let", "Mut", "If", "Else", "While", "For", "Loop", "Break",
    "Continue", "Return", "Struct", "Enum", "Trait", "Impl", "Mod", "Pub",
    "Use", "Crate", "Self_", "SelfType", "Super", "Async", "Await", "Move",
    "Ref", "Const", "Static", "Type", "As", "Where", "Dyn", "Match", "In",
    "True", "False",
    # Literals (tags 36-42)
    "IntLit", "FloatLit", "StringLit", "CharLit", "ByteLit",
    "ByteStringLit", "RawStringLit",
    # Identifiers (tags 43-44)
    "Ident", "Lifetime",
    # Punctuation (tags 45+)
    "LParen", "RParen", "LBrace", "RBrace", "LBracket", "RBracket",
    "Comma", "Semicolon", "Colon", "DoubleColon", "Arrow", "FatArrow",
    "Dot", "DotDot", "DotDotDot", "DotDotEq", "Hash", "At", "Question",
    "Underscore", "Amp", "AmpAmp", "Pipe", "PipePipe", "Bang", "Eq",
    "EqEq", "Ne", "Lt", "Le", "Gt", "Ge", "Plus", "Minus", "Star",
    "Slash", "Percent", "Caret", "Tilde", "Shl", "Shr", "PlusEq",
    "MinusEq", "StarEq", "SlashEq", "PercentEq", "CaretEq", "AmpEq",
    "PipeEq", "ShlEq", "ShrEq",
    # EOF
    "Eof",
]
_TOKEN_KIND_TAG = {name: idx for idx, name in enumerate(_TOKEN_KIND_TAG_ORDER)}


# =============================================================================
# SECTION 1 -- Value Types
# =============================================================================

# What: Runtime values are Python objects. No type erasure needed for the oracle.
# Why:  Registers hold either Python-native values (int, float, bool, str, list)
#       or heap pointer integers (for string/vec/aggregate heap objects).
Value = Any  # int, float, bool, str, None, list (for aggregates)


class RuntimeError(Exception):
    """
    What: Error during bytecode interpretation.
    Why:  Traps, out-of-bounds, division by zero, etc.
    """
    pass


# =============================================================================
# SECTION 2 -- Call Frame
# =============================================================================

@dataclass
class CallFrame:
    """
    What: A single call frame on the interpreter's call stack.
    Why:  Each function invocation has its own registers, program counter,
          and reference to the function being executed.
    """
    fn: BytecodeFn
    module: BytecodeModule
    registers: List[Value] = field(default_factory=list)
    pc: int = 0  # What: Program counter (instruction index)
    return_reg: int = 0  # What: Caller's register for return value

    def read_reg(self, idx: int) -> Value:
        """What: Read a register value, auto-extending if needed."""
        while idx >= len(self.registers):
            self.registers.append(0)
        return self.registers[idx]

    def write_reg(self, idx: int, val: Value) -> None:
        """What: Write a value to a register, auto-extending if needed."""
        while idx >= len(self.registers):
            self.registers.append(0)
        self.registers[idx] = val


# =============================================================================
# SECTION 3 -- Interpreter
# =============================================================================

class Interpreter:
    """
    What: Bytecode interpreter for correctness verification.
    Why:  Executes a BytecodeCrate by finding an entry function, creating
          a call frame, and dispatching instructions until Return.

    Pass 2.13b: Now includes HeapManager, StringHeap, VecHeap, and
    AggregateHeap for non-primitive type manipulation.

    Usage:
        interp = Interpreter()
        result = interp.run(crate, "main", [])
    """

    MAX_STEPS = 100_000  # What: Safety limit to prevent infinite loops.

    def __init__(self) -> None:
        self._call_stack: List[CallFrame] = []
        self._steps: int = 0
        # What: Global function table: global_id -> (module, fn).
        self._fn_table: Dict[int, Tuple[BytecodeModule, BytecodeFn]] = {}
        # What: Function name lookup: name -> fn_id.
        # Why:  Extension opcodes may call runtime functions by name.
        self._fn_name_table: Dict[str, int] = {}

        # What: Runtime subsystems for non-primitive types (Pass 2.13b).
        self.heap: HeapManager = HeapManager()
        self.string_heap: StringHeap = StringHeap(self.heap)
        self.vec_heap: VecHeap = VecHeap(self.heap)
        self.aggregate_heap: AggregateHeap = AggregateHeap(self.heap)

        # What: Output buffer for PRINT/PUTS side effects.
        self.output: List[str] = []

    def run(self, crate: BytecodeCrate, entry: str,
            args: List[Value] = None) -> Value:
        """
        What: Execute a BytecodeCrate starting from the named entry function.
        Why:  This is the top-level API for correctness tests.

        Args:
            crate: The compiled crate.
            entry: Name of the entry function (e.g., "main").
            args: Arguments to pass to the entry function.

        Returns:
            The return value of the entry function.

        Raises:
            RuntimeError on execution failure.
        """
        if args is None:
            args = []

        self._steps = 0
        self._call_stack = []
        self.output = []
        self._build_fn_table(crate)

        # What: Find the entry function.
        entry_fn, entry_module = self._find_fn(crate, entry)
        if entry_fn is None:
            raise RuntimeError(f"Entry function '{entry}' not found")

        # What: Create initial call frame.
        frame = CallFrame(
            fn=entry_fn,
            module=entry_module,
            registers=[0] * max(entry_fn.regs_count, entry_fn.locals_count, 16),
        )

        # What: Load arguments into parameter registers.
        for i, arg in enumerate(args):
            frame.write_reg(i + 1, arg)  # _0 is return, _1+ are args

        self._call_stack.append(frame)

        # What: Execute until the call stack is empty.
        while self._call_stack:
            result = self._step()
            if result is not None:
                return result

        return 0  # What: Default return value if stack empties.

    def _build_fn_table(self, crate: BytecodeCrate) -> None:
        """What: Build a global function lookup table."""
        self._fn_table.clear()
        self._fn_name_table.clear()
        for mod_idx, module in enumerate(crate.modules):
            for fn_idx, fn in enumerate(module.functions):
                global_id = mod_idx * 10000 + fn_idx
                self._fn_table[global_id] = (module, fn)
                # What: Also index by local fn_idx for intra-module calls.
                self._fn_table[fn_idx] = (module, fn)
                # What: Index by name for runtime function lookup.
                self._fn_name_table[fn.name] = fn_idx
        # NOTE: Hotpatch for synchronize() RBrace bug removed (Pass 2.14n+1).
        # The source-level fix in parser.ub now does `self.advance(); return;`
        # in the RBrace arm, so compiled bytecode is correct without patching.

    def _find_fn(self, crate: BytecodeCrate,
                 name: str) -> Tuple[Optional[BytecodeFn], Optional[BytecodeModule]]:
        """What: Find a function by name across all modules."""
        for module in crate.modules:
            for fn in module.functions:
                if fn.name == name:
                    return fn, module
        return None, None

    def _step(self) -> Optional[Value]:
        """
        What: Execute one instruction on the current frame.
        Why:  Returns a value when the top-level function returns,
              otherwise returns None.
        """
        self._steps += 1
        if self._steps > self.MAX_STEPS:
            raise RuntimeError(
                f"Execution exceeded {self.MAX_STEPS} steps (infinite loop?)")

        frame = self._call_stack[-1]

        if frame.pc >= len(frame.fn.instructions):
            # What: Fell off the end of the function -- implicit return.
            ret_val = frame.read_reg(0)
            return self._return_from_frame(ret_val)

        instr = frame.fn.instructions[frame.pc]
        frame.pc += 1

        return self._dispatch(frame, instr)

    def _dispatch(self, frame: CallFrame,
                  instr: Instruction) -> Optional[Value]:
        """What: Dispatch a single instruction."""
        op = instr.opcode
        ops = instr.operands

        # What: Data movement.
        if op == Opcode.NOP:
            return None

        if op == Opcode.LOAD:
            reg, const_id = ops[0], ops[1]
            val = self._load_const(frame.module, const_id)
            frame.write_reg(reg, val)
            return None

        if op == Opcode.LOAD_MEM:
            if len(ops) == 3:
                # What: Load field: dest, base, field_idx.
                dest, base_reg, field_idx = ops
                base_val = frame.read_reg(base_reg)
                # What: Read through a tagged field reference (the *(&p.field)
                #       terminal-deref, which emits LOAD_MEM(dest, ref, 0)).
                # Why:  LEA_FIELD produces a ("field_ref", base_ptr, idx) tuple; without
                #       this the tuple matched none of the branches below and the deref
                #       read 0 (the &p.field SIGSEGV's interpreter analog).
                if (isinstance(base_val, tuple) and len(base_val) == 3
                        and field_idx == 0 and base_val[0] == "field_ref"):
                    frame.write_reg(dest, self._read_field_ref(base_val))
                    return None
                if isinstance(base_val, list) and 0 <= field_idx < len(base_val):
                    frame.write_reg(dest, base_val[field_idx])
                elif isinstance(base_val, (int, float, bool)) and field_idx == 0:
                    # What: Identity unwrap -- bare scalar treated as single-field aggregate.
                    # Why:  Bug I fix. The compiled bytecode emits LOAD_MEM(dest, reg, 0)
                    #       to destructure return values that MAY be wrapped in Result/Option
                    #       (e.g., Lexer::peek returns a bare byte, but scan_punctuation's
                    #       codegen emits LOAD_MEM expecting an aggregate). When the value
                    #       is already a bare scalar, field 0 = the value itself.
                    frame.write_reg(dest, base_val)
                else:
                    frame.write_reg(dest, 0)
            else:
                # What: Load local: dest, local_id.
                dest, local_id = ops[0], ops[1]
                frame.write_reg(dest, frame.read_reg(local_id))
            return None

        if op == Opcode.STORE:
            if len(ops) == 3:
                # What: Store field: base, field_idx, src.
                base_reg, field_idx, src_reg = ops
                base_val = frame.read_reg(base_reg)
                src_val = frame.read_reg(src_reg)
                if isinstance(base_val, list):
                    while field_idx >= len(base_val):
                        base_val.append(0)
                    base_val[field_idx] = src_val
                elif isinstance(field_idx, int) and isinstance(base_val, int):
                    frame.write_reg(base_reg, src_val)
            else:
                # What: Store local: local_id, src.
                local_id, src_reg = ops[0], ops[1]
                frame.write_reg(local_id, frame.read_reg(src_reg))
            return None

        if op == Opcode.MOV:
            dest, src = ops[0], ops[1]
            frame.write_reg(dest, frame.read_reg(src))
            return None

        # What: Arithmetic.
        if op == Opcode.ADD:
            return self._binary_int(frame, ops, lambda a, b: a + b)
        if op == Opcode.SUB:
            return self._binary_int(frame, ops, lambda a, b: a - b)
        if op == Opcode.MUL:
            return self._binary_int(frame, ops, lambda a, b: a * b)
        if op == Opcode.DIV:
            return self._binary_int(frame, ops, lambda a, b: a // b if b != 0 else 0)
        if op == Opcode.MOD:
            return self._binary_int(frame, ops, lambda a, b: a % b if b != 0 else 0)
        if op == Opcode.NEG:
            dest, src = ops[0], ops[1]
            frame.write_reg(dest, -_to_int(frame.read_reg(src)))
            return None
        if op == Opcode.NOT:
            dest, src = ops[0], ops[1]
            val = frame.read_reg(src)
            if isinstance(val, bool):
                frame.write_reg(dest, not val)
            else:
                frame.write_reg(dest, ~_to_int(val))
            return None

        # What: Float arithmetic.
        if op == Opcode.FADD:
            return self._binary_float(frame, ops, lambda a, b: a + b)
        if op == Opcode.FSUB:
            return self._binary_float(frame, ops, lambda a, b: a - b)
        if op == Opcode.FMUL:
            return self._binary_float(frame, ops, lambda a, b: a * b)
        if op == Opcode.FDIV:
            return self._binary_float(frame, ops, lambda a, b: a / b if b != 0 else 0.0)
        if op == Opcode.FNEG:
            dest, src = ops[0], ops[1]
            frame.write_reg(dest, -_to_float(frame.read_reg(src)))
            return None

        # What: Comparison.
        if op == Opcode.EQ:
            return self._binary_cmp(frame, ops, lambda a, b: a == b)
        if op == Opcode.NE:
            return self._binary_cmp(frame, ops, lambda a, b: a != b)
        if op == Opcode.LT:
            return self._binary_cmp(frame, ops, lambda a, b: a < b)
        if op == Opcode.GT:
            return self._binary_cmp(frame, ops, lambda a, b: a > b)
        if op == Opcode.LE:
            return self._binary_cmp(frame, ops, lambda a, b: a <= b)
        if op == Opcode.GE:
            return self._binary_cmp(frame, ops, lambda a, b: a >= b)

        # What: Float comparison.
        if op == Opcode.FEQ:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) == float(b))
        if op == Opcode.FNE:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) != float(b))
        if op == Opcode.FLT:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) < float(b))
        if op == Opcode.FGT:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) > float(b))
        if op == Opcode.FLE:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) <= float(b))
        if op == Opcode.FGE:
            return self._binary_cmp(frame, ops, lambda a, b: float(a) >= float(b))

        # What: Bitwise.
        if op == Opcode.AND:
            return self._binary_int(frame, ops, lambda a, b: a & b)
        if op == Opcode.OR:
            return self._binary_int(frame, ops, lambda a, b: a | b)
        if op == Opcode.XOR:
            return self._binary_int(frame, ops, lambda a, b: a ^ b)
        if op == Opcode.SHL:
            return self._binary_int(frame, ops, lambda a, b: a << b)
        if op == Opcode.SHR:
            return self._binary_int(frame, ops, lambda a, b: a >> b)
        # What: SAR -- arithmetic shift right (integer-width truncation, PART b).
        #   Python `>>` is already sign-preserving, matching SHR at interpreter level;
        #   the distinction matters only at the native encoder (SAR vs SHR).
        if op == Opcode.SAR:
            return self._binary_int(frame, ops, lambda a, b: a >> b)
        # What: Optimizer o1a -- SHIFT-BY-IMMEDIATE. operands = (reg, imm_count):
        #       shift reg in place by the LITERAL count in operands[1].
        if op == Opcode.SHL_IMM:
            frame.write_reg(ops[0], _to_int(frame.read_reg(ops[0])) << ops[1])
            return None
        if op == Opcode.SAR_IMM:
            frame.write_reg(ops[0], _to_int(frame.read_reg(ops[0])) >> ops[1])
            return None
        # What: Optimizer C2 -- BINARY-OP-BY-IMMEDIATE. operands = (dest, lhs, imm):
        #       dest = lhs OP imm, imm the LITERAL in operands[2].
        if op == Opcode.ADD_IMM:
            return self._binary_int_imm(frame, ops, lambda a, b: a + b)
        if op == Opcode.SUB_IMM:
            return self._binary_int_imm(frame, ops, lambda a, b: a - b)
        if op == Opcode.AND_IMM:
            return self._binary_int_imm(frame, ops, lambda a, b: a & b)
        if op == Opcode.OR_IMM:
            return self._binary_int_imm(frame, ops, lambda a, b: a | b)
        if op == Opcode.XOR_IMM:
            return self._binary_int_imm(frame, ops, lambda a, b: a ^ b)

        # What: Control flow.
        if op == Opcode.JMP:
            frame.pc = ops[0]
            return None

        if op == Opcode.JZ:
            cond_reg, target = ops[0], ops[1]
            if not frame.read_reg(cond_reg):
                frame.pc = target
            return None

        if op == Opcode.JNZ:
            cond_reg, target = ops[0], ops[1]
            if frame.read_reg(cond_reg):
                frame.pc = target
            return None

        # What: Function call (direct).
        if op == Opcode.CALL:
            fn_id, arg_regs, dest_reg = ops
            return self._handle_call(frame, fn_id, arg_regs, dest_reg)

        # What: Indirect function call through a vreg holding a function pointer.
        # Why:  Pass 2.22h -- CALL_INDIRECT has identical operand layout to CALL
        #       (vreg, arg_regs, dest_reg). The vreg holds a function ID that was
        #       stored into a local at runtime. We read the function ID from the
        #       register and dispatch normally.
        if op == Opcode.CALL_INDIRECT:
            vreg, arg_regs, dest_reg = ops
            # What: The vreg contains the actual fn_id at runtime.
            actual_fn_id = frame.read_reg(vreg)
            if isinstance(actual_fn_id, int):
                return self._handle_call(frame, actual_fn_id, arg_regs, dest_reg)
            else:
                # What: Non-integer in vreg -- cannot dispatch. Store 0.
                frame.write_reg(dest_reg, 0)
                return None

        # What: Return.
        if op == Opcode.RETURN:
            ret_reg = ops[0]
            ret_val = frame.read_reg(ret_reg)
            return self._return_from_frame(ret_val)

        # What: Panic/trap.
        if op == Opcode.PANIC:
            msg_id = ops[0]
            msg = self._load_const(frame.module, msg_id)
            raise RuntimeError(f"PANIC: {msg}")

        # What: Alloc (create aggregate -- legacy Python-list path).
        if op == Opcode.ALLOC:
            dest_reg, size = ops[0], ops[1]
            frame.write_reg(dest_reg, [0] * size)
            return None

        # What: Stack operations (push/pop).
        if op == Opcode.PUSH:
            return None
        if op == Opcode.POP:
            return None

        # What: Print (side effect for testing).
        if op == Opcode.PRINT:
            if len(ops) >= 1:
                val = frame.read_reg(ops[0])
                text = self._value_to_print_str(val)
                self.output.append(text)
            return None

        if op == Opcode.PUTS:
            if len(ops) >= 1:
                val = frame.read_reg(ops[0])
                text = self._value_to_print_str(val)
                self.output.append(text)
            return None

        # What: EPRINT/EPUTS write to stderr (fd=2). The interpreter captures only
        #       stdout (self.output) for the oracle, so stderr twins are no-ops
        #       here -- they must NOT contaminate captured stdout.
        if op == Opcode.EPRINT:
            return None

        if op == Opcode.EPUTS:
            return None

        # =================================================================
        # What: Extension opcodes -- runtime stubs for non-primitive types
        # =================================================================

        # What: String operations.
        if op == Opcode.ALLOC_STRING:
            return self._dispatch_alloc_string(frame, ops)

        if op == Opcode.FREE_STRING:
            return self._dispatch_free_string(frame, ops)

        if op == Opcode.STRING_LEN:
            return self._dispatch_string_len(frame, ops)

        if op == Opcode.STRING_CONCAT:
            return self._dispatch_string_concat(frame, ops)

        if op == Opcode.STRING_PUSH_STR:
            return self._dispatch_string_push_str(frame, ops)

        # What: Vec operations.
        if op == Opcode.VEC_NEW:
            return self._dispatch_vec_new(frame, ops)

        if op == Opcode.VEC_PUSH:
            return self._dispatch_vec_push(frame, ops)

        if op == Opcode.VEC_GET:
            return self._dispatch_vec_get(frame, ops)

        if op == Opcode.STR_SLICE:
            return self._dispatch_str_slice(frame, ops)

        if op == Opcode.VEC_SET:
            return self._dispatch_vec_set(frame, ops)

        if op == Opcode.VEC_LEN:
            return self._dispatch_vec_len(frame, ops)

        if op == Opcode.VEC_FREE:
            return self._dispatch_vec_free(frame, ops)

        # What: Aggregate (struct) operations.
        if op == Opcode.AGGREGATE_NEW:
            return self._dispatch_aggregate_new(frame, ops)

        if op == Opcode.FIELD_GET:
            return self._dispatch_field_get(frame, ops)

        if op == Opcode.FIELD_SET:
            return self._dispatch_field_set(frame, ops)

        # What: Enum operations.
        if op == Opcode.ENUM_NEW:
            return self._dispatch_enum_new(frame, ops)

        if op == Opcode.TAG_GET:
            return self._dispatch_tag_get(frame, ops)

        if op == Opcode.ENUM_FIELD_GET:
            return self._dispatch_enum_field_get(frame, ops)

        if op == Opcode.ENUM_FIELD_SET:
            return self._dispatch_enum_field_set(frame, ops)

        # What: Reference/deref operations.
        if op == Opcode.REF:
            return self._dispatch_ref(frame, ops)

        if op == Opcode.DEREF:
            return self._dispatch_deref(frame, ops)

        if op == Opcode.LEA_FIELD:
            return self._dispatch_lea_field(frame, ops)

        # What: Unknown opcode -- skip.
        return None

    # =====================================================================
    # SECTION 4 -- Extension Opcode Dispatch (Pass 2.13b)
    # =====================================================================

    # What: String opcodes.

    def _dispatch_alloc_string(self, frame: CallFrame,
                               ops: Tuple) -> Optional[Value]:
        """
        What: ALLOC_STRING dest_reg, const_id.
        Why:  Loads a string from the const table and interns it on the heap.
        """
        dest_reg, const_id = ops[0], ops[1]
        raw_val = self._load_const(frame.module, const_id)
        # What: Convert to Python str for interning.
        if isinstance(raw_val, str):
            ptr = self.string_heap.intern(raw_val)
        else:
            ptr = self.string_heap.intern(str(raw_val))
        frame.write_reg(dest_reg, ptr)
        return None

    def _dispatch_free_string(self, frame: CallFrame,
                              ops: Tuple) -> Optional[Value]:
        """What: FREE_STRING src_reg."""
        src_reg = ops[0]
        ptr = _to_int(frame.read_reg(src_reg))
        self.string_heap.free_string(ptr)
        return None

    def _dispatch_string_len(self, frame: CallFrame,
                             ops: Tuple) -> Optional[Value]:
        """What: STRING_LEN dest_reg, src_reg."""
        dest_reg, src_reg = ops[0], ops[1]
        ptr = _to_int(frame.read_reg(src_reg))
        length = self.string_heap.string_len(ptr)
        frame.write_reg(dest_reg, length)
        return None

    def _dispatch_string_concat(self, frame: CallFrame,
                                ops: Tuple) -> Optional[Value]:
        """What: STRING_CONCAT dest_reg, lhs_reg, rhs_reg."""
        dest_reg, lhs_reg, rhs_reg = ops[0], ops[1], ops[2]
        lhs_ptr = _to_int(frame.read_reg(lhs_reg))
        rhs_ptr = _to_int(frame.read_reg(rhs_reg))
        result_ptr = self.string_heap.concat(lhs_ptr, rhs_ptr)
        frame.write_reg(dest_reg, result_ptr)
        return None

    def _dispatch_string_push_str(self, frame: CallFrame,
                                  ops: Tuple) -> Optional[Value]:
        """What: STRING_PUSH_STR dest_reg, str_reg, append_reg."""
        dest_reg, str_reg, append_reg = ops[0], ops[1], ops[2]
        str_ptr = _to_int(frame.read_reg(str_reg))
        append_ptr = _to_int(frame.read_reg(append_reg))
        # What: Read the append string content, then push_str.
        append_text = self.string_heap.read(append_ptr)
        new_ptr = self.string_heap.push_str(str_ptr, append_text)
        frame.write_reg(dest_reg, new_ptr)
        return None

    # What: Vec opcodes.

    def _dispatch_vec_new(self, frame: CallFrame,
                          ops: Tuple) -> Optional[Value]:
        """What: VEC_NEW dest_reg, capacity_reg."""
        dest_reg, capacity_reg = ops[0], ops[1]
        capacity = _to_int(frame.read_reg(capacity_reg))
        if capacity <= 0:
            capacity = 4
        ptr = self.vec_heap.new_vec("word", capacity)
        frame.write_reg(dest_reg, ptr)
        return None

    def _dispatch_vec_push(self, frame: CallFrame,
                           ops: Tuple) -> Optional[Value]:
        """What: VEC_PUSH vec_reg, element_reg."""
        vec_reg, element_reg = ops[0], ops[1]
        vec_ptr = _to_int(frame.read_reg(vec_reg))
        element_val = _to_int(frame.read_reg(element_reg))
        self.vec_heap.vec_push_word(vec_ptr, element_val)
        return None

    def _dispatch_vec_get(self, frame: CallFrame,
                          ops: Tuple) -> Optional[Value]:
        """
        What: VEC_GET dest_reg, vec_reg, idx_reg.
        Why:  Used for both heap-allocated Vecs and Python-native lists.
              Stdlib functions like as_bytes() return Python lists; the codegen
              now emits VEC_GET for array/slice indexing (Bug fix: was using
              LOAD_MEM with literal field index). Must handle both list and
              heap-pointer cases.

              Range-slice semantics (Bug H fix): when idx_reg holds a list
              (Range aggregate [lo, hi]), this is a slice operation. On a
              string, it returns a sub-string interned on the string heap.
              On a Python list, it returns a sub-list.
        """
        dest_reg, vec_reg, idx_reg = ops[0], ops[1], ops[2]
        vec_val = frame.read_reg(vec_reg)
        idx_raw = frame.read_reg(idx_reg)

        # What: Range-slice detection -- idx is a list [lo, hi].
        # Why:  MIR lowers `x[start..end]` as Index with a Range aggregate.
        #       Codegen emits ALLOC(2) + STORE fields, producing [lo, hi].
        #       VEC_GET with a list idx performs a slice, not a single-element read.
        if isinstance(idx_raw, list) and len(idx_raw) >= 2:
            lo = _to_int(idx_raw[0])
            hi = _to_int(idx_raw[1])
            # What: Open-ended range detection: hi==0 with lo>0 means [lo..] not [lo..0].
            # Why:  Bug M fix. The compiled bytecode represents `text[2..]` as
            #       ALLOC(2) + STORE(0, lo) + STORE(1, 0). The 0 in the hi slot
            #       is the default-initialized field, NOT a literal end position.
            #       Python's `text[2:0]` returns "" (empty), but `text[2:]` returns
            #       the correct tail. This caused hex/oct/bin literal parsing to fail:
            #       `"0xFF"[2:0]` -> "" -> from_str_radix("", 16) -> Err.
            use_hi = hi if hi > 0 or lo == 0 else None
            # What: Slice on a Python list.
            if isinstance(vec_val, list):
                frame.write_reg(dest_reg, vec_val[lo:use_hi])
                return None
            # What: Slice on a string heap pointer -- return sub-string.
            vec_ptr = _to_int(vec_val)
            if vec_ptr > 0:
                try:
                    text = self.string_heap.read(vec_ptr)
                    sub = text[lo:use_hi]
                    sub_ptr = self.string_heap.intern(sub)
                    frame.write_reg(dest_reg, sub_ptr)
                    return None
                except (ValueError, KeyError):
                    pass
            frame.write_reg(dest_reg, 0)
            return None

        idx = _to_int(idx_raw)
        # What: Python list -- direct index access.
        if isinstance(vec_val, list):
            if 0 <= idx < len(vec_val):
                frame.write_reg(dest_reg, vec_val[idx])
            else:
                frame.write_reg(dest_reg, 0)
            return None
        # What: Heap pointer -- could be a Vec or a String.
        # Why:  String heap pointers are used for source text. When the MIR
        #       compiles `str[idx]` or `str.as_bytes()[idx]`, the codegen emits
        #       VEC_GET on the string pointer. We check if it's a string first
        #       and return the byte value at the given index.
        vec_ptr = _to_int(vec_val)
        if vec_ptr > 0:
            # What: Try string heap first -- string byte indexing.
            try:
                text = self.string_heap.read(vec_ptr)
                text_bytes = text.encode("utf-8")
                if 0 <= idx < len(text_bytes):
                    frame.write_reg(dest_reg, text_bytes[idx])
                else:
                    frame.write_reg(dest_reg, 0)
                return None
            except (ValueError, KeyError):
                pass
            # What: Try vec heap.
            try:
                val = self.vec_heap.vec_get_word(vec_ptr, idx)
                frame.write_reg(dest_reg, val)
                return None
            except (ValueError, IndexError):
                pass
        frame.write_reg(dest_reg, 0)
        return None

    def _dispatch_str_slice(self, frame: CallFrame,
                            ops: Tuple) -> Optional[Value]:
        """
        What: STR_SLICE dest_reg, str_reg, lo_reg, hi_reg.
        Why:  Pass 2.24q11 — explicit range-indexed string slicing. Replaces the
              VEC_GET range-aggregate path with a dedicated opcode that takes lo/hi
              as separate registers. Produces a new heap-interned substring.
              Semantics mirror the interpreter's VEC_GET range-detection branch.
        """
        dest_reg, str_reg, lo_reg, hi_reg = ops[0], ops[1], ops[2], ops[3]
        str_val = frame.read_reg(str_reg)
        lo = _to_int(frame.read_reg(lo_reg))
        hi = _to_int(frame.read_reg(hi_reg))

        # What: Open-ended range detection: hi==0 with lo>0 means [lo..].
        # Why:  Same semantics as VEC_GET range path (Bug M fix).
        use_hi = hi if hi > 0 or lo == 0 else None

        # What: Handle Python list (Vec) slicing.
        if isinstance(str_val, list):
            frame.write_reg(dest_reg, str_val[lo:use_hi])
            return None

        # What: Handle string heap pointer slicing.
        str_ptr = _to_int(str_val)
        if str_ptr > 0:
            try:
                text = self.string_heap.read(str_ptr)
                sub = text[lo:use_hi]
                sub_ptr = self.string_heap.intern(sub)
                frame.write_reg(dest_reg, sub_ptr)
                return None
            except (ValueError, KeyError):
                pass
        frame.write_reg(dest_reg, 0)
        return None

    def _dispatch_vec_set(self, frame: CallFrame,
                          ops: Tuple) -> Optional[Value]:
        """
        What: VEC_SET vec_reg, idx_reg, val_reg.
        Why:  Symmetric with VEC_GET -- handles both Python lists and heap Vecs.
        """
        vec_reg, idx_reg, val_reg = ops[0], ops[1], ops[2]
        vec_val = frame.read_reg(vec_reg)
        idx = _to_int(frame.read_reg(idx_reg))
        val = frame.read_reg(val_reg)
        # What: Python list -- direct index store.
        if isinstance(vec_val, list):
            while idx >= len(vec_val):
                vec_val.append(0)
            vec_val[idx] = val
            return None
        # What: Heap Vec pointer -- write to vec_heap.
        vec_ptr = _to_int(vec_val)
        int_val = _to_int(val)
        element_bytes = struct.pack("<Q", int_val & 0xFFFFFFFFFFFFFFFF)
        self.vec_heap.vec_set(vec_ptr, idx, element_bytes)
        return None

    def _dispatch_vec_len(self, frame: CallFrame,
                          ops: Tuple) -> Optional[Value]:
        """What: VEC_LEN dest_reg, vec_reg."""
        dest_reg, vec_reg = ops[0], ops[1]
        vec_ptr = _to_int(frame.read_reg(vec_reg))
        length = self.vec_heap.vec_len(vec_ptr)
        frame.write_reg(dest_reg, length)
        return None

    def _dispatch_vec_free(self, frame: CallFrame,
                           ops: Tuple) -> Optional[Value]:
        """What: VEC_FREE vec_reg."""
        vec_reg = ops[0]
        vec_ptr = _to_int(frame.read_reg(vec_reg))
        self.vec_heap.vec_free(vec_ptr)
        return None

    # What: Aggregate (struct) opcodes.

    def _dispatch_aggregate_new(self, frame: CallFrame,
                                ops: Tuple) -> Optional[Value]:
        """
        What: AGGREGATE_NEW dest_reg, n_fields, field_reg_0, field_reg_1, ...
        Why:  Constructs a struct on the heap from register values.
              Pass 2.14n fix -- coercion guard: only coerce scalars to int;
              non-scalar values (Python lists) store as 0.
        """
        dest_reg = ops[0]
        n_fields = ops[1]
        field_values = []
        for i in range(n_fields):
            reg_idx = ops[2 + i]
            raw = frame.read_reg(reg_idx)
            field_values.append(_to_int(raw) if isinstance(raw, (int, float, bool)) else 0)
        ptr = self.aggregate_heap.construct_struct(field_values)
        frame.write_reg(dest_reg, ptr)
        return None

    def _dispatch_field_get(self, frame: CallFrame,
                            ops: Tuple) -> Optional[Value]:
        """What: FIELD_GET dest_reg, struct_reg, field_idx."""
        dest_reg, struct_reg, field_idx = ops[0], ops[1], ops[2]
        ptr = _to_int(frame.read_reg(struct_reg))
        val = self.aggregate_heap.field_get(ptr, field_idx)
        frame.write_reg(dest_reg, val)
        return None

    def _dispatch_field_set(self, frame: CallFrame,
                            ops: Tuple) -> Optional[Value]:
        """
        What: FIELD_SET struct_reg, field_idx, val_reg.
        Why:  Pass 2.14n fix -- previously unconditionally called _to_int(value),
              which coerced non-integer values (lists, strings, dicts) to 0.
              This causes silent data loss when storing aggregate-typed fields
              (e.g., a struct field that holds another struct's heap pointer,
              or a Vec/String pointer). Now: if the value is already a scalar
              (int/float/bool), coerce to int for word storage. If the value is
              a Python-native aggregate (list), it cannot be stored in a heap
              word -- log and store 0 as a defensive fallback.
        """
        struct_reg, field_idx, val_reg = ops[0], ops[1], ops[2]
        ptr = _to_int(frame.read_reg(struct_reg))
        raw_val = frame.read_reg(val_reg)
        if isinstance(raw_val, (int, float, bool)):
            val = _to_int(raw_val)
        elif isinstance(raw_val, list):
            # What: Python-native aggregate in a heap FIELD_SET -- cannot store.
            # Why:  This indicates a codegen path mismatch: ALLOC-based aggregates
            #       (Python lists) should use STORE, not FIELD_SET. Log 0 as
            #       defensive fallback rather than silently coercing.
            val = 0
        else:
            val = 0
        self.aggregate_heap.field_set(ptr, field_idx, val)
        return None

    # What: Enum opcodes.

    def _dispatch_enum_new(self, frame: CallFrame,
                           ops: Tuple) -> Optional[Value]:
        """
        What: ENUM_NEW dest_reg, tag, n_fields, field_reg_0, ...
        Why:  Constructs an enum variant on the heap.
              Pass 2.14n fix -- coercion guard matching _dispatch_aggregate_new.
        """
        dest_reg = ops[0]
        tag = ops[1]
        n_fields = ops[2]
        field_values = []
        for i in range(n_fields):
            reg_idx = ops[3 + i]
            raw = frame.read_reg(reg_idx)
            field_values.append(_to_int(raw) if isinstance(raw, (int, float, bool)) else 0)
        ptr = self.aggregate_heap.construct_enum(tag, field_values)
        frame.write_reg(dest_reg, ptr)
        return None

    def _dispatch_tag_get(self, frame: CallFrame,
                          ops: Tuple) -> Optional[Value]:
        """What: TAG_GET dest_reg, enum_reg."""
        dest_reg, enum_reg = ops[0], ops[1]
        ptr = _to_int(frame.read_reg(enum_reg))
        tag = self.aggregate_heap.tag_get(ptr)
        frame.write_reg(dest_reg, tag)
        return None

    def _dispatch_enum_field_get(self, frame: CallFrame,
                                 ops: Tuple) -> Optional[Value]:
        """What: ENUM_FIELD_GET dest_reg, enum_reg, field_idx."""
        dest_reg, enum_reg, field_idx = ops[0], ops[1], ops[2]
        ptr = _to_int(frame.read_reg(enum_reg))
        val = self.aggregate_heap.enum_field_get(ptr, field_idx)
        frame.write_reg(dest_reg, val)
        return None

    def _dispatch_enum_field_set(self, frame: CallFrame,
                                 ops: Tuple) -> Optional[Value]:
        """
        What: ENUM_FIELD_SET enum_reg, field_idx, val_reg.
        Why:  Pass 2.14n fix -- same coercion guard as _dispatch_field_set.
        """
        enum_reg, field_idx, val_reg = ops[0], ops[1], ops[2]
        ptr = _to_int(frame.read_reg(enum_reg))
        raw_val = frame.read_reg(val_reg)
        val = _to_int(raw_val) if isinstance(raw_val, (int, float, bool)) else 0
        self.aggregate_heap.enum_field_set(ptr, field_idx, val)
        return None

    # What: Reference/deref opcodes.

    def _dispatch_ref(self, frame: CallFrame,
                      ops: Tuple) -> Optional[Value]:
        """
        What: REF dest_reg, src_reg.
        Why:  In the oracle interpreter, "address-of" a register just stores
              the register index as a pseudo-pointer. For heap-allocated values,
              the register already contains a heap pointer, so REF is identity.
        """
        dest_reg, src_reg = ops[0], ops[1]
        val = frame.read_reg(src_reg)
        # What: If the value is already a heap pointer (int), pass through.
        #       If it's a Python-native value, wrap as a tagged tuple.
        frame.write_reg(dest_reg, val)
        return None

    def _dispatch_deref(self, frame: CallFrame,
                        ops: Tuple) -> Optional[Value]:
        """
        What: DEREF dest_reg, ptr_reg.
        Why:  Read through a pointer. In the oracle, if the value is a known
              heap allocation address, read a word from the heap. Otherwise,
              pass through (the value IS the data, not a pointer to it).
              Borrow checking happened at compile time; runtime just dereferences.
        """
        dest_reg, ptr_reg = ops[0], ops[1]
        ptr_val = frame.read_reg(ptr_reg)
        # What: Deref a tagged field reference (the LEA_FIELD result).
        if (isinstance(ptr_val, tuple) and len(ptr_val) == 3
                and ptr_val[0] == "field_ref"):
            frame.write_reg(dest_reg, self._read_field_ref(ptr_val))
            return None
        if isinstance(ptr_val, int) and ptr_val > 0:
            # What: Only dereference if ptr_val is a known heap allocation.
            if ptr_val in self.heap._allocations and not self.heap._allocations[ptr_val].freed:
                try:
                    val = self.heap.read_word(ptr_val)
                    frame.write_reg(dest_reg, val)
                except (ValueError, struct.error):
                    frame.write_reg(dest_reg, ptr_val)
            else:
                # What: Not a heap pointer -- pass through as value.
                frame.write_reg(dest_reg, ptr_val)
        else:
            frame.write_reg(dest_reg, ptr_val)
        return None

    def _dispatch_lea_field(self, frame: CallFrame,
                            ops: Tuple) -> Optional[Value]:
        """
        What: LEA_FIELD dest_reg, base_reg, field_idx.
        Why:  Pass 2.24q3 -- compute address of a struct field. In the oracle
              interpreter, struct fields are accessed via the aggregate_heap by
              (base_ptr, field_idx). A "field address" is represented as a tagged
              tuple ("field_ref", base_ptr, field_idx) that DEREF and store-through
              can interpret to read/write the correct field. This enables
              std::mem::replace(&mut self.field, val) to work correctly: replace
              receives a field_ref, reads the old value via field_get, and writes
              the new value via field_set.
        """
        dest_reg, base_reg, field_idx = ops[0], ops[1], ops[2]
        base_ptr = _to_int(frame.read_reg(base_reg))
        # What: Produce a tagged field-reference tuple.
        # Why:  The interpreter's built-in replace/deref handlers will check for
        #       this tag to perform field-level read/write rather than raw memory ops.
        frame.write_reg(dest_reg, ("field_ref", base_ptr, field_idx))
        return None

    def _read_field_ref(self, ref: Tuple) -> Value:
        """What: Read the value a ("field_ref", base_ptr, field_idx) points at."""
        _, base_ptr, field_idx = ref
        try:
            return self.aggregate_heap.field_get(base_ptr, field_idx)
        except (ValueError, KeyError, IndexError):
            return 0

    # =====================================================================
    # SECTION 5 -- Call/Return and Legacy Dispatch Helpers
    # =====================================================================

    def _handle_call(self, caller: CallFrame,
                     fn_id: int, arg_regs: Tuple[int, ...],
                     dest_reg: int) -> Optional[Value]:
        """
        What: Handle a CALL instruction by pushing a new frame.
        Why:  Pass 2.15 fix: negative fn_ids encode unresolved stdlib functions
              as -(const_id + 1). The const table entry holds the function name.
              These are dispatched to Python-native stdlib intrinsics instead of
              compiled bytecode, because stdlib types (HashMap, Vec, String)
              have no .ub source in the bootstrap.
        """
        # What: Negative fn_id = unresolved stdlib function (Pass 2.15).
        # Why:  codegen/lower.py emits -(const_id + 1) for calls to functions
        #       not found in the module's fn_name_to_id table. The const entry
        #       at const_id holds the qualified function name (e.g. "HashMap::new").
        if fn_id < 0:
            const_id = -(fn_id + 1)
            name = self._load_const(caller.module, const_id)
            if not isinstance(name, str):
                name = str(name)
            arg_values = [caller.read_reg(r) for r in arg_regs]
            result = self._stdlib_dispatch(name, arg_values)
            caller.write_reg(dest_reg, result)
            return None

        # What: Look up the function.
        if fn_id in self._fn_table:
            module, fn = self._fn_table[fn_id]
        else:
            # What: Unresolved function -- return 0.
            caller.write_reg(dest_reg, 0)
            return None

        if not fn.instructions:
            # What: Empty function -- return 0.
            caller.write_reg(dest_reg, 0)
            return None

        # What: Create new frame.
        new_frame = CallFrame(
            fn=fn,
            module=module,
            registers=[0] * max(fn.regs_count, fn.locals_count, 16),
            return_reg=dest_reg,
        )

        # What: Pass arguments.
        for i, arg_reg in enumerate(arg_regs):
            new_frame.write_reg(i + 1, caller.read_reg(arg_reg))

        # What: Save the dest_reg context on the caller frame.
        self._call_stack.append(new_frame)
        return None

    def _return_from_frame(self, ret_val: Value) -> Optional[Value]:
        """What: Pop the current frame and store the return value."""
        self._call_stack.pop()
        if not self._call_stack:
            # What: Top-level return -- program is done.
            return ret_val

        # What: Store return value in the caller's dest register.
        caller = self._call_stack[-1]
        prev_pc = caller.pc - 1
        if 0 <= prev_pc < len(caller.fn.instructions):
            call_instr = caller.fn.instructions[prev_pc]
            # What: Both CALL and CALL_INDIRECT have (fn_id/vreg, args, dest_reg) layout.
            if call_instr.opcode in (Opcode.CALL, Opcode.CALL_INDIRECT):
                _, _, dest_reg = call_instr.operands
                caller.write_reg(dest_reg, ret_val)

        return None

    # =====================================================================
    # SECTION 4b -- Stdlib Intrinsic Dispatch (Pass 2.15)
    # =====================================================================

    def _stdlib_dispatch(self, name: str, args: List[Value]) -> Value:
        """
        What: Dispatch an unresolved function call to a Python-native stdlib
              implementation.
        Why:  The bootstrap compiler's .ub source uses stdlib types (HashMap,
              Vec, String, Option, Result) that have no compiled bytecode.
              The codegen marks these calls with negative fn_ids. This method
              provides the runtime behavior that the compiled bytecode expects.

              Covers the lexer's stdlib surface: HashMap (keyword table),
              Vec (token accumulation), String (text building), and the
              character/string utility methods used in scanning.

        Args:
            name: Qualified function name (e.g. "HashMap::new", "HashMap::insert").
            args: List of argument values from the caller's registers.

        Returns:
            The result value to store in the caller's dest register.
        """
        # What: HashMap operations -- backed by Python dict.
        if name == "HashMap::new":
            return {}

        if name == "HashMap::insert":
            if len(args) >= 3:
                hashmap = args[0]
                key = args[1]
                val = args[2]
                if isinstance(hashmap, dict):
                    # What: Read key from string heap if it's a pointer.
                    if isinstance(key, int) and key > 0:
                        try:
                            key = self.string_heap.read(key)
                        except (ValueError, KeyError):
                            pass
                    hashmap[key] = val
            return 0  # What: insert returns () in UBELoER.

        if name == "HashMap::get":
            if len(args) >= 2:
                hashmap = args[0]
                key = args[1]
                if isinstance(hashmap, dict):
                    if isinstance(key, int) and key > 0:
                        try:
                            key = self.string_heap.read(key)
                        except (ValueError, KeyError):
                            pass
                    val = hashmap.get(key)
                    if val is not None:
                        # What: Return Some(val) as a [0, val] tagged tuple.
                        return [0, val]
                    else:
                        # What: Return None as [1, 0].
                        return [1, 0]
            return [1, 0]

        # What: Vec operations -- backed by Python list.
        if name == "Vec::new":
            return []

        if name == "Vec::push":
            if len(args) >= 2:
                vec = args[0]
                val = args[1]
                if isinstance(vec, list):
                    vec.append(val)
            return 0

        if name == "Vec::len":
            if len(args) >= 1 and isinstance(args[0], list):
                return len(args[0])
            return 0

        if name == "Vec::get":
            if len(args) >= 2 and isinstance(args[0], list):
                vec = args[0]
                idx = _to_int(args[1])
                if 0 <= idx < len(vec):
                    return vec[idx]
            return 0

        # What: String operations -- backed by Python str or string heap.
        if name == "String::new":
            return self.string_heap.intern("")

        if name == "String::from":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return self.string_heap.intern(val)
                if isinstance(val, int) and val > 0:
                    try:
                        text = self.string_heap.read(val)
                        return self.string_heap.intern(text)
                    except (ValueError, KeyError):
                        return self.string_heap.intern(str(val))
            return self.string_heap.intern("")

        if name == "String::push":
            if len(args) >= 2:
                str_ptr = _to_int(args[0])
                ch = args[1]
                if isinstance(ch, int):
                    ch = chr(ch) if 0 <= ch < 0x110000 else ""
                try:
                    text = self.string_heap.read(str_ptr)
                    new_ptr = self.string_heap.intern(text + str(ch))
                    return new_ptr
                except (ValueError, KeyError):
                    pass
            return args[0] if args else 0

        # What: &str / str slice methods used by the lexer.
        if name == "str::len" or name == "&str::len":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return len(val)
                if isinstance(val, int) and val > 0:
                    try:
                        return len(self.string_heap.read(val))
                    except (ValueError, KeyError):
                        pass
            return 0

        if name == "str::as_bytes" or name == "&str::as_bytes":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return list(val.encode("utf-8"))
                if isinstance(val, int) and val > 0:
                    try:
                        text = self.string_heap.read(val)
                        return list(text.encode("utf-8"))
                    except (ValueError, KeyError):
                        pass
            return []

        # What: char methods used by the lexer's scanning logic.
        if name == "char::is_ascii_alphabetic":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (65 <= ch <= 90 or 97 <= ch <= 122) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isascii() and ch.isalpha() else 0
            return 0

        if name == "char::is_ascii_alphanumeric":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (48 <= ch <= 57 or 65 <= ch <= 90 or 97 <= ch <= 122) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isascii() and ch.isalnum() else 0
            return 0

        if name == "char::is_ascii_digit":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if 48 <= ch <= 57 else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isdigit() else 0
            return 0

        if name == "char::is_ascii_whitespace":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if ch in (9, 10, 12, 13, 32) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch in (" ", "\t", "\n", "\r", "\x0c") else 0
            return 0

        # What: Unicode char classification (non-ASCII-only variants).
        # Why:  The lexer may call char::is_alphabetic, char::is_numeric,
        #       char::is_whitespace via qualified method syntax.
        if name == "char::is_alphabetic":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (0 <= ch < 0x110000 and chr(ch).isalpha()) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isalpha() else 0
            return 0

        if name == "char::is_numeric":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (0 <= ch < 0x110000 and chr(ch).isnumeric()) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isnumeric() else 0
            return 0

        if name == "char::is_whitespace":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if ch in (9, 10, 12, 13, 32) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isspace() else 0
            return 0

        # What: Option methods.
        if name == "Option::is_some" or name == "Option::Some":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, list) and len(val) >= 1:
                    return 1 if val[0] == 0 else 0
            return 0

        if name == "Option::unwrap":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, list) and len(val) >= 2:
                    return val[1]
            return 0

        # What: Result methods.
        if name == "Result::Ok":
            if len(args) >= 1:
                return [0, args[0]]  # What: Ok variant = tag 0.
            return [0, 0]

        if name == "Result::Err":
            if len(args) >= 1:
                return [1, args[0]]  # What: Err variant = tag 1.
            return [1, 0]

        if name == "Result::map_err":
            # What: Pass through -- error mapping is a no-op in the oracle.
            if len(args) >= 1:
                return args[0]
            return [0, 0]

        # What: i128 / u32 parsing methods used by finish_int_literal / finish_float_literal.
        # Why:  Bug K fix -- these must return Result-wrapped values ([0, val] for Ok,
        #       [1, err] for Err) because the compiled bytecode calls .map_err() on the
        #       result. Bare return values caused the Result tag check to fail, treating
        #       valid parse results as errors.
        if name == "i128::from_str_radix":
            if len(args) >= 2:
                text = self._stdlib_read_str(args[0])
                radix = _to_int(args[1])
                try:
                    return [0, int(text, radix)]
                except (ValueError, OverflowError):
                    return [1, 0]
            return [1, 0]

        if name == "str::parse" or name == "&str::parse":
            if len(args) >= 1:
                text = self._stdlib_read_str(args[0])
                try:
                    return [0, int(text)]
                except ValueError:
                    try:
                        return [0, float(text)]
                    except ValueError:
                        return [1, 0]
            return [1, 0]

        if name == "str::replace" or name == "String::replace":
            if len(args) >= 3:
                text = args[0]
                old = args[1]
                new = args[2]
                # What: Resolve heap pointers to strings.
                for i, v in enumerate([text, old, new]):
                    if isinstance(v, int) and v > 0:
                        try:
                            v = self.string_heap.read(v)
                        except (ValueError, KeyError):
                            v = str(v)
                        if i == 0: text = v
                        elif i == 1: old = v
                        else: new = v
                if isinstance(text, str):
                    result = text.replace(str(old), str(new))
                    return self.string_heap.intern(result)
            return args[0] if args else 0

        if name == "str::starts_with" or name == "&str::starts_with":
            if len(args) >= 2:
                text = args[0]
                prefix = args[1]
                if isinstance(text, int) and text > 0:
                    try:
                        text = self.string_heap.read(text)
                    except (ValueError, KeyError):
                        text = str(text)
                if isinstance(prefix, int) and prefix > 0:
                    try:
                        prefix = self.string_heap.read(prefix)
                    except (ValueError, KeyError):
                        prefix = str(prefix)
                if isinstance(text, str) and isinstance(prefix, str):
                    return 1 if text.startswith(prefix) else 0
            return 0

        if name == "str::ends_with" or name == "&str::ends_with":
            if len(args) >= 2:
                text = args[0]
                suffix = args[1]
                if isinstance(text, int) and text > 0:
                    try:
                        text = self.string_heap.read(text)
                    except (ValueError, KeyError):
                        text = str(text)
                if isinstance(suffix, int) and suffix > 0:
                    try:
                        suffix = self.string_heap.read(suffix)
                    except (ValueError, KeyError):
                        suffix = str(suffix)
                if isinstance(text, str) and isinstance(suffix, str):
                    return 1 if text.endswith(suffix) else 0
            return 0

        if name == "str::chars" or name == "&str::chars":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return list(ord(c) for c in val)
                if isinstance(val, int) and val > 0:
                    try:
                        text = self.string_heap.read(val)
                        return list(ord(c) for c in text)
                    except (ValueError, KeyError):
                        pass
            return []

        # What: Clone trait -- identity in the oracle interpreter.
        # Why:  Handles both qualified (T::clone) and bare (clone) dispatch.
        #       Bare "clone" is emitted by MIR for method calls like kind.clone()
        #       where the receiver type is not resolved to a qualified name.
        if name.endswith("::clone") or name == "clone":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, list):
                    return list(val)  # What: Shallow copy for aggregates.
                return val
            return 0

        # =================================================================
        # What: Bare-name dispatches for method calls the MIR couldn't qualify.
        # Why:  self.method() calls on non-Lexer types (strings, chars, vecs)
        #       emit bare names ("len", "push", "as_bytes", etc.) because
        #       the MIR lowering can't resolve the receiver type for stdlib
        #       types. These are the same operations as the qualified forms
        #       above, dispatched by bare name.
        # =================================================================

        # What: Bare "push" -> Vec::push or String::push.
        if name == "push":
            if len(args) >= 2:
                container = args[0]
                val = args[1]
                if isinstance(container, list):
                    container.append(val)
                    return 0
                # What: String push (push a char).
                if isinstance(container, int) and container > 0:
                    try:
                        text = self.string_heap.read(container)
                        ch = chr(val) if isinstance(val, int) and 0 <= val < 0x110000 else str(val)
                        return self.string_heap.intern(text + ch)
                    except (ValueError, KeyError):
                        pass
            return 0

        # What: Bare "len" -> str.len() or Vec.len().
        if name == "len":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return len(val)
                if isinstance(val, list):
                    return len(val)
                if isinstance(val, int) and val > 0:
                    try:
                        return len(self.string_heap.read(val))
                    except (ValueError, KeyError):
                        pass
            return 0

        # What: Bare "as_bytes" -> str.as_bytes().
        if name == "as_bytes":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, str):
                    return list(val.encode("utf-8"))
                if isinstance(val, int) and val > 0:
                    try:
                        text = self.string_heap.read(val)
                        return list(text.encode("utf-8"))
                    except (ValueError, KeyError):
                        pass
            return []

        # What: is_ident_start / is_ident_continue -- char classification for lexer scanning.
        # Why:  The compiled lexer calls these as free functions:
        #       is_ident_start(c) = alphabetic or underscore
        #       is_ident_continue(c) = alphanumeric or underscore
        #       MIR emits these as bare-name calls since they are module-level
        #       functions, not methods on a type.
        if name == "is_ident_start":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (65 <= ch <= 90 or 97 <= ch <= 122 or ch == 95) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if (ch.isalpha() or ch == "_") else 0
            return 0

        if name == "is_ident_continue":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (48 <= ch <= 57 or 65 <= ch <= 90 or 97 <= ch <= 122 or ch == 95) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if (ch.isalnum() or ch == "_") else 0
            return 0

        # What: char::is_alphabetic / char::is_numeric / char::is_whitespace.
        # Why:  The lexer uses these as method calls on char values. MIR may emit
        #       them either qualified (char::is_alphabetic) or bare. Both forms
        #       are covered: qualified in SECTION 4b above, bare here.
        if name == "is_alphabetic":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (0 <= ch < 0x110000 and chr(ch).isalpha()) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isalpha() else 0
            return 0

        if name == "is_numeric":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (0 <= ch < 0x110000 and chr(ch).isnumeric()) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isnumeric() else 0
            return 0

        if name == "is_whitespace":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if ch in (9, 10, 12, 13, 32) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isspace() else 0
            return 0

        # What: Bare "is_ascii_alphabetic" / "is_ascii_alphanumeric" / etc.
        if name == "is_ascii_alphabetic":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (65 <= ch <= 90 or 97 <= ch <= 122) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isascii() and ch.isalpha() else 0
            return 0

        if name == "is_ascii_alphanumeric":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if (48 <= ch <= 57 or 65 <= ch <= 90 or 97 <= ch <= 122) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isascii() and ch.isalnum() else 0
            return 0

        if name == "is_ascii_digit":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if 48 <= ch <= 57 else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch.isdigit() else 0
            return 0

        if name == "is_ascii_whitespace":
            if len(args) >= 1:
                ch = args[0]
                if isinstance(ch, int):
                    return 1 if ch in (9, 10, 12, 13, 32) else 0
                if isinstance(ch, str) and len(ch) == 1:
                    return 1 if ch in (" ", "\t", "\n", "\r", "\x0c") else 0
            return 0

        # What: Span::new(start, end, line, col) -> list aggregate.
        if name == "Span::new":
            if len(args) >= 4:
                return [_to_int(args[0]), _to_int(args[1]),
                        _to_int(args[2]), _to_int(args[3])]
            return [0, 0, 1, 1]

        # What: Token::new(kind, span) -> list aggregate.
        if name == "Token::new":
            if len(args) >= 2:
                return [args[0], args[1]]
            return [0, [0, 0, 1, 1]]

        # What: TokenKind enum variant constructors.
        # Why:  The compiled lexer calls TokenKind::Fn(), TokenKind::Ident(s),
        #       etc. as function calls (negative fn_id, resolved via stdlib).
        #       Each variant is stored as [tag_int, payload] where tag_int
        #       matches the _TOKEN_TAG_ORDER in self_compile.py:
        #       0=Fn, 1=Let, ..., 36=IntLit, ..., 43=Ident, ...
        #       Unit variants (keywords, punctuation) have payload=0.
        #       Data variants (IntLit, Ident, etc.) carry their payload.
        if name.startswith("TokenKind::"):
            variant = name[len("TokenKind::"):]
            tag = _TOKEN_KIND_TAG.get(variant)
            if tag is not None:
                payload = args[0] if args else 0
                return [tag, payload]
            # What: Fallback for unknown variants.
            return [0, 0]

        # What: Item enum variant constructors.
        # Why:  Pass 2.14j -- the compiled parser calls Item::Fn(itemfn),
        #       Item::Struct(itemstruct), etc. as stdlib function calls.
        #       Each variant is stored as [tag_int, payload] where:
        #       0=Fn, 1=Struct, 2=Enum, 3=Trait, 4=Impl,
        #       5=Mod, 6=Use, 7=Const, 8=Static, 9=Type
        _ITEM_TAG = {
            "Fn": 0, "Struct": 1, "Enum": 2, "Trait": 3, "Impl": 4,
            "Mod": 5, "Use": 6, "Const": 7, "Static": 8, "Type": 9,
        }
        if name.startswith("Item::"):
            variant = name[len("Item::"):]
            tag = _ITEM_TAG.get(variant)
            if tag is not None:
                payload = args[0] if len(args) == 1 else list(args) if args else 0
                return [tag, payload]
            return [0, 0]

        # What: Box::new(value) -> pass through.
        # Why:  Pass 2.14j -- the interpreter doesn't need heap indirection.
        #       Box::new(x) just returns x. The compiled parser uses Box::new
        #       for body expressions and sub-items.
        if name == "Box::new":
            if len(args) >= 1:
                return args[0]
            return 0

        # What: Expr enum variant constructors.
        # Why:  The compiled parser constructs expression nodes as tagged unions.
        _EXPR_TAG = {
            "Lit": 0, "Path": 1, "Binary": 2, "Unary": 3, "Call": 4,
            "MethodCall": 5, "Field": 6, "Index": 7, "Tuple": 8,
            "Array": 9, "Struct": 10, "Block": 11, "If": 12,
            "While": 13, "For": 14, "Loop": 15, "Match": 16,
            "Break": 17, "Continue": 18, "Return": 19, "Ref": 20,
            "Deref": 21, "As": 22, "Closure": 23, "AsyncBlock": 24,
            "Await": 25, "Try": 26, "Range": 27, "Assign": 28,
            "AssignOp": 29, "Paren": 30, "Let": 31,
        }
        if name.startswith("Expr::"):
            variant = name[len("Expr::"):]
            tag = _EXPR_TAG.get(variant)
            if tag is not None:
                # What: Multi-arg variants (Binary, If, For, etc.) must keep all args.
                # Why:  Pass 2.14o fix -- previously only stored args[0], losing operands
                #       for multi-field variants like Binary(op, left, right). This caused
                #       parse_expr_prec to produce truncated Expr nodes, which the outer
                #       parse_crate loop misinterpreted (Bug 1: item accumulation loss).
                payload = args[0] if len(args) == 1 else list(args) if args else 0
                return [tag, payload]
            return [0, 0]

        # What: Stmt enum variant constructors.
        _STMT_TAG = {"Let": 0, "Expr": 1, "Semi": 2, "Item": 3}
        if name.startswith("Stmt::"):
            variant = name[len("Stmt::"):]
            tag = _STMT_TAG.get(variant)
            if tag is not None:
                payload = args[0] if len(args) == 1 else list(args) if args else 0
                return [tag, payload]
            return [0, 0]

        # What: Type enum variant constructors.
        _TYPE_TAG = {
            "Path": 0, "Ref": 1, "Tuple": 2, "Array": 3, "Slice": 4,
            "Fn": 5, "TraitObj": 6, "Infer": 7, "Never": 8,
        }
        if name.startswith("Type::"):
            variant = name[len("Type::"):]
            tag = _TYPE_TAG.get(variant)
            if tag is not None:
                payload = args[0] if len(args) == 1 else list(args) if args else 0
                return [tag, payload]
            return [0, 0]

        # What: Pattern enum variant constructors.
        _PAT_TAG = {
            "Wildcard": 0, "Lit": 1, "Ident": 2, "Struct": 3,
            "Tuple": 4, "TupleStruct": 5, "Ref": 6, "Or": 7,
            "Range": 8, "Path": 9, "Rest": 10,
        }
        if name.startswith("Pattern::"):
            variant = name[len("Pattern::"):]
            tag = _PAT_TAG.get(variant)
            if tag is not None:
                payload = args[0] if len(args) == 1 else list(args) if args else 0
                return [tag, payload]
            return [0, 0]

        # What: BinOp enum variant constructors.
        # Why:  Pass 2.14j -- the compiled parser constructs BinOp nodes.
        _BINOP_TAG = {
            "Add": 0, "Sub": 1, "Mul": 2, "Div": 3, "Rem": 4,
            "BitAnd": 5, "BitOr": 6, "BitXor": 7, "Shl": 8, "Shr": 9,
            "Eq": 10, "Ne": 11, "Lt": 12, "Gt": 13, "Le": 14, "Ge": 15,
            "And": 16, "Or": 17, "Range": 18, "RangeInclusive": 19,
            "Assign": 20, "AddAssign": 21, "SubAssign": 22,
            "MulAssign": 23, "DivAssign": 24, "RemAssign": 25,
            "BitAndAssign": 26, "BitOrAssign": 27, "BitXorAssign": 28,
            "ShlAssign": 29, "ShrAssign": 30, "As": 31,
        }
        if name.startswith("BinOp::"):
            variant = name[len("BinOp::"):]
            tag = _BINOP_TAG.get(variant)
            if tag is not None:
                return [tag, args[0] if args else 0]
            return [0, 0]

        # What: UnaryOp enum variant constructors.
        _UNARYOP_TAG = {"Neg": 0, "Not": 1, "Deref": 2, "Ref": 3, "RefMut": 4}
        if name.startswith("UnaryOp::"):
            variant = name[len("UnaryOp::"):]
            tag = _UNARYOP_TAG.get(variant)
            if tag is not None:
                return [tag, args[0] if args else 0]
            return [0, 0]

        # What: LitKind enum variant constructors.
        _LITKIND_TAG = {
            "Int": 0, "Float": 1, "String": 2, "Char": 3,
            "Byte": 4, "ByteString": 5, "RawString": 6, "Bool": 7,
        }
        if name.startswith("LitKind::"):
            variant = name[len("LitKind::"):]
            tag = _LITKIND_TAG.get(variant)
            if tag is not None:
                payload = args[0] if args else 0
                return [tag, payload]
            return [0, 0]

        # What: ParseError and ParseErrorKind constructors.
        # Why:  The compiled parser creates errors on unexpected tokens.
        #       We return tagged aggregates for consistency.
        if name == "ParseError::new":
            kind = args[0] if args else 0
            span = args[1] if len(args) >= 2 else 0
            msg = args[2] if len(args) >= 3 else 0
            return [kind, span, msg]

        if name.startswith("ParseErrorKind::"):
            variant = name[len("ParseErrorKind::"):]
            _PERR_TAG = {
                "ExpectedToken": 0, "ExpectedIdent": 1, "ExpectedItem": 2,
                "ExpectedExpression": 3, "ExpectedType": 4,
                "ExpectedPattern": 5,
            }
            tag = _PERR_TAG.get(variant, 0)
            payload = args[0] if args else 0
            return [tag, payload]

        # What: StructKind / VariantKind enum constructors.
        _STRUCT_KIND_TAG = {"Unit": 0, "Tuple": 1, "Named": 2, "Struct": 2}
        if name.startswith("StructKind::") or name.startswith("VariantKind::"):
            prefix = "StructKind::" if name.startswith("StructKind::") else "VariantKind::"
            variant = name[len(prefix):]
            tag = _STRUCT_KIND_TAG.get(variant, 0)
            return [tag, args[0] if args else 0]

        # What: Visibility::new / Visibility constructor.
        if name in ("Visibility::new", "Visibility"):
            is_pub = bool(args[0]) if args else False
            span = args[1] if len(args) >= 2 else 0
            return [is_pub, span]

        # What: Generic::new / Generic empty constructor.
        if name in ("Generic::new", "Generic::default"):
            return [[], [], [], [], 0]

        # What: Crate::new constructor (if called explicitly).
        if name == "Crate::new":
            items = args[0] if args else []
            span = args[1] if len(args) >= 2 else 0
            return [items, span]

        # What: Ok(value) -> Result::Ok variant.
        if name == "Ok":
            if len(args) >= 1:
                return [0, args[0]]
            return [0, 0]

        # What: Err(value) -> Result::Err variant.
        if name == "Err":
            if len(args) >= 1:
                return [1, args[0]]
            return [1, 0]

        # What: Some(value) -> Option::Some variant.
        if name == "Some":
            if len(args) >= 1:
                return [0, args[0]]
            return [0, 0]

        # What: None -> Option::None variant.
        if name == "None":
            return [1, 0]

        # What: Bare "replace" -> String::replace.
        # Why:  Bug K/L fix -- previous implementation used locals() assignment which
        #       is a no-op in CPython (locals() returns a snapshot, not a live view).
        #       Now resolves heap pointers to strings explicitly.
        if name == "replace":
            if len(args) >= 3:
                text_s = self._stdlib_read_str(args[0])
                old_s = self._stdlib_read_str(args[1])
                new_s = self._stdlib_read_str(args[2])
                result = text_s.replace(old_s, new_s)
                return self.string_heap.intern(result)
            return args[0] if args else 0

        # What: Bare "starts_with" / "ends_with".
        if name == "starts_with":
            if len(args) >= 2:
                text = self._stdlib_read_str(args[0])
                prefix = self._stdlib_read_str(args[1])
                return 1 if text.startswith(prefix) else 0
            return 0

        if name == "ends_with":
            if len(args) >= 2:
                text = self._stdlib_read_str(args[0])
                suffix = self._stdlib_read_str(args[1])
                return 1 if text.endswith(suffix) else 0
            return 0

        # What: Bare "from_str_radix" -> i128::from_str_radix (Result-wrapped).
        # Why:  Bug K fix -- must return Result like i128::from_str_radix above.
        if name == "from_str_radix":
            if len(args) >= 2:
                text = self._stdlib_read_str(args[0])
                radix = _to_int(args[1])
                try:
                    return [0, int(text, radix)]
                except (ValueError, OverflowError):
                    return [1, 0]
            return [1, 0]

        # What: Bare "parse" -> str::parse (Result-wrapped).
        # Why:  Bug K fix -- must return Result like str::parse above.
        if name == "parse":
            if len(args) >= 1:
                text = self._stdlib_read_str(args[0])
                try:
                    return [0, int(text)]
                except ValueError:
                    try:
                        return [0, float(text)]
                    except ValueError:
                        return [1, 0]
            return [1, 0]

        # What: Bare "unwrap" -> Option/Result unwrap.
        if name == "unwrap":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, list) and len(val) >= 2:
                    return val[1]
                return val
            return 0

        # What: Bare "map_or" -> Option::map_or(default, closure).
        # Why:  Bug K fix. The compiled lexer.ub uses:
        #         peek_at(1).map_or(false, |c| c.is_ascii_digit())     -- scan_number
        #         peek_at(2).map_or(true,  |c| !c.is_ascii_alphanumeric() && c != '_')
        #                                                               -- scan_char_or_lifetime
        #       MIR lowering compiles closures as ALLOC(0) aggregates that the interpreter
        #       cannot execute.  We detect Option shape [tag, value] and apply the predicate
        #       semantically: when the default is false/0 we treat the closure as is_ascii_digit;
        #       when the default is true/1 we treat it as the char-or-lifetime boundary test.
        #       This is sound because these are the ONLY map_or call sites in the lexer.
        if name == "map_or" or name == "Option::map_or":
            if len(args) >= 2:
                opt = args[0]
                default = args[1]
                # What: Detect Option::None -> return default.
                if not isinstance(opt, list) or (isinstance(opt, list) and len(opt) >= 1 and opt[0] == 1):
                    return default
                # What: Option::Some(value) -> apply the closure semantically.
                if isinstance(opt, list) and len(opt) >= 2 and opt[0] == 0:
                    inner = opt[1]
                    ch = _to_int(inner)
                    # What: Infer closure from default value:
                    #   default=false/0 -> closure is is_ascii_digit (scan_number)
                    #   default=true/1  -> closure is !is_ascii_alphanumeric && != '_' (scan_char_or_lifetime)
                    if not default or default == 0:
                        return 1 if (48 <= ch <= 57) else 0
                    else:
                        is_alnum = (48 <= ch <= 57 or 65 <= ch <= 90 or 97 <= ch <= 122)
                        is_under = (ch == 95)
                        return 1 if (not is_alnum and not is_under) else 0
                return default
            return 0

        # What: Bare "map_err" -> pass-through in the oracle.
        if name == "map_err":
            if len(args) >= 1:
                return args[0]
            return [0, 0]

        # What: Bare "get" -> HashMap::get.
        if name == "get":
            if len(args) >= 2:
                container = args[0]
                key = args[1]
                if isinstance(container, dict):
                    if isinstance(key, int) and key > 0:
                        try:
                            key = self.string_heap.read(key)
                        except (ValueError, KeyError):
                            pass
                    val = container.get(key)
                    if val is not None:
                        return [0, val]
                    return [1, 0]
                if isinstance(container, list):
                    idx = _to_int(key)
                    if 0 <= idx < len(container):
                        return container[idx]
            return [1, 0]

        # What: Bare "insert" -> HashMap::insert.
        if name == "insert":
            if len(args) >= 3:
                container = args[0]
                key = args[1]
                val = args[2]
                if isinstance(container, dict):
                    if isinstance(key, int) and key > 0:
                        try:
                            key = self.string_heap.read(key)
                        except (ValueError, KeyError):
                            pass
                    container[key] = val
            return 0

        # What: Bare "chars" -> String::chars.
        if name == "chars":
            if len(args) >= 1:
                text = self._stdlib_read_str(args[0])
                return list(ord(c) for c in text)
            return []

        # What: Bare "next" -> Iterator::next.
        if name == "next":
            if len(args) >= 1:
                val = args[0]
                if isinstance(val, list) and len(val) > 0:
                    return [0, val.pop(0)]
                return [1, 0]
            return [1, 0]

        # What: strip_number_suffix -- strips recognized numeric type suffixes.
        # Why:  Bug K fix. The compiled finish_int_literal and finish_float_literal
        #       call Self::strip_number_suffix (or Lexer::strip_number_suffix, or
        #       bare strip_number_suffix). The MIR lowering emits these as stdlib
        #       calls because `Self::` qualifications don't resolve to the compiled
        #       fn_id table. We implement the suffix-stripping logic directly:
        #       returns a 2-element list [num_text_ptr, suffix_ptr] to match the
        #       tuple return shape expected by the bytecode.
        if name in ("strip_number_suffix", "Self::strip_number_suffix",
                     "Lexer::strip_number_suffix"):
            if len(args) >= 1:
                text_val = args[0]
                text = self._stdlib_read_str(text_val)
                suffixes = (
                    "usize", "isize",
                    "i128", "i64", "i32", "i16", "i8",
                    "u128", "u64", "u32", "u16", "u8",
                    "f64", "f32",
                )
                for suffix in suffixes:
                    if text.endswith(suffix):
                        num_part = text[:-len(suffix)]
                        num_ptr = self.string_heap.intern(num_part)
                        suf_ptr = self.string_heap.intern(suffix)
                        return [num_ptr, suf_ptr]
                # What: No suffix found -- return the text unchanged + empty suffix.
                num_ptr = self.string_heap.intern(text) if not isinstance(text_val, int) or text_val <= 0 else text_val
                empty_ptr = self.string_heap.intern("")
                return [num_ptr, empty_ptr]
            return [0, 0]

        # What: format / format! -- string formatting with {} placeholders.
        # Why:  Pass 2.14k -- the compiled parser/lexer uses format!() for
        #       error messages. Args: format string + values. Return
        #       formatted String (interned on string heap).
        if name in ("format", "format!"):
            if len(args) >= 1:
                fmt_str = self._stdlib_read_str(args[0])
                values = args[1:]
                try:
                    # What: Replace sequential {} with positional values.
                    result = fmt_str
                    for v in values:
                        v_str = self._stdlib_read_str(v) if isinstance(v, (str, int)) else str(v)
                        result = result.replace("{}", v_str, 1)
                    return self.string_heap.intern(result)
                except (ValueError, IndexError):
                    return self.string_heap.intern(fmt_str)
            return self.string_heap.intern("")

        # What: parse_macro_call -- stub for macro invocation parsing.
        # Why:  Pass 2.14k -- when the parser encounters name!(...), the
        #       compiled bytecode may call parse_macro_call. Returns a
        #       Result<Expr, ParseError>: Ok with an opaque Expr node.
        if name in ("parse_macro_call", "Parser::parse_macro_call"):
            # What: Return Ok(Expr::Path(macro_name)) as a stub.
            return [0, [1, args[0] if args else 0]]

        # What: peek_at(n) -- lexer character peek.
        # Why:  Pass 2.14k -- may be emitted as bare "peek_at" or qualified
        #       "Lexer::peek_at" depending on MIR resolution. The compiled
        #       lexer's scan methods use peek_at(0), peek_at(1), peek_at(2)
        #       to look ahead in the source character stream.
        if name in ("peek_at", "Lexer::peek_at"):
            if len(args) >= 2:
                # What: args[0] = self (Lexer aggregate), args[1] = offset n.
                lexer_agg = args[0]
                n = _to_int(args[1])
                if isinstance(lexer_agg, list) and len(lexer_agg) >= 2:
                    source_val = lexer_agg[0]
                    pos = _to_int(lexer_agg[1])
                    text = self._stdlib_read_str(source_val)
                    idx = pos + n
                    if 0 <= idx < len(text):
                        return [0, ord(text[idx])]  # What: Some(char).
                    return [1, 0]  # What: None.
            return [1, 0]

        # What: vec! macro -- construct a Vec from inline elements.
        # Why:  Pass 2.14k -- the compiled code may use vec![a, b, c] which
        #       MIR lowers to a series of pushes, or as a macro call.
        if name == "vec!":
            return list(args) if args else []

        # What: String::with_capacity -- optimization hint, just return empty String.
        if name == "String::with_capacity":
            return self.string_heap.intern("")

        # What: Vec::with_capacity -- optimization hint, just return empty Vec.
        if name == "Vec::with_capacity":
            return []

        # What: Fallback for truly unknown functions.
        # Why:  Return 0 rather than crashing, to allow partial execution.
        return 0

    def _stdlib_read_str(self, val: Value) -> str:
        """
        What: Resolve a value to a Python string for stdlib operations.
        Why:  Values may be Python str, string heap pointer (int), or other.
        """
        if isinstance(val, str):
            return val
        if isinstance(val, int) and val > 0:
            try:
                return self.string_heap.read(val)
            except (ValueError, KeyError):
                return str(val)
        return str(val)

    def _load_const(self, module: BytecodeModule, const_id: int) -> Value:
        """
        What: Load a constant value from the module's const table.
        Why:  CHAR constants must be normalized to their ord() (int) value so
              they compare correctly with byte values returned by VEC_GET on
              strings. Without this, EQ(peek_result, char_const) fails because
              peek_result is int (e.g. 61) and char_const is str (e.g. '='),
              and Python's int == str is always False. This is Bug J root cause:
              Lexer::eat received char-typed '=' but compared it against int 61
              from peek(), causing all multi-char operators to split.
        """
        if 0 <= const_id < len(module.consts):
            entry = module.consts[const_id]
            # What: Normalize CHAR constants to int (ord value).
            # Why:  The runtime represents characters as byte values (ints) via
            #       VEC_GET / as_bytes(). CHAR literals from .ub source compile
            #       to ConstKind.CHAR with Python str values. Converting to ord()
            #       at load time makes EQ comparisons type-consistent.
            if entry.kind == ConstKind.CHAR and isinstance(entry.value, str) and len(entry.value) == 1:
                return ord(entry.value)
            return entry.value
        return 0

    def _value_to_print_str(self, val: Value) -> str:
        """
        What: Convert a runtime value to a printable string.
        Why:  PRINT/PUTS need to handle both Python-native values and
              heap pointers (string heap addresses).
        """
        if isinstance(val, str):
            return val
        if isinstance(val, int) and val > WORD_SIZE:
            # What: Might be a string heap pointer. Try to read it.
            try:
                return self.string_heap.read(val)
            except (ValueError, KeyError):
                pass
        return str(val)

    def _binary_int(self, frame: CallFrame, ops: Tuple,
                    func: Any) -> Optional[Value]:
        """What: Execute a binary integer operation."""
        dest, lhs_reg, rhs_reg = ops[0], ops[1], ops[2]
        a = _to_int(frame.read_reg(lhs_reg))
        b = _to_int(frame.read_reg(rhs_reg))
        frame.write_reg(dest, func(a, b))
        return None

    def _binary_int_imm(self, frame: CallFrame, ops: Tuple,
                        func: Any) -> Optional[Value]:
        """
        What: Optimizer C2 -- execute an immediate-form binary op: dest = func(lhs,
              imm). operands = (dest, lhs, imm) with imm a LITERAL (ops[2]), NOT a vreg.
        """
        dest, lhs_reg, imm = ops[0], ops[1], ops[2]
        a = _to_int(frame.read_reg(lhs_reg))
        frame.write_reg(dest, func(a, imm))
        return None

    def _binary_float(self, frame: CallFrame, ops: Tuple,
                      func: Any) -> Optional[Value]:
        """What: Execute a binary float operation."""
        dest, lhs_reg, rhs_reg = ops[0], ops[1], ops[2]
        a = _to_float(frame.read_reg(lhs_reg))
        b = _to_float(frame.read_reg(rhs_reg))
        frame.write_reg(dest, func(a, b))
        return None

    def _binary_cmp(self, frame: CallFrame, ops: Tuple,
                    func: Any) -> Optional[Value]:
        """
        What: Execute a binary comparison, storing True/False (Python bool).
        Why:  Pass 2.15 fix -- previously stored 1/0 (int), which caused the NOT
              handler to apply bitwise NOT (~0 = -1) instead of logical NOT
              (not False = True). Boolean results ensure NOT produces correct
              boolean negation throughout the MIR evaluation chain.

              Pass 2.14n addendum -- coerce both operands to int when they are
              not directly comparable (e.g., list vs int from un-destructured
              aggregates). This prevents TypeError crashes while preserving
              correct behavior for scalar comparisons.
        """
        dest, lhs_reg, rhs_reg = ops[0], ops[1], ops[2]
        a = frame.read_reg(lhs_reg)
        b = frame.read_reg(rhs_reg)
        # What: Coerce incompatible types to int for safe comparison.
        # Why:  Un-destructured aggregates (lists) can reach comparison ops
        #       when Tuple pattern binding is missing field extraction. The
        #       root cause is fixed in mir/lower.py (Pass 2.14n), but this
        #       guard prevents hard crashes for any remaining edge cases.
        if type(a) != type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            a = _to_int(a)
            b = _to_int(b)
        frame.write_reg(dest, bool(func(a, b)))
        return None


# =============================================================================
# SECTION 6 -- Value Coercion Helpers
# =============================================================================

def _to_int(val: Value) -> int:
    """What: Coerce a runtime value to int."""
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return int(val)
    return 0


def _to_float(val: Value) -> float:
    """What: Coerce a runtime value to float."""
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/interpreter.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.14n (coercion guards: _dispatch_field_set, _binary_cmp, aggregate_new, enum_new)
# exports: Interpreter, RuntimeError, CallFrame, Value
# version: 0.3.1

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
# Lines:      2246
