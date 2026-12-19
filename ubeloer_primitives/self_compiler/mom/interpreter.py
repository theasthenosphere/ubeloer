"""
UBELoER v4.0.0 Phase 2.5 -- Microop Interpreter (Correctness Oracle)
=======================================================================
What: Interprets microop instruction streams at the register-machine level.
      Used as a correctness oracle: compile UBELoER programs -> bytecode ->
      microops, run through this interpreter, verify same output as the
      bytecode interpreter.
Why:  This proves the bytecode -> microop lowering preserves semantics.
      Production execution goes through GEODE's own microop materializer;
      this is a testing tool only.

Execution model:
    - Physical register array (16 GPR + 16 XMM + flags)
    - Stack (byte array with RSP tracking)
    - Data segment (read-only memory for constants)
    - Call stack for function invocations
    - No real syscalls: syscall is simulated (write/exit/mmap stubbed)

Owns: MicroopRuntimeError, InterpreterFrame, MicroopInterpreter
Depends on: __future__, dataclasses, typing, struct, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import struct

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
    MicroopFn, MicroopModule, MicroopCrate,
    PhysReg, RegClass,
    CC_EQ, CC_NE, CC_LT, CC_GT, CC_LE, CC_GE, CC_Z, CC_NZ,
    RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
)


# =============================================================================
# SECTION 1 -- Interpreter State
# =============================================================================

class MicroopRuntimeError(Exception):
    """What: Error during microop interpretation."""
    pass


@dataclass
class InterpreterFrame:
    """
    What: A call frame on the microop interpreter's call stack.
    Why:  Tracks the function being executed and the return address.
    """
    fn_name: str
    return_mop_idx: int  # What: Microop index to resume in the caller.
    saved_rbp: int = 0   # What: Saved frame pointer value.


class MicroopInterpreter:
    """
    What: Interprets MicroopCrate instruction streams.
    Why:  Correctness oracle for the bytecode -> microop lowering.

    Usage:
        interp = MicroopInterpreter()
        result = interp.run(microop_crate, "main", [42])
    """

    MAX_STEPS = 500_000  # What: Safety limit.
    STACK_SIZE = 65536   # What: 64KB stack.

    def __init__(self) -> None:
        # What: 16 GPR + 16 XMM registers, all initialized to 0.
        self._gprs: List[int] = [0] * 16
        self._xmms: List[float] = [0.0] * 16
        # What: Condition flags: (zero, sign, overflow, carry).
        self._flags_zero: bool = False
        self._flags_sign: bool = False
        self._flags_less: bool = False  # What: Signed less-than.
        # What: Parity/unordered flag (UCOMISD PF). True when a float compare had
        #       a NaN operand. NaN bug -- needed for CC_P/CC_NP and the PF-aware
        #       float-compare lowering.
        self._flags_unord: bool = False
        # What: Stack memory.
        self._stack: bytearray = bytearray(self.STACK_SIZE)
        # What: Data segments indexed by module name.
        self._data_segments: Dict[str, bytes] = {}
        # What: Function table: name -> (MicroopFn, module_name).
        self._fn_table: Dict[str, Tuple[MicroopFn, str]] = {}
        # What: Function table by index within module.
        self._fn_by_idx: Dict[int, Tuple[MicroopFn, str]] = {}
        # What: Call stack.
        self._call_stack: List[InterpreterFrame] = []
        # What: Local storage (for STORE_LOCAL/LOAD_LOCAL).
        self._locals: Dict[int, int] = {}
        # What: Step counter.
        self._steps: int = 0
        # What: Heap allocator position.
        self._heap: Dict[int, bytearray] = {}
        self._next_heap_addr: int = 0x10000

    def run(
        self, crate: MicroopCrate, entry: str, args: List[int] = None,
    ) -> int:
        """
        What: Execute a MicroopCrate starting from the named entry function.
        Why:  Top-level API matching the bytecode interpreter's interface.

        Returns the value left in RAX when the entry function returns.
        """
        if args is None:
            args = []

        self._reset()
        self._load_crate(crate)

        # What: Find entry function.
        if entry not in self._fn_table:
            raise MicroopRuntimeError(f"Entry function '{entry}' not found")

        fn, mod_name = self._fn_table[entry]

        # What: Initialize stack pointer.
        self._gprs[RSP.idx] = self.STACK_SIZE - 8  # What: Leave room for alignment.
        self._gprs[RBP.idx] = self._gprs[RSP.idx]

        # What: Load arguments per System V calling convention.
        arg_regs = [RDI.idx, RSI.idx, RDX.idx, RCX.idx, 8, 9]  # R8=8, R9=9
        for i, arg in enumerate(args):
            if i < 6:
                self._gprs[arg_regs[i]] = arg

        # What: Execute the entry function.
        return self._execute_fn(fn, mod_name)

    def _reset(self) -> None:
        """What: Reset interpreter state."""
        self._gprs = [0] * 16
        self._xmms = [0.0] * 16
        self._flags_zero = False
        self._flags_sign = False
        self._flags_less = False
        self._flags_unord = False
        self._stack = bytearray(self.STACK_SIZE)
        self._data_segments.clear()
        self._fn_table.clear()
        self._fn_by_idx.clear()
        self._call_stack.clear()
        self._locals.clear()
        self._steps = 0
        self._heap.clear()
        self._next_heap_addr = 0x10000

    def _load_crate(self, crate: MicroopCrate) -> None:
        """What: Load all modules and functions into the function table."""
        for mod in crate.modules:
            self._data_segments[mod.name] = mod.data_segment.data
            for fn_idx, fn in enumerate(mod.functions):
                self._fn_table[fn.name] = (fn, mod.name)
                self._fn_by_idx[fn_idx] = (fn, mod.name)

    def _execute_fn(self, fn: MicroopFn, mod_name: str) -> int:
        """What: Execute a function's microop stream to completion."""
        pc = 0
        data = self._data_segments.get(mod_name, b"")

        while pc < len(fn.microops):
            self._steps += 1
            if self._steps > self.MAX_STEPS:
                raise MicroopRuntimeError(
                    f"Execution exceeded {self.MAX_STEPS} steps")

            mop = fn.microops[pc]
            result = self._dispatch(mop, pc, fn, mod_name, data)

            if result is not None:
                if isinstance(result, tuple) and result[0] == "jump":
                    pc = result[1]
                    continue
                elif isinstance(result, tuple) and result[0] == "call":
                    callee_fn, callee_mod = result[1], result[2]
                    self._call_stack.append(InterpreterFrame(
                        fn_name=fn.name,
                        return_mop_idx=pc + 1,
                        saved_rbp=self._gprs[RBP.idx],
                    ))
                    ret_val = self._execute_fn(callee_fn, callee_mod)
                    self._gprs[RAX.idx] = ret_val
                    frame = self._call_stack.pop()
                    pc = pc + 1
                    continue
                elif isinstance(result, tuple) and result[0] == "ret":
                    return self._gprs[RAX.idx]
                elif isinstance(result, tuple) and result[0] == "exit":
                    return result[1]

            pc += 1

        return self._gprs[RAX.idx]

    def _dispatch(
        self, mop: Microop, pc: int,
        fn: MicroopFn, mod_name: str, data: bytes,
    ) -> Optional[Any]:
        """What: Dispatch a single microop instruction."""
        k = mop.kind
        ops = mop.operands

        # What: No-op.
        if k == MicroopKind.NOP:
            return None

        # What: Register-to-register move.
        if k == MicroopKind.MOV_R:
            dst = self._resolve_reg(ops[0])
            if len(ops) > 1 and ops[1].tag == "imm":
                self._write_gpr(dst, ops[1].value)
            elif len(ops) > 1 and ops[1].tag == "reg":
                src = self._resolve_reg(ops[1])
                self._write_gpr(dst, self._read_gpr(src))
            return None

        # What: Load immediate.
        if k == MicroopKind.LOAD_IMM:
            dst = self._resolve_reg(ops[0])
            val = ops[1].value if len(ops) > 1 else 0
            self._write_gpr(dst, val)
            return None

        # What: Load from data segment (constant reference).
        if k == MicroopKind.LOAD_CONST_REF:
            dst = self._resolve_reg(ops[0])
            offset = ops[1].value if len(ops) > 1 else 0
            val = self._read_data(data, offset)
            self._write_gpr(dst, val)
            return None

        # What: Load from memory.
        if k == MicroopKind.LOAD_R:
            dst = self._resolve_reg(ops[0])
            if len(ops) > 1 and ops[1].tag == "mem":
                base_reg, offset = ops[1].value
                addr = self._read_gpr(base_reg) + offset
                val = self._read_mem(addr)
                self._write_gpr(dst, val)
            return None

        # What: Store to memory.
        if k == MicroopKind.STORE_R:
            if len(ops) >= 2 and ops[0].tag == "mem":
                base_reg, offset = ops[0].value
                addr = self._read_gpr(base_reg) + offset
                src = self._resolve_reg(ops[1])
                self._write_mem(addr, self._read_gpr(src))
            return None

        # What: LEA (load effective address).
        if k == MicroopKind.LEA:
            dst = self._resolve_reg(ops[0])
            if len(ops) > 1 and ops[1].tag == "mem":
                base_reg, offset = ops[1].value
                self._write_gpr(dst, self._read_gpr(base_reg) + offset)
            return None

        # What: LEA_SYM (address of a symbol -- a fn name) -- Closure Stage 0.
        # Why:  A named-fn-as-value reifies to its real .text code address on the
        #       native ELF path (encoder emits lea+PC32 against the fn symbol). The
        #       abstract oracle has no real text layout, so we resolve the symbol to a
        #       representative NONZERO address: a fn-value never reads back as 0 (the
        #       placeholder bug this fixes), and `(g as i64) > 1000` agrees with the
        #       native binary. The actual indirect CALL is validated on the ELF path
        #       (CALL_INDIRECT is a no-op in the oracle).
        if k == MicroopKind.LEA_SYM:
            dst = self._resolve_reg(ops[0])
            self._write_gpr(dst, 0x401000)
            return None

        # What: Store local.
        if k == MicroopKind.STORE_LOCAL:
            slot = ops[0].value if ops[0].tag == "imm" else 0
            src = self._resolve_reg(ops[1])
            self._locals[slot] = self._read_gpr(src)
            return None

        # What: Load local.
        if k == MicroopKind.LOAD_LOCAL:
            dst = self._resolve_reg(ops[0])
            slot = ops[1].value if len(ops) > 1 and ops[1].tag == "imm" else 0
            self._write_gpr(dst, self._locals.get(slot, 0))
            return None

        # What: Integer arithmetic.
        if k == MicroopKind.ADD_R:
            return self._binary_gpr(ops, lambda a, b: a + b)
        if k == MicroopKind.SUB_R:
            return self._binary_gpr(ops, lambda a, b: a - b)
        if k == MicroopKind.MUL_R:
            return self._binary_gpr(ops, lambda a, b: a * b)
        if k == MicroopKind.DIV_R:
            dst = self._resolve_reg(ops[0])
            divisor_reg = self._resolve_reg(ops[1])
            dividend = self._read_gpr(dst)
            divisor = self._read_gpr(divisor_reg)
            if divisor == 0:
                raise MicroopRuntimeError("Division by zero")
            self._write_gpr(PhysReg(RegClass.GPR, 0), dividend // divisor)  # RAX = quotient
            self._write_gpr(PhysReg(RegClass.GPR, 2), dividend % divisor)   # RDX = remainder
            return None
        if k == MicroopKind.MOD_R:
            return self._binary_gpr(ops, lambda a, b: a % b if b != 0 else 0)
        if k == MicroopKind.NEG_R:
            dst = self._resolve_reg(ops[0])
            self._write_gpr(dst, -self._read_gpr(dst))
            return None
        if k == MicroopKind.INC_R:
            dst = self._resolve_reg(ops[0])
            self._write_gpr(dst, self._read_gpr(dst) + 1)
            return None
        if k == MicroopKind.DEC_R:
            dst = self._resolve_reg(ops[0])
            self._write_gpr(dst, self._read_gpr(dst) - 1)
            return None

        # What: Float arithmetic.
        if k == MicroopKind.FADD:
            return self._binary_xmm(ops, lambda a, b: a + b)
        if k == MicroopKind.FSUB:
            return self._binary_xmm(ops, lambda a, b: a - b)
        if k == MicroopKind.FMUL:
            return self._binary_xmm(ops, lambda a, b: a * b)
        if k == MicroopKind.FDIV:
            return self._binary_xmm(ops, lambda a, b: a / b if b != 0 else 0.0)
        if k == MicroopKind.FNEG:
            dst = self._resolve_reg(ops[0])
            if dst.cls == RegClass.XMM:
                self._xmms[dst.idx] = -self._xmms[dst.idx]
            return None
        if k == MicroopKind.FMOV:
            dst = self._resolve_reg(ops[0])
            src = self._resolve_reg(ops[1])
            if dst.cls == RegClass.XMM and src.cls == RegClass.XMM:
                self._xmms[dst.idx] = self._xmms[src.idx]
            return None
        if k == MicroopKind.FLOAD:
            dst = self._resolve_reg(ops[0])
            offset = ops[1].value if len(ops) > 1 else 0
            val = self._read_data_float(data, offset)
            if dst.cls == RegClass.XMM:
                self._xmms[dst.idx] = val
            else:
                self._write_gpr(dst, int(val))
            return None
        if k == MicroopKind.FSTORE:
            if len(ops) >= 2 and ops[0].tag == "mem":
                base_reg, offset = ops[0].value
                src = self._resolve_reg(ops[1])
                # What: Float store simplified (not writing to real memory in oracle).
            return None
        if k == MicroopKind.FCMP:
            l = self._resolve_reg(ops[0])
            r = self._resolve_reg(ops[1])
            if l.cls == RegClass.XMM and r.cls == RegClass.XMM:
                a, b = self._xmms[l.idx], self._xmms[r.idx]
            else:
                a, b = float(self._read_gpr(l)), float(self._read_gpr(r))
            # What: Model UCOMISD precisely (NaN bug). If EITHER operand is NaN
            #       the result is UNORDERED: x86 sets ZF=CF=PF=1. The PF-aware
            #       lowering's CC_NP guard corrects the boolean. NaN detected via
            #       the IEEE self-inequality `x != x`.
            if a != a or b != b:
                self._flags_unord = True
                self._flags_zero = True
                self._flags_less = True
                self._flags_sign = True
            else:
                self._flags_unord = False
                self._flags_zero = (a == b)
                self._flags_less = (a < b)
                self._flags_sign = (a < b)
            return None

        # What: Bitwise.
        if k == MicroopKind.AND_R:
            return self._binary_gpr(ops, lambda a, b: a & b)
        if k == MicroopKind.OR_R:
            return self._binary_gpr(ops, lambda a, b: a | b)
        if k == MicroopKind.XOR_R:
            return self._binary_gpr(ops, lambda a, b: a ^ b)
        if k == MicroopKind.NOT_R:
            dst = self._resolve_reg(ops[0])
            self._write_gpr(dst, ~self._read_gpr(dst))
            return None
        if k == MicroopKind.SHL_R:
            return self._binary_gpr(ops, lambda a, b: a << (b & 63))
        if k == MicroopKind.SHR_R:
            return self._binary_gpr(ops, lambda a, b: a >> (b & 63))
        if k == MicroopKind.SAR_R:
            return self._binary_gpr(ops, lambda a, b: a >> (b & 63))

        # What: Compare.
        if k == MicroopKind.CMP_R:
            l = self._resolve_reg(ops[0])
            if len(ops) > 1 and ops[1].tag == "imm":
                a = self._read_gpr(l)
                b = ops[1].value
            elif len(ops) > 1:
                r = self._resolve_reg(ops[1])
                a = self._read_gpr(l)
                b = self._read_gpr(r)
            else:
                return None
            diff = a - b
            self._flags_zero = (diff == 0)
            self._flags_sign = (diff < 0)
            self._flags_less = (a < b)
            return None

        # What: Test (bitwise AND, set flags).
        if k == MicroopKind.TEST_R:
            l = self._resolve_reg(ops[0])
            r = self._resolve_reg(ops[1])
            result = self._read_gpr(l) & self._read_gpr(r)
            self._flags_zero = (result == 0)
            self._flags_sign = (result < 0)
            self._flags_less = False
            return None

        # What: Unconditional branch.
        if k == MicroopKind.BR:
            target = ops[0].value if ops[0].tag == "label" else ops[0].value
            return ("jump", target)

        # What: Conditional branch.
        if k == MicroopKind.BR_IF:
            target = ops[0].value if ops[0].tag == "label" else ops[0].value
            cc = ops[1].value if len(ops) > 1 else 0
            if self._check_condition(cc):
                return ("jump", target)
            return None

        # What: Call direct.
        if k == MicroopKind.CALL_DIRECT:
            fn_id = ops[0].value if ops[0].tag == "fn" else ops[0].value
            # What: Look up by index first, then by name.
            if fn_id in self._fn_by_idx:
                callee_fn, callee_mod = self._fn_by_idx[fn_id]
                return ("call", callee_fn, callee_mod)
            return None

        # What: Call indirect (via function pointer -- simplified).
        if k == MicroopKind.CALL_INDIRECT:
            return None

        # What: Return.
        if k == MicroopKind.RET:
            return ("ret",)

        # What: Stack push.
        if k == MicroopKind.PUSH_R:
            reg = self._resolve_reg(ops[0])
            rsp = self._gprs[RSP.idx] - 8
            self._gprs[RSP.idx] = rsp
            self._write_stack(rsp, self._read_gpr(reg))
            return None

        # What: Stack pop.
        if k == MicroopKind.POP_R:
            reg = self._resolve_reg(ops[0])
            rsp = self._gprs[RSP.idx]
            val = self._read_stack(rsp)
            self._write_gpr(reg, val)
            self._gprs[RSP.idx] = rsp + 8
            return None

        # What: Alloca (stack allocation).
        if k == MicroopKind.ALLOCA:
            dst = self._resolve_reg(ops[0])
            size = ops[1].value if len(ops) > 1 and ops[1].tag == "imm" else 0
            # What: Allocate from our simulated heap for simplicity.
            addr = self._next_heap_addr
            self._heap[addr] = bytearray(size)
            self._next_heap_addr += size + (8 - size % 8) % 8
            self._write_gpr(dst, addr)
            return None

        # What: Syscall (simulated).
        if k == MicroopKind.SYSCALL:
            return self._handle_syscall()

        # What: Trap.
        if k == MicroopKind.TRAP:
            raise MicroopRuntimeError("TRAP executed")

        # What: Breakpoint.
        if k == MicroopKind.BRK:
            return None

        # What: Unknown microop -- skip.
        return None

    # =========================================================================
    # Helper methods
    # =========================================================================

    def _resolve_reg(self, op: Operand) -> PhysReg:
        """What: Extract the PhysReg from an operand."""
        if op.tag == "reg":
            return op.value
        return PhysReg(RegClass.GPR, 0)

    def _read_gpr(self, reg: PhysReg) -> int:
        """What: Read a GPR value."""
        if reg.cls == RegClass.GPR and 0 <= reg.idx < 16:
            return self._gprs[reg.idx]
        elif reg.cls == RegClass.STACK:
            return self._locals.get(reg.idx, 0)
        return 0

    def _write_gpr(self, reg: PhysReg, val: int) -> None:
        """What: Write a GPR value."""
        if reg.cls == RegClass.GPR and 0 <= reg.idx < 16:
            self._gprs[reg.idx] = val
        elif reg.cls == RegClass.STACK:
            self._locals[reg.idx] = val

    def _read_data(self, data: bytes, offset: int) -> int:
        """What: Read an i64 from the data segment."""
        if offset + 8 <= len(data):
            return struct.unpack("<q", data[offset:offset + 8])[0]
        return 0

    def _read_data_float(self, data: bytes, offset: int) -> float:
        """What: Read an f64 from the data segment."""
        if offset + 8 <= len(data):
            return struct.unpack("<d", data[offset:offset + 8])[0]
        return 0.0

    def _read_mem(self, addr: int) -> int:
        """What: Read 8 bytes from heap memory."""
        for base, buf in self._heap.items():
            if base <= addr < base + len(buf):
                offset = addr - base
                if offset + 8 <= len(buf):
                    return struct.unpack("<q", buf[offset:offset + 8])[0]
                # What: Partial read, zero-extend.
                partial = buf[offset:]
                partial = partial + b"\x00" * (8 - len(partial))
                return struct.unpack("<q", partial)[0]
        return 0

    def _write_mem(self, addr: int, val: int) -> None:
        """What: Write 8 bytes to heap memory."""
        packed = struct.pack("<q", val)
        for base, buf in self._heap.items():
            if base <= addr < base + len(buf):
                offset = addr - base
                for i, b in enumerate(packed):
                    if offset + i < len(buf):
                        buf[offset + i] = b
                return
        # What: Write to unallocated memory -- ignore in oracle.

    def _read_stack(self, addr: int) -> int:
        """What: Read 8 bytes from stack."""
        if 0 <= addr and addr + 8 <= len(self._stack):
            return struct.unpack("<q", self._stack[addr:addr + 8])[0]
        return 0

    def _write_stack(self, addr: int, val: int) -> None:
        """What: Write 8 bytes to stack."""
        if 0 <= addr and addr + 8 <= len(self._stack):
            packed = struct.pack("<q", val)
            self._stack[addr:addr + 8] = packed

    def _binary_gpr(self, ops, func) -> None:
        """What: Execute a binary GPR operation."""
        dst = self._resolve_reg(ops[0])
        src = self._resolve_reg(ops[1])
        a = self._read_gpr(dst)
        b = self._read_gpr(src)
        self._write_gpr(dst, func(a, b))
        return None

    def _binary_xmm(self, ops, func) -> None:
        """What: Execute a binary XMM operation."""
        dst = self._resolve_reg(ops[0])
        src = self._resolve_reg(ops[1])
        if dst.cls == RegClass.XMM and src.cls == RegClass.XMM:
            self._xmms[dst.idx] = func(self._xmms[dst.idx], self._xmms[src.idx])
        return None

    def _check_condition(self, cc: int) -> bool:
        """What: Check a condition code against current flags."""
        if cc == CC_EQ:
            return self._flags_zero
        elif cc == CC_NE:
            return not self._flags_zero
        elif cc == CC_LT:
            return self._flags_less
        elif cc == CC_GT:
            return not self._flags_zero and not self._flags_less
        elif cc == CC_LE:
            return self._flags_zero or self._flags_less
        elif cc == CC_GE:
            return not self._flags_less
        elif cc == CC_Z:
            return self._flags_zero
        elif cc == CC_NZ:
            return not self._flags_zero
        # What: Class B1 (compare half) -- unsigned CCs (8-11), used by the now-unsigned
        #       float compares (UCOMISD sets CF/ZF/PF). Numeric literals mirror the .ub
        #       check_condition; Fcmp sets _flags_less=(a<b), _flags_zero=(a==b) from
        #       real f64 values, so unsigned below/above map onto those flags. CC_UGT=8,
        #       CC_ULT=9, CC_UGE=10, CC_ULE=11.
        elif cc == 8:
            return not self._flags_zero and not self._flags_less   # CC_UGT
        elif cc == 9:
            return self._flags_less                                # CC_ULT
        elif cc == 10:
            return not self._flags_less                            # CC_UGE
        elif cc == 11:
            return self._flags_zero or self._flags_less            # CC_ULE
        # What: Parity/unordered CCs (NaN bug). CC_P=12 fires on unordered
        #       (PF=1), CC_NP=13 on ordered (PF=0).
        elif cc == 12:
            return self._flags_unord                               # CC_P
        elif cc == 13:
            return not self._flags_unord                           # CC_NP
        return False

    def _handle_syscall(self) -> Optional[Any]:
        """
        What: Simulate a Linux syscall.
        Why:  The interpreter doesn't make real syscalls; it simulates
              the common ones needed for correctness testing.
        """
        syscall_num = self._gprs[RAX.idx]

        # What: exit_group (231) or exit (60).
        if syscall_num in (60, 231):
            exit_code = self._gprs[RDI.idx]
            return ("exit", exit_code)

        # What: mmap (9) -- simulated heap allocation.
        if syscall_num == 9:
            size = self._gprs[RSI.idx]
            addr = self._next_heap_addr
            self._heap[addr] = bytearray(max(size, 8))
            self._next_heap_addr += max(size, 8)
            self._gprs[RAX.idx] = addr
            return None

        # What: munmap (11) -- no-op in oracle.
        if syscall_num == 11:
            self._gprs[RAX.idx] = 0
            return None

        # What: write (1) -- no-op in oracle (side effect).
        if syscall_num == 1:
            self._gprs[RAX.idx] = self._gprs[RDX.idx]  # Return bytes written.
            return None

        # What: Unknown syscall -- return 0.
        self._gprs[RAX.idx] = 0
        return None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/interpreter.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: MicroopInterpreter, MicroopRuntimeError
# simulated_syscalls: exit(60), exit_group(231), mmap(9), munmap(11), write(1)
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
# Lines:      682
