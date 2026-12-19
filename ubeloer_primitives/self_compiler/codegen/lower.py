"""
UBELoER v4.0.0 Phase 2.4 -- MIR to Bytecode Lowering
========================================================
What: Transforms a typed, borrow-checked MirCrate into a BytecodeCrate.
      For each MIR function body, traverses basic blocks in order, emitting
      bytecode instructions for statements, terminators, and rvalues.
Why:  The MIR is too structured for direct execution -- basic blocks with
      typed terminators must be linearized into a flat instruction stream
      with explicit jumps. This lowering is the core of Pass 2.4.

Integration:
    - Consumes: mir/mir.py MIR nodes (Pass 2.3 output)
    - Produces: codegen/bytecode.py Instruction stream
    - Uses: codegen/regalloc.py for register allocation
    - Uses: codegen/bytecode.py for Opcode mapping
    - Uses: MIR BinOp/UnOp to Opcode mapping (defined here)

Owns: CodegenError, FnLowerer, lower_mir_crate
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirFn, MirStruct, MirEnum, MirTrait, MirImpl,
    MirConst as MirConstItem, MirStatic as MirStaticItem, MirTypeAlias,
    MirBody, Local, LocalId, BasicBlock, BasicBlockId,
    Statement, Terminator, Place, PlaceElem, Rvalue, Operand,
    Ty, IntTy, UIntTy, FloatTy, FnSig, GenericArgs, Region,
    Const, BinOp as MirBinOp, UnOp, CastKind, AggregateKind,
    Mutability, SwitchTargets,
)
from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate, Import, Export,
)
from ubeloer_primitives.self_compiler.codegen.regalloc import (
    LinearScanAllocator, RegAllocResult,
)
from ubeloer_primitives.self_compiler.lexer.token import Span


# =============================================================================
# SECTION 1 -- Error Types
# =============================================================================

class CodegenError(Exception):
    """
    What: Error during bytecode code generation.
    Why:  Wraps lowering failures with context about what MIR node failed.
    """
    def __init__(self, message: str, span: Optional[Span] = None) -> None:
        self.span = span
        super().__init__(message)


# =============================================================================
# SECTION 2 -- BinOp / UnOp to Opcode Mapping
# =============================================================================

# What: Maps MIR BinOp enum values to Opcode values.
# Why:  MIR uses semantic operation names; bytecode uses numeric opcodes
#       from the loer_self.loer registry.
_BINOP_TO_OPCODE: Dict[MirBinOp, Opcode] = {
    MirBinOp.ADD: Opcode.ADD,
    MirBinOp.SUB: Opcode.SUB,
    MirBinOp.MUL: Opcode.MUL,
    MirBinOp.DIV: Opcode.DIV,
    MirBinOp.REM: Opcode.MOD,
    MirBinOp.BIT_AND: Opcode.AND,
    MirBinOp.BIT_OR: Opcode.OR,
    MirBinOp.BIT_XOR: Opcode.XOR,
    MirBinOp.SHL: Opcode.SHL,
    MirBinOp.SHR: Opcode.SHR,
    MirBinOp.EQ: Opcode.EQ,
    MirBinOp.NE: Opcode.NE,
    MirBinOp.LT: Opcode.LT,
    MirBinOp.GT: Opcode.GT,
    MirBinOp.LE: Opcode.LE,
    MirBinOp.GE: Opcode.GE,
}

# What: Optimizer C2 -- immediate-form ALU opcode per imm-able BinOp. A scalar
#       integer-constant RHS fitting a sign-extended imm32 folds into the
#       instruction (Load(const)+reg-form op -> single `op r,imm32`). Only the
#       five signedness-agnostic ops (Add/Sub/And/Or/Xor); Mul/Div/Rem/Shl/Shr/
#       compares are excluded. Mirrors lower.ub c2_binop_to_imm_opcode.
_C2_BINOP_TO_IMM_OPCODE: Dict[MirBinOp, Opcode] = {
    MirBinOp.ADD: Opcode.ADD_IMM,
    MirBinOp.SUB: Opcode.SUB_IMM,
    MirBinOp.BIT_AND: Opcode.AND_IMM,
    MirBinOp.BIT_OR: Opcode.OR_IMM,
    MirBinOp.BIT_XOR: Opcode.XOR_IMM,
}

# What: Float binary ops (used when operand type is float).
_FLOAT_BINOP_TO_OPCODE: Dict[MirBinOp, Opcode] = {
    MirBinOp.ADD: Opcode.FADD,
    MirBinOp.SUB: Opcode.FSUB,
    MirBinOp.MUL: Opcode.FMUL,
    MirBinOp.DIV: Opcode.FDIV,
    MirBinOp.LT: Opcode.FLT,
    MirBinOp.GT: Opcode.FGT,
    MirBinOp.LE: Opcode.FLE,
    MirBinOp.GE: Opcode.FGE,
    MirBinOp.EQ: Opcode.FEQ,
    MirBinOp.NE: Opcode.FNE,
}

# What: Maps MIR UnOp to Opcode.
_UNOP_TO_OPCODE: Dict[UnOp, Opcode] = {
    UnOp.NEG: Opcode.NEG,
    UnOp.NOT: Opcode.NOT,
}

# What: Float unary ops.
_FLOAT_UNOP_TO_OPCODE: Dict[UnOp, Opcode] = {
    UnOp.NEG: Opcode.FNEG,
}


# =============================================================================
# SECTION 3 -- FnLowerer (Per-Function Bytecode Emission)
# =============================================================================

class FnLowerer:
    """
    What: Lowers a single MIR function body to a BytecodeFn.
    Why:  Each function has its own register space, constant references,
          and instruction stream. This class manages emission state.

    State:
        bc_fn: BytecodeFn being constructed.
        module: Parent BytecodeModule (for const table access).
        reg_alloc: Register allocation result for this function.
        bb_to_offset: Map from BasicBlockId to first instruction index.
        pending_jumps: List of (instr_idx, target_bb) for backpatching.
    """

    def __init__(self, module: BytecodeModule,
                 mir_fn: MirFn,
                 reg_alloc: RegAllocResult) -> None:
        self.module = module
        self.mir_fn = mir_fn
        self.reg_alloc = reg_alloc
        self.bc_fn = BytecodeFn(
            name=mir_fn.name,
            locals_count=0,
            regs_count=0,
        )
        # What: Map from BasicBlockId to instruction offset in the flat stream.
        self.bb_to_offset: Dict[BasicBlockId, int] = {}
        # What: Pending forward-jump patches: (instr_idx, target_bb_id).
        self.pending_jumps: List[Tuple[int, BasicBlockId]] = []
        # What: Fn-level name -> fn_id resolution (populated by module).
        self.fn_name_to_id: Dict[str, int] = {}
        self._enum_payload_locals: Set[int] = set()
        # What: When True, print helpers emit the stderr (fd=2) opcode variants
        #       EPUTS/EPRINT instead of PUTS/PRINT. Set per print-macro lowering
        #       (eprintln!/eprint! -> True, println!/print! -> False); mirrors
        #       codegen/lower.ub's emit_stderr field.
        self.emit_stderr: bool = False

    def lower(self) -> BytecodeFn:
        """
        What: Lower the entire MIR function body to bytecode.
        Why:  Traverses basic blocks in ID order, emitting instructions for
              each statement and terminator. After all blocks are emitted,
              backpatches forward jumps.
        """
        body = self.mir_fn.body
        if body is None:
            # What: Extern or bodyless function -- emit empty fn.
            return self.bc_fn

        self.bc_fn.locals_count = body.local_count()
        self.bc_fn.regs_count = max(
            self.reg_alloc.regs_used,
            body.local_count(),
        )
        # What: Carry MIR arg_count to BytecodeFn param_count.
        # Why:  Pass 2.24q75 -- structural fix. MirBody.arg_count is set during
        #       MIR-build (mir/lower.py:233) from the actual function signature.
        #       Carrying it through eliminates the _infer_param_count heuristic
        #       in the MOM adapter, which returned inflated counts for functions
        #       whose bytecode has high-indexed vregs read-before-written (e.g.,
        #       CALL arg tuples). The inflated count caused spurious stack-arg
        #       LOAD_R emissions that clobbered live registers at function entry.
        self.bc_fn.param_count = body.arg_count
        # What: mark the arity above as KNOWN, including when it is zero.
        # Why:  this is the ONE site that has the real answer. Without the flag a
        #       nullary function is indistinguishable from an unpopulated one, and
        #       the adapter sends it to the over-reporting inference heuristic.
        #       See BytecodeFn.param_count_known.
        self.bc_fn.param_count_known = True

        # What: First pass -- emit all blocks.
        for bb in body.basic_blocks:
            self._lower_basic_block(bb)

        # What: Second pass -- backpatch jump targets.
        for instr_idx, target_bb in self.pending_jumps:
            target_offset = self.bb_to_offset.get(target_bb, 0)
            self.bc_fn.patch_jump_target(instr_idx, target_offset)

        return self.bc_fn

    def _lower_basic_block(self, bb: BasicBlock) -> None:
        """What: Emit instructions for all statements + terminator in a basic block."""
        # What: Record the instruction offset for this block.
        self.bb_to_offset[bb.id] = self.bc_fn.instruction_count()

        for stmt in bb.statements:
            self._lower_statement(stmt)

        if bb.terminator is not None:
            self._lower_terminator(bb.terminator)

    # -----------------------------------------------------------------
    # Statement Lowering
    # -----------------------------------------------------------------

    def _lower_statement(self, stmt: Statement) -> None:
        """
        What: Lower a single MIR Statement to bytecode instruction(s).
        Why:  Each statement type has a specific lowering strategy.
        """
        span = stmt.source_info

        if stmt.tag == "Assign":
            place, rvalue = stmt.data
            # What: Evaluate the rvalue into a register, then store to the place.
            result_reg = self._lower_rvalue(rvalue, span)
            # PART (b) -- SUB-64 ARITHMETIC width normalization. A sub-64 Add/Sub/Mul/
            #   Shl whose dest is a sub-64 int local must WRAP to its declared width
            #   (i32 100000*100000 -> 1410065408, not 10^10). In-range results are
            #   unchanged (the mask/shift is a no-op), so non-overflowing programs are
            #   NOT regressed. Only no-projection dest places carry a scalar local type.
            if rvalue.tag == "BinaryOp" and not place.projection:
                op = rvalue.data[0]
                if op in (MirBinOp.ADD, MirBinOp.SUB, MirBinOp.MUL, MirBinOp.SHL):
                    body = self.mir_fn.body
                    if body is not None and place.local < len(body.locals):
                        dest_ty = body.locals[place.local].ty
                        self._normalize_reg_to_ty(result_reg, dest_ty, span)
            self._store_to_place(place, result_reg, span)
            if rvalue.tag == "Use" and not place.projection:
                operand = rvalue.data
                if operand.tag in ("Copy", "Move"):
                    src_place = operand.data
                    if hasattr(src_place, 'projection') and src_place.projection:
                        projs = src_place.projection
                        for pi in range(len(projs) - 1):
                            if (projs[pi].tag == "Downcast"
                                    and projs[pi + 1].tag == "Field"):
                                self._enum_payload_locals.add(place.local)
                                break
                    elif (hasattr(src_place, 'local')
                          and src_place.local in self._enum_payload_locals):
                        self._enum_payload_locals.add(place.local)

        elif stmt.tag == "StorageLive":
            # What: No-op at bytecode level; registers are pre-allocated.
            pass

        elif stmt.tag == "StorageDead":
            # What: Emit no-op. Drop sequences would go here for types with
            #       Drop impls, but that is handled by explicit Drop terminators
            #       in the MIR after borrow checking.
            pass

        elif stmt.tag == "SetStatic":
            # What: Store a value to a static mut variable via STORE_EXTERN.
            # Why:  Pass 2.24q6 -- static mut writes must emit a STORE_EXTERN
            #       bytecode instruction targeting the symbol's EXTERN_REF const
            #       entry. At runtime, this becomes a RIP-relative store to the
            #       symbol's .bss address.
            name, rvalue = stmt.data
            src_reg = self._lower_rvalue(rvalue, span)
            # What: Find or create the EXTERN_REF const entry for this symbol.
            const_id = self._find_extern_ref_const(name)
            self.bc_fn.emit(Instruction.store_extern(const_id, src_reg, span))

        elif stmt.tag == "Nop":
            # What: Skip entirely.
            pass

    # -----------------------------------------------------------------
    # Terminator Lowering
    # -----------------------------------------------------------------

    def _lower_terminator(self, term: Terminator) -> None:
        """
        What: Lower a MIR Terminator to bytecode instruction(s).
        Why:  Terminators control flow between basic blocks. Each terminator
              maps to one or more jump/call instructions.
        """
        span = term.source_info

        if term.tag == "Goto":
            target_bb = term.data
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))

        elif term.tag == "SwitchInt":
            discr_operand, targets = term.data
            discr_reg = self._lower_operand(discr_operand, span)
            self._lower_switch_int(discr_reg, targets, span)

        elif term.tag == "Return":
            ret_reg = self._reg_for_local(0)
            self.bc_fn.emit(Instruction.ret(ret_reg, span))

        elif term.tag == "Unreachable":
            msg_id = self.module.add_const(
                ConstEntry(ConstKind.STRING, "unreachable code", "str"))
            self.bc_fn.emit(Instruction.trap(msg_id, span))

        elif term.tag == "Drop":
            place, target_bb, _unwind = term.data
            # What: Emit drop as a no-op for now (Drop trait integration is
            #       Phase 2.5 territory). Then jump to target.
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))

        elif term.tag == "Call":
            func_operand, arg_operands, destination, target_bb = term.data
            self._lower_call(func_operand, arg_operands, destination,
                             target_bb, span)

        elif term.tag == "Assert":
            cond_operand, expected, target_bb, msg = term.data
            self._lower_assert(cond_operand, expected, target_bb, msg, span)

    def _lower_switch_int(self, discr_reg: int, targets: SwitchTargets,
                          span: Optional[Span]) -> None:
        """
        What: Lower SwitchInt to a chain of compare-and-jump instructions.
        Why:  Small switches (< 8 arms) use linear compare chains.
              Larger switches could use table jumps, but for bootstrap
              correctness the linear chain is always correct.
        """
        # What: For each (value, target), emit: cmp discr == value; jnz target.
        tmp_reg = self.bc_fn.regs_count
        self.bc_fn.regs_count += 1

        for val, target_bb in targets.values:
            const_id = self.module.add_const(
                ConstEntry(ConstKind.INT, val, "i32"))
            val_reg = self.bc_fn.regs_count
            self.bc_fn.regs_count += 1
            self.bc_fn.emit(Instruction.load_const(val_reg, const_id, span))
            self.bc_fn.emit(
                Instruction.cmp_eq(tmp_reg, discr_reg, val_reg, span))
            idx = self.bc_fn.emit(
                Instruction.jump_if_nonzero(tmp_reg, 0, span))
            self.pending_jumps.append((idx, target_bb))

        # What: Fallthrough to otherwise target.
        idx = self.bc_fn.emit(Instruction.jump(0, span))
        self.pending_jumps.append((idx, targets.otherwise))

    def _lower_call(self, func_operand: Operand,
                    arg_operands: List[Operand],
                    destination: Optional[Place],
                    target_bb: Optional[BasicBlockId],
                    span: Optional[Span]) -> None:
        """
        What: Lower a Call terminator to bytecode.
        Why:  Function calls push arguments, invoke CALL, store the result,
              and jump to the continuation block.

              Pass 2.15 fix: if the destination register aliases an argument
              register, use a separate temporary for the call result. This
              prevents self-clobbering in &mut self method calls where the
              register allocator mapped the result temp to the same register
              as the receiver parameter (typically r1). The caller-save
              pattern ensures the argument register retains its value after
              the call, while the result goes to a fresh temp that subsequent
              code references via the result temp's register.
        """
        # What: ORACLE Phase 1 -- intercept println!/print! with a single string
        #       LITERAL arg and emit a direct write(1,...) via PUTS, BEFORE the
        #       name resolves to a negative sentinel (an unresolved Call the linker
        #       binds to a 3-byte xor eax,eax;ret no-op stub). This makes compiled
        #       programs emit REAL stdout so the corpus oracle can check output.
        if self._try_lower_print_literal(
                func_operand, arg_operands, destination, target_bb, span):
            return

        # What: Resolve function ID or vreg (with direct/indirect signal).
        # Why:  Pass 2.22h -- _resolve_fn_operand now returns (value, is_indirect)
        #       so we can emit the correct opcode at the bytecode level.
        fn_id_or_vreg, is_indirect = self._resolve_fn_operand(func_operand)

        # What: Evaluate argument operands into registers.
        arg_regs = tuple(
            self._lower_operand(arg, span) for arg in arg_operands
        )

        # What: Destination register for the result.
        dest_reg = 0
        if destination is not None:
            dest_reg = self._reg_for_local(destination.local)

        # What: Anti-clobbering guard for dest == any arg register.
        # Why:  The interpreter writes the return value to dest_reg in the
        #       caller's frame AFTER the callee returns. If dest_reg is the
        #       same as an argument register, the argument value is destroyed.
        #       For &mut self methods, self (arg r1) gets replaced by the
        #       return value, breaking the loop that reuses self.
        #
        #       Fix: always route the result through a fresh temp register
        #       when it would alias an argument. The CALL writes to the temp,
        #       then we MOV temp -> actual_dest. This preserves all argument
        #       registers during the call (the callee reads them from its
        #       own frame copy), and the MOV afterward is fine because the
        #       arguments have already been consumed.
        if is_indirect:
            # What: Emit CALL_INDIRECT -- callee is a function pointer in a vreg.
            # Why:  Pass 2.22h -- using a distinct opcode prevents the MOM adapter
            #       from confusing vreg numbers with fn_ids when they collide
            #       numerically (the 6 silent misrouting bugs from Pass 2.22f).
            if dest_reg in arg_regs:
                temp_dest = self._alloc_temp_reg()
                self.bc_fn.emit(Instruction.call_indirect(
                    fn_id_or_vreg, arg_regs, temp_dest, span))
                self.bc_fn.emit(Instruction.mov(dest_reg, temp_dest, span))
            else:
                self.bc_fn.emit(Instruction.call_indirect(
                    fn_id_or_vreg, arg_regs, dest_reg, span))
        else:
            # What: Emit CALL -- callee is a known function by direct fn_id.
            if dest_reg in arg_regs:
                temp_dest = self._alloc_temp_reg()
                self.bc_fn.emit(Instruction.call(
                    fn_id_or_vreg, arg_regs, temp_dest, span))
                self.bc_fn.emit(Instruction.mov(dest_reg, temp_dest, span))
            else:
                self.bc_fn.emit(Instruction.call(
                    fn_id_or_vreg, arg_regs, dest_reg, span))

        # What: Jump to continuation block.
        if target_bb is not None:
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))

    def _try_lower_print_literal(
            self, func_operand: Operand,
            arg_operands: List[Operand],
            destination: Optional[Place],
            target_bb: Optional[BasicBlockId],
            span: Optional[Span]) -> bool:
        """
        What: ORACLE Phase 1 -- lower `println!("lit")` / `print!("lit")` (single
              string-literal arg, no `{}` format holes) to a direct write(1,...)
              via PUTS instead of an unresolved Call -> no-op stub. Returns True
              iff it handled the call (caller returns early); False leaves the
              call on the normal (format-arg / non-literal -> Phase 2 noop) path.
        Why:  Verdict-flipper for the stdout oracle.
              CORRECTION (2026-07-20): this file used to claim the compiler's own
              bundle has ZERO print-macro sites and that self-compile blast radius
              is 0. That is FALSE -- mir/lower.ub:2649 is an `eprintln!` with a
              String arg, and it fires on every generic/trait/dyn program that has
              an unresolved path. The stale claim is why the Python bootstrap's
              int-only limit went unnoticed: it silently dropped that diagnostic
              from canon.elf. See _try_lower_print_int for the parity fix.
        """
        if func_operand.tag != "Constant":
            return False
        const = func_operand.data
        if const.tag != "Unevaluated":
            return False
        name = const.data
        if name not in ("println", "print", "eprintln", "eprint"):
            return False
        # What: eprintln!/eprint! write to stderr (fd=2); the newline flag follows
        #       the *ln variants. Set emit_stderr so the shared print helpers emit
        #       EPUTS/EPRINT. Nothing else emits PUTS/PRINT, so no reset is needed
        #       (every print-macro lowering re-sets it). Mirrors lower.ub.
        self.emit_stderr = name in ("eprintln", "eprint")
        add_nl = name in ("println", "eprintln")
        # What: Phase 2 -- `println!("{}", <int>)` (one `{}` hole + int arg).
        if len(arg_operands) == 2:
            return self._try_lower_print_int(
                add_nl, arg_operands, destination, target_bb, span)
        # What: Phase 2b -- N holes, N args (N >= 2).
        # Why:  Until this existed, a format macro with two or more interpolated
        #       arguments IN THE COMPILER'S OWN SOURCE fell through to the noop and
        #       rendered NOTHING in canon -- no sentinel, no partial output. One arg
        #       worked, so arity (not type) was the discriminator. The .ub side
        #       renders N holes correctly, so the two producers disagreed: a 2-arg
        #       diagnostic would be absent from canon and present in stage2, which is
        #       a canon != stage2 compiler-stderr divergence exactly like the one the
        #       Phase 2 docstring below describes (measured then at 22 CERR diffs).
        #       It also capped every compiler diagnostic at ONE interpolated value,
        #       which is why spans could not be added.
        if len(arg_operands) >= 3:
            return self._try_lower_print_multi(
                add_nl, arg_operands, destination, target_bb, span)
        # What: Phase 1 -- exactly one arg that traces to a string literal.
        if len(arg_operands) != 1:
            return False
        arg = arg_operands[0]
        if arg.tag != "Copy" and arg.tag != "Move":
            return False
        place = arg.data
        if getattr(place, "projection", None):
            return False
        s = self._trace_str_literal(place.local)
        if s is None:
            return False
        # What: Leave format strings (a `{}` hole needs a value) on the Phase 2 /
        #       noop path -- a single string arg with braces has no paired value.
        if "{" in s or "}" in s:
            return False
        # What: println! appends a trailing newline; emit ONE PUTS of content+'\n'
        #       (mirrors lower.ub, which appends to avoid a self-host-crashing
        #       second String alloc in the same call).
        self._emit_puts_str(s + "\n" if add_nl else s, span)
        # What: println/print evaluate to () -- store unit(0) to the result place.
        if destination is not None:
            dest_reg = self._reg_for_local(destination.local)
            unit_id = self.module.add_const(
                ConstEntry(ConstKind.UNIT, None, "()"))
            self.bc_fn.emit(Instruction.load_const(dest_reg, unit_id, span))
        if target_bb is not None:
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))
        return True

    def _try_lower_print_int(
            self, is_println: bool,
            arg_operands: List[Operand],
            destination: Optional[Place],
            target_bb: Optional[BasicBlockId],
            span: Optional[Span]) -> bool:
        """
        What: ORACLE Phase 2 -- lower `println!("{}", <int>)` / `print!("{}", <int>)`
              (exactly one `{}` hole + integer OR String value) to
              PUTS(prefix) + PRINT(int) | PUTS(string bytes) + PUTS(suffix[+newline]).
              Returns True iff handled; False (defer to noop) for multi-hole /
              non-literal formats / any other arg type (no {:?}, no float, no bool,
              no char -- those remain .ub-only, see the parity note below).
        Why:  PARITY with codegen/lower.ub. lower.ub routes print macros through
              `fmt_render`, whose `kind==0 / argk==2` arm renders a String arg via
              `emit_puts_value`. This function is the Python bootstrap's only print
              path, and it used to bail on every non-int arg -- so every
              String-formatted diagnostic the compiler writes ABOUT ITSELF was
              silently dropped from canon.elf while stage2 emitted it. That is a
              canon != stage2 compiler-stderr divergence (measured: 22 CERR diff
              lines over 11 generic/trait/dyn corpus programs, all of them the
              unresolved-path warning at mir/lower.ub:2649, whose arg is a String).
              NOTE the blast radius: lower.py compiles the COMPILER, so this only
              changes canon.elf's OWN diagnostics. Corpus programs are compiled BY
              canon/stage2 and therefore already took lower.ub's `fmt_render` path
              (covered by progs/btostrp.ub, oracle "hello") -- emitted user-program
              behaviour is untouched.
        """
        arg0, arg1 = arg_operands[0], arg_operands[1]
        if arg0.tag != "Copy" and arg0.tag != "Move":
            return False
        if getattr(arg0.data, "projection", None):
            return False
        fmt = self._trace_str_literal(arg0.data.local)
        if fmt is None:
            return False
        if arg1.tag != "Copy" and arg1.tag != "Move":
            return False
        if getattr(arg1.data, "projection", None):
            return False
        # What: The arg must be renderable: an integer (PRINT) or a String
        #       (PUTS of its bytes). Anything else still defers to the noop.
        is_int_arg = self._is_int_local(arg1.data.local)
        is_str_arg = (not is_int_arg) and self._is_string_local(arg1.data.local)
        if not is_int_arg and not is_str_arg:
            return False
        split = self._split_fmt_once(fmt)
        if split is None:
            return False
        prefix, suffix = split
        val_reg = self._lower_operand(arg1, span)
        if prefix:
            self._emit_puts_str(prefix, span)
        if is_str_arg:
            # What: String arg -- write the string's own bytes (mirror of
            #       lower.ub render_one_arg's argk==2 arm -> emit_puts_value).
            self._emit_puts_value(val_reg, span)
        else:
            # b13: a SIGNED negative value must render as `-` + magnitude; PRINT itself
            #      is unsigned (correct for a large u64 with the high bit set), so the
            #      arg's static signedness drives whether we branch on the sign here.
            print_reg = self._emit_signed_print_prep(val_reg, arg1.data.local, span)
            self.bc_fn.emit(Instruction(
                Opcode.EPRINT if self.emit_stderr else Opcode.PRINT,
                (print_reg,), span))
        tail = suffix + "\n" if is_println else suffix
        if tail:
            self._emit_puts_str(tail, span)
        if destination is not None:
            dest_reg = self._reg_for_local(destination.local)
            unit_id = self.module.add_const(
                ConstEntry(ConstKind.UNIT, None, "()"))
            self.bc_fn.emit(Instruction.load_const(dest_reg, unit_id, span))
        if target_bb is not None:
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))
        return True

    def _is_int_local(self, local: LocalId) -> bool:
        """What: True iff `local`'s MIR type is a signed/unsigned integer."""
        body = self.mir_fn.body
        if body is None or local >= len(body.locals):
            return False
        ty = body.locals[local].ty
        return ty is not None and ty.tag in ("Int", "UInt")

    def _is_string_local(self, local: LocalId) -> bool:
        """
        What: True iff `local`'s MIR type is `String`.
        Why:  Mirror of codegen/lower.ub `is_string_ty` (Ty::Path(name) with
              name == "String"), which lower.ub reaches via collect_string_locals
              -> is_string_local -> print_place_kind == 2. Ty.mk_path stores
              (path_name, GenericArgs), so the name is data[0].
        """
        body = self.mir_fn.body
        if body is None or local >= len(body.locals):
            return False
        ty = body.locals[local].ty
        if ty is None or ty.tag != "Path":
            return False
        data = ty.data
        name = data[0] if isinstance(data, tuple) and data else data
        return name == "String"

    def _emit_puts_value(self, buf_reg: int, span: Optional[Span]) -> None:
        """
        What: Emit PUTS(buf, len) for a RUNTIME String whose address is in
              `buf_reg` -- len is read from the String's own length prefix.
        Why:  Byte-for-byte mirror of codegen/lower.ub `emit_puts_value`. A String
              is [u32 len][utf-8 bytes][NUL] (ConstEmitter layout; the PUTS microop
              expansion adds 4 to reach the content). Only the LOW TWO bytes of the
              u32 prefix are read (byte0 | byte1<<8), exactly as .ub does -- a
              deliberate 64KiB cap, not an oversight; matching it is what keeps
              canon and stage2 emitting identical bytes.
        How:  Two byte-width loads rather than one 8-byte load: a String shorter
              than 4 bytes has fewer than 8 bytes of allocation, so a quadword read
              at `buf` would over-read past the object.
        """
        len_reg = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction(
            Opcode.LOAD_BYTE_MEM, (len_reg, buf_reg), span))
        b1addr = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction(
            Opcode.ADD_IMM, (b1addr, buf_reg, 1), span))
        b1 = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction(
            Opcode.LOAD_BYTE_MEM, (b1, b1addr), span))
        self.bc_fn.emit(Instruction(Opcode.SHL_IMM, (b1, 8), span))
        self.bc_fn.emit(Instruction(Opcode.OR, (len_reg, len_reg, b1), span))
        self.bc_fn.emit(Instruction(
            Opcode.EPUTS if self.emit_stderr else Opcode.PUTS,
            (buf_reg, len_reg), span))

    def _is_signed_int_local(self, local: LocalId) -> bool:
        """What: True iff `local` is a SIGNED integer (Int variant, not UInt)."""
        body = self.mir_fn.body
        if body is None or local >= len(body.locals):
            return False
        ty = body.locals[local].ty
        return ty is not None and ty.tag == "Int"

    def _emit_signed_print_prep(self, val_reg: int, local: LocalId,
                                span: Optional[Span]) -> int:
        """
        What: b13 -- prepare the register PRINT will emit so a SIGNED negative value
              renders as `-` + magnitude. For an UNSIGNED arg (or a non-int) returns
              `val_reg` unchanged, so a large u64 with the high bit set still prints
              as its true positive value (PRINT is an unsigned int->decimal).
        How:  Work on a COPY (never clobber the source local), then test the 64-bit
              sign via SAR 63 (0 if >=0, -1 if <0). When negative, PUTS("-") and NEG
              the copy to its magnitude; when non-negative the JZ skips both. Signed
              iN values already arrive sign-extended (MIR-level width normalization),
              so the 64-bit sign test + NEG magnitude are exact for i8..i64. Two's
              complement makes iN::MIN correct too: NEG(MIN)==MIN and its unsigned
              reading is exactly |MIN|.
        """
        if not self._is_signed_int_local(local):
            return val_reg
        work = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction.mov(work, val_reg, span))
        sign = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction.mov(sign, work, span))
        self.bc_fn.emit(Instruction(Opcode.SAR_IMM, (sign, 63), span))
        # Non-negative (sign == 0) -> skip the '-' and the negation.
        jz_idx = self.bc_fn.emit(Instruction.jump_if_zero(sign, 0, span))
        self._emit_puts_str("-", span)
        self.bc_fn.emit(Instruction.unary_op(Opcode.NEG, work, work, span))
        self.bc_fn.patch_jump_target(jz_idx, self.bc_fn.instruction_count())
        return work

    def _try_lower_print_multi(
            self, is_println: bool,
            arg_operands: List[Operand],
            destination: Optional[Place],
            target_bb: Optional[BasicBlockId],
            span: Optional[Span]) -> bool:
        """
        What: Phase 2b -- lower `println!("{} {}", a, b, ...)` with N >= 2 holes and
              N matching args, to PUTS(chunk0) + render(a) + PUTS(chunk1) + render(b)
              ... + PUTS(chunkN [+ newline]). Returns True iff handled; False defers
              to the noop exactly as the other phases do.
        Why:  The single-hole path (Phase 2) returned False for every multi-hole
              format, and the fall-through is a NOOP, so a two-argument format macro
              in the compiler's own source printed NOTHING in canon while lower.ub
              rendered it correctly in stage2. Same divergence class the Phase 2
              docstring records, and the reason compiler diagnostics were capped at
              one interpolated value (blocking spans).

              Blast radius is identical to Phase 2 and worth restating: lower.py
              compiles the COMPILER, so this changes canon.elf's own diagnostics
              only. Corpus programs are compiled BY canon/stage2 and already took
              lower.ub's `fmt_render` path, which handles N holes -- emitted
              user-program behaviour is untouched.

              Each arg must be an integer (PRINT) or a String (PUTS of its bytes),
              the same admissibility rule Phase 2 uses; anything else defers, so no
              partial or wrong render can be emitted.
        """
        arg0 = arg_operands[0]
        if arg0.tag != "Copy" and arg0.tag != "Move":
            return False
        if getattr(arg0.data, "projection", None):
            return False
        fmt = self._trace_str_literal(arg0.data.local)
        if fmt is None:
            return False
        value_args = arg_operands[1:]
        chunks = self._split_fmt_n(fmt, len(value_args))
        if chunks is None:
            return False
        # What: Admit ALL args before emitting ANY instruction.
        # Why:  A half-emitted print is worse than a deferred one -- bailing midway
        #       would leave PUTS instructions for a call that then falls through to
        #       the noop path and prints a truncated line.
        kinds = []
        for a in value_args:
            if a.tag != "Copy" and a.tag != "Move":
                return False
            if getattr(a.data, "projection", None):
                return False
            is_int = self._is_int_local(a.data.local)
            is_str = (not is_int) and self._is_string_local(a.data.local)
            if not is_int and not is_str:
                return False
            kinds.append(is_str)
        for i, a in enumerate(value_args):
            if chunks[i]:
                self._emit_puts_str(chunks[i], span)
            val_reg = self._lower_operand(a, span)
            if kinds[i]:
                self._emit_puts_value(val_reg, span)
            else:
                print_reg = self._emit_signed_print_prep(val_reg, a.data.local, span)
                self.bc_fn.emit(Instruction(
                    Opcode.EPRINT if self.emit_stderr else Opcode.PRINT,
                    (print_reg,), span))
        tail = chunks[-1] + "\n" if is_println else chunks[-1]
        if tail:
            self._emit_puts_str(tail, span)
        if destination is not None:
            dest_reg = self._reg_for_local(destination.local)
            unit_id = self.module.add_const(
                ConstEntry(ConstKind.UNIT, None, "()"))
            self.bc_fn.emit(Instruction.load_const(dest_reg, unit_id, span))
        if target_bb is not None:
            idx = self.bc_fn.emit(Instruction.jump(0, span))
            self.pending_jumps.append((idx, target_bb))
        return True

    @staticmethod
    def _split_fmt_n(fmt: str, holes: int) -> Optional[List[str]]:
        """
        What: Split a format string at EVERY `{}` hole into `holes + 1` literal
              chunks, or None if the hole count does not match `holes` or any
              chunk carries a stray brace (`{{`/`}}` escapes stay deferred).
        Why:  The N-hole generalisation of _split_fmt_once. Kept separate rather
              than replacing it, so the long-standing single-hole path keeps its
              exact behaviour and this cannot perturb it.
        """
        chunks = fmt.split("{}")
        if len(chunks) != holes + 1:
            return None
        for c in chunks:
            if "{" in c or "}" in c:
                return None
        return chunks

    @staticmethod
    def _split_fmt_once(fmt: str) -> Optional[Tuple[str, str]]:
        """
        What: Split a format string at its SINGLE `{}` hole into (prefix, suffix),
              or None if there is no `{}` or the prefix/suffix carry any further
              brace (a second hole or `{{`/`}}` escape -- deferred).
        """
        i = fmt.find("{}")
        if i < 0:
            return None
        prefix, suffix = fmt[:i], fmt[i + 2:]
        if "{" in prefix or "}" in prefix or "{" in suffix or "}" in suffix:
            return None
        return (prefix, suffix)

    def _emit_puts_str(self, s: str, span: Optional[Span]) -> None:
        """
        What: Emit PUTS(buf, len) for a compile-time string `s` -> write(1, s).
        Why:  buf loads the .rodata ADDRESS of a STRING const (which points at the
              4-byte length prefix; the PUTS microop expansion adds 4 to reach the
              content); len is the UTF-8 byte length as an immediate.
        """
        byte_len = len(s.encode("utf-8"))
        str_id = self.module.add_const(ConstEntry(ConstKind.STRING, s, "str"))
        buf_reg = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction.load_const(buf_reg, str_id, span))
        len_id = self.module.add_const(ConstEntry(ConstKind.INT, byte_len, "i64"))
        len_reg = self._alloc_temp_reg()
        self.bc_fn.emit(Instruction.load_const(len_reg, len_id, span))
        self.bc_fn.emit(Instruction(
            Opcode.EPUTS if self.emit_stderr else Opcode.PUTS,
            (buf_reg, len_reg), span))

    def _trace_str_literal(self, local: LocalId) -> Optional[str]:
        """
        What: Return the string value assigned to `local` by a
              `local = Use(Constant(Scalar(str, str-ty)))` statement, or None.
        Why:  Codegen sees a println! arg as Copy(temp); the string literal lives
              in a prior single-assignment temp. Scan the body to recover it.
        """
        body = self.mir_fn.body
        if body is None:
            return None
        for bb in body.basic_blocks:
            for stmt in bb.statements:
                if stmt.tag != "Assign":
                    continue
                dst_place, rvalue = stmt.data
                if dst_place.local != local or dst_place.projection:
                    continue
                if rvalue.tag != "Use":
                    continue
                operand = rvalue.data
                if operand.tag != "Constant":
                    continue
                c = operand.data
                if c.tag != "Scalar":
                    continue
                val, ty = c.data
                if isinstance(val, str) and self._is_str_ty(ty):
                    return val
        return None

    @staticmethod
    def _is_str_ty(ty: Any) -> bool:
        """What: True for `Str` or `&Str` (the type of a string literal)."""
        if ty is None:
            return False
        if ty.tag == "Str":
            return True
        if ty.tag == "Ref":
            inner = ty.data[1]
            return inner is not None and inner.tag == "Str"
        return False

    def _lower_assert(self, cond_operand: Operand, expected: bool,
                      target_bb: BasicBlockId, msg: str,
                      span: Optional[Span]) -> None:
        """
        What: Lower Assert terminator to conditional trap + jump.
        Why:  If the condition doesn't match expected, panic with message.
              Otherwise, jump to the target block.
        """
        cond_reg = self._lower_operand(cond_operand, span)
        msg_id = self.module.add_const(
            ConstEntry(ConstKind.STRING, msg or "assertion failed", "str"))

        if expected:
            # What: Expected true -> trap if zero.
            idx = self.bc_fn.emit(
                Instruction.jump_if_nonzero(cond_reg, 0, span))
            self.bc_fn.emit(Instruction.trap(msg_id, span))
            # What: Patch the jnz to skip the trap.
            skip_target = self.bc_fn.instruction_count()
            self.bc_fn.patch_jump_target(idx, skip_target)
        else:
            # What: Expected false -> trap if nonzero.
            idx = self.bc_fn.emit(
                Instruction.jump_if_zero(cond_reg, 0, span))
            self.bc_fn.emit(Instruction.trap(msg_id, span))
            skip_target = self.bc_fn.instruction_count()
            self.bc_fn.patch_jump_target(idx, skip_target)

        # What: Jump to continuation.
        jump_idx = self.bc_fn.emit(Instruction.jump(0, span))
        self.pending_jumps.append((jump_idx, target_bb))

    # -----------------------------------------------------------------
    # Rvalue Lowering
    # -----------------------------------------------------------------

    def _lower_rvalue(self, rvalue: Rvalue, span: Optional[Span]) -> int:
        """
        What: Lower a MIR Rvalue to bytecode, returning the register holding
              the result.
        Why:  Each rvalue variant has a specific emission pattern.
        """
        if rvalue.tag == "Use":
            return self._lower_operand(rvalue.data, span)

        if rvalue.tag == "BinaryOp":
            return self._lower_binary_op(rvalue.data, span)

        if rvalue.tag == "UnaryOp":
            return self._lower_unary_op(rvalue.data, span)

        if rvalue.tag == "Ref":
            return self._lower_ref(rvalue.data, span)

        if rvalue.tag == "AddressOf":
            return self._lower_address_of(rvalue.data, span)

        if rvalue.tag == "Cast":
            return self._lower_cast(rvalue.data, span)

        if rvalue.tag == "Aggregate":
            return self._lower_aggregate(rvalue.data, span)

        if rvalue.tag == "Discriminant":
            return self._lower_discriminant(rvalue.data, span)

        if rvalue.tag == "Repeat":
            return self._lower_repeat(rvalue.data, span)

        if rvalue.tag == "Len":
            return self._lower_len(rvalue.data, span)

        # What: Unknown rvalue -- return a zero register as fallback.
        return self._alloc_temp_reg()

    def _operand_ty(self, operand) -> Optional[Any]:
        """
        What: Resolve the MIR Ty of an Operand (Copy/Move/Constant), or None.
        Why:  Class B1 — _lower_binary_op/_lower_unary_op need operand type to
              select integer vs float opcode tables. The dead _FLOAT_BINOP_TO_OPCODE
              and _FLOAT_UNOP_TO_OPCODE tables (defined above) were never consulted
              because the lowering ignored operand type entirely, miscompiling
              every float arithmetic op to its integer ADD/SUB/MUL/DIV form.
        """
        body = self.mir_fn.body
        if operand.tag == "Copy" or operand.tag == "Move":
            place = operand.data
            if body is not None and place.local < len(body.locals):
                return body.locals[place.local].ty
            return None
        if operand.tag == "Constant":
            const = operand.data
            if const.tag == "Scalar":
                # What: Const::Scalar carries (val, ty).
                return const.data[1]
            if const.tag == "ZeroSized":
                return const.data
            if const.tag == "ExternStatic":
                return const.data[1]
            if const.tag == "Aggregate":
                return const.data[1]
        return None

    def _is_float_ty(self, ty) -> bool:
        """What: True iff ty is a MIR Float type (f32/f64)."""
        return ty is not None and ty.tag == "Float"

    def _c2_scalar_int_imm(self, operand) -> Optional[int]:
        """
        What: Optimizer C2 -- if `operand` is a scalar INTEGER constant whose value
              fits a sign-extended imm32, return that signed i64 value; else None.
        Why:  x86 `81 /ext id` sign-extends imm32 to 64 bits, so the imm-form ALU op
              is exact ONLY when the constant equals that sign-extension. Reinterpret
              the u128 Scalar value's low 64 bits as signed (== lower.ub `v as i64`)
              and accept only [-2^31, 2^31-1]. A value like 0xFFFFFFFF (+4294967295)
              is REJECTED here, so it keeps the Load + reg-form (identical to .ub).
        """
        if operand.tag != "Constant":
            return None
        const = operand.data
        if const.tag != "Scalar":
            return None
        val, ty = const.data
        if ty is None or ty.tag not in ("Int", "UInt"):
            return None
        if not isinstance(val, int):
            return None
        # What: Reinterpret low 64 bits as signed i64 (matches .ub `v as i64`).
        v = val & 0xFFFFFFFFFFFFFFFF
        if v >= (1 << 63):
            v -= (1 << 64)
        if -2147483648 <= v <= 2147483647:
            return v
        return None

    def _is_unsigned_int_ty(self, ty) -> bool:
        """
        What: True iff ty is a MIR UInt type (u8/u16/u32/u64/usize). BUG 0.1.
        Why:  Div/Rem on unsigned operands must lower to the UNSIGNED div opcode
              (xor rdx,rdx + DIV /6), not signed idiv -- idiv mis-divides
              high-bit-set unsigned values (e.g. u64::MAX / 3).
        """
        return ty is not None and ty.tag == "UInt"

    def _lower_binary_op(self, data: Tuple, span: Optional[Span]) -> int:
        """What: Lower BinaryOp to a binary opcode instruction."""
        op, lhs_operand, rhs_operand = data

        # What: Optimizer C2 -- immediate-form ALU (mirrors lower.ub). When the RHS is
        #       a scalar integer constant fitting a sign-extended imm32, emit the
        #       imm-form opcode (ADD_IMM/SUB_IMM/AND_IMM/OR_IMM/XOR_IMM, operands
        #       (dest, lhs, imm)) instead of Load(const)+reg-form op -- dropping the
        #       constant materialization (up to a 10-byte movabs) at every loop-counter
        #       / bitmask site. rhs is NOT lowered on this path. See ADD_IMM docs.
        c2_opcode = _C2_BINOP_TO_IMM_OPCODE.get(op)
        if c2_opcode is not None:
            imm = self._c2_scalar_int_imm(rhs_operand)
            if imm is not None:
                lhs_reg = self._lower_operand(lhs_operand, span)
                dest_reg = self._alloc_temp_reg()
                self.bc_fn.emit(
                    Instruction(c2_opcode, (dest_reg, lhs_reg, imm), span))
                return dest_reg

        lhs_reg = self._lower_operand(lhs_operand, span)
        rhs_reg = self._lower_operand(rhs_operand, span)
        dest_reg = self._alloc_temp_reg()

        # What: Choose integer or float opcode based on operand type.
        # Why:  Class B1 — float arithmetic was being miscompiled to integer
        #       opcodes because lowering never inspected operand type.
        lhs_ty = self._operand_ty(lhs_operand)
        rhs_ty = self._operand_ty(rhs_operand)
        is_float = self._is_float_ty(lhs_ty) or self._is_float_ty(rhs_ty)

        if is_float:
            opcode = _FLOAT_BINOP_TO_OPCODE.get(op)
            if opcode is None:
                opcode = _BINOP_TO_OPCODE.get(op, Opcode.ADD)
        else:
            opcode = _BINOP_TO_OPCODE.get(op, Opcode.ADD)
            # What: BUG 0.1 -- unsigned Div/Rem must use the UNSIGNED div opcode.
            # Why:  Default idiv mis-divides unsigned operands with the high bit
            #       set. Operand signedness is known here from the MIR Ty.
            is_unsigned = (self._is_unsigned_int_ty(lhs_ty)
                           or self._is_unsigned_int_ty(rhs_ty))
            if is_unsigned:
                if opcode == Opcode.DIV:
                    opcode = Opcode.UDIV
                elif opcode == Opcode.MOD:
                    opcode = Opcode.UMOD
                # What: BUG A2 -- unsigned ordering compares must emit ja/jae/jb/
                #       jbe, not the signed jg/jge/jl/jle (wrong for high-bit-set
                #       u64/usize, e.g. u64::MAX > 1 returned 0).
                elif opcode == Opcode.GT:
                    opcode = Opcode.UGT
                elif opcode == Opcode.LT:
                    opcode = Opcode.ULT
                elif opcode == Opcode.GE:
                    opcode = Opcode.UGE
                elif opcode == Opcode.LE:
                    opcode = Opcode.ULE
            else:
                # What: Integer-width truncation -- a SIGNED right shift is ARITHMETIC
                #   (SAR), preserving the sign ((-8) >> 1 == -4), NOT logical SHR. This
                #   also realizes the `SHL N ; SAR N` sign-extend the MIR-level
                #   normalization emits for a signed iN result. Unsigned Shr stays SHR.
                if opcode == Opcode.SHR:
                    opcode = Opcode.SAR

        self.bc_fn.emit(
            Instruction.binary_op(opcode, dest_reg, lhs_reg, rhs_reg, span))
        return dest_reg

    def _lower_unary_op(self, data: Tuple, span: Optional[Span]) -> int:
        """What: Lower UnaryOp to a unary opcode instruction."""
        op, operand = data
        src_reg = self._lower_operand(operand, span)
        dest_reg = self._alloc_temp_reg()

        # What: Choose integer or float opcode based on operand type. Class B1.
        operand_ty = self._operand_ty(operand)
        if self._is_float_ty(operand_ty):
            opcode = _FLOAT_UNOP_TO_OPCODE.get(op, _UNOP_TO_OPCODE.get(op, Opcode.NEG))
        else:
            opcode = _UNOP_TO_OPCODE.get(op, Opcode.NEG)
            # What: BUG 0.2 -- `!int` is a full bitwise complement (~x), not the
            #       boolean bit-0 toggle. `!bool` keeps Opcode.NOT (XOR 1); the
            #       self-compiler relies on bool `!` everywhere. Only switch to
            #       BIT_NOT when the operand is KNOWN to be an integer type.
            if (op == UnOp.NOT and operand_ty is not None
                    and operand_ty.tag in ("Int", "UInt")):
                opcode = Opcode.BIT_NOT

        self.bc_fn.emit(
            Instruction.unary_op(opcode, dest_reg, src_reg, span))

        # What: Narrow-width `!` correction (2026-09-25). BitNotR is a full
        #       64-bit NOT (x86 has no narrower NOT), but u8/u16/u32 semantics
        #       only own the low bits -- every upper cell bit flips and
        #       corrupts widening uses. Mask the complement back to the
        #       declared width. This fuses the in-tree workaround
        #       (`x ^ 0xFFFFFFFFu32`) INTO the semantics so the pattern is no
        #       longer load-bearing. NOTE: AND_IMM is NOT usable for
        #       0xFFFFFFFF+ -- x86 imm32 sign-extends, which turns the mask
        #       into all-ones (an identity AND). Register-form AND with a
        #       materialized pool const is the only exact route (mirrors
        #       _c2_scalar_int_imm's documented rejection rule). Mirrors
        #       lower.ub's collect_uint_width_masks / operand_uint_mask.
        if opcode == Opcode.BIT_NOT and operand_ty is not None \
                and operand_ty.tag == "UInt":
            width = _uint_width(operand_ty)
            if width < 64:
                imm_mask = (1 << width) - 1
                mask_entry = ConstEntry(ConstKind.INT, imm_mask, "u64")
                const_id = self.module.add_const(mask_entry)
                mask_reg = self._alloc_temp_reg()
                self.bc_fn.emit(Instruction.load_const(mask_reg, const_id, span))
                self.bc_fn.emit(Instruction.binary_op(
                    Opcode.AND, dest_reg, dest_reg, mask_reg, span))
        return dest_reg

    def _lower_ref(self, data: Tuple, span: Optional[Span]) -> int:
        """
        What: Lower Ref (create reference) to address-of.
        Why:  Pass 2.24q3 fix -- previously called _reg_for_place which LOADS
              the value at field projections. For &/&mut, we must produce the
              ADDRESS of the place, not its value. Without this fix,
              std::mem::replace(&mut self.buckets, new_vec) receives the Vec
              pointer (a data value) instead of the address of the field slot,
              causing a segfault when replace writes through it.
              Pass 2.24q39 -- for IMMUTABLE refs, pass is_mut=False so that
              _addr_of_place can use LOAD_FIELD (value) instead of LEA_FIELD
              (slot address) for the final field projection preceded by Deref.
        """
        _region, _mutability, place = data
        from ..mir.mir import Mutability
        is_mut = (_mutability == Mutability.MUT)
        return self._addr_of_place(place, span, is_mut=is_mut)

    def _lower_address_of(self, data: Tuple, span: Optional[Span]) -> int:
        """
        What: Lower AddressOf (raw pointer) to address-of.
        Why:  Pass 2.24q3 -- same fix as _lower_ref; raw pointers to fields
              must also compute the field address, not load the field value.
        """
        _mutability, place = data
        return self._addr_of_place(place, span)

    def _addr_of_place(self, place, span=None, is_mut=True) -> int:
        """
        What: Compute the ADDRESS of a place (local + projections).
        Why:  Pass 2.24q3 -- Ref and AddressOf must produce the memory address
              where the place lives, NOT the value stored there. For simple
              places (no projections), the register holding the local IS the
              address (identity semantics in bytecode). For projected places
              (field access), we must emit LEA_FIELD to compute
              base + field_idx * 8 rather than LOAD_MEM which loads the value.
              This fixes the &mut self.field bug: HashMap::grow's call to
              std::mem::replace(&mut self.buckets, ...) was passing the Vec
              pointer value instead of the address of the buckets field slot.
        """
        base_reg = self._reg_for_local(place.local)

        if not place.projection:
            # What: No projection -- the register IS the address.
            # Why:  For locals, the register holds the heap pointer to the
            #       aggregate (for structs) or is the value itself (for scalars).
            #       Taking &local means "address of this slot" which in the
            #       bytecode VM is the register value (identity semantics).
            return base_reg

        # What: Walk projections, computing address instead of loading value.
        # Why:  Each Field projection adds an offset; Deref follows a pointer.
        #       The key difference from _reg_for_place: Field projections emit
        #       LEA_FIELD (address computation) instead of LOAD_MEM (value load).
        current_reg = base_reg
        after_downcast = False
        for i, proj in enumerate(place.projection):
            is_last = (i == len(place.projection) - 1)
            dest = self._alloc_temp_reg()

            if proj.tag == "Field":
                idx, _ty = proj.data
                if after_downcast:
                    idx = idx + 1
                    after_downcast = False
                if is_last:
                    # What: Last Field projection. Opcode depends on whether the field
                    #       stores an INLINE SCALAR or a HEAP POINTER:
                    #         - scalar field (Int/UInt/Float/Bool/Char): the slot holds
                    #           the value INLINE, so &field is the slot ADDRESS ->
                    #           LEA_FIELD (base + idx*8); the deref reads through it.
                    #           Without this `&p.y; *r` yielded the VALUE 7 as the
                    #           address and *7 SIGSEGV'd.
                    #         - aggregate/pointer field (Path/Vec/Str/Ref/...): the slot
                    #           already holds a HEAP POINTER, so &field must yield that
                    #           pointer VALUE -> LOAD_FIELD. (q92/R32: the parser's
                    #           `&token.kind` -> `match kind` single-deref relies on this;
                    #           LEA_FIELD there gave self+offset and the tag read hit the
                    #           SLOT not the enum -> V1 parser-stage heap-OOM.)
                    field_is_scalar = (
                        _ty is not None
                        and _ty.tag in ("Int", "UInt", "Float", "Bool", "Char"))
                    if field_is_scalar:
                        self.bc_fn.emit(
                            Instruction.lea_field(dest, current_reg, idx, span))
                    else:
                        self.bc_fn.emit(
                            Instruction.load_field(dest, current_reg, idx, span))
                else:
                    # What: Intermediate field -- must load value to follow pointer chain.
                    # Why:  e.g., &mut self.inner.field -- we load self.inner (a pointer)
                    #       then LEA the field within it.
                    self.bc_fn.emit(
                        Instruction.load_field(dest, current_reg, idx, span))
            elif proj.tag == "Index":
                # What: Dynamic indexing -- use VEC_GET or VEC_GET_BYTE.
                # Why:  &mut vec[i] needs the address of element i. For pointer-stored
                #       Vecs, VEC_GET returns the heap pointer to the element struct,
                #       which IS the address. elem_size distinguishes byte arrays
                #       (stride 1) from word arrays (stride 8). (Bug A.2 -- Pass 2.24q5)
                idx_local, elem_size, trusted = proj.data
                idx_reg = self._reg_for_local(idx_local)
                if elem_size == 1:
                    self.bc_fn.emit(
                        Instruction.vec_get_byte(dest, current_reg, idx_reg, span, trusted))
                else:
                    self.bc_fn.emit(
                        Instruction.vec_get(dest, current_reg, idx_reg, span, trusted))
            elif proj.tag == "Subslice":
                # What: Range sub-slice -- emit STR_SLICE(dest, str, lo, hi).
                # Why:  Pass 2.24q11 — PlaceElem.subslice carries lo/hi locals
                #       for range-indexed string slicing. Must NOT use VEC_GET
                #       which would treat the range aggregate as a scalar index.
                lo_local, hi_local = proj.data
                lo_reg = self._reg_for_local(lo_local)
                hi_reg = self._reg_for_local(hi_local)
                self.bc_fn.emit(
                    Instruction.str_slice(dest, current_reg, lo_reg, hi_reg, span))
            elif proj.tag == "Deref":
                # What: Deref in address context -- follow the pointer.
                # Why:  &mut (*ptr).field -- deref gets the pointed-to aggregate,
                #       then we can LEA the field within it.
                self.bc_fn.emit(Instruction.mov(dest, current_reg, span))
            elif proj.tag == "Downcast":
                self.bc_fn.emit(Instruction.mov(dest, current_reg, span))
                after_downcast = True

            current_reg = dest

        return current_reg

    def _norm_width_of_ty(self, ty) -> int:
        """
        What: Integer-width-truncation. Return the normalization width (8/16/32) for a
              SUB-64-bit integer Ty, or 0 for "no normalization" (i64/u64/usize/isize/
              i128/u128/non-integer).
        Why:  UBELoER holds every integer 64-bit in a register and never truncates to
              the DECLARED width. A narrowing cast / sub-64 Add/Sub/Mul/Shl result must
              wrap to its declared width so overflow behaves like the source type.
        """
        if ty is None:
            return 0
        if ty.tag == "Int":
            name = ty.data.name if hasattr(ty.data, "name") else str(ty.data)
            if name == "I8":
                return 8
            if name == "I16":
                return 16
            if name == "I32":
                return 32
            return 0
        if ty.tag == "UInt":
            name = ty.data.name if hasattr(ty.data, "name") else str(ty.data)
            if name == "U8":
                return 8
            if name == "U16":
                return 16
            if name == "U32":
                return 32
            return 0
        return 0

    def _ty_is_signed_int(self, ty) -> bool:
        """What: True iff ty is a SIGNED integer (Int variant). Drives SHL/SAR vs AND."""
        return ty is not None and ty.tag == "Int"

    def _emit_normalize_width(self, reg: int, width: int, is_signed: bool,
                              span: Optional[Span]) -> None:
        """
        What: Normalize the value in `reg` IN PLACE to a sub-64-bit integer's declared
              width so overflow WRAPS like the source type.
        Why:    - UNSIGNED uN: AND reg, ((1<<N)-1)   (zero the high 64-N bits).
                - SIGNED   iN: SHL reg, (64-N); SAR reg, (64-N)  (arithmetic shift --
                  BOTH truncates AND sign-extends, preserving a negative wrap).
              width 0 / >=64 is a no-op; for an in-range value the op is a no-op too, so
              correct programs stay UNCHANGED. The mask/count immediate is staged into a
              scratch register via an INT const + LOAD, the same shape as switch-int.
        """
        if width == 0 or width >= 64:
            return
        if is_signed:
            # Optimizer o1a: the count (64-N) is a COMPILE-TIME CONSTANT, so emit the
            #   immediate-count shift opcodes (SHL_IMM/SAR_IMM, operands[1]=literal),
            #   NOT the CL-staged Load+SHL/SAR. They lower to `shl r,imm8`/`sar r,imm8`
            #   (one in-place microop each), collapsing ~9 instrs to 2 with ZERO
            #   semantic change (a 64-bit shift masks its count to 6 bits). No const
            #   table entry -- the literal count rides operands[1] directly.
            sh = 64 - width
            self.bc_fn.emit(Instruction(Opcode.SHL_IMM, (reg, sh), span))
            self.bc_fn.emit(Instruction(Opcode.SAR_IMM, (reg, sh), span))
        else:
            mask = (1 << width) - 1
            mask_id = self.module.add_const(ConstEntry(ConstKind.INT, mask, "i64"))
            mask_reg = self._alloc_temp_reg()
            self.bc_fn.emit(Instruction.load_const(mask_reg, mask_id, span))
            self.bc_fn.emit(
                Instruction.binary_op(Opcode.AND, reg, reg, mask_reg, span))

    def _normalize_reg_to_ty(self, reg: int, ty, span: Optional[Span]) -> None:
        """What: Normalize `reg` to a Ty's declared sub-64-bit integer width (cast path)."""
        width = self._norm_width_of_ty(ty)
        if width == 0:
            return
        self._emit_normalize_width(reg, width, self._ty_is_signed_int(ty), span)

    def _lower_cast(self, data: Tuple, span: Optional[Span]) -> int:
        """What: Lower Cast. Float<->int casts (R149) emit an SSE conversion opcode
        (mapped to CVTSI2SD / CVTTSD2SI + the MOVQ bridge); all other casts are a MOV."""
        kind, operand, target_ty = data
        src_reg = self._lower_operand(operand, span)
        dest_reg = self._alloc_temp_reg()
        if kind == CastKind.FLOAT_TO_INT:
            self.bc_fn.emit(Instruction(Opcode.FCVT_F2I, (dest_reg, src_reg), span))
        elif kind == CastKind.INT_TO_FLOAT:
            self.bc_fn.emit(Instruction(Opcode.FCVT_I2F, (dest_reg, src_reg), span))
        else:
            self.bc_fn.emit(Instruction.mov(dest_reg, src_reg, span))
        # PART (a) -- NARROWING-cast width normalization. When the TARGET int type is
        #   sub-64-bit (u8/u16/u32, i8/i16/i32) the casted value is truncated to that
        #   width (`1000 as u8` -> 232). Widening / i64/u64/usize / float targets = no-op.
        self._normalize_reg_to_ty(dest_reg, target_ty, span)
        return dest_reg

    def _lower_aggregate(self, data: Tuple, span: Optional[Span]) -> int:
        """What: Lower Aggregate (struct/tuple/array construction)."""
        kind, _name, operands = data
        dest_reg = self._alloc_temp_reg()
        field_count = len(operands)

        # What: Allocate space for the aggregate.
        self.bc_fn.emit(Instruction.alloc(dest_reg, field_count, span))

        # What: Store each field.
        for i, field_operand in enumerate(operands):
            field_reg = self._lower_operand(field_operand, span)
            self.bc_fn.emit(
                Instruction.store_field(dest_reg, i, field_reg, span))

        return dest_reg

    def _lower_discriminant(self, place: Place,
                            span: Optional[Span]) -> int:
        """What: Lower Discriminant (read enum tag) to a field load.
        Why:  Pass 2.24q22 attempted Ref-type-aware double-deref but that broke
              HashMap because HashMap's Vec<Option<(K,V)>> stores Options INLINE
              (16-byte slot of {tag, payload}), while Token.kind stores TokenKind
              as a BOXED POINTER (8-byte field of pointer). Both produce a
              Ref-typed local at the match scrutinee, but their pointee layouts
              differ. Single-load is correct for inline storage; double is
              needed for boxed.

              Without representation info in MIR's type layer, codegen can't
              tell them apart. Returning to single-load (correct for HashMap +
              `?` op + direct enum locals). Lexer's `match &tok.kind` remains
              broken; worked around at source level until enum representation
              is unified (tracked under q23+).
        """
        base_reg = self._reg_for_place(place)
        dest_reg = self._alloc_temp_reg()
        # What: Discriminant is stored at field index 0 by convention.
        self.bc_fn.emit(
            Instruction.load_field(dest_reg, base_reg, 0, span))
        return dest_reg

    def _lower_repeat(self, data: Tuple, span: Optional[Span]) -> int:
        """What: Lower Repeat [expr; N] to alloc + loop fill."""
        operand, count = data
        src_reg = self._lower_operand(operand, span)
        dest_reg = self._alloc_temp_reg()

        self.bc_fn.emit(Instruction.alloc(dest_reg, count, span))

        # What: Unroll small repeats (count <= 8); emit loop otherwise.
        if count <= 8:
            for i in range(count):
                self.bc_fn.emit(
                    Instruction.store_field(dest_reg, i, src_reg, span))
        else:
            # What: Emit a counted loop.
            counter_reg = self._alloc_temp_reg()
            limit_reg = self._alloc_temp_reg()
            cmp_reg = self._alloc_temp_reg()

            zero_id = self.module.add_const(
                ConstEntry(ConstKind.INT, 0, "i32"))
            count_id = self.module.add_const(
                ConstEntry(ConstKind.INT, count, "i32"))
            one_id = self.module.add_const(
                ConstEntry(ConstKind.INT, 1, "i32"))
            one_reg = self._alloc_temp_reg()

            self.bc_fn.emit(
                Instruction.load_const(counter_reg, zero_id, span))
            self.bc_fn.emit(
                Instruction.load_const(limit_reg, count_id, span))
            self.bc_fn.emit(
                Instruction.load_const(one_reg, one_id, span))

            loop_top = self.bc_fn.instruction_count()
            self.bc_fn.emit(Instruction.binary_op(
                Opcode.LT, cmp_reg, counter_reg, limit_reg, span))
            exit_idx = self.bc_fn.emit(
                Instruction.jump_if_zero(cmp_reg, 0, span))

            # What: Class B2 — write to slot `counter_reg`, not hardcoded 0.
            # Why:  Previously `store_field(dest, 0, src)` clobbered slot 0 every
            #       iteration and left slots 1..N-1 uninitialized. VEC_SET indexes
            #       by counter so each slot receives `src_reg`.
            self.bc_fn.emit(
                Instruction.vec_set(dest_reg, counter_reg, src_reg, span))
            self.bc_fn.emit(Instruction.binary_op(
                Opcode.ADD, counter_reg, counter_reg, one_reg, span))
            self.bc_fn.emit(Instruction.jump(loop_top, span))

            exit_offset = self.bc_fn.instruction_count()
            self.bc_fn.patch_jump_target(exit_idx, exit_offset)

        return dest_reg

    def _lower_len(self, place: Place, span: Optional[Span]) -> int:
        """
        What: Lower Len (array/slice/Vec/Str length) to a dedicated len opcode.
        Why:  Class B4 — prior version emitted load_field(dest, base, -1) which
              indexed a non-existent slot 8 bytes below the base pointer (reads
              garbage). The Vec runtime stores length at a real field and exposes
              VEC_LEN; Str exposes STRING_LEN. Dispatch on the underlying place
              type and use the proper opcode so the value isn't junk.
        """
        base_reg = self._reg_for_place(place)
        dest_reg = self._alloc_temp_reg()

        # What: Resolve the place type to choose Str vs Vec/Slice/Array path.
        body = self.mir_fn.body
        place_ty = None
        if body is not None and place.local < len(body.locals):
            place_ty = body.locals[place.local].ty
            # What: Peel Ref/RawPtr wrappers — Len("&Vec<T>") is len of the Vec.
            while place_ty is not None and place_ty.tag in ("Ref", "RawPtr"):
                if place_ty.tag == "Ref":
                    place_ty = place_ty.data[1]
                else:
                    place_ty = place_ty.data[0]

        if place_ty is not None and place_ty.tag == "Str":
            self.bc_fn.emit(
                Instruction.string_len(dest_reg, base_reg, span))
        else:
            # What: Default to VEC_LEN for Vec/Slice/Array/Path<Vec,_>.
            #       Runtime VEC_LEN expects a heap-Vec layout.
            self.bc_fn.emit(
                Instruction.vec_len(dest_reg, base_reg, span))
        return dest_reg

    # -----------------------------------------------------------------
    # Operand Lowering
    # -----------------------------------------------------------------

    def _lower_operand(self, operand: Operand,
                       span: Optional[Span]) -> int:
        """
        What: Lower a MIR Operand to a register ID.
        Why:  Copy and Move produce the register of the underlying place.
              Constants are loaded from the const table.
        """
        if operand.tag == "Copy" or operand.tag == "Move":
            return self._reg_for_place(operand.data)

        if operand.tag == "Constant":
            return self._lower_const(operand.data, span)

        # What: Fallback for unrecognized operand.
        return self._alloc_temp_reg()

    def _lower_const(self, const: Const, span: Optional[Span]) -> int:
        """What: Load a MIR Const into a register via the const table."""
        reg = self._alloc_temp_reg()

        if const.tag == "Scalar":
            val, ty = const.data
            entry = self._mir_const_to_entry(val, ty)
            const_id = self.module.add_const(entry)
            self.bc_fn.emit(Instruction.load_const(reg, const_id, span))

        elif const.tag == "ZeroSized":
            # What: Unit/empty struct -- load 0.
            const_id = self.module.add_const(
                ConstEntry(ConstKind.UNIT, None, "()"))
            self.bc_fn.emit(Instruction.load_const(reg, const_id, span))

        elif const.tag == "Unevaluated":
            # What: Closure Stage 0 -- a fn-as-value in VALUE position reifies to the
            #       fn's real .text code ADDRESS. Register a const tagged "fnaddr"
            #       carrying the fn name and emit LOAD_CONST_REF; the MOM adapter
            #       recognizes the tag, recovers the name, and rewrites that
            #       LOAD_CONST_REF into a LEA_SYM microop (lea reg,[rip+disp32] +
            #       R_X86_64_PC32 reloc against the fn symbol). Was tagged "fn_ref",
            #       which left a plain LOAD_CONST_REF -> the .rodata ADDRESS of the
            #       const (a data address, not the fn) -> a fn-value `f(5)` did
            #       `call *<data-addr>` (the SIGSEGV this stage fixes). Every other
            #       value-position Unevaluated is a Call func_op resolved separately,
            #       so retagging this arm only affects genuine fn-as-value reification.
            const_id = self.module.add_const(
                ConstEntry(ConstKind.STRING, const.data, "fnaddr"))
            self.bc_fn.emit(Instruction.load_const(reg, const_id, span))

        elif const.tag == "ExternStatic":
            # What: Extern static global read -- linker-resolved symbol.
            # Why:  Pass 2.23a4 -- extern statics produce a const table entry
            #       with kind EXTERN_REF. The MOM adapter recognizes this and
            #       emits a LOAD_EXTERN microop, which the encoder translates
            #       to a RIP-relative load with a relocation for the symbol name.
            name, _ty = const.data
            const_id = self.module.add_const(
                ConstEntry(ConstKind.EXTERN_REF, name, "extern_static"))
            self.bc_fn.emit(Instruction.load_const(reg, const_id, span))

        elif const.tag == "Aggregate":
            # What: Compound constant -- alloc + store fields.
            fields, _ty = const.data
            field_count = len(fields)
            self.bc_fn.emit(Instruction.alloc(reg, field_count, span))
            for i, field_const in enumerate(fields):
                field_reg = self._lower_const(field_const, span)
                self.bc_fn.emit(
                    Instruction.store_field(reg, i, field_reg, span))

        return reg

    def _mir_const_to_entry(self, val: Any, ty: Ty) -> ConstEntry:
        """
        What: Convert a MIR scalar value + Ty to a ConstEntry.
        Why:  Each MIR Const carries a value and its type. The codegen needs
              to store this in the bytecode const table with the right kind tag.
        """
        if ty.tag == "Bool":
            return ConstEntry(ConstKind.BOOL, bool(val), "bool")
        if ty.tag == "Int":
            return ConstEntry(ConstKind.INT, int(val) if val is not None else 0,
                              f"i{_int_width(ty)}")
        if ty.tag == "UInt":
            return ConstEntry(ConstKind.INT, int(val) if val is not None else 0,
                              f"u{_uint_width(ty)}")
        if ty.tag == "Float":
            return ConstEntry(ConstKind.FLOAT,
                              float(val) if val is not None else 0.0,
                              f"f{_float_width(ty)}")
        if ty.tag == "Char":
            return ConstEntry(ConstKind.CHAR, val, "char")
        if ty.tag == "Str":
            return ConstEntry(ConstKind.STRING, str(val), "str")
        if ty.tag == "Unit":
            return ConstEntry(ConstKind.UNIT, None, "()")
        # What: Reference types (&str, &[T], etc.) -- unwrap to inner type.
        # Why:  Bug fix: `&str` string literals have type Ref(Region, Str, Immut).
        #       Previously fell through to the INT fallback, producing value=0
        #       instead of the actual string content. This caused all keyword
        #       strings in build_keyword_table to load as 0.
        if ty.tag == "Ref":
            _region, inner_ty, _mutability = ty.data
            if inner_ty.tag == "Str":
                return ConstEntry(ConstKind.STRING, str(val) if val is not None else "", "&str")
            if inner_ty.tag == "Slice":
                return ConstEntry(ConstKind.STRING, str(val) if val is not None else "", "&[T]")
            # What: For other reference types, recurse on the inner type.
            return self._mir_const_to_entry(val, inner_ty)
        # What: Fallback for complex types.
        return ConstEntry(ConstKind.INT, int(val) if isinstance(val, (int, bool)) else 0,
                          str(ty))

    def _find_extern_ref_const(self, name: str) -> int:
        """
        What: Find or create an EXTERN_REF const table entry for a static symbol.
        Why:  Pass 2.24q6 -- STORE_EXTERN instructions need a const_id that points
              to the EXTERN_REF entry for the target symbol. The entry may already
              exist (registered by _register_static_item during crate lowering) or
              we create it on demand for robustness.
        """
        # What: Search existing const table for a matching EXTERN_REF entry.
        for i, entry in enumerate(self.module.consts):
            if entry.kind == ConstKind.EXTERN_REF and entry.value == name:
                return i
        # What: Not found -- register a new EXTERN_REF entry.
        return self.module.add_const(
            ConstEntry(ConstKind.EXTERN_REF, name, "static_mut"))

    # -----------------------------------------------------------------
    # Place / Register Helpers
    # -----------------------------------------------------------------

    def _reg_for_local(self, local_id: LocalId) -> int:
        """What: Get the register allocated for a local."""
        return self.reg_alloc.reg_for(local_id)

    def _reg_for_place(self, place: Place) -> int:
        """
        What: Get the register for a place, handling projections.
        Why:  Simple places (no projections) map directly to the local's
              register. Projected places (field, index, deref) require
              additional load instructions.
        """
        base_reg = self._reg_for_local(place.local)

        if not place.projection:
            return base_reg

        current_reg = base_reg
        after_downcast = False
        for i, proj in enumerate(place.projection):
            is_last = (i == len(place.projection) - 1)
            dest = self._alloc_temp_reg()
            if proj.tag == "Field":
                idx, _ty = proj.data
                # What: After a Downcast, field indices are relative to the
                #       variant's payload fields. In the interpreter's enum
                #       representation [tag, field0, field1, ...], field 0 of
                #       the variant is at list index 1. Offset by 1 to skip
                #       the discriminant tag.
                # Why:  Bug fix for `?` operator: Downcast(0).Field(0) must
                #       read the Ok payload at list[1], not the tag at list[0].
                if after_downcast:
                    idx = idx + 1
                    after_downcast = False
                self.bc_fn.emit(
                    Instruction.load_field(dest, current_reg, idx))
            elif proj.tag == "Index":
                # What: Dynamic array/vec indexing -- use VEC_GET or VEC_GET_BYTE.
                # Why:  Bug fix: previously used load_field which treats the
                #       third operand as a LITERAL field index. For Index
                #       projections, the index comes from a register (variable
                #       at runtime). VEC_GET reads the index from a register.
                #       elem_size=1 for byte arrays emits VEC_GET_BYTE (stride 1,
                #       zero-extending byte load).  (Bug A.2 fix -- Pass 2.24q5)
                idx_local, elem_size, trusted = proj.data
                idx_reg = self._reg_for_local(idx_local)
                if elem_size == 1:
                    self.bc_fn.emit(
                        Instruction.vec_get_byte(dest, current_reg, idx_reg, None, trusted))
                else:
                    self.bc_fn.emit(
                        Instruction.vec_get(dest, current_reg, idx_reg, None, trusted))
            elif proj.tag == "Subslice":
                # What: Range sub-slice -- emit STR_SLICE(dest, str, lo, hi).
                # Why:  Pass 2.24q11 — same as the address-of path above.
                lo_local, hi_local = proj.data
                lo_reg = self._reg_for_local(lo_local)
                hi_reg = self._reg_for_local(hi_local)
                self.bc_fn.emit(
                    Instruction.str_slice(dest, current_reg, lo_reg, hi_reg))
            elif proj.tag == "Deref":
                # What: Pass 2.24q66 -- terminal Deref must emit a real LOAD;
                #       intermediate Deref can stay a MOV (next projection will
                #       operate on the dereferenced aggregate).
                # Pass 2.24q97: skip terminal Deref when the local was assigned
                #       from a Downcast+Field (enum payload extraction). The
                #       Field already loaded the VALUE, not a pointer. Deref
                #       would treat the value as a pointer → SIGSEGV at
                #       si_addr=value (e.g., 0x2a for IntLit(42)).
                if is_last and place.local not in self._enum_payload_locals:
                    self.bc_fn.emit(
                        Instruction.load_field(dest, current_reg, 0))
                else:
                    self.bc_fn.emit(Instruction.mov(dest, current_reg))
            elif proj.tag == "Downcast":
                # What: Downcast is a no-op at register level; the discriminant
                #       has already been checked. But we set after_downcast so
                #       the next Field projection offsets by 1 to skip the tag.
                self.bc_fn.emit(Instruction.mov(dest, current_reg))
                after_downcast = True
            current_reg = dest

        return current_reg

    def _is_byte_pointee(self, local_id: LocalId) -> bool:
        """
        What: Check if a local's type is a pointer/reference to u8.
        Why:  Pass 2.23c2 -- deref-assigns to &mut u8 must use byte-width
              memory stores. This inspects the MIR local's type to determine
              if the pointee is u8 (UInt::U8).
        """
        body = self.mir_fn.body
        if body is None or local_id >= len(body.locals):
            return False
        ty = body.locals[local_id].ty
        # What: Check Ref(region, pointee, mutability) or RawPtr(pointee, mutability).
        if ty.tag == "Ref":
            _region, pointee, _mut = ty.data
            return (pointee.tag == "UInt" and pointee.data == UIntTy.U8)
        elif ty.tag == "RawPtr":
            pointee, _mut = ty.data
            return (pointee.tag == "UInt" and pointee.data == UIntTy.U8)
        return False

    def _store_to_place(self, place: Place, src_reg: int,
                        span: Optional[Span]) -> None:
        """What: Store a register value to a place (local + projections)."""
        if not place.projection:
            dest_reg = self._reg_for_local(place.local)
            self.bc_fn.emit(Instruction.mov(dest_reg, src_reg, span))
            return

        # What: For projected places, walk to the parent and store the field.
        base_reg = self._reg_for_local(place.local)
        if len(place.projection) == 1:
            proj = place.projection[0]
            if proj.tag == "Field":
                idx, _ty = proj.data
                self.bc_fn.emit(
                    Instruction.store_field(base_reg, idx, src_reg, span))
                return
            if proj.tag == "Index":
                # What: Dynamic array/vec index store -- VEC_SET_BYTE (stride 1) for
                #       u8 byte arrays, else VEC_SET (stride 8). Symmetric with the
                #       VEC_GET/VEC_GET_BYTE split in _reg_for_place.
                # Why:  V2a ROOT FIX -- the byte-width variant IS needed: the native
                #       canon's own ElfWriter._fixup_symtab_for_exec does
                #       `output[i] = byte` on a Vec<u8>. VEC_SET multiplies the index
                #       by 8 and stores 8 bytes, so that write landed at idx*8 and
                #       clobbered 8 bytes -- the symtab st_value fixup never persisted,
                #       so canon's emitted stage2 ELF kept st_value as a FILE OFFSET
                #       (not a vaddr) and gdb could not place breakpoints. elem_size==1
                #       -> VEC_SET_BYTE (no shift, single-byte store) makes it persist.
                idx_local, elem_size, _trusted = proj.data
                idx_reg = self._reg_for_local(idx_local)
                if elem_size == 1:
                    self.bc_fn.emit(
                        Instruction.vec_set_byte(base_reg, idx_reg, src_reg, span))
                else:
                    self.bc_fn.emit(
                        Instruction.vec_set(base_reg, idx_reg, src_reg, span))
                return
            if proj.tag == "Deref":
                # What: Store through a pointer: *ptr = val.
                # Why:  Pass 2.23c2 -- the old code emitted store_local which
                #       writes to the stack frame slot, NOT through the pointer.
                #       We need to emit a memory store through base_reg (the ptr).
                #       Additionally, if the pointee is u8, we must emit a byte-
                #       width store to avoid corrupting adjacent memory.
                if self._is_byte_pointee(place.local):
                    self.bc_fn.emit(
                        Instruction.store_byte_mem(base_reg, src_reg, span))
                else:
                    self.bc_fn.emit(
                        Instruction.store_deref(base_reg, src_reg, span))
                return

        # What: Multi-level projection -- walk to penultimate, store at last.
        current_reg = base_reg
        for proj in place.projection[:-1]:
            dest = self._alloc_temp_reg()
            if proj.tag == "Field":
                idx, _ty = proj.data
                self.bc_fn.emit(
                    Instruction.load_field(dest, current_reg, idx, span))
            else:
                self.bc_fn.emit(Instruction.mov(dest, current_reg, span))
            current_reg = dest

        last_proj = place.projection[-1]
        if last_proj.tag == "Field":
            idx, _ty = last_proj.data
            self.bc_fn.emit(
                Instruction.store_field(current_reg, idx, src_reg, span))
        else:
            self.bc_fn.emit(Instruction.mov(current_reg, src_reg, span))

    def _alloc_temp_reg(self) -> int:
        """What: Allocate a new temporary register beyond the allocated set."""
        reg = self.bc_fn.regs_count
        self.bc_fn.regs_count += 1
        return reg

    def _resolve_fn_operand(self, operand: Operand) -> Tuple[int, bool]:
        """
        What: Resolve a function operand to (id_or_vreg, is_indirect).
        Why:  Function calls in MIR reference functions by operand (usually
              an Unevaluated const with the function name). We resolve to
              the module's function table index for direct calls.

              Pass 2.22h: returns a tuple (value, is_indirect) where:
                - is_indirect=False: value is a direct fn_id (positive index
                  into module fn table, or negative stdlib sentinel).
                - is_indirect=True: value is the vreg holding the function
                  pointer. The caller emits CALL_INDIRECT instead of CALL.

              WHY this distinction matters at bytecode level: previously both
              direct and indirect calls used the same CALL opcode with the
              fn_id field overloaded. When a vreg number happened to be < the
              module's function count, the MOM adapter could not distinguish it
              from a valid fn_id, causing silent dispatch to the wrong function.
              6 such collisions were identified in Pass 2.22f.

              Pass 2.15 fix A: when an unqualified name like "next_token" is
              not found, try suffix-matching against qualified names in the
              fn_name_to_id table (e.g., match "Lexer::next_token"). This
              handles self.method() calls where MIR lowering couldn't resolve
              the receiver type to produce the qualified name.

              Pass 2.15 fix B: truly unresolved functions (stdlib types like
              HashMap, Vec, String) are encoded as NEGATIVE IDs:
              -(const_id + 1) where const_id points to the function name in
              the const table. The interpreter dispatches these to Python-native
              stdlib intrinsics.
        """
        if operand.tag == "Constant":
            const = operand.data
            if const.tag == "Unevaluated":
                name = const.data
                fn_idx = self.fn_name_to_id.get(name)
                if fn_idx is not None:
                    return (fn_idx, False)

                # What: Try suffix-matching for unqualified method names.
                # Why:  MIR lowering of self.method() may produce bare "method"
                #       instead of "Type::method" when receiver type inference
                #       doesn't resolve fully. We search fn_name_to_id for any
                #       entry ending with "::name" and pick the first match.
                if "::" not in name:
                    suffix = f"::{name}"
                    for qualified, idx in self.fn_name_to_id.items():
                        if qualified.endswith(suffix):
                            return (idx, False)

                # What: Unresolved -- encode name as negative const-ref sentinel.
                # Why:  Returning len(module.functions) aliased to real functions,
                #       causing infinite recursion (build_keyword_table -> itself).
                #       Negative IDs are never valid function indices, so the
                #       interpreter can detect them and dispatch to stdlib intrinsics.
                name_const_id = self.module.add_const(
                    ConstEntry(ConstKind.STRING, name, "fn_ref_unresolved"))
                return (-(name_const_id + 1), False)
        # What: Indirect call through a register -- return the vreg.
        # Why:  Pass 2.22h -- Copy/Move operand means the callee is a function
        #       pointer stored in a local variable. We return is_indirect=True
        #       so the caller emits CALL_INDIRECT, keeping the bytecode honest
        #       about which calls are direct (known fn_id) vs indirect (vreg).
        if operand.tag in ("Copy", "Move"):
            return (self._reg_for_place(operand.data), True)
        return (0, False)


# =============================================================================
# SECTION 4 -- Type Width Helpers
# =============================================================================

def _int_width(ty: Ty) -> int:
    """What: Extract bit width from an Int type."""
    if ty.data == IntTy.I8: return 8
    if ty.data == IntTy.I16: return 16
    if ty.data == IntTy.I32: return 32
    if ty.data == IntTy.I64: return 64
    if ty.data == IntTy.I128: return 128
    return 64  # What: isize -> 64 as default


def _uint_width(ty: Ty) -> int:
    """What: Extract bit width from a UInt type."""
    if ty.data == UIntTy.U8: return 8
    if ty.data == UIntTy.U16: return 16
    if ty.data == UIntTy.U32: return 32
    if ty.data == UIntTy.U64: return 64
    if ty.data == UIntTy.U128: return 128
    return 64  # What: usize -> 64 as default


def _float_width(ty: Ty) -> int:
    """What: Extract bit width from a Float type."""
    if ty.data == FloatTy.F32: return 32
    return 64


# =============================================================================
# SECTION 5 -- Module / Crate Lowering
# =============================================================================

def _lower_fn_to_bytecode(mir_fn: MirFn, module: BytecodeModule,
                          fn_name_to_id: Dict[str, int]) -> BytecodeFn:
    """
    What: Lower a single MirFn to a BytecodeFn.
    Why:  Allocates registers, creates a FnLowerer, and runs lowering.
    """
    body = mir_fn.body
    if body is None:
        return BytecodeFn(name=mir_fn.name)

    allocator = LinearScanAllocator()
    reg_result = allocator.allocate(body)

    lowerer = FnLowerer(module, mir_fn, reg_result)
    lowerer.fn_name_to_id = dict(fn_name_to_id)
    return lowerer.lower()


def lower_mir_crate(mir_crate: MirCrate) -> BytecodeCrate:
    """
    What: Lower an entire MirCrate to a BytecodeCrate.
    Why:  This is the top-level entry point for Pass 2.4. For each function
          item in the MIR, produce a BytecodeFn and collect into a
          BytecodeModule within the BytecodeCrate.

    Returns:
        BytecodeCrate with all functions compiled to bytecode.

    Raises:
        CodegenError on compilation failure.
    """
    bc_crate = BytecodeCrate(name=mir_crate.name)
    module = BytecodeModule(name=mir_crate.name)

    # What: First pass -- collect all function names for cross-reference.
    # Why:  Extern function declarations are registered with NEGATIVE fn_ids
    #       so the encoder emits an undefined symbol relocation instead of
    #       a direct intra-module call. The negative ID is derived from a const
    #       table entry containing the extern function's name (Pass 2.23b1 fix).
    fn_name_to_id: Dict[str, int] = {}
    fn_items: List[MirFn] = []
    # What: Pre-register extern functions into a temporary module's const table.
    # Why:  Pass 2.23b1 -- ExternFn and unresolved calls MUST use the same ID
    #       namespace (const-table-derived negative IDs) so the MOM adapter can
    #       recover the actual symbol name from the const table for correct
    #       linker relocation emission. The old separate extern_fn_counter caused
    #       ID collisions with const-table IDs (both starting at -1), making
    #       syscalls and stdlib calls resolve to the same linker symbol.
    _extern_fn_names: List[str] = []
    for item in mir_crate.items:
        if item.tag == "ExternFn":
            _extern_fn_names.append(item.data.name)

    for item in mir_crate.items:
        if item.tag == "Fn":
            fn_name_to_id[item.data.name] = len(fn_items)
            fn_items.append(item.data)
        elif item.tag == "Impl":
            # What: Collect impl methods.
            for method in item.data.methods:
                qualified_name = f"{item.data.self_type_name}::{method.name}"
                fn_name_to_id[qualified_name] = len(fn_items)
                fn_name_to_id[method.name] = len(fn_items)
                fn_name_to_id[f"Self::{method.name}"] = len(fn_items)
                fn_items.append(method)
        elif item.tag == "ExternFn":
            # What: Register extern function with negative ID for link-time resolution.
            # Why:  Pass 2.23b1 -- extern functions get their ID via the const table
            #       (same mechanism as unresolved calls). This ensures the MOM adapter
            #       can look up the actual symbol name from the const table and emit
            #       correct relocation symbols that the linker resolves against the
            #       proper .o files (e.g., syscall_stubs.o for __ubeloer_load_ptr).
            #       The const entry is pre-allocated below after the module is created.
            pass  # What: Deferred to after module creation (needs module.add_const)

    # What: Pre-register extern function names as const table entries.
    # Why:  Pass 2.23b1 -- extern functions need const-table-derived negative IDs
    #       so the MOM adapter can recover their actual symbol names for linker
    #       relocation emission. By adding them BEFORE struct/enum metadata and
    #       BEFORE function lowering, they get low const_ids and their negative
    #       fn_ids won't collide with other unresolved calls added later.
    for extern_name in _extern_fn_names:
        const_id = module.add_const(
            ConstEntry(ConstKind.STRING, extern_name, "fn_ref_extern"))
        fn_name_to_id[extern_name] = -(const_id + 1)

    # What: Lower struct/enum items as type metadata constants.
    for item in mir_crate.items:
        if item.tag == "Struct":
            _register_struct_metadata(item.data, module)
        elif item.tag == "Enum":
            _register_enum_metadata(item.data, module)
        elif item.tag == "Const":
            _register_const_item(item.data, module)
        elif item.tag == "Static":
            _register_static_item(item.data, module)

    # What: Second pass -- lower each function.
    for mir_fn in fn_items:
        try:
            bc_fn = _lower_fn_to_bytecode(mir_fn, module, fn_name_to_id)
            module.add_function(bc_fn)
            module.exports.append(Export(
                item_name=mir_fn.name, kind="fn",
                fn_id=module.fn_index_by_name(mir_fn.name)))
        except Exception as e:
            raise CodegenError(
                f"Failed to lower function '{mir_fn.name}': {e}",
                span=mir_fn.span)

    bc_crate.modules.append(module)
    return bc_crate


def _register_struct_metadata(mir_struct: MirStruct,
                              module: BytecodeModule) -> None:
    """What: Register struct type metadata in the module const table."""
    module.add_const(ConstEntry(
        ConstKind.STRING, mir_struct.name, "struct_type"))


def _register_enum_metadata(mir_enum: MirEnum,
                            module: BytecodeModule) -> None:
    """What: Register enum type metadata in the module const table."""
    module.add_const(ConstEntry(
        ConstKind.STRING, mir_enum.name, "enum_type"))


def _register_const_item(mir_const: MirConstItem,
                         module: BytecodeModule) -> None:
    """What: Register a const item value in the module const table."""
    if mir_const.value is not None:
        if mir_const.value.tag == "Scalar":
            val, ty = mir_const.value.data
            module.add_const(ConstEntry(
                ConstKind.INT, val, mir_const.name))


def _register_static_item(mir_static: MirStaticItem,
                           module: BytecodeModule) -> None:
    """
    What: Register a static item as a linker-resolved symbol in the module const table.
    Why:  Pass 2.24q6 -- same-file `static mut` variables need EXTERN_REF entries
          so that LOAD_EXTERN / STORE_EXTERN bytecode instructions can reference
          them by symbol name. The MOM adapter and x86_64 encoder then produce
          RIP-relative loads/stores with relocations that the linker resolves.
          Previously this only stored scalar initializer values (useless for runtime
          mutation), which made all reads return 0 and all writes no-ops.

          The type_tag now also CARRIES THE INITIALIZER, as "static_mut:<int>".
          Why encode it in a string instead of using a field: this side's ConstEntry
          layout is transposed relative to .ub's -- here `value` holds the symbol
          NAME, so it is occupied and cannot double as the initializer carrier the
          way .ub's dead i64 `value` does. type_tag is the free channel here, and a
          string payload is the convention this side already uses. Same information,
          different carrier; mom/adapter.py decodes it.

          A bare "static_mut" (no suffix) still means "no initializer" and is still
          accepted by the decoder, so nothing that predates this change breaks.
    """
    # What: Always register as EXTERN_REF so codegen can emit LOAD/STORE_EXTERN.
    tag = "static_mut"
    value = getattr(mir_static, "value", None)
    if value is not None:
        if getattr(value, "tag", None) == "Scalar":
            scalar_val = value.data[0] if isinstance(value.data, tuple) else value.data
            tag = f"static_mut:{int(scalar_val)}"
        else:
            # LOUD REFUSAL -- an initializer WAS written but does not const-fold
            # (struct, array, or non-foldable expression). The old behaviour was to
            # zero the slot and say nothing, which IS the bug this change fixes, so
            # falling back to 0 here would reintroduce it in a new place.
            raise CodegenError(
                "static initializer is not a compile-time scalar: "
                f"{mir_static.name}",
                span=getattr(mir_static, "span", None))
    module.add_const(ConstEntry(
        ConstKind.EXTERN_REF, mir_static.name, tag))


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/lower.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: lower_mir_crate, CodegenError, FnLowerer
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
# Lines:      2077
