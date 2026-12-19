"""
UBELoER v4.0.0 Phase 2.3 -- Mid-Level IR (MIR)
=================================================
What: Typed, borrow-checked intermediate representation between parser AST
      and bytecode emission. The MIR is the architectural contract for
      Pass 2.4 (bytecode codegen) and Pass 2.5 (MOM microop materialization).
Why:  The AST is too high-level for codegen (nested expressions, sugar).
      The MIR desugars everything into basic blocks, explicit temporaries,
      and typed places, making it trivial to emit flat bytecode or hand
      off to the MOM for microop scheduling.

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .mir import (
    MirCrate, MirItem, MirFn, MirStruct, MirEnum, MirTrait, MirImpl,
    MirConst, MirStatic, MirTypeAlias,
    MirBody, Local, LocalId, BasicBlock, BasicBlockId,
    Statement, Terminator, Place, PlaceElem, Rvalue, Operand,
    Ty, IntTy, UIntTy, FloatTy, FnSig, GenericArgs, Region,
    Const, BinOp as MirBinOp, UnOp, CastKind, AggregateKind,
    SwitchTargets,
)

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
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
# Lines:      30
