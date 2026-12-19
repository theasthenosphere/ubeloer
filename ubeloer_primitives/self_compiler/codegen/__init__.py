"""
UBELoER v4.0.0 Phase 2.4 -- MIR to Bytecode Codegen
======================================================
What: Lowers typed, borrow-checked MIR (Pass 2.3) into UBELoER bytecode
      using the 180+ opcode set from loer_self.loer. This is the fourth
      bootstrap phase of the self-hosted compiler.
Why:  Bytecode is the portable compilation target consumed by Pass 2.5
      (MOM integration) for GEODE microop materialization. The bytecode is
      a flat, register-based instruction stream that is trivial to interpret,
      serialize, and hand to downstream backends.

Submodules:
    bytecode    -- Instruction enum, BytecodeFn, BytecodeModule, BytecodeCrate
    lower       -- MIR -> bytecode lowering (per-function, per-statement, per-rvalue)
    regalloc    -- Linear-scan register allocator
    monomorphize -- Generic template expansion at bytecode level
    link        -- Cross-module reference resolution
    serialize   -- Binary .ubc format writer/loader
    interpreter -- Correctness oracle (not production VM)

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .bytecode import (
    Opcode, Instruction, ConstEntry, BytecodeFn, BytecodeModule,
    BytecodeCrate, Import, Export,
)
from .lower import lower_mir_crate, CodegenError
from .regalloc import LinearScanAllocator, RegAllocResult
from .monomorphize import MonomorphizePass
from .link import link_crate, LinkError
from .serialize import write_ubc, load_ubc
from .interpreter import Interpreter, RuntimeError as InterpRuntimeError
from .runtime import HeapManager, StringHeap, VecHeap, AggregateHeap

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (MIR -> bytecode + runtime stubs)
# version: 0.2.0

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
# Lines:      41
