"""
UBELoER v4.0.0 Phase 2.5 -- MOM Integration (Bytecode to GEODE Microops)
===========================================================================
What: Lowers bytecode (Pass 2.4) into hardware-level microops for GEODE
      materialization. This is the architectural boundary between the self-
      compiler and the GEODE runtime.
Why:  Bytecode is portable but abstract (virtual registers, symbolic
      function IDs). MOM resolves these to physical registers, concrete
      call frames, and target-hardware instruction sequences that GEODE's
      microop materializer can directly execute or emit as native machine
      code.

Submodules:
    microop         -- Microop enum, MicroopFn, MicroopModule, MicroopCrate
    opcode_to_microop -- Per-opcode mapping from UBELoER bytecode to microops
    regalloc_lower  -- Virtual register -> physical register lowering
    const_emit      -- Constant table -> data segment materialization
    frame           -- Call frame prologue/epilogue emission
    source_map      -- Microop-idx -> bytecode-idx -> MIR span -> file:line:col
    adapter         -- Top-level lower_bytecode_to_microops contract
    interpreter     -- Microop-level correctness oracle

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .microop import (
    Microop, MicroopKind, Operand as MicroopOperand,
    MicroopFn, MicroopModule, MicroopCrate,
    PhysReg, RegClass, Target,
)
from .opcode_to_microop import OPCODE_MAP, OpcodeMapContext, map_instruction
from .regalloc_lower import (
    PhysRegAllocator, PhysRegAllocResult, X86_64RegFile,
)
from .const_emit import ConstEmitter, DataSegment, DataEntry
from .frame import FrameEmitter, FrameLayout
from .source_map import MicroopSourceMap, SourceLocation
from .adapter import (
    lower_bytecode_to_microops, MomError, MomErrorKind,
)
from .interpreter import MicroopInterpreter

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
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
# Lines:      48
