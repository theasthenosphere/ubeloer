"""
UBELoER v4.0.0 Phase 2.18 -- Static Linker Package
====================================================
What: Static linker for UBELoER native ELF64 binaries on x86-64 Linux.
Why:  Takes multiple ET_REL .o files (compiled UBELoER modules + CRT0 +
      runtime stubs) and resolves all relocations to produce a single
      ET_EXEC executable. This is the link step of the native compile
      pipeline: Pass 2.17 (encoder) -> Pass 2.16 (ELF writer) -> here.

Exports:
    elf_reader       -- read_object_file: parse ET_REL .o files
    symbol_resolver  -- SymbolTable: merge + resolve cross-object symbols
    relocator        -- apply_relocations: patch machine code bytes
    layout           -- compute_layout: assign virtual addresses to sections
    linker           -- link: top-level driver combining all stages

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .linker import link
from .elf_reader import read_object_file, ElfObject
from .symbol_resolver import SymbolTable, LinkError
from .relocator import apply_relocations
from .layout import compute_layout

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: link, read_object_file, ElfObject, SymbolTable, LinkError,
#          apply_relocations, compute_layout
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
# Lines:      33
