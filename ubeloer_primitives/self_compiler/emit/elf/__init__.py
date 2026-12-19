"""
UBELoER v4.0.0 Phase 2.16 -- ELF64 Writer Package
===================================================
What: ELF64 binary format writer for x86-64 Linux targets.
Why:  Stage 1 and Stage 2 of the bootstrap closure must produce real ELF
      binaries -- not Python wrappers. This package takes a MicroopCrate and
      emits well-formed ELF64 (relocatable .o or executable) that readelf
      can inspect and the kernel can load.

Exports:
    elf_types    -- Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym, Elf64Rela, constants
    section_builder -- ElfSection dataclass, section construction helpers
    writer       -- ElfWriter: add_section / add_symbol / build_executable / build_relocatable
    crate_to_elf -- crate_to_elf_relocatable / crate_to_elf_executable

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .elf_types import (
    ELF_MAGIC,
    Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym, Elf64Rela,
    ET_REL, ET_EXEC, ET_DYN,
    EM_X86_64,
    SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOBITS,
    PT_LOAD, PT_NULL,
    SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR,
    STB_LOCAL, STB_GLOBAL,
    STT_NOTYPE, STT_FUNC, STT_OBJECT, STT_SECTION,
    STV_DEFAULT,
    R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32,
    SHN_UNDEF, SHN_ABS,
)
from .section_builder import ElfSection
from .writer import ElfWriter
from .crate_to_elf import crate_to_elf_relocatable, crate_to_elf_executable

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: see docstring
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
# Lines:      43
