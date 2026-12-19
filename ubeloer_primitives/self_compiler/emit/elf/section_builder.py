"""
UBELoER v4.0.0 Phase 2.16 -- ELF Section Builder
==================================================
What: Dataclass and helpers for constructing ELF sections before final layout.
Why:  ELF sections are built incrementally (code emitted, data appended,
      symbols registered) before their file offsets are known. This module
      provides the intermediate representation that ElfWriter consumes.

Interface contract:
    - Pass 2.17 (x86-64 encoder): produces bytes that become ElfSection.data
      for .text sections.
    - Pass 2.18 (linker): reads ElfSection metadata to resolve relocations
      and merge sections from multiple .o files.

Owns: ElfSection, make_null_section, make_text_section, make_rodata_section, make_data_section, make_bss_section, make_shstrtab_section, make_strtab_section, make_symtab_section, make_rela_section, StringTable
Depends on: __future__, dataclasses, typing
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional

from .elf_types import (
    SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOTE, SHT_NOBITS, SHT_NULL,
    SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR,
    Elf64Sym, Elf64Rela,
)


# =============================================================================
# SECTION 1 -- ElfSection Dataclass
# =============================================================================

@dataclass
class ElfSection:
    """
    What: An ELF section before final layout (offset not yet assigned).
    Why:  Sections are built during code generation, then ElfWriter assigns
          file offsets and packs them into the final binary.

    Fields:
        name      -- Section name (e.g., ".text", ".rodata"). Stored in .shstrtab.
        type_     -- SHT_* constant (PROGBITS, SYMTAB, STRTAB, RELA, NOBITS, NULL).
        flags     -- SHF_* bitmask (ALLOC, WRITE, EXECINSTR).
        data      -- Raw section content bytes. Empty for SHT_NOBITS (.bss).
        addralign -- Alignment requirement (power of 2). Default 1.
        entsize   -- Fixed entry size for table sections (symtab=24, rela=24). 0 otherwise.
        link      -- Index of associated section (e.g., .symtab links to .strtab).
        info      -- Extra info: for .symtab, index of first global symbol;
                     for .rela.X, index of section X that relocations apply to.
        vaddr     -- Virtual address assigned during layout (0 until then).
    """
    name: str = ""
    type_: int = SHT_PROGBITS
    flags: int = 0
    data: bytes = b""
    addralign: int = 1
    entsize: int = 0
    link: int = 0
    info: int = 0
    vaddr: int = 0

    def size(self) -> int:
        """What: Size of this section in bytes (data length, or bss_size for NOBITS)."""
        return len(self.data)


# =============================================================================
# SECTION 2 -- Section Factory Helpers
# =============================================================================

def make_null_section() -> ElfSection:
    """
    What: Create the mandatory null section (index 0).
    Why:  ELF spec requires section header index 0 to be a SHT_NULL entry
          with all fields zeroed.
    """
    return ElfSection(name="", type_=SHT_NULL, flags=0, data=b"", addralign=0)


def make_text_section(code: bytes, addralign: int = 16) -> ElfSection:
    """
    What: Create a .text section containing executable machine code.
    Why:  Every function's encoded instructions go here. ALLOC + EXECINSTR.
    """
    return ElfSection(
        name=".text",
        type_=SHT_PROGBITS,
        flags=SHF_ALLOC | SHF_EXECINSTR,
        data=code,
        addralign=addralign,
    )


def make_rodata_section(data: bytes, addralign: int = 8) -> ElfSection:
    """
    What: Create a .rodata section containing read-only data (constants, string literals).
    Why:  DataSegments marked as constant go here. ALLOC only, no WRITE.
    """
    return ElfSection(
        name=".rodata",
        type_=SHT_PROGBITS,
        flags=SHF_ALLOC,
        data=data,
        addralign=addralign,
    )


def make_data_section(data: bytes, addralign: int = 8) -> ElfSection:
    """
    What: Create a .data section containing initialized read-write data.
    Why:  Mutable global data goes here. ALLOC + WRITE.
    """
    return ElfSection(
        name=".data",
        type_=SHT_PROGBITS,
        flags=SHF_ALLOC | SHF_WRITE,
        data=data,
        addralign=addralign,
    )


def ubmeta_note_bytes(
    abi_major: int = 1,
    abi_minor: int = 0,
    min_kernel: int = 23,
    flags: int = 0,
) -> bytes:
    """ABI_V1 §5 .note.ubmeta payload — single definition for both twins."""
    name = b"UBELoER\x00"
    desc = struct.pack("<IIII", abi_major, abi_minor, min_kernel, flags)
    return struct.pack("<III", len(name), len(desc), 1) + name + desc


def make_note_ubmeta_section(
    abi_major: int = 1,
    abi_minor: int = 0,
    min_kernel: int = 23,
    flags: int = 0,
) -> ElfSection:
    """Allocatable .note.ubmeta for a native OS image (loader policy)."""
    return ElfSection(
        name=".note.ubmeta",
        type_=SHT_NOTE,
        flags=SHF_ALLOC,
        data=ubmeta_note_bytes(abi_major, abi_minor, min_kernel, flags),
        addralign=4,
    )


def make_bss_section(size: int, addralign: int = 8) -> ElfSection:
    """
    What: Create a .bss section header for uninitialized data.
    Why:  BSS occupies no file space -- only a section header with sh_size.
          The kernel zeros this memory on load. ALLOC + WRITE.
    """
    # What: Store requested size as zero-bytes for sh_size calculation.
    # Why:  SHT_NOBITS sections have data=b"" in the file, but we track
    #       the logical size in a separate field. ElfWriter uses len(data)
    #       for PROGBITS and bss_size for NOBITS.
    sec = ElfSection(
        name=".bss",
        type_=SHT_NOBITS,
        flags=SHF_ALLOC | SHF_WRITE,
        data=b"",
        addralign=addralign,
    )
    # What: Abuse -- store requested size via a bytes object of that length
    #       that will NOT be written to file (SHT_NOBITS check in writer).
    # Why:  Keeps the ElfSection interface uniform; writer checks type_.
    sec._bss_size = size  # type: ignore[attr-defined]
    return sec


def make_shstrtab_section(data: bytes) -> ElfSection:
    """
    What: Create the .shstrtab section (section header string table).
    Why:  Contains null-terminated section names. Referenced by e_shstrndx.
    """
    return ElfSection(
        name=".shstrtab",
        type_=SHT_STRTAB,
        flags=0,
        data=data,
        addralign=1,
    )


def make_strtab_section(data: bytes) -> ElfSection:
    """
    What: Create the .strtab section (symbol name string table).
    Why:  Contains null-terminated symbol names. Referenced by .symtab's sh_link.
    """
    return ElfSection(
        name=".strtab",
        type_=SHT_STRTAB,
        flags=0,
        data=data,
        addralign=1,
    )


def make_symtab_section(
    data: bytes,
    strtab_idx: int,
    first_global_idx: int,
) -> ElfSection:
    """
    What: Create the .symtab section (symbol table).
    Why:  Maps symbol names to addresses/offsets. sh_link points to .strtab,
          sh_info = index of first non-local symbol.

    Args:
        data           -- Packed Elf64Sym entries.
        strtab_idx     -- Section index of .strtab.
        first_global_idx -- Symbol index of first STB_GLOBAL symbol.
    """
    return ElfSection(
        name=".symtab",
        type_=SHT_SYMTAB,
        flags=0,
        data=data,
        addralign=8,
        entsize=Elf64Sym.SIZE,
        link=strtab_idx,
        info=first_global_idx,
    )


def make_rela_section(
    name: str,
    data: bytes,
    symtab_idx: int,
    target_section_idx: int,
) -> ElfSection:
    """
    What: Create a .rela.X section (relocations for section X).
    Why:  Tells the linker which bytes in section X need patching.
          sh_link = .symtab index, sh_info = target section index.

    Args:
        name                -- Section name (e.g., ".rela.text").
        data                -- Packed Elf64Rela entries.
        symtab_idx          -- Section index of .symtab.
        target_section_idx  -- Section index of the section being relocated.
    """
    return ElfSection(
        name=name,
        type_=SHT_RELA,
        flags=0,
        data=data,
        addralign=8,
        entsize=Elf64Rela.SIZE,
        link=symtab_idx,
        info=target_section_idx,
    )


# =============================================================================
# SECTION 3 -- String Table Builder
# =============================================================================

class StringTable:
    """
    What: Interning string table builder for .strtab / .shstrtab.
    Why:  ELF string tables are null-terminated byte blobs. Each unique string
          gets one offset; duplicate names reuse the same offset. This saves
          space and satisfies the ELF spec requirement that index 0 is always
          the empty string (a single NUL byte).
    """

    def __init__(self) -> None:
        # What: Start with a single NUL byte (the empty-string entry at offset 0).
        self._data = bytearray(b'\x00')
        # What: Map from string to its offset in the table.
        self._intern: dict[str, int] = {"": 0}

    def add(self, name: str) -> int:
        """
        What: Intern a string and return its offset in the table.
        Why:  If the string was already added, return the existing offset
              (deduplication). Otherwise append it with a NUL terminator.
        """
        if name in self._intern:
            return self._intern[name]
        offset = len(self._data)
        self._data.extend(name.encode('utf-8'))
        self._data.append(0)  # What: NUL terminator
        self._intern[name] = offset
        return offset

    def data(self) -> bytes:
        """What: Return the complete string table as bytes."""
        return bytes(self._data)

    def offset_of(self, name: str) -> int:
        """
        What: Look up the offset of a previously interned string.
        Why:  Used after building the table to set sh_name / st_name fields.
        """
        return self._intern[name]


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/section_builder.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: ElfSection, make_null_section, make_text_section, make_rodata_section,
#          make_data_section, make_bss_section, make_shstrtab_section,
#          make_strtab_section, make_symtab_section, make_rela_section, StringTable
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
# Lines:      284
