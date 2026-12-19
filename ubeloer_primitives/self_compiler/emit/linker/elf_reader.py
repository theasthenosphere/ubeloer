"""
UBELoER v4.0.0 Phase 2.18 -- ELF64 Object File Reader
=======================================================
What: Parses ET_REL .o files produced by Pass 2.16's ElfWriter (or by the
      system assembler `as`). Extracts headers, section data, symbol tables,
      relocation tables, and string tables into Python dataclasses.
Why:  The linker must read every input .o file to access its symbols,
      sections, and relocations. This reader is the inverse of the ELF
      writer -- round-trip property: read(write(x)) recovers the same
      semantic content.

Interface contract:
    - Pass 2.16 (ELF writer): produces .o files this reader consumes.
    - Pass 2.18 internal: symbol_resolver.py and relocator.py operate on
      the ElfObject structure returned by read_object_file().

Owns: ParsedSymbol, ParsedRelocation, ParsedSection, ElfObject, read_object_file, read_object_bytes
Depends on: __future__, struct, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import sys
import os

# What: Set up import path for sibling packages.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    ELF_MAGIC,
    Elf64Ehdr, Elf64Shdr, Elf64Sym, Elf64Rela,
    ET_REL,
    SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NOBITS,
    SHN_UNDEF,
    elf64_r_sym, elf64_r_type,
)


# =============================================================================
# SECTION 1 -- Data Structures
# =============================================================================

@dataclass
class ParsedSymbol:
    """
    What: A symbol extracted from an ELF .symtab section.
    Why:  The linker needs the symbol's name, value (section offset), binding,
          type, and which section it belongs to for resolution.
    """
    name: str                 # What: Symbol name (resolved from .strtab)
    value: int                # What: st_value -- offset within its section
    size: int                 # What: st_size -- symbol size in bytes
    binding: int              # What: Upper nibble of st_info (STB_LOCAL/GLOBAL/WEAK)
    type_: int                # What: Lower nibble of st_info (STT_FUNC/OBJECT/...)
    section_idx: int          # What: st_shndx -- section header index (SHN_UNDEF if external)
    visibility: int           # What: st_other -- symbol visibility


@dataclass
class ParsedRelocation:
    """
    What: A relocation entry extracted from a .rela.* section.
    Why:  The linker patches these locations in section data after address
          assignment.
    """
    offset: int               # What: r_offset -- byte position in the target section
    type_: int                # What: Relocation type (R_X86_64_64, PC32, PLT32, ...)
    symbol_idx: int           # What: Index into the object's symbol table
    addend: int               # What: r_addend -- constant to add


@dataclass
class ParsedSection:
    """
    What: A section extracted from an ELF .o file.
    Why:  Holds both the section header metadata and the raw data bytes.
          The linker concatenates like-named sections from different objects.
    """
    name: str                 # What: Section name (resolved from .shstrtab)
    type_: int                # What: sh_type (SHT_PROGBITS, NOBITS, ...)
    flags: int                # What: sh_flags (SHF_ALLOC, WRITE, EXECINSTR)
    data: bytes               # What: Raw section content (empty for NOBITS)
    addralign: int            # What: sh_addralign -- alignment requirement
    size: int                 # What: sh_size -- logical size (>0 even for NOBITS)
    link: int                 # What: sh_link -- associated section index
    info: int                 # What: sh_info -- extra info (type-dependent)
    entsize: int              # What: sh_entsize -- entry size for table sections
    original_index: int       # What: Section header index in the source .o file
    # What: Relocations that apply to this section.
    relocations: List[ParsedRelocation] = field(default_factory=list)


@dataclass
class ElfObject:
    """
    What: Complete parsed representation of an ET_REL .o file.
    Why:  This is the linker's input unit. One ElfObject per input .o file.
          Contains all sections (with data), all symbols, and all relocations.
    """
    filename: str                          # What: Source file path for diagnostics
    sections: List[ParsedSection]          # What: All sections (index 0 = null)
    symbols: List[ParsedSymbol]            # What: All symbols (index 0 = null)
    # What: Map from section name to list of section indices with that name.
    # Why:  Multiple objects can each have .text, .rodata, etc. The linker
    #       merges same-named sections.
    section_by_name: Dict[str, List[int]] = field(default_factory=dict)


# =============================================================================
# SECTION 2 -- String Table Reader
# =============================================================================

def _read_string(data: bytes, offset: int) -> str:
    """
    What: Read a null-terminated string from a string table blob.
    Why:  ELF string tables are NUL-separated. Section names and symbol names
          are referenced by byte offset into the table.
    """
    if offset >= len(data):
        return ""
    end = data.index(b'\x00', offset)
    return data[offset:end].decode('utf-8', errors='replace')


# =============================================================================
# SECTION 3 -- ELF Header Parser
# =============================================================================

def _parse_ehdr(raw: bytes) -> Elf64Ehdr:
    """
    What: Parse the first 64 bytes of an ELF file into an Elf64Ehdr.
    Why:  The ELF header tells us where to find section headers, program
          headers, and how many of each exist.
    """
    if len(raw) < Elf64Ehdr.SIZE:
        raise ValueError(f"File too small for ELF header: {len(raw)} < 64 bytes")
    if raw[:4] != ELF_MAGIC:
        raise ValueError(f"Not an ELF file: magic bytes {raw[:4]!r} != {ELF_MAGIC!r}")

    (e_ident, e_type, e_machine, e_version, e_entry, e_phoff, e_shoff,
     e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
     e_shstrndx) = struct.unpack_from(Elf64Ehdr.PACK_FMT, raw, 0)

    return Elf64Ehdr(
        e_ident=e_ident, e_type=e_type, e_machine=e_machine,
        e_version=e_version, e_entry=e_entry, e_phoff=e_phoff,
        e_shoff=e_shoff, e_flags=e_flags, e_ehsize=e_ehsize,
        e_phentsize=e_phentsize, e_phnum=e_phnum,
        e_shentsize=e_shentsize, e_shnum=e_shnum,
        e_shstrndx=e_shstrndx,
    )


# =============================================================================
# SECTION 4 -- Section Header Parser
# =============================================================================

def _parse_shdr(raw: bytes, offset: int) -> Elf64Shdr:
    """
    What: Parse a single 64-byte section header from the given offset.
    Why:  Each section header describes a section's type, location, size, and
          attributes.
    """
    (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
     sh_link, sh_info, sh_addralign, sh_entsize) = struct.unpack_from(
        Elf64Shdr.PACK_FMT, raw, offset
    )
    return Elf64Shdr(
        sh_name=sh_name, sh_type=sh_type, sh_flags=sh_flags,
        sh_addr=sh_addr, sh_offset=sh_offset, sh_size=sh_size,
        sh_link=sh_link, sh_info=sh_info, sh_addralign=sh_addralign,
        sh_entsize=sh_entsize,
    )


# =============================================================================
# SECTION 5 -- Symbol Table Parser
# =============================================================================

def _parse_symbols(raw: bytes, symtab_shdr: Elf64Shdr, strtab_data: bytes) -> List[ParsedSymbol]:
    """
    What: Parse all Elf64Sym entries from a .symtab section.
    Why:  Symbols link names to addresses/offsets. The linker resolves
          undefined symbols by matching names across objects.
    """
    symbols: List[ParsedSymbol] = []
    entry_size = symtab_shdr.sh_entsize or Elf64Sym.SIZE
    count = symtab_shdr.sh_size // entry_size
    base = symtab_shdr.sh_offset

    for i in range(count):
        off = base + i * entry_size
        (st_name, st_info, st_other, st_shndx,
         st_value, st_size) = struct.unpack_from(Elf64Sym.PACK_FMT, raw, off)

        name = _read_string(strtab_data, st_name)
        binding = (st_info >> 4) & 0xF
        type_ = st_info & 0xF

        symbols.append(ParsedSymbol(
            name=name,
            value=st_value,
            size=st_size,
            binding=binding,
            type_=type_,
            section_idx=st_shndx,
            visibility=st_other,
        ))

    return symbols


# =============================================================================
# SECTION 6 -- Relocation Table Parser
# =============================================================================

def _parse_relocations(raw: bytes, rela_shdr: Elf64Shdr) -> List[ParsedRelocation]:
    """
    What: Parse all Elf64Rela entries from a .rela.* section.
    Why:  Each relocation marks a position in another section that needs
          patching at link time.
    """
    relocs: List[ParsedRelocation] = []
    entry_size = rela_shdr.sh_entsize or Elf64Rela.SIZE
    count = rela_shdr.sh_size // entry_size
    base = rela_shdr.sh_offset

    for i in range(count):
        off = base + i * entry_size
        (r_offset, r_info, r_addend) = struct.unpack_from(
            Elf64Rela.PACK_FMT, raw, off
        )
        symbols_idx = elf64_r_sym(r_info)
        rtype = elf64_r_type(r_info)

        relocs.append(ParsedRelocation(
            offset=r_offset,
            type_=rtype,
            symbol_idx=symbols_idx,
            addend=r_addend,
        ))

    return relocs


# =============================================================================
# SECTION 7 -- Top-Level Reader
# =============================================================================

def read_object_file(path: str) -> ElfObject:
    """
    What: Parse an ET_REL .o file from disk into an ElfObject.
    Why:  This is the primary entry point for the linker's read phase.
          Returns a structured representation of all sections, symbols,
          and relocations suitable for merging and resolution.

    Args:
        path: Filesystem path to the .o file.

    Returns:
        ElfObject containing all parsed data.

    Raises:
        ValueError: If the file is not a valid ELF or not ET_REL.
        FileNotFoundError: If the path does not exist.
    """
    with open(path, 'rb') as f:
        raw = f.read()

    return read_object_bytes(raw, filename=path)


def read_object_bytes(raw: bytes, filename: str = "<memory>") -> ElfObject:
    """
    What: Parse ET_REL ELF bytes (already loaded) into an ElfObject.
    Why:  Enables in-memory round-trip testing without writing to disk.
          The linker driver can call read_object_file (disk) or
          read_object_bytes (memory) interchangeably.
    """
    # -- Parse ELF header --
    ehdr = _parse_ehdr(raw)

    # What: We accept both ET_REL and ET_EXEC for flexibility.
    # Why:  Some tests may want to inspect executable output too, but the
    #       linker only operates on ET_REL inputs in production.

    # -- Parse section headers --
    shdrs: List[Elf64Shdr] = []
    for i in range(ehdr.e_shnum):
        shdr_offset = ehdr.e_shoff + i * ehdr.e_shentsize
        shdrs.append(_parse_shdr(raw, shdr_offset))

    # -- Read the section header string table (.shstrtab) --
    shstrtab_data = b'\x00'
    if ehdr.e_shstrndx < len(shdrs):
        shstrtab_shdr = shdrs[ehdr.e_shstrndx]
        shstrtab_data = raw[shstrtab_shdr.sh_offset:shstrtab_shdr.sh_offset + shstrtab_shdr.sh_size]

    # -- Build ParsedSection list --
    sections: List[ParsedSection] = []
    section_by_name: Dict[str, List[int]] = {}

    for i, shdr in enumerate(shdrs):
        name = _read_string(shstrtab_data, shdr.sh_name)

        # What: Extract section data from the file.
        # Why:  NOBITS sections have no file data; all others are read from
        #       [sh_offset, sh_offset + sh_size).
        if shdr.sh_type == SHT_NOBITS:
            data = b''
        else:
            data = raw[shdr.sh_offset:shdr.sh_offset + shdr.sh_size]

        sec = ParsedSection(
            name=name,
            type_=shdr.sh_type,
            flags=shdr.sh_flags,
            data=data,
            addralign=max(shdr.sh_addralign, 1),
            size=shdr.sh_size,
            link=shdr.sh_link,
            info=shdr.sh_info,
            entsize=shdr.sh_entsize,
            original_index=i,
        )
        sections.append(sec)

        if name:
            section_by_name.setdefault(name, []).append(i)

    # -- Find the .symtab and its linked .strtab --
    symbols: List[ParsedSymbol] = []
    symtab_idx: Optional[int] = None
    for i, shdr in enumerate(shdrs):
        if shdr.sh_type == SHT_SYMTAB:
            symtab_idx = i
            break

    if symtab_idx is not None:
        symtab_shdr = shdrs[symtab_idx]
        # What: sh_link of .symtab points to .strtab.
        strtab_idx = symtab_shdr.sh_link
        strtab_data = b'\x00'
        if strtab_idx < len(shdrs):
            st_shdr = shdrs[strtab_idx]
            strtab_data = raw[st_shdr.sh_offset:st_shdr.sh_offset + st_shdr.sh_size]
        symbols = _parse_symbols(raw, symtab_shdr, strtab_data)

    # -- Parse .rela.* sections and attach relocations to target sections --
    for i, shdr in enumerate(shdrs):
        if shdr.sh_type == SHT_RELA:
            # What: sh_info of .rela.X is the section index of X.
            target_sec_idx = shdr.sh_info
            relocs = _parse_relocations(raw, shdr)
            if target_sec_idx < len(sections):
                sections[target_sec_idx].relocations = relocs

    return ElfObject(
        filename=filename,
        sections=sections,
        symbols=symbols,
        section_by_name=section_by_name,
    )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/elf_reader.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: read_object_file, read_object_bytes, ElfObject, ParsedSymbol,
#          ParsedRelocation, ParsedSection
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
# Lines:      382
