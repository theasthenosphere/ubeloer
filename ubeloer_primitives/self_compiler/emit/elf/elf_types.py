"""
UBELoER v4.0.0 Phase 2.16 -- ELF64 Type Definitions
=====================================================
What: Pure-data ELF64 header structures and constants for x86-64 Linux.
Why:  The ELF writer needs exact binary representations of ELF headers.
      These dataclasses map 1:1 to the System V ABI ELF64 spec (see
      /usr/include/elf.h and `man 5 elf`). All packing uses little-endian
      byte order (x86-64 is LE).

Interface contract:
    - Pass 2.17 (x86-64 encoder): does NOT touch these types; it produces
      raw machine code bytes that go into .text section data.
    - Pass 2.18 (linker): uses Elf64Rela and relocation constants to
      resolve cross-module references.

Owns: elf64_st_info, elf64_r_info, elf64_r_sym, elf64_r_type, Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym, Elf64Rela
Depends on: __future__, struct, dataclasses, typing
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import ClassVar


# =============================================================================
# SECTION 1 -- ELF Magic and Identity Constants
# =============================================================================

# What: ELF magic bytes at offset 0 of every ELF file.
# Why:  Kernel and readelf use this 4-byte signature to identify ELF format.
ELF_MAGIC = b'\x7fELF'

# What: e_ident array constants.
# Why:  The 16-byte e_ident encodes class (32/64), data encoding (LE/BE),
#       version, OS/ABI, and padding.
ELFCLASS64 = 2          # What: 64-bit ELF
ELFDATA2LSB = 1         # What: Little-endian data encoding
EV_CURRENT = 1          # What: Current ELF version
ELFOSABI_NONE = 0       # What: UNIX System V ABI (generic)

# What: Default 16-byte e_ident for ELF64 LE.
# Why:  Every ELF file we emit starts with this exact identity header.
ELF_IDENT = (
    ELF_MAGIC
    + bytes([ELFCLASS64, ELFDATA2LSB, EV_CURRENT, ELFOSABI_NONE])
    + b'\x00' * 8       # What: Padding bytes (ei_abiversion + 7 pad)
)

assert len(ELF_IDENT) == 16, f"e_ident must be 16 bytes, got {len(ELF_IDENT)}"


# =============================================================================
# SECTION 2 -- Object File Type Constants
# =============================================================================

# What: e_type values -- what kind of ELF file this is.
ET_NONE = 0             # What: No file type
ET_REL = 1              # What: Relocatable object file (.o)
ET_EXEC = 2             # What: Executable file
ET_DYN = 3              # What: Shared object (.so)

# What: e_machine -- target architecture.
EM_X86_64 = 62          # What: AMD x86-64


# =============================================================================
# SECTION 3 -- Section Header Constants
# =============================================================================

# What: sh_type -- section type.
SHT_NULL = 0            # What: Inactive section header (index 0)
SHT_PROGBITS = 1        # What: Program-defined data (.text, .rodata, .data)
SHT_SYMTAB = 2          # What: Symbol table
SHT_STRTAB = 3          # What: String table
SHT_RELA = 4            # What: Relocation entries with addends
SHT_NOTE = 7            # What: Note section (.note.ubmeta, ABI_V1 §5)
SHT_NOBITS = 8          # What: BSS -- occupies no file space

# What: sh_flags -- section attribute flags.
SHF_WRITE = 0x1         # What: Section is writable at runtime
SHF_ALLOC = 0x2         # What: Section occupies memory during execution
SHF_EXECINSTR = 0x4     # What: Section contains executable instructions

# What: Special section header index values.
SHN_UNDEF = 0           # What: Undefined / missing symbol section
SHN_ABS = 0xFFF1        # What: Absolute value, not relocated


# =============================================================================
# SECTION 4 -- Program Header Constants
# =============================================================================

# What: p_type -- segment type.
PT_NULL = 0             # What: Unused entry
PT_LOAD = 1             # What: Loadable segment

# What: p_flags -- segment permissions.
PF_X = 0x1              # What: Execute permission
PF_W = 0x2              # What: Write permission
PF_R = 0x4              # What: Read permission


# =============================================================================
# SECTION 5 -- Symbol Table Constants
# =============================================================================

# What: Symbol binding (upper nibble of st_info).
STB_LOCAL = 0           # What: Symbol visible only within its object file
STB_GLOBAL = 1          # What: Symbol visible to all combined object files
STB_WEAK = 2            # What: Like global, but lower precedence

# What: Symbol type (lower nibble of st_info).
STT_NOTYPE = 0          # What: Type not specified
STT_OBJECT = 1          # What: Data object (variable, array)
STT_FUNC = 2            # What: Function entry point
STT_SECTION = 3         # What: Associated with a section (for relocation)

# What: Symbol visibility (lower 2 bits of st_other).
STV_DEFAULT = 0         # What: Default visibility


def elf64_st_info(binding: int, type_: int) -> int:
    """
    What: Encode symbol binding and type into st_info byte.
    Why:  ELF spec packs binding in upper nibble, type in lower nibble.
    """
    return (binding << 4) | (type_ & 0xF)


# =============================================================================
# SECTION 6 -- Relocation Constants (x86-64)
# =============================================================================

# What: Relocation types for x86-64.
# Why:  Pass 2.18 (linker) must resolve these to patch machine code.
R_X86_64_NONE = 0       # What: No relocation
R_X86_64_64 = 1         # What: Direct 64-bit address (S + A)
R_X86_64_PC32 = 2       # What: PC-relative 32-bit (S + A - P)
R_X86_64_PLT32 = 4      # What: PLT-relative 32-bit (L + A - P)
R_X86_64_32 = 10        # What: Direct 32-bit zero-extended (S + A)
R_X86_64_32S = 11       # What: Direct 32-bit sign-extended (S + A)


def elf64_r_info(sym_idx: int, type_: int) -> int:
    """
    What: Encode symbol index and relocation type into r_info field.
    Why:  ELF64 packs sym in upper 32 bits, type in lower 32 bits.
    """
    return (sym_idx << 32) | (type_ & 0xFFFFFFFF)


def elf64_r_sym(r_info: int) -> int:
    """What: Extract symbol index from r_info."""
    return r_info >> 32


def elf64_r_type(r_info: int) -> int:
    """What: Extract relocation type from r_info."""
    return r_info & 0xFFFFFFFF


# =============================================================================
# SECTION 7 -- ELF64 Header Structures
# =============================================================================

@dataclass
class Elf64Ehdr:
    """
    What: ELF64 file header (64 bytes).
    Why:  First thing in every ELF file. Tells the kernel/loader where to find
          program headers (for execution) and section headers (for linking).
    """
    # What: Struct pack format -- little-endian, matches ELF64 spec exactly.
    PACK_FMT: ClassVar[str] = '<16sHHIQQQIHHHHHH'
    SIZE: ClassVar[int] = 64

    e_ident: bytes = ELF_IDENT       # What: Magic + class + data + version + OS/ABI + pad
    e_type: int = ET_EXEC            # What: Object file type
    e_machine: int = EM_X86_64       # What: Target architecture
    e_version: int = EV_CURRENT      # What: ELF version
    e_entry: int = 0                 # What: Entry point virtual address
    e_phoff: int = 0                 # What: Program header table file offset
    e_shoff: int = 0                 # What: Section header table file offset
    e_flags: int = 0                 # What: Processor-specific flags
    e_ehsize: int = 64               # What: ELF header size (always 64 for ELF64)
    e_phentsize: int = 56            # What: Program header entry size
    e_phnum: int = 0                 # What: Number of program headers
    e_shentsize: int = 64            # What: Section header entry size
    e_shnum: int = 0                 # What: Number of section headers
    e_shstrndx: int = 0              # What: Section header string table index

    def pack(self) -> bytes:
        """What: Serialize to 64 bytes of binary ELF header."""
        return struct.pack(
            self.PACK_FMT,
            self.e_ident,
            self.e_type,
            self.e_machine,
            self.e_version,
            self.e_entry,
            self.e_phoff,
            self.e_shoff,
            self.e_flags,
            self.e_ehsize,
            self.e_phentsize,
            self.e_phnum,
            self.e_shentsize,
            self.e_shnum,
            self.e_shstrndx,
        )


@dataclass
class Elf64Phdr:
    """
    What: ELF64 program header (56 bytes).
    Why:  Tells the kernel how to map file segments into memory for execution.
          Only present in ET_EXEC and ET_DYN files.
    """
    PACK_FMT: ClassVar[str] = '<IIQQQQQQ'
    SIZE: ClassVar[int] = 56

    p_type: int = PT_LOAD            # What: Segment type
    p_flags: int = PF_R              # What: Segment permissions (R/W/X)
    p_offset: int = 0                # What: File offset of segment data
    p_vaddr: int = 0                 # What: Virtual address in memory
    p_paddr: int = 0                 # What: Physical address (usually = vaddr)
    p_filesz: int = 0               # What: Size of segment in file
    p_memsz: int = 0                # What: Size of segment in memory (>= filesz for BSS)
    p_align: int = 0x1000            # What: Alignment (page size = 4096)

    def pack(self) -> bytes:
        """What: Serialize to 56 bytes of binary program header."""
        return struct.pack(
            self.PACK_FMT,
            self.p_type,
            self.p_flags,
            self.p_offset,
            self.p_vaddr,
            self.p_paddr,
            self.p_filesz,
            self.p_memsz,
            self.p_align,
        )


@dataclass
class Elf64Shdr:
    """
    What: ELF64 section header (64 bytes).
    Why:  Describes a section in the ELF file -- its type, location, size,
          and attributes. The section header table is indexed by shndx.
    """
    PACK_FMT: ClassVar[str] = '<IIQQQQIIQQ'
    SIZE: ClassVar[int] = 64

    sh_name: int = 0                 # What: Offset into .shstrtab for section name
    sh_type: int = SHT_NULL          # What: Section type
    sh_flags: int = 0                # What: Section attribute flags
    sh_addr: int = 0                 # What: Virtual address if loaded
    sh_offset: int = 0              # What: File offset of section data
    sh_size: int = 0                 # What: Section size in bytes
    sh_link: int = 0                 # What: Link to associated section (type-dependent)
    sh_info: int = 0                 # What: Extra info (type-dependent)
    sh_addralign: int = 1            # What: Address alignment constraint
    sh_entsize: int = 0              # What: Entry size for fixed-size entries (symtab, rela)

    def pack(self) -> bytes:
        """What: Serialize to 64 bytes of binary section header."""
        return struct.pack(
            self.PACK_FMT,
            self.sh_name,
            self.sh_type,
            self.sh_flags,
            self.sh_addr,
            self.sh_offset,
            self.sh_size,
            self.sh_link,
            self.sh_info,
            self.sh_addralign,
            self.sh_entsize,
        )


@dataclass
class Elf64Sym:
    """
    What: ELF64 symbol table entry (24 bytes).
    Why:  Links symbol names to addresses/offsets within sections. The linker
          uses these to resolve cross-module references.
    """
    PACK_FMT: ClassVar[str] = '<IBBHQQ'
    SIZE: ClassVar[int] = 24

    st_name: int = 0                 # What: Offset into .strtab for symbol name
    st_info: int = 0                 # What: Binding (upper 4) + type (lower 4)
    st_other: int = STV_DEFAULT      # What: Visibility
    st_shndx: int = SHN_UNDEF       # What: Section header index this symbol belongs to
    st_value: int = 0                # What: Symbol value (address or offset)
    st_size: int = 0                 # What: Size of the symbol (0 if unknown)

    def pack(self) -> bytes:
        """What: Serialize to 24 bytes of binary symbol table entry."""
        return struct.pack(
            self.PACK_FMT,
            self.st_name,
            self.st_info,
            self.st_other,
            self.st_shndx,
            self.st_value,
            self.st_size,
        )


@dataclass
class Elf64Rela:
    """
    What: ELF64 relocation entry with addend (24 bytes).
    Why:  Marks a position in a section that needs patching when the final
          address of a symbol is known. Pass 2.18 (linker) resolves these.

    Relocation types the writer emits:
        R_X86_64_64   -- Direct 64-bit address: S + A
        R_X86_64_PC32 -- PC-relative 32-bit:    S + A - P
        R_X86_64_PLT32 -- PLT-relative 32-bit:  L + A - P
    """
    PACK_FMT: ClassVar[str] = '<QQq'
    SIZE: ClassVar[int] = 24

    r_offset: int = 0                # What: Offset in section where relocation applies
    r_info: int = 0                  # What: Symbol index (upper 32) + type (lower 32)
    r_addend: int = 0                # What: Constant addend

    def pack(self) -> bytes:
        """What: Serialize to 24 bytes of binary relocation entry."""
        return struct.pack(
            self.PACK_FMT,
            self.r_offset,
            self.r_info,
            self.r_addend,
        )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/elf_types.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: ELF_MAGIC, ELF_IDENT, Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym,
#          Elf64Rela, all ET_/EM_/SHT_/SHF_/PT_/PF_/STB_/STT_/STV_/R_X86_64_
#          constants, elf64_st_info, elf64_r_info, elf64_r_sym, elf64_r_type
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
# Lines:      352
