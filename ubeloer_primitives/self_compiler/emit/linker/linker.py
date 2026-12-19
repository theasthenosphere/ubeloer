"""
UBELoER v4.0.0 Phase 2.18 -- Static Linker Driver
===================================================
What: Top-level driver that combines the ELF reader, symbol resolver,
      layout engine, and relocator to produce a static ELF64 executable
      from multiple ET_REL .o files.
Why:  This is the main entry point for Pass 2.18. It orchestrates the
      full link pipeline: read -> resolve -> layout -> relocate -> emit.

Pipeline:
    1. Read all .o files (elf_reader.read_object_file)
    2. Build merged symbol table (symbol_resolver.SymbolTable)
    3. Compute output layout (layout.compute_layout)
    4. Assign symbol virtual addresses from layout
    5. Apply relocations (relocator.apply_relocations)
    6. Build final ELF via Pass 2.16's ElfWriter in ET_EXEC mode
    7. Write to disk; chmod +x

Interface contract:
    - Input: List of paths to ET_REL .o files, or list of raw bytes.
    - Output: A single ET_EXEC ELF64 file at the specified path.
    - Pass 2.16 (ELF writer): used to emit the final binary.
    - Pass 2.20 (CRT0): provides _start symbol.
    - Pass 2.19 (runtime): provides __ubeloer_runtime_init, syscall stubs.
    - Pass 2.21 (Stage 1): will call link() to produce the bootstrap binary.

Owns: link, link_objects, link_bytes
Depends on: __future__, os, stat, typing, sys, ubeloer_primitives
"""

from __future__ import annotations

import os
import stat
from typing import List, Optional

import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
    SHT_PROGBITS, SHT_NOBITS,
    STB_LOCAL, STT_SECTION,
    SHN_UNDEF,
    Elf64Ehdr, Elf64Phdr,
)
from ubeloer_primitives.self_compiler.emit.elf.section_builder import (
    ElfSection,
    make_text_section, make_rodata_section, make_data_section, make_bss_section,
)
from ubeloer_primitives.self_compiler.emit.elf.writer import ElfWriter

from .elf_reader import read_object_file, read_object_bytes, ElfObject
from .symbol_resolver import SymbolTable, LinkError
from .layout import compute_layout, OutputLayout, DEFAULT_BASE_VADDR, PAGE_SIZE
from .relocator import apply_relocations


# =============================================================================
# SECTION 1 -- Link Driver
# =============================================================================

def link(
    input_objects: List[str],
    output_path: str,
    entry_symbol: str = "_start",
    base_vaddr: int = DEFAULT_BASE_VADDR,
) -> None:
    """
    What: Link multiple .o files into a static ELF64 executable.
    Why:  This is the top-level API for Pass 2.18. Takes file paths to
          ET_REL objects and produces a runnable executable.

    Args:
        input_objects: List of paths to .o files.
        output_path:   Where to write the output executable.
        entry_symbol:  Name of the entry point symbol (default: "_start").
        base_vaddr:    Base virtual address (default: 0x400000).

    Raises:
        LinkError: On undefined symbols, multiple definitions, or relocation errors.
        FileNotFoundError: If an input .o file doesn't exist.
        ValueError: If input files are not valid ELF.
    """
    # -- Step 1: Read all input objects --
    objects: List[ElfObject] = []
    for path in input_objects:
        obj = read_object_file(path)
        objects.append(obj)

    link_objects(objects, output_path, entry_symbol, base_vaddr)


def link_objects(
    objects: List[ElfObject],
    output_path: str,
    entry_symbol: str = "_start",
    base_vaddr: int = DEFAULT_BASE_VADDR,
) -> None:
    """
    What: Link pre-parsed ElfObject instances into a static ELF64 executable.
    Why:  Allows the linker to work with in-memory objects (for testing or
          pipeline integration) without requiring filesystem paths.
    """
    # -- Step 2: Build merged symbol table --
    symtab = SymbolTable()
    for obj_idx, obj in enumerate(objects):
        symtab.merge_object(obj, obj_idx)

    # What: Check for unresolved symbols after merging all objects.
    symtab.check_undefined()

    # -- Step 3: Compute header size for layout --
    # What: Reserve space for ELF header + estimated program headers.
    # Why:  The first loadable section's vaddr must account for the headers.
    #       We estimate 4 PT_LOAD segments max (.text, .rodata, .data, .bss).
    max_phdrs = 4
    header_size = Elf64Ehdr.SIZE + max_phdrs * Elf64Phdr.SIZE

    # -- Step 4: Compute output layout --
    layout = compute_layout(objects, base_vaddr, file_header_size=header_size)

    # -- Step 5: Assign symbol virtual addresses from layout --
    _assign_symbol_vaddrs(objects, layout, symtab)

    # -- Step 6: Apply relocations --
    apply_relocations(objects, layout, symtab)

    # -- Step 7: Resolve entry point --
    all_globals = symtab.all_globals()
    if entry_symbol not in all_globals:
        raise LinkError(
            f"entry point symbol '{entry_symbol}' not found in any input object"
        )
    entry_vaddr = all_globals[entry_symbol].vaddr

    # -- Step 8: Build final ELF --
    elf_bytes = _build_executable(layout, entry_vaddr, base_vaddr, header_size, symtab)

    # -- Step 9: Write to disk and make executable --
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(elf_bytes)
    # What: chmod +x so the kernel will execute it.
    current_mode = os.stat(output_path).st_mode
    os.chmod(output_path, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def link_bytes(
    input_bytes: List[bytes],
    entry_symbol: str = "_start",
    base_vaddr: int = DEFAULT_BASE_VADDR,
) -> bytes:
    """
    What: Link in-memory .o file bytes and return the executable bytes.
    Why:  Used by tests and the pipeline to avoid disk I/O.

    Args:
        input_bytes:  List of raw ELF64 .o file bytes.
        entry_symbol: Entry point symbol name.
        base_vaddr:   Base virtual address.

    Returns:
        Raw bytes of the linked ELF64 executable.
    """
    objects = [
        read_object_bytes(data, filename=f"<input_{i}>")
        for i, data in enumerate(input_bytes)
    ]

    symtab = SymbolTable()
    for obj_idx, obj in enumerate(objects):
        symtab.merge_object(obj, obj_idx)
    symtab.check_undefined()

    max_phdrs = 4
    header_size = Elf64Ehdr.SIZE + max_phdrs * Elf64Phdr.SIZE

    layout = compute_layout(objects, base_vaddr, file_header_size=header_size)
    _assign_symbol_vaddrs(objects, layout, symtab)
    apply_relocations(objects, layout, symtab)

    all_globals = symtab.all_globals()
    if entry_symbol not in all_globals:
        raise LinkError(f"entry point symbol '{entry_symbol}' not found")
    entry_vaddr = all_globals[entry_symbol].vaddr

    return _build_executable(layout, entry_vaddr, base_vaddr, header_size, symtab)


# =============================================================================
# SECTION 2 -- Symbol Address Assignment
# =============================================================================

def _assign_symbol_vaddrs(
    objects: List[ElfObject],
    layout: OutputLayout,
    symtab: SymbolTable,
) -> None:
    """
    What: Compute and assign virtual addresses for all symbols based on
          the output layout.
    Why:  Each symbol's vaddr = its input section's placed vaddr + the
          symbol's offset within that section.
    """
    for obj_idx, obj in enumerate(objects):
        for sym_idx, sym in enumerate(obj.symbols):
            if sym.section_idx == SHN_UNDEF or sym.section_idx >= len(obj.sections):
                continue
            if sym_idx == 0 and sym.name == "" and sym.section_idx == SHN_UNDEF:
                continue

            # What: Find this symbol's section in the layout.
            placement = layout.placement_map.get((obj_idx, sym.section_idx))
            if placement is None:
                continue

            vaddr = placement.vaddr + sym.value

            if sym.binding == STB_LOCAL:
                symtab.set_local_vaddr(obj_idx, sym_idx, vaddr)
            elif sym.name:
                symtab.set_vaddr(sym.name, vaddr)


# =============================================================================
# SECTION 3 -- Executable Builder
# =============================================================================

def _build_executable(
    layout: OutputLayout,
    entry_vaddr: int,
    base_vaddr: int,
    header_size: int,
    symtab: Optional[SymbolTable] = None,
) -> bytes:
    """
    What: Build the final ELF64 executable bytes from the resolved layout.
    Why:  Uses Pass 2.16's ElfWriter to produce structurally correct ELF
          with program headers, section headers, and all data.
    """
    writer = ElfWriter()

    # What: Add each output section as an ElfSection.
    # Why:  The writer needs sections to build section headers and program headers.
    section_indices: dict[str, int] = {}
    section_name_to_writer_idx: dict[str, int] = {}
    for out_sec in layout.sections:
        if out_sec.type_ == SHT_NOBITS:
            sec = make_bss_section(out_sec.size, addralign=out_sec.addralign)
        else:
            sec = ElfSection(
                name=out_sec.name,
                type_=SHT_PROGBITS,
                flags=out_sec.flags,
                data=bytes(out_sec.data),
                addralign=out_sec.addralign,
            )
        idx = writer.add_section(sec)
        section_indices[out_sec.name] = idx
        section_name_to_writer_idx[out_sec.name] = idx

    # What: Add resolved global symbols to the output .symtab.
    # Why:  readelf and debuggers need the symbol table to map addresses to names.
    #       Without symbols, `readelf -s` shows nothing useful.
    if symtab is not None:
        for name, rsym in symtab.all_globals().items():
            # What: Find which output section this symbol belongs to.
            placement = layout.placement_map.get(
                (rsym.object_idx, rsym.section_idx)
            )
            if placement is None:
                continue
            out_sec_name = placement.output_section_name
            writer_sec_idx = section_name_to_writer_idx.get(out_sec_name)
            if writer_sec_idx is None:
                continue

            # What: Compute the symbol's offset within the output section.
            sym_offset = placement.offset_in_output + rsym.offset_in_section
            writer.add_symbol(
                name=name,
                section_idx=writer_sec_idx,
                offset=sym_offset,
                size=rsym.size,
                binding=rsym.binding,
                type_=rsym.type_,
            )

    # What: Compute entry point offset within .text section.
    # Why:  ElfWriter.set_entry_point takes an offset within .text, not a vaddr.
    #       The writer adds the .text vaddr itself.
    text_out = None
    for out_sec in layout.sections:
        if out_sec.name == ".text":
            text_out = out_sec
            break

    if text_out is not None:
        entry_offset_in_text = entry_vaddr - text_out.vaddr
        writer.set_entry_point(entry_offset_in_text)
    else:
        writer.set_entry_point(0)

    return writer.build_executable()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/linker.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: link, link_objects, link_bytes
# contract-2.16: uses ElfWriter.build_executable() for final binary
# contract-2.17: input .o files contain encoded machine code
# contract-2.19: runtime .o provides __ubeloer_runtime_init, syscall stubs
# contract-2.20: crt0.o provides _start entry point
# contract-2.21: Stage 1 calls link() with all .o files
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
# Lines:      325
