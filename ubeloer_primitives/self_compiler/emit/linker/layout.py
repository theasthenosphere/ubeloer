"""
UBELoER v4.0.0 Phase 2.18 -- Section Layout / Address Assignment
==================================================================
What: Decides where each section from each input .o file lands in the
      output executable's virtual address space. Concatenates like-named
      sections in input order.
Why:  Before relocations can be resolved, every section needs a known
      virtual address. The layout also determines which sections become
      PT_LOAD segments and their file offsets.

Layout strategy:
    Base address: 0x400000 (matches Pass 2.16 ET_EXEC default)
    Section order: .text, .rodata, .data, .bss
    Alignment: page-aligned (4096) at PT_LOAD boundaries
    Within each output section: per-object input sections concatenated
    in input order, each aligned to its sh_addralign.

Interface contract:
    - elf_reader.py provides ElfObject with ParsedSection lists.
    - symbol_resolver.py queries section_vaddrs to compute symbol vaddrs.
    - relocator.py uses section_vaddrs to compute relocation targets.
    - linker.py uses the OutputLayout to build the final executable.

Owns: InputSectionPlacement, OutputSection, OutputLayout, compute_layout
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    SHT_PROGBITS, SHT_NOBITS, SHT_NULL,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
)

from .elf_reader import ElfObject, ParsedSection


# =============================================================================
# SECTION 1 -- Constants
# =============================================================================

# What: Default base virtual address for the executable.
# Why:  Matches the traditional Linux x86-64 default and Pass 2.16's convention.
DEFAULT_BASE_VADDR = 0x400000

# What: Page size for segment alignment.
# Why:  Linux x86-64 uses 4K pages. PT_LOAD segments must be page-aligned.
PAGE_SIZE = 0x1000

# What: Canonical section ordering for the output executable.
# Why:  Text (code) first, then read-only data, then read-write data, then BSS.
#       This minimizes the number of PT_LOAD segments needed: one R+X, one R,
#       one R+W. Sections not in this list go after BSS.
SECTION_ORDER = [".text", ".rodata", ".data", ".bss"]


# =============================================================================
# SECTION 2 -- Data Structures
# =============================================================================

@dataclass
class InputSectionPlacement:
    """
    What: Records where a specific input section (from a specific object)
          ends up in the output.
    Why:  The relocator needs to know the base vaddr of each input section
          to compute relocation targets. The linker uses this to concatenate
          section data.
    """
    object_idx: int             # What: Index of the source object
    section_idx: int            # What: Section index within that object
    output_section_name: str    # What: Which output section this merges into
    offset_in_output: int       # What: Byte offset within the output section
    size: int                   # What: Size of this input section's contribution
    vaddr: int                  # What: Virtual address of this input section's start


@dataclass
class OutputSection:
    """
    What: An output section in the final executable, composed of merged
          input sections from multiple objects.
    Why:  The layout produces one OutputSection per canonical section name.
          The linker concatenates the data and the ELF writer emits it.
    """
    name: str                   # What: Section name (e.g., ".text")
    vaddr: int                  # What: Virtual address of the section start
    size: int                   # What: Total size in bytes
    data: bytearray             # What: Concatenated section data
    flags: int                  # What: SHF_* flags for the output section
    addralign: int              # What: Maximum alignment of any input section
    type_: int                  # What: SHT_PROGBITS or SHT_NOBITS
    # What: The individual input sections that compose this output section.
    placements: List[InputSectionPlacement] = field(default_factory=list)


@dataclass
class OutputLayout:
    """
    What: Complete layout of the output executable.
    Why:  Contains all output sections with their vaddrs and data,
          plus a mapping from (object_idx, section_idx) to placement
          so the relocator can find any input section's base vaddr.
    """
    sections: List[OutputSection]                              # What: Ordered output sections
    placement_map: Dict[Tuple[int, int], InputSectionPlacement]  # What: (obj, sec) -> placement
    base_vaddr: int                                             # What: Executable base address
    # What: Total size of loadable content (for computing file offsets).
    total_loadable_size: int = 0


# =============================================================================
# SECTION 3 -- Section Classification
# =============================================================================

def _classify_section(sec: ParsedSection) -> Optional[str]:
    """
    What: Determine which output section a given input section should merge into.
    Why:  Sections are merged by name (.text + .text -> .text, etc.). Only
          sections with SHF_ALLOC are loadable; non-ALLOC sections (symtab,
          strtab, rela) are not placed in the output.

    Returns:
        Output section name, or None if the section should be skipped.
    """
    # What: Only ALLOC sections go into the executable.
    if not (sec.flags & SHF_ALLOC):
        return None

    # What: Skip null sections.
    if sec.type_ == SHT_NULL:
        return None

    # What: Map by canonical name if it matches.
    if sec.name in SECTION_ORDER:
        return sec.name

    # What: Classify by flags if name doesn't match a canonical name.
    if sec.flags & SHF_EXECINSTR:
        return ".text"
    elif sec.flags & SHF_WRITE:
        if sec.type_ == SHT_NOBITS:
            return ".bss"
        return ".data"
    else:
        return ".rodata"


# =============================================================================
# SECTION 4 -- Layout Computation
# =============================================================================

def compute_layout(
    objects: List[ElfObject],
    base_vaddr: int = DEFAULT_BASE_VADDR,
    file_header_size: int = 0,
) -> OutputLayout:
    """
    What: Assign virtual addresses to all loadable sections from all input
          objects, producing the output layout.
    Why:  This is the spatial planning step of linking. Every section gets a
          vaddr; every symbol's vaddr can then be computed as
          section_vaddr + symbol_offset.

    Args:
        objects:          List of parsed .o files.
        base_vaddr:       Base virtual address for the executable.
        file_header_size: Bytes reserved at the start for ELF header + phdrs.
                          The first section's vaddr = base_vaddr + file_header_size.

    Returns:
        OutputLayout with all sections placed.
    """
    # -- Step 1: Collect all input sections, grouped by output section name --
    # What: Map from output section name to list of (object_idx, section_idx, section).
    grouped: Dict[str, List[Tuple[int, int, ParsedSection]]] = {}

    for obj_idx, obj in enumerate(objects):
        for sec_idx, sec in enumerate(obj.sections):
            output_name = _classify_section(sec)
            if output_name is None:
                continue
            grouped.setdefault(output_name, []).append((obj_idx, sec_idx, sec))

    # -- Step 2: Order output sections canonically --
    ordered_names: List[str] = []
    for name in SECTION_ORDER:
        if name in grouped:
            ordered_names.append(name)
    # What: Append any non-canonical names at the end.
    for name in sorted(grouped.keys()):
        if name not in ordered_names:
            ordered_names.append(name)

    # -- Step 3: Assign addresses --
    output_sections: List[OutputSection] = []
    placement_map: Dict[Tuple[int, int], InputSectionPlacement] = {}
    current_vaddr = base_vaddr + file_header_size

    # What: Align to page boundary for the first section.
    if current_vaddr % PAGE_SIZE != 0:
        current_vaddr = (current_vaddr + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)

    for name in ordered_names:
        inputs = grouped[name]

        # What: Determine output section flags (union of all input flags).
        out_flags = 0
        out_type = SHT_PROGBITS
        max_align = 1

        for _, _, sec in inputs:
            out_flags |= sec.flags
            if sec.type_ == SHT_NOBITS:
                out_type = SHT_NOBITS
            max_align = max(max_align, sec.addralign)

        # What: Page-align between sections with different permissions.
        # Why:  Text (R+X) and data (R+W) need different PT_LOAD segments.
        if output_sections:
            prev = output_sections[-1]
            prev_perm = prev.flags & (SHF_EXECINSTR | SHF_WRITE)
            this_perm = out_flags & (SHF_EXECINSTR | SHF_WRITE)
            if prev_perm != this_perm:
                # What: Align to page boundary for new permission region.
                if current_vaddr % PAGE_SIZE != 0:
                    current_vaddr = (current_vaddr + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)

        # What: Align section start to its alignment requirement.
        if current_vaddr % max_align != 0:
            current_vaddr = (current_vaddr + max_align - 1) & ~(max_align - 1)

        section_start = current_vaddr
        section_data = bytearray()
        placements: List[InputSectionPlacement] = []

        for obj_idx, sec_idx, sec in inputs:
            # What: Align this input section's contribution within the output.
            align = max(sec.addralign, 1)
            offset_in_output = len(section_data)
            if offset_in_output % align != 0:
                padding = align - (offset_in_output % align)
                section_data.extend(b'\x00' * padding)
                offset_in_output += padding

            input_vaddr = section_start + offset_in_output

            # What: Append section data (or allocate BSS space).
            if sec.type_ == SHT_NOBITS:
                input_size = sec.size
                section_data.extend(b'\x00' * input_size)
            else:
                input_size = len(sec.data)
                section_data.extend(sec.data)

            placement = InputSectionPlacement(
                object_idx=obj_idx,
                section_idx=sec_idx,
                output_section_name=name,
                offset_in_output=offset_in_output,
                size=input_size,
                vaddr=input_vaddr,
            )
            placements.append(placement)
            placement_map[(obj_idx, sec_idx)] = placement

        output_sec = OutputSection(
            name=name,
            vaddr=section_start,
            size=len(section_data),
            data=section_data,
            flags=out_flags,
            addralign=max_align,
            type_=out_type,
            placements=placements,
        )
        output_sections.append(output_sec)
        current_vaddr = section_start + len(section_data)

    total_loadable = current_vaddr - base_vaddr

    return OutputLayout(
        sections=output_sections,
        placement_map=placement_map,
        base_vaddr=base_vaddr,
        total_loadable_size=total_loadable,
    )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/layout.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: compute_layout, OutputLayout, OutputSection, InputSectionPlacement,
#          DEFAULT_BASE_VADDR, PAGE_SIZE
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
# Lines:      310
