"""
UBELoER v4.0.0 Phase 2.18 -- Relocation Applier
==================================================
What: Patches machine code bytes with resolved symbol addresses. For each
      relocation in each input section, computes the target value and writes
      it into the output section data at the relocation offset.
Why:  Relocations are the deferred address bindings that make separate
      compilation possible. The encoder (Pass 2.17) emits placeholder
      displacements; the assembler (Pass 2.20) does the same. This module
      resolves them to final addresses.

Supported relocation types (System V x86-64 ABI):
    R_X86_64_64   -- S + A           write 8 bytes (absolute 64-bit)
    R_X86_64_PC32 -- S + A - P       write 4 bytes (PC-relative 32-bit)
    R_X86_64_PLT32 -- S + A - P      write 4 bytes (same as PC32 in static link)
    R_X86_64_32   -- S + A           write 4 bytes (zero-extend, range-checked)
    R_X86_64_32S  -- S + A           write 4 bytes (sign-extend, range-checked)

Where: S = symbol virtual address, A = addend, P = relocation site vaddr.

Interface contract:
    - layout.py provides OutputLayout with section vaddrs.
    - symbol_resolver.py provides the SymbolTable for address lookups.
    - elf_reader.py provides ElfObject with per-section relocation lists.

Owns: apply_relocations
Depends on: __future__, struct, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations

import struct
from typing import List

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
    R_X86_64_NONE, R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32,
    R_X86_64_32, R_X86_64_32S,
    STT_SECTION,
    SHN_UNDEF,
)

from .elf_reader import ElfObject, ParsedSection, ParsedRelocation
from .symbol_resolver import SymbolTable, ResolvedSymbol, LinkError
from .layout import OutputLayout, InputSectionPlacement


# =============================================================================
# SECTION 1 -- Relocation Application
# =============================================================================

def apply_relocations(
    objects: List[ElfObject],
    layout: OutputLayout,
    symtab: SymbolTable,
) -> None:
    """
    What: Walk all relocations in all input objects and patch the output
          section data in-place.
    Why:  After layout assigns vaddrs, every relocation can be fully resolved.
          This modifies layout.sections[*].data directly.

    Args:
        objects: The original parsed .o files (for symbol/relocation data).
        layout:  The output layout (sections with vaddrs and mutable data).
        symtab:  The merged symbol table with resolved addresses.

    Raises:
        LinkError: On unresolvable relocations or overflow.
    """
    for obj_idx, obj in enumerate(objects):
        for sec_idx, sec in enumerate(obj.sections):
            if not sec.relocations:
                continue

            # What: Find the placement of this section in the output.
            placement = layout.placement_map.get((obj_idx, sec_idx))
            if placement is None:
                # What: This section was not placed (non-ALLOC). Skip.
                continue

            # What: Find the output section that this placement belongs to.
            out_sec = None
            for osec in layout.sections:
                if osec.name == placement.output_section_name:
                    out_sec = osec
                    break
            if out_sec is None:
                continue

            _apply_section_relocations(
                relocs=sec.relocations,
                obj=obj,
                obj_idx=obj_idx,
                sec_idx=sec_idx,
                placement=placement,
                out_data=out_sec.data,
                objects=objects,
                layout=layout,
                symtab=symtab,
            )


def _apply_section_relocations(
    relocs: List[ParsedRelocation],
    obj: ElfObject,
    obj_idx: int,
    sec_idx: int,
    placement: InputSectionPlacement,
    out_data: bytearray,
    objects: List[ElfObject],
    layout: OutputLayout,
    symtab: SymbolTable,
) -> None:
    """
    What: Apply all relocations for one input section.
    Why:  Factored out for clarity. Each relocation modifies bytes in the
          output section's data buffer.
    """
    for reloc in relocs:
        # What: Compute the virtual address of the relocation site (P).
        # Why:  P = placement.vaddr + reloc.offset (offset within input section).
        P = placement.vaddr + reloc.offset

        # What: Compute the output offset for writing.
        # Why:  Within out_data, this section starts at placement.offset_in_output.
        write_offset = placement.offset_in_output + reloc.offset

        # What: Resolve the target symbol to get its virtual address (S).
        try:
            resolved = symtab.resolve_by_obj_sym_idx(
                obj_idx, reloc.symbol_idx, obj.symbols
            )
        except LinkError:
            sym_name = "<unknown>"
            if reloc.symbol_idx < len(obj.symbols):
                sym_name = obj.symbols[reloc.symbol_idx].name
            raise LinkError(
                f"unresolvable relocation in '{obj.filename}' section "
                f"'{obj.sections[sec_idx].name}' at offset {reloc.offset}: "
                f"symbol '{sym_name}' not found"
            )

        # What: Get the symbol's virtual address.
        if resolved.type_ == STT_SECTION:
            # What: Section symbol -- resolve via placement map.
            sec_placement = layout.placement_map.get(
                (resolved.object_idx, resolved.section_idx)
            )
            if sec_placement is None:
                raise LinkError(
                    f"section symbol references unplaced section "
                    f"(object {resolved.object_idx}, section {resolved.section_idx})"
                )
            S = sec_placement.vaddr
        else:
            S = resolved.vaddr

        A = reloc.addend

        # What: Dispatch by relocation type.
        if reloc.type_ == R_X86_64_NONE:
            continue

        elif reloc.type_ == R_X86_64_64:
            # What: S + A, write 8 bytes (little-endian).
            value = S + A
            _write_u64(out_data, write_offset, value)

        elif reloc.type_ in (R_X86_64_PC32, R_X86_64_PLT32):
            # What: S + A - P, write 4 bytes (signed 32-bit, little-endian).
            # Why:  PLT32 is identical to PC32 in static linking (no PLT stub).
            value = S + A - P
            if value < -(1 << 31) or value >= (1 << 31):
                sym_name = resolved.name
                raise LinkError(
                    f"relocation overflow for '{sym_name}': PC-relative "
                    f"displacement {value:#x} exceeds 32-bit range "
                    f"(S={S:#x}, A={A}, P={P:#x})"
                )
            _write_s32(out_data, write_offset, value)

        elif reloc.type_ == R_X86_64_32:
            # What: S + A, write 4 bytes (zero-extended, range-checked).
            value = S + A
            if value < 0 or value >= (1 << 32):
                raise LinkError(
                    f"relocation overflow for '{resolved.name}': "
                    f"value {value:#x} exceeds unsigned 32-bit range"
                )
            _write_u32(out_data, write_offset, value)

        elif reloc.type_ == R_X86_64_32S:
            # What: S + A, write 4 bytes (sign-extended, range-checked).
            value = S + A
            if value < -(1 << 31) or value >= (1 << 31):
                raise LinkError(
                    f"relocation overflow for '{resolved.name}': "
                    f"value {value:#x} exceeds signed 32-bit range"
                )
            _write_s32(out_data, write_offset, value)

        else:
            raise LinkError(
                f"unsupported relocation type {reloc.type_} "
                f"in '{obj.filename}' section '{obj.sections[sec_idx].name}'"
            )


# =============================================================================
# SECTION 2 -- Byte Writing Helpers
# =============================================================================

def _write_u64(buf: bytearray, offset: int, value: int) -> None:
    """
    What: Write an unsigned 64-bit little-endian value into a buffer.
    Why:  R_X86_64_64 relocations patch 8 bytes.
    """
    struct.pack_into('<Q', buf, offset, value & 0xFFFFFFFFFFFFFFFF)


def _write_u32(buf: bytearray, offset: int, value: int) -> None:
    """
    What: Write an unsigned 32-bit little-endian value into a buffer.
    Why:  R_X86_64_32 relocations patch 4 bytes (zero-extend).
    """
    struct.pack_into('<I', buf, offset, value & 0xFFFFFFFF)


def _write_s32(buf: bytearray, offset: int, value: int) -> None:
    """
    What: Write a signed 32-bit little-endian value into a buffer.
    Why:  R_X86_64_PC32 and PLT32 relocations patch 4 bytes (sign-extend).
    """
    struct.pack_into('<i', buf, offset, value)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/relocator.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: apply_relocations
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
# Lines:      253
