"""
UBELoER v4.0.0 Phase 2.16 -- MicroopCrate to ELF Converter
============================================================
What: Converts a MicroopCrate (from self_compiler/mom/) into an ELF64
      binary -- either a relocatable .o file or a standalone executable.
Why:  This is the bridge between the compiler's MOM output and the ELF
      writer. Each MicroopFn becomes a .text symbol, each DataSegment
      becomes .rodata/.data content, and each Relocation becomes an
      ELF relocation entry.

Interface contract:
    - Input: MicroopCrate with pre-encoded machine code bytes in each
      MicroopFn (Pass 2.17 fills these). Until 2.17 lands, functions
      with no encoded bytes are stubbed with NOP instructions.
    - Output for Pass 2.18 (linker):
      * ET_REL with .text, .rodata, .data, .symtab, .strtab, .shstrtab,
        and .rela.text sections.
      * Relocation types: R_X86_64_64 (fn_addr), R_X86_64_PC32 (data_offset).
      * The linker resolves all relocations and produces the final executable.

Owns: crate_to_elf_relocatable, crate_to_elf_executable
Depends on: __future__, sys, os, typing, ubeloer_primitives
"""

from __future__ import annotations

import sys
import os
from typing import Dict, List, Optional, Tuple

# What: Add parent paths so we can import from the mom package.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from .elf_types import (
    STB_GLOBAL, STB_LOCAL,
    STT_FUNC, STT_OBJECT, STT_NOTYPE,
    R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
)
from .section_builder import (
    ElfSection, make_text_section, make_rodata_section, make_data_section,
    make_bss_section,
)
from .writer import ElfWriter


# =============================================================================
# SECTION 1 -- NOP Stub for Pre-2.17 Functions
# =============================================================================

# What: x86-64 NOP opcode (single byte).
# Why:  Before Pass 2.17 provides real machine code, we fill functions with
#       NOP sleds so the ELF is structurally valid and inspectable.
NOP_BYTE = b'\x90'


def _get_function_bytes(fn) -> bytes:
    """
    What: Extract or generate machine code bytes for a MicroopFn.
    Why:  If the function has pre-encoded machine code (set by Pass 2.17's
          encoder), use it. Otherwise, emit a NOP sled of appropriate size.

    The convention is: MicroopFn gains a `machine_code: bytes` attribute
    when Pass 2.17 encodes it. Until then, we use the microop count as a
    rough size estimate (1 NOP per microop).
    """
    # What: Check for pre-encoded machine code from Pass 2.17.
    machine_code = getattr(fn, 'machine_code', None)
    if machine_code is not None and len(machine_code) > 0:
        return machine_code

    # What: Stub with NOPs -- one byte per microop, minimum 1 byte.
    n = max(fn.microop_count(), 1)
    return NOP_BYTE * n


# =============================================================================
# SECTION 2 -- Relocatable Object File
# =============================================================================

def crate_to_elf_relocatable(crate) -> bytes:
    """
    What: Convert a MicroopCrate to an ET_REL (.o) ELF64 file.
    Why:  Produces an object file that Pass 2.18 (linker) can combine with
          others to produce a final executable. Each MicroopFn becomes a
          symbol in .text, each DataSegment becomes .rodata content.

    Integration contract (Pass 2.17):
        This function delegates machine code encoding to Pass 2.17's encode_fn()
        to produce correct .text bytes and TextRelocation entries. Relocation
        types and byte offsets come directly from the encoder -- NOT from the
        MOM-level Relocation objects, which use microop indices (not byte offsets)
        and coarse-grained kind strings (not ELF relocation types).

    Args:
        crate -- A MicroopCrate instance (from self_compiler/mom/microop.py).

    Returns:
        bytes -- The complete ELF64 relocatable object file.
    """
    # What: Import Pass 2.17 encoder for machine code generation.
    from ubeloer_primitives.self_compiler.emit.x86_64.encoder import (
        encode_fn, RelocationKind,
    )

    writer = ElfWriter()

    # What: Accumulate all function machine code into a single .text blob.
    # Why:  ELF convention: one .text section per object file, with symbols
    #       marking each function's offset within it.
    text_data = bytearray()
    # What: Track each function's offset within .text and its TextRelocations.
    fn_offsets: Dict[str, Tuple[int, int]] = {}  # name -> (offset, size)
    fn_text_relocs: Dict[str, list] = {}  # name -> List[TextRelocation]

    for module in crate.modules:
        # What: Build a function name table for CALL_DIRECT symbol resolution.
        fn_names: Dict[int, str] = {}
        for idx, fn in enumerate(module.functions):
            fn_names[idx] = fn.name

        for fn in module.functions:
            # What: Align each function to 16-byte boundary.
            # Why:  x86-64 functions are typically 16-byte aligned for
            #       instruction cache performance.
            align = 16
            if len(text_data) % align != 0:
                padding = align - (len(text_data) % align)
                text_data.extend(NOP_BYTE * padding)

            offset = len(text_data)

            # What: Check for pre-encoded machine code (set by builder or prior pass).
            machine_code = getattr(fn, 'machine_code', None)
            text_relocs = getattr(fn, '_text_relocations', None)

            if machine_code is not None and len(machine_code) > 0:
                # What: Use pre-encoded bytes and relocations directly.
                code = machine_code
                relocs = text_relocs if text_relocs is not None else []
            elif fn.microops:
                # What: Encode microops to machine code via Pass 2.17.
                # Why:  This is the primary path -- the encoder produces both the
                #       correct .text bytes AND the TextRelocation entries with
                #       accurate byte offsets and relocation kinds.
                try:
                    code, relocs = encode_fn(fn, fn_names)
                except Exception:
                    # What: Encoding failed -- fall back to NOP stub.
                    code = _get_function_bytes(fn)
                    relocs = []
            else:
                # What: Empty function -- NOP stub.
                code = _get_function_bytes(fn)
                relocs = []

            text_data.extend(code)
            fn_offsets[fn.name] = (offset, len(code))
            fn_text_relocs[fn.name] = relocs

    # What: Build .rodata from all module data segments.
    rodata_data = bytearray()
    data_offsets: Dict[str, int] = {}  # module_name -> offset in rodata

    for module in crate.modules:
        if module.data_segment.total_size() > 0:
            data_offsets[module.name] = len(rodata_data)
            rodata_data.extend(module.data_segment.data)

    # What: Add sections to writer.
    text_idx = -1
    rodata_idx = -1

    if len(text_data) > 0:
        text_sec = make_text_section(bytes(text_data))
        text_idx = writer.add_section(text_sec)

    if len(rodata_data) > 0:
        rodata_sec = make_rodata_section(bytes(rodata_data))
        rodata_idx = writer.add_section(rodata_sec)

    # What: Pass 2.24q6 -- collect same-file static mut symbols for .bss emission.
    # Why:  Same-file `static mut` variables need defined .bss symbols so the linker
    #       can resolve LOAD_EXTERN / STORE_EXTERN relocations against them. Without
    #       .bss entries, static muts are treated as undefined externals (like
    #       __ubeloer_argc from CRT0), but no other .o file defines them.
    bss_idx = -1
    bss_symbol_offsets: Dict[str, int] = {}  # sym_name -> offset in .bss
    bss_total_size = 0
    for module in crate.modules:
        for sidx, sym_name in enumerate(getattr(module, 'bss_symbols', [])):
            # REFUSE, do not silently zero. `.bss` is SHT_NOBITS: it occupies no
            # file bytes and therefore CANNOT carry a non-zero initializer. The
            # executable path writes real initializer bytes into `.data`, so
            # accepting one here would make the two emitters silently DISAGREE
            # about the same program -- the object file would zero exactly the
            # value the executable honours. Routing initialized statics into a
            # real `.data` section here is the eventual fix; until then this is a
            # refusal rather than a wrong answer.
            _inits = getattr(module, 'bss_inits', [])
            if sidx < len(_inits) and _inits[sidx] != 0:
                raise ValueError(
                    "relocatable output cannot represent a non-zero static "
                    f"initializer for '{sym_name}' (.bss is SHT_NOBITS); "
                    "use executable output")
            if sym_name not in bss_symbol_offsets:
                # What: Each static mut gets 8 bytes (qword) in .bss, aligned to 8.
                align = 8
                if bss_total_size % align != 0:
                    bss_total_size += align - (bss_total_size % align)
                bss_symbol_offsets[sym_name] = bss_total_size
                bss_total_size += 8  # What: All statics are 8 bytes (i64/usize/ptr).

    if bss_total_size > 0:
        bss_sec = make_bss_section(bss_total_size, addralign=8)
        bss_idx = writer.add_section(bss_sec)

    # What: Add symbols for each function.
    sym_indices: Dict[str, int] = {}  # fn_name -> symbol index

    for fn_name, (offset, size) in fn_offsets.items():
        sym_idx = writer.add_symbol(
            name=fn_name,
            section_idx=text_idx,
            offset=offset,
            size=size,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        sym_indices[fn_name] = sym_idx

    # What: Pass 2.24q6 -- add defined symbols for .bss statics.
    # Why:  Each same-file static mut needs a globally-visible symbol defined
    #       in .bss so that LOAD_EXTERN / STORE_EXTERN relocations resolve to
    #       the correct memory address at link time.
    if bss_idx >= 0:
        for sym_name, bss_offset in bss_symbol_offsets.items():
            sym_idx = writer.add_symbol(
                name=sym_name,
                section_idx=bss_idx,
                offset=bss_offset,
                size=8,
                binding=STB_GLOBAL,
                type_=STT_OBJECT,
            )
            sym_indices[sym_name] = sym_idx

    # What: Pre-register __data_segment+N symbols pointing into .rodata.
    # Why:  The encoder produces TextRelocations with symbol names like
    #       "__data_segment+8", "__data_segment+16", etc. These reference byte
    #       offsets within the module's DataSegment. By creating defined symbols
    #       at those offsets within .rodata, the linker can resolve them instead
    #       of leaving them as unresolved SHN_UNDEF entries (Bug B2, Pass 2.22).
    if rodata_idx >= 0:
        # What: Scan fn_text_relocs (populated during encoding above) to
        #       discover __data_segment+N symbol names that need resolution.
        # Why:  These relocations are in the local fn_text_relocs dict, NOT on
        #       fn._text_relocations (which is set by the builder, not encode_fn).
        data_seg_symbols: set = set()
        for fn_name, relocs in fn_text_relocs.items():
            for tr in relocs:
                if tr.symbol.startswith("__data_segment+"):
                    data_seg_symbols.add(tr.symbol)

        # What: Create a defined symbol for each unique __data_segment+N.
        for sym_name in data_seg_symbols:
            if sym_name in sym_indices:
                continue
            # What: Parse the byte offset from the symbol name.
            try:
                seg_offset = int(sym_name.split("+", 1)[1])
            except (IndexError, ValueError):
                continue
            # What: The offset IS the absolute offset within concatenated .rodata
            #       because the encoder uses per-module DataSegment offsets and
            #       modules are concatenated in order (matching data_offsets).
            #       For multi-module crates, we'd need module attribution; for
            #       Stage 1 (single module), seg_offset is the rodata offset.
            sym_idx = writer.add_symbol(
                name=sym_name,
                section_idx=rodata_idx,
                offset=seg_offset,
                size=0,
                binding=STB_LOCAL,
                type_=STT_OBJECT,
            )
            sym_indices[sym_name] = sym_idx

    # What: Process TextRelocation entries from the encoder.
    # Why:  The encoder (Pass 2.17) produces byte-accurate relocation offsets
    #       and correct relocation kinds (PLT32 for calls, PC32 for data refs,
    #       64 for absolute addresses). We map these 1:1 to Elf64Rela entries.
    #       This replaces the old approach that used MOM-level Relocation objects
    #       with microop-index-based offsets and coarse "fn_addr"/"data_offset" kinds.
    for fn_name, relocs in fn_text_relocs.items():
        if not relocs or fn_name not in fn_offsets:
            continue

        fn_offset, _ = fn_offsets[fn_name]

        for tr in relocs:
            # What: Look up or create the target symbol.
            target_sym_idx = sym_indices.get(tr.symbol)
            if target_sym_idx is None:
                # What: External symbol -- add as undefined.
                target_sym_idx = writer.add_symbol(
                    name=tr.symbol,
                    section_idx=-1,  # What: SHN_UNDEF -- linker resolves this.
                    offset=0,
                    size=0,
                    binding=STB_GLOBAL,
                    type_=STT_NOTYPE,
                )
                sym_indices[tr.symbol] = target_sym_idx

            # What: Map encoder RelocationKind to ELF relocation type.
            if tr.kind == RelocationKind.R_X86_64_PLT32:
                rela_type = R_X86_64_PLT32
            elif tr.kind == RelocationKind.R_X86_64_PC32:
                rela_type = R_X86_64_PC32
            elif tr.kind == RelocationKind.R_X86_64_64:
                rela_type = R_X86_64_64
            else:
                rela_type = R_X86_64_PLT32  # What: Safe default for calls.

            # What: Compute the absolute offset within .text.
            # Why:  tr.offset is relative to the function's .text bytes.
            #       Add the function's base offset within the concatenated
            #       .text section.
            abs_offset = fn_offset + tr.offset

            writer.add_relocation(
                section_idx=text_idx,
                offset=abs_offset,
                sym_idx=target_sym_idx,
                type_=rela_type,
                addend=tr.addend,
            )

    return writer.build_relocatable()


# =============================================================================
# SECTION 3 -- Standalone Executable
# =============================================================================

def crate_to_elf_executable(crate, entry: str = "_start") -> bytes:
    """
    What: Convert a MicroopCrate to an ET_EXEC ELF64 executable.
    Why:  Produces a standalone binary for x86-64 Linux that can be directly
          executed. All functions are statically linked in-process (no
          external linker needed).

    Args:
        crate -- A MicroopCrate instance.
        entry -- Name of the entry-point function (default "_start").

    Returns:
        bytes -- The complete ELF64 executable.

    Note:
        Instruction encoding is Pass 2.17's responsibility. Until then,
        functions are stubbed with NOPs. The entry-point function MUST have
        pre-encoded machine code for the executable to actually run correctly.
    """
    writer = ElfWriter()

    # What: Accumulate code into .text, same as relocatable.
    text_data = bytearray()
    fn_offsets: Dict[str, Tuple[int, int]] = {}

    for module in crate.modules:
        for fn in module.functions:
            align = 16
            if len(text_data) % align != 0:
                padding = align - (len(text_data) % align)
                text_data.extend(NOP_BYTE * padding)

            offset = len(text_data)
            code = _get_function_bytes(fn)
            text_data.extend(code)
            fn_offsets[fn.name] = (offset, len(code))

    # What: Build .rodata from data segments.
    rodata_data = bytearray()
    for module in crate.modules:
        if module.data_segment.total_size() > 0:
            rodata_data.extend(module.data_segment.data)

    # What: Add sections.
    text_idx = -1
    rodata_idx = -1

    if len(text_data) > 0:
        text_sec = make_text_section(bytes(text_data))
        text_idx = writer.add_section(text_sec)

    if len(rodata_data) > 0:
        rodata_sec = make_rodata_section(bytes(rodata_data))
        rodata_idx = writer.add_section(rodata_sec)

    # What: Add symbols.
    for fn_name, (offset, size) in fn_offsets.items():
        writer.add_symbol(
            name=fn_name,
            section_idx=text_idx,
            offset=offset,
            size=size,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )

    # What: Set entry point.
    # Why:  The kernel jumps to this address when the executable starts.
    if entry in fn_offsets:
        entry_offset, _ = fn_offsets[entry]
        writer.set_entry_point(entry_offset)
    else:
        # What: Default to start of .text if entry function not found.
        writer.set_entry_point(0)

    # What: No relocations in executable -- all addresses are resolved.
    # Why:  For a fully static executable, the writer assigns virtual
    #       addresses directly. External references would need a linker
    #       (Pass 2.18) or dynamic linking support (future work).

    return writer.build_executable()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/crate_to_elf.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# exports: crate_to_elf_relocatable, crate_to_elf_executable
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
# Lines:      441
