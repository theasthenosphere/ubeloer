"""
UBELoER v4.0.0 Phase 2.18 -- Symbol Table Resolution
======================================================
What: Merges symbol tables from multiple ET_REL .o files and resolves
      all cross-object references. Detects undefined symbols (link error)
      and multiple definitions (link error unless STB_WEAK).
Why:  Symbol resolution is the core semantic operation of linking. Each
      .o file declares symbols (functions, data) and references symbols
      from other files. The linker must match every reference to exactly
      one definition.

Resolution rules (System V ABI):
    - STB_LOCAL symbols are visible only within their defining object.
      They never participate in cross-object resolution.
    - STB_GLOBAL symbols are visible across all objects. Two objects both
      defining the same GLOBAL symbol is a link error (multiple definition).
    - STB_WEAK symbols are like GLOBAL but lower precedence. A GLOBAL
      definition overrides a WEAK one. Two WEAK definitions: first wins.
      A WEAK reference with no definition resolves to 0 (not an error).

Interface contract:
    - elf_reader.py provides ElfObject with ParsedSymbol lists.
    - relocator.py queries the resolved address of each symbol.
    - layout.py assigns section virtual addresses that feed into resolution.

Owns: LinkError, ResolvedSymbol, SymbolTable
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
    STB_LOCAL, STB_GLOBAL, STB_WEAK,
    STT_NOTYPE, STT_SECTION,
    SHN_UNDEF, SHN_ABS,
)

from .elf_reader import ElfObject, ParsedSymbol


# =============================================================================
# SECTION 1 -- Link Error
# =============================================================================

class LinkError(Exception):
    """
    What: Raised when symbol resolution fails irrecoverably.
    Why:  Undefined symbols, multiple definitions, or relocation overflow
          are fatal link errors. The error message identifies the problem
          symbol and the conflicting object files.
    """
    pass


# =============================================================================
# SECTION 2 -- Resolved Symbol
# =============================================================================

@dataclass
class ResolvedSymbol:
    """
    What: A symbol with its final resolved virtual address.
    Why:  After section layout assigns virtual addresses, each defined symbol
          gets vaddr = section_vaddr + symbol_offset_within_section. The
          relocator reads this to patch machine code.
    """
    name: str                 # What: Symbol name
    vaddr: int                # What: Final virtual address (0 until layout)
    size: int                 # What: Symbol size in bytes
    binding: int              # What: STB_LOCAL / STB_GLOBAL / STB_WEAK
    type_: int                # What: STT_FUNC / STT_OBJECT / ...
    # What: Which object + section defined this symbol.
    # Why:  For diagnostics and for computing the vaddr during layout.
    object_idx: int           # What: Index into the linker's object list
    section_idx: int          # What: Section index within that object
    offset_in_section: int    # What: Byte offset within the section


# =============================================================================
# SECTION 3 -- Symbol Table
# =============================================================================

class SymbolTable:
    """
    What: Merged symbol table across all input objects.
    Why:  The linker builds one SymbolTable from all .o files, resolves
          cross-object references, and then the relocator queries it for
          each relocation target.
    """

    def __init__(self) -> None:
        # What: Map from symbol name to its definition.
        # Why:  Only GLOBAL and WEAK symbols participate in cross-object
        #       resolution. LOCAL symbols are tracked per-object.
        self._globals: Dict[str, ResolvedSymbol] = {}

        # What: Per-object local symbol lists.
        # Why:  LOCAL symbols are only visible within their defining object.
        #       Indexed by (object_idx, original_symbol_idx).
        self._locals: Dict[Tuple[int, int], ResolvedSymbol] = {}

        # What: Track which object+symbol_idx contributed each definition.
        # Why:  For multiple-definition diagnostics.
        self._definition_sources: Dict[str, str] = {}

        # What: Undefined references collected during merge.
        # Why:  After all objects are merged, any name still in this set
        #       that wasn't resolved is a link error.
        self._undefined: Dict[str, str] = {}  # name -> first referencing file

    def merge_object(self, obj: ElfObject, object_idx: int) -> None:
        """
        What: Add all symbols from one ElfObject into the merged table.
        Why:  Called once per input .o file. Symbols are classified as
              LOCAL (stored per-object) or GLOBAL/WEAK (merged globally).

        Args:
            obj:        Parsed .o file.
            object_idx: Index of this object in the linker's input list.
        """
        for sym_idx, sym in enumerate(obj.symbols):
            # What: Skip the null symbol (index 0 in every .symtab).
            if sym_idx == 0 and sym.name == "" and sym.section_idx == SHN_UNDEF:
                continue

            # What: Skip section symbols -- they're internal bookkeeping.
            if sym.type_ == STT_SECTION:
                continue

            # What: Skip empty-named symbols that are not meaningful.
            if not sym.name:
                continue

            is_defined = sym.section_idx != SHN_UNDEF

            if sym.binding == STB_LOCAL:
                # What: LOCAL symbols are only visible within their object.
                if is_defined:
                    resolved = ResolvedSymbol(
                        name=sym.name,
                        vaddr=0,  # What: Assigned during layout.
                        size=sym.size,
                        binding=sym.binding,
                        type_=sym.type_,
                        object_idx=object_idx,
                        section_idx=sym.section_idx,
                        offset_in_section=sym.value,
                    )
                    self._locals[(object_idx, sym_idx)] = resolved
                # What: Undefined LOCAL is unusual but harmless -- ignore.
                continue

            # What: GLOBAL or WEAK symbol.
            if is_defined:
                self._add_definition(sym, object_idx, obj.filename)
            else:
                # What: Undefined reference -- record for later checking.
                if sym.name not in self._globals and sym.name not in self._undefined:
                    self._undefined[sym.name] = obj.filename

    def _add_definition(
        self, sym: ParsedSymbol, object_idx: int, filename: str,
    ) -> None:
        """
        What: Register a defined GLOBAL or WEAK symbol.
        Why:  Handles the conflict rules: GLOBAL+GLOBAL = error,
              GLOBAL overrides WEAK, WEAK+WEAK = first wins.
        """
        existing = self._globals.get(sym.name)
        resolved = ResolvedSymbol(
            name=sym.name,
            vaddr=0,
            size=sym.size,
            binding=sym.binding,
            type_=sym.type_,
            object_idx=object_idx,
            section_idx=sym.section_idx,
            offset_in_section=sym.value,
        )

        if existing is None:
            # What: First definition -- accept.
            self._globals[sym.name] = resolved
            self._definition_sources[sym.name] = filename
            # What: Remove from undefined if it was previously referenced.
            self._undefined.pop(sym.name, None)
        elif sym.binding == STB_WEAK and existing.binding != STB_WEAK:
            # What: Existing is GLOBAL, new is WEAK -- existing wins.
            pass
        elif sym.binding != STB_WEAK and existing.binding == STB_WEAK:
            # What: Existing is WEAK, new is GLOBAL -- new wins.
            self._globals[sym.name] = resolved
            self._definition_sources[sym.name] = filename
        elif sym.binding == STB_WEAK and existing.binding == STB_WEAK:
            # What: Both WEAK -- first definition wins (per System V ABI).
            pass
        else:
            # What: Both GLOBAL -- multiple definition error.
            raise LinkError(
                f"multiple definition of '{sym.name}': "
                f"defined in '{self._definition_sources[sym.name]}' "
                f"and '{filename}'"
            )

    def check_undefined(self) -> None:
        """
        What: Verify that all referenced symbols have been defined.
        Why:  After all objects are merged, any name still in _undefined
              that has no entry in _globals is a link error.

        Raises:
            LinkError: With a list of all undefined symbols.
        """
        truly_undefined = []
        for name, referencing_file in self._undefined.items():
            if name not in self._globals:
                truly_undefined.append((name, referencing_file))

        if truly_undefined:
            lines = [f"undefined symbol '{n}' (referenced by '{f}')"
                     for n, f in truly_undefined]
            raise LinkError(
                f"link failed: {len(truly_undefined)} undefined symbol(s):\n"
                + "\n".join(f"  - {line}" for line in lines)
            )

    def resolve(self, name: str, object_idx: int = -1, sym_idx: int = -1) -> ResolvedSymbol:
        """
        What: Look up a symbol by name, checking globals first then locals.
        Why:  The relocator needs the resolved address of each relocation
              target. For cross-object references, the name is in _globals.
              For local references within the same object, check _locals.

        Args:
            name:       Symbol name to resolve.
            object_idx: The object making the reference (for local lookup).
            sym_idx:    The original symbol index (for local lookup).

        Returns:
            ResolvedSymbol with the definition info.

        Raises:
            LinkError: If the symbol cannot be found.
        """
        # What: Try global/weak resolution first.
        if name in self._globals:
            return self._globals[name]

        # What: Try local resolution within the same object.
        local = self._locals.get((object_idx, sym_idx))
        if local is not None:
            return local

        # What: Try finding any local with matching name in same object.
        for (oi, si), rsym in self._locals.items():
            if oi == object_idx and rsym.name == name:
                return rsym

        raise LinkError(f"undefined symbol '{name}' during relocation")

    def resolve_by_obj_sym_idx(
        self, object_idx: int, sym_idx: int, symbols: List[ParsedSymbol],
    ) -> ResolvedSymbol:
        """
        What: Resolve a relocation target given the object and symbol index.
        Why:  Relocations reference symbols by index within the object's
              .symtab. This method handles the indirection: look up the
              symbol name, then resolve it.

        Args:
            object_idx: Which input object.
            sym_idx:    Symbol index within that object's .symtab.
            symbols:    The object's parsed symbol list.
        """
        if sym_idx < 0 or sym_idx >= len(symbols):
            raise LinkError(
                f"relocation references symbol index {sym_idx} "
                f"but object has only {len(symbols)} symbols"
            )

        sym = symbols[sym_idx]

        # What: Null symbol -- should not happen in well-formed relocs.
        if sym_idx == 0 and sym.name == "" and sym.section_idx == SHN_UNDEF:
            raise LinkError("relocation references the null symbol (index 0)")

        # What: Section symbol -- resolve to the section's base address.
        if sym.type_ == STT_SECTION:
            # What: Return a synthetic resolved symbol for the section.
            return ResolvedSymbol(
                name=f"<section:{sym.section_idx}>",
                vaddr=0,  # What: Caller must add section base address.
                size=0,
                binding=STB_LOCAL,
                type_=STT_SECTION,
                object_idx=object_idx,
                section_idx=sym.section_idx,
                offset_in_section=0,
            )

        return self.resolve(sym.name, object_idx=object_idx, sym_idx=sym_idx)

    def all_globals(self) -> Dict[str, ResolvedSymbol]:
        """What: Return all resolved global/weak symbols. Why: For entry point lookup."""
        return dict(self._globals)

    def set_vaddr(self, name: str, vaddr: int) -> None:
        """
        What: Update a global symbol's virtual address after layout.
        Why:  Layout assigns section vaddrs; symbols get section_vaddr + offset.
        """
        if name in self._globals:
            self._globals[name].vaddr = vaddr

    def set_local_vaddr(self, object_idx: int, sym_idx: int, vaddr: int) -> None:
        """
        What: Update a local symbol's virtual address after layout.
        Why:  Same as set_vaddr but for per-object locals.
        """
        key = (object_idx, sym_idx)
        if key in self._locals:
            self._locals[key].vaddr = vaddr


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/symbol_resolver.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# exports: SymbolTable, ResolvedSymbol, LinkError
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
# Lines:      344
