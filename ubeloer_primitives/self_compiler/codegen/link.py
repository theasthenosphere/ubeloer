"""
UBELoER v4.0.0 Phase 2.4 -- Module Linker
============================================
What: Resolves cross-module references in a BytecodeCrate. For each import,
      looks up the item in the target module's exports and patches Call
      instructions to reference the resolved function ID.
Why:  Individual modules are compiled independently and reference external
      symbols by name. The linker resolves these names to concrete IDs,
      producing a fully-linked BytecodeCrate with no unresolved symbols.

Resolution strategy:
    1. Build a global symbol table from all module exports.
    2. For each module, resolve each import against the global table.
    3. Walk all Call instructions and patch function ID operands from
       unresolved (name-based) to resolved (global ID).
    4. Error if any import remains unresolved.

Owns: LinkError, GlobalSymbol, link_crate, resolve_uses
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, BytecodeFn, BytecodeModule,
    BytecodeCrate, Import, Export, ConstEntry, ConstKind,
)


# =============================================================================
# SECTION 1 -- Error Types
# =============================================================================

class LinkError(Exception):
    """
    What: Error during module linking.
    Why:  Wraps unresolved symbol errors with context about which module
          and which import failed.
    """
    def __init__(self, message: str,
                 module_name: str = "",
                 symbol_name: str = "") -> None:
        self.module_name = module_name
        self.symbol_name = symbol_name
        super().__init__(message)


# =============================================================================
# SECTION 2 -- Global Symbol Table
# =============================================================================

@dataclass
class GlobalSymbol:
    """
    What: A resolved symbol in the global symbol table.
    Why:  After linking, all references point to a (module_idx, fn_idx) pair.
    """
    module_idx: int
    fn_idx: int
    kind: str = "fn"
    name: str = ""

    @property
    def global_id(self) -> int:
        """
        What: Compute a globally-unique function ID.
        Why:  For the flat bytecode format, each function needs a unique
              integer ID across all modules. We use module_idx * 10000 + fn_idx
              as a simple encoding. (Production would use a proper relocation
              table.)
        """
        return self.module_idx * 10000 + self.fn_idx


def _build_global_symbol_table(
    crate: BytecodeCrate,
) -> Dict[str, GlobalSymbol]:
    """
    What: Build a global symbol table from all module exports.
    Why:  The linker resolves imports by looking up names in this table.
    """
    table: Dict[str, GlobalSymbol] = {}

    for mod_idx, module in enumerate(crate.modules):
        for export in module.exports:
            symbol = GlobalSymbol(
                module_idx=mod_idx,
                fn_idx=export.fn_id if export.fn_id is not None else 0,
                kind=export.kind,
                name=export.item_name,
            )
            table[export.item_name] = symbol

            # What: Also register module-qualified names.
            qualified = f"{module.name}::{export.item_name}"
            table[qualified] = symbol

    return table


# =============================================================================
# SECTION 3 -- Linker
# =============================================================================

def link_crate(crate: BytecodeCrate) -> BytecodeCrate:
    """
    What: Resolve all cross-module references in a BytecodeCrate.
    Why:  Produces a linked crate where all Call instructions reference
          resolved function IDs. Raises LinkError if any import is unresolved.

    Algorithm:
        1. Build global symbol table from exports.
        2. For each module, resolve imports and patch Call instructions.
        3. Collect unresolved symbols and report.
    """
    symbol_table = _build_global_symbol_table(crate)
    errors: List[str] = []

    for mod_idx, module in enumerate(crate.modules):
        # What: Resolve imports.
        for imp in module.imports:
            qualified = f"{imp.module_name}::{imp.item_name}"
            if qualified not in symbol_table and imp.item_name not in symbol_table:
                errors.append(
                    f"Unresolved import: {qualified} in module '{module.name}'")

        # What: Patch Call instructions.
        _patch_module_calls(module, symbol_table)

    if errors:
        raise LinkError(
            f"Link failed with {len(errors)} unresolved symbol(s):\n"
            + "\n".join(f"  - {e}" for e in errors))

    return crate


def _patch_module_calls(module: BytecodeModule,
                        symbol_table: Dict[str, GlobalSymbol]) -> None:
    """
    What: Walk all Call instructions in a module and resolve fn references.
    Why:  Call instructions may reference functions by a placeholder ID or
          by name (via const table string). The linker resolves these to
          global function IDs.
    """
    # What: Build local fn name -> global ID lookup for this module.
    local_names: Dict[str, int] = {}
    for export in module.exports:
        if export.item_name in symbol_table:
            local_names[export.item_name] = (
                symbol_table[export.item_name].global_id)

    # What: Also resolve from const table entries that are fn_ref strings.
    fn_ref_const_to_global: Dict[int, int] = {}
    for const_idx, entry in enumerate(module.consts):
        if entry.type_tag == "fn_ref" and isinstance(entry.value, str):
            name = entry.value
            if name in symbol_table:
                fn_ref_const_to_global[const_idx] = (
                    symbol_table[name].global_id)
            elif name in local_names:
                fn_ref_const_to_global[const_idx] = local_names[name]

    for fn in module.functions:
        for i, instr in enumerate(fn.instructions):
            if instr.opcode == Opcode.CALL:
                fn_id, arg_regs, dest_reg = instr.operands
                # What: If fn_id is a local function index, map to global.
                if fn_id < len(module.functions):
                    fn_name = module.functions[fn_id].name
                    if fn_name in symbol_table:
                        resolved = symbol_table[fn_name].global_id
                        fn.instructions[i] = Instruction(
                            Opcode.CALL,
                            (resolved, arg_regs, dest_reg),
                            instr.source_span,
                        )
            # What: CALL_INDIRECT -- do NOT rewrite. The vreg field is a
            #       register number, not a fn_id; linking doesn't touch it.
            # Why:  Pass 2.22h -- indirect calls resolve at runtime, not link time.


# =============================================================================
# SECTION 4 -- Convenience: resolve_uses
# =============================================================================

def resolve_uses(crate: BytecodeCrate,
                 use_paths: List[Tuple[str, str]]) -> Dict[str, int]:
    """
    What: Resolve a list of `use module::item` paths to global function IDs.
    Why:  Used by the self-bootstrap to verify that token.ub / lexer.ub /
          parser.ub cross-references resolve correctly.

    Args:
        crate: The BytecodeCrate to resolve against.
        use_paths: List of (module_name, item_name) pairs.

    Returns:
        Dict mapping "module::item" to global function ID.

    Raises:
        LinkError if any path is unresolved.
    """
    table = _build_global_symbol_table(crate)
    result: Dict[str, int] = {}
    unresolved: List[str] = []

    for mod_name, item_name in use_paths:
        qualified = f"{mod_name}::{item_name}"
        if qualified in table:
            result[qualified] = table[qualified].global_id
        elif item_name in table:
            result[qualified] = table[item_name].global_id
        else:
            unresolved.append(qualified)

    if unresolved:
        raise LinkError(
            f"Unresolved use paths: {', '.join(unresolved)}")

    return result


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/link.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: link_crate, resolve_uses, LinkError, GlobalSymbol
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
# Lines:      241
