"""
UBELoER v4.0.0 Phase 2.20 -- CRT0 / Entry Point Package
=========================================================
What: Minimal C runtime zero (CRT0) for native UBELoER ELF64 binaries.
      Provides the _start entry point that the kernel jumps to, plus the
      argc/argv/envp built-in API for user programs.
Why:  The Linux kernel loads an ELF binary and jumps to the e_entry address
      but does NOT call main(). CRT0 bridges that gap: it extracts argc/argv
      from the kernel-prepared stack, initializes the runtime, calls main(),
      and exits with the return value.

Submodules:
    start.s        -- x86-64 assembly implementing _start
    _start.ub      -- UBELoER type-system declarations for _start symbols
    crt0_builder   -- build_crt0_object() assembles start.s into .o bytes
    argv.ub        -- UBELoER declarations for argc/argv/envp built-ins
    argv           -- Stage 0 Python implementations of the argv API

Exports:
    build_crt0_object     -- Assemble start.s -> crt0.o bytes
    crt0_symbols          -- All symbols CRT0 defines or references
    crt0_defined_symbols  -- Symbols CRT0 defines (_start, globals)
    crt0_undefined_symbols -- Symbols CRT0 needs (runtime_init, main)
    link_with_crt0        -- Convenience: assemble + link into executable
    args_count            -- Return argc
    arg_at                -- Return argv[idx]
    env_get               -- Return envp value by name
    args_all              -- Return all argv as list
    program_name          -- Return argv[0]

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .crt0_builder import (
    build_crt0_object,
    crt0_symbols,
    crt0_defined_symbols,
    crt0_undefined_symbols,
    link_with_crt0,
)

from .argv import (
    args_count,
    arg_at,
    env_get,
    args_all,
    program_name,
)

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/crt0/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.20 (CRT0 / entry point)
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
# Lines:      56
