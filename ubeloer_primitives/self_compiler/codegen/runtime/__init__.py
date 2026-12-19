"""
UBELoER v4.0.0 Phase 2.13b -- Runtime Stubs for Non-Primitive Types
=====================================================================
What: Runtime subsystem for the bytecode interpreter providing heap
      allocation, string interning, Vec construction, and aggregate
      (struct/enum) manipulation.
Why:  Pass 2.12 proved native execution for primitives. Self-compilation
      requires manipulating strings, Vec<Token>, AST nodes, etc. These
      runtime stubs bridge the gap between primitive bytecode and the
      full type system needed for self-hosting.

Submodules:
    heap         -- Bump+free-list heap allocator over a Python bytearray
    string_heap  -- String interning and UTF-8 heap storage
    vec_heap     -- Vec construction, push, get, growth on the heap
    aggregate    -- Struct/enum construction and field access on the heap

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .heap import HeapManager
from .string_heap import StringHeap
from .vec_heap import VecHeap
from .aggregate import AggregateHeap

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/runtime/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs for non-primitive types)
# exports: HeapManager, StringHeap, VecHeap, AggregateHeap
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
# Lines:      32
