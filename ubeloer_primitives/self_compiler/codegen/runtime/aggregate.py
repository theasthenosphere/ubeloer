"""
UBELoER v4.0.0 Phase 2.13b -- Aggregate Heap (Stage 0)
========================================================
What: Struct and enum (sum type) construction and field access on the
      bytecode heap. Provides heap-backed aggregate construction that
      mirrors the type system's layout computation.
Why:  The self-compiler builds AST nodes (structs) and pattern-matches
      on token kinds (enums). These need to be heap-allocated values
      that the bytecode can construct and decompose by field index.

Design:
    - Struct layout on heap: contiguous word-sized slots, one per field.
      [field_0: u64] [field_1: u64] ... [field_n: u64]
      Total size = n_fields * WORD_SIZE.
    - Enum layout on heap:
      [tag: u64 (discriminant)] [field_0: u64] ... [field_m: u64]
      Total size = (1 + max_variant_fields) * WORD_SIZE.
      The tag at offset 0 identifies the active variant.
    - Fields are always word-sized in Stage 0. Compound types are stored
      as heap pointers. Stage 1+ will support variable-size fields using
      the type system's layout_compute.

Limitation (Stage 0):
    - Fixed word-sized fields. No packed/unaligned access.
    - No variant-specific field count validation at runtime; the type
      checker has already validated this at compile time.

Owns: AggregateHeap
Depends on: __future__, typing
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from .heap import HeapManager, WORD_SIZE, NULL_PTR


# What: Offset of the discriminant tag in enum heap layout.
ENUM_TAG_OFFSET = 0
# What: Offset of the first payload field in enum heap layout.
ENUM_PAYLOAD_OFFSET = WORD_SIZE


class AggregateHeap:
    """
    What: Struct and enum construction/access on the bytecode heap.
    Why:  Provides AGGREGATE_NEW, FIELD_GET, FIELD_SET, TAG_GET operations
          for the interpreter.

    Usage:
        agg = AggregateHeap(heap_manager)
        ptr = agg.construct_struct([10, 20, 30])
        val = agg.field_get(ptr, 1, WORD_SIZE)  # returns 20
        agg.field_set(ptr, 0, 99)               # field 0 = 99
    """

    def __init__(self, heap: HeapManager) -> None:
        # What: Underlying heap allocator.
        self._heap: HeapManager = heap
        # What: Metadata per aggregate: addr -> ("struct"|"enum", n_fields).
        self._meta: Dict[int, Tuple[str, int]] = {}

    # -----------------------------------------------------------------
    # Struct construction
    # -----------------------------------------------------------------

    def construct_struct(self, field_values: List[int]) -> int:
        """
        What: Allocate and initialize a struct on the heap.
        Why:  Implements the AGGREGATE_NEW opcode for struct types.

        Args:
            field_values: List of word-sized field values (ints/pointers).

        Returns:
            Heap address of the constructed struct.
        """
        n_fields = len(field_values)
        if n_fields == 0:
            # What: Zero-sized type (unit struct). Allocate minimal.
            n_fields = 1

        size = n_fields * WORD_SIZE
        addr = self._heap.alloc(size, WORD_SIZE)

        # What: Write each field value.
        for i, val in enumerate(field_values):
            self._heap.write_word(addr + i * WORD_SIZE, val)

        self._meta[addr] = ("struct", len(field_values))
        return addr

    # -----------------------------------------------------------------
    # Enum construction
    # -----------------------------------------------------------------

    def construct_enum(self, tag: int, field_values: List[int],
                       max_fields: int = 0) -> int:
        """
        What: Allocate and initialize an enum variant on the heap.
        Why:  Implements the AGGREGATE_NEW opcode for sum types.

        Args:
            tag: Discriminant value (0-indexed variant index).
            field_values: Payload field values for the active variant.
            max_fields: Maximum number of payload fields across all variants.
                        Used to determine allocation size so any variant fits.

        Returns:
            Heap address of the constructed enum value.
        """
        n_payload = max(len(field_values), max_fields)
        if n_payload == 0:
            n_payload = 0  # What: Unit variant has no payload.

        # What: tag (1 word) + payload fields.
        total_words = 1 + n_payload
        size = total_words * WORD_SIZE
        addr = self._heap.alloc(size, WORD_SIZE)

        # What: Write discriminant tag at offset 0.
        self._heap.write_word(addr + ENUM_TAG_OFFSET, tag)

        # What: Write payload fields.
        for i, val in enumerate(field_values):
            self._heap.write_word(
                addr + ENUM_PAYLOAD_OFFSET + i * WORD_SIZE, val
            )

        self._meta[addr] = ("enum", total_words - 1)
        return addr

    # -----------------------------------------------------------------
    # Field access (struct and enum)
    # -----------------------------------------------------------------

    def field_get(self, ptr: int, field_idx: int,
                  field_size: int = WORD_SIZE) -> int:
        """
        What: Read a field value from a struct at heap address `ptr`.
        Why:  Implements the FIELD_GET opcode.

        Args:
            ptr: Heap address of the struct/enum.
            field_idx: 0-based field index.
            field_size: Size of the field in bytes (always WORD_SIZE in Stage 0).

        Returns:
            The field value as an integer (or pointer).
        """
        if ptr == NULL_PTR:
            raise ValueError("AggregateHeap.field_get: null pointer dereference")
        offset = field_idx * field_size
        return self._heap.read_word(ptr + offset)

    def field_set(self, ptr: int, field_idx: int, value: int,
                  field_size: int = WORD_SIZE) -> None:
        """
        What: Write a value to a field of a struct at heap address `ptr`.
        Why:  Implements the FIELD_SET opcode.

        Args:
            ptr: Heap address of the struct/enum.
            field_idx: 0-based field index.
            value: The word-sized value to store.
            field_size: Size of the field (always WORD_SIZE in Stage 0).
        """
        if ptr == NULL_PTR:
            raise ValueError("AggregateHeap.field_set: null pointer dereference")
        offset = field_idx * field_size
        self._heap.write_word(ptr + offset, value)

    def tag_get(self, ptr: int) -> int:
        """
        What: Read the discriminant tag from an enum at heap address `ptr`.
        Why:  Implements the TAG_GET opcode for pattern matching dispatch.

        Args:
            ptr: Heap address of the enum value.

        Returns:
            The discriminant tag (0-indexed variant index).
        """
        if ptr == NULL_PTR:
            raise ValueError("AggregateHeap.tag_get: null pointer dereference")
        return self._heap.read_word(ptr + ENUM_TAG_OFFSET)

    def enum_field_get(self, ptr: int, field_idx: int) -> int:
        """
        What: Read a payload field from an enum (accounting for tag offset).
        Why:  Enum fields start after the tag word.
        """
        if ptr == NULL_PTR:
            raise ValueError("AggregateHeap.enum_field_get: null pointer dereference")
        return self._heap.read_word(
            ptr + ENUM_PAYLOAD_OFFSET + field_idx * WORD_SIZE
        )

    def enum_field_set(self, ptr: int, field_idx: int, value: int) -> None:
        """
        What: Write a payload field to an enum (accounting for tag offset).
        Why:  Enum fields start after the tag word.
        """
        if ptr == NULL_PTR:
            raise ValueError("AggregateHeap.enum_field_set: null pointer dereference")
        self._heap.write_word(
            ptr + ENUM_PAYLOAD_OFFSET + field_idx * WORD_SIZE, value
        )

    # -----------------------------------------------------------------
    # Free
    # -----------------------------------------------------------------

    def free_aggregate(self, ptr: int) -> None:
        """
        What: Free a heap-allocated aggregate.
        Why:  Releases the memory. Does NOT recursively free pointer fields;
              that is the caller's responsibility (or the compiler's drop glue).
        """
        if ptr == NULL_PTR:
            return
        self._heap.free(ptr)
        if ptr in self._meta:
            del self._meta[ptr]

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def aggregate_count(self) -> int:
        """What: Number of tracked aggregate instances."""
        return len(self._meta)

    def get_kind(self, ptr: int) -> Optional[str]:
        """What: Return 'struct' or 'enum' for a tracked aggregate."""
        if ptr in self._meta:
            return self._meta[ptr][0]
        return None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/runtime/aggregate.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs)
# exports: AggregateHeap, ENUM_TAG_OFFSET, ENUM_PAYLOAD_OFFSET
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
# Lines:      246
