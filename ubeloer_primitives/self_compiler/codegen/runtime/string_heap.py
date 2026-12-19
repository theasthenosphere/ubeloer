"""
UBELoER v4.0.0 Phase 2.13b -- String Heap (Stage 0)
=====================================================
What: String interning and UTF-8 heap storage for the bytecode interpreter.
      Wraps HeapManager to provide String-specific allocation, interning,
      and read operations.
Why:  The self-compiler manipulates strings extensively (source text, token
      literals, error messages, identifier names). These need to be heap-
      allocated values that the bytecode can reference by pointer.

Design:
    - String layout on heap: [length: u64 (8 bytes)] [utf8_bytes: length bytes]
    - Interning: identical strings share the same heap address.
    - Intern table: Python dict mapping str -> heap address.
    - Heap read converts back to Python str for the oracle interpreter.
    - String creation: ALLOC_STRING opcode pops length from stack, allocs on heap.

Owns: StringHeap
Depends on: __future__, typing
"""

from __future__ import annotations
from typing import Dict, Optional

from .heap import HeapManager, WORD_SIZE, NULL_PTR


# What: Size of the string header (length field) in bytes.
STRING_HEADER_SIZE = WORD_SIZE  # 8 bytes for u64 length


class StringHeap:
    """
    What: String interning and UTF-8 heap storage layer.
    Why:  Provides high-level string operations over the raw HeapManager.
          Strings are interned: identical content shares the same address.

    Usage:
        string_heap = StringHeap(heap_manager)
        ptr = string_heap.intern("hello")
        text = string_heap.read(ptr)
        assert text == "hello"
    """

    def __init__(self, heap: HeapManager) -> None:
        # What: Underlying heap allocator.
        self._heap: HeapManager = heap
        # What: Intern table mapping Python str -> heap address.
        # Why:  Deduplicates identical strings to save memory and enable
        #       pointer equality comparison.
        self._intern_table: Dict[str, int] = {}
        # What: Reverse lookup: heap address -> Python str.
        # Why:  Fast read without re-decoding UTF-8 from the heap.
        self._reverse_table: Dict[int, str] = {}

    # -----------------------------------------------------------------
    # Core API
    # -----------------------------------------------------------------

    def intern(self, s: str) -> int:
        """
        What: Intern a string on the heap. Returns existing address if
              the same string was already interned.
        Why:  String interning enables O(1) equality checks via pointer
              comparison and avoids redundant heap allocations.

        Args:
            s: The Python string to intern.

        Returns:
            Heap address of the interned string.
        """
        # What: Check if already interned.
        if s in self._intern_table:
            return self._intern_table[s]

        # What: Encode to UTF-8 and allocate on heap.
        utf8_bytes = s.encode("utf-8")
        byte_len = len(utf8_bytes)
        total_size = STRING_HEADER_SIZE + byte_len

        addr = self._heap.alloc(total_size, WORD_SIZE)

        # What: Write string header (length as u64).
        self._heap.write_word(addr, byte_len)

        # What: Write UTF-8 payload bytes.
        if byte_len > 0:
            self._heap.write_bytes(addr + STRING_HEADER_SIZE, utf8_bytes)

        # What: Register in intern tables.
        self._intern_table[s] = addr
        self._reverse_table[addr] = s

        return addr

    def alloc_string(self, s: str) -> int:
        """
        What: Allocate a new (non-interned) string on the heap.
        Why:  For mutable strings that may be modified after allocation.
              Each call creates a fresh allocation even for identical content.

        Args:
            s: The Python string to allocate.

        Returns:
            Heap address of the newly allocated string.
        """
        utf8_bytes = s.encode("utf-8")
        byte_len = len(utf8_bytes)
        total_size = STRING_HEADER_SIZE + byte_len

        addr = self._heap.alloc(total_size, WORD_SIZE)

        # What: Write string header (length as u64).
        self._heap.write_word(addr, byte_len)

        # What: Write UTF-8 payload bytes.
        if byte_len > 0:
            self._heap.write_bytes(addr + STRING_HEADER_SIZE, utf8_bytes)

        # What: Track in reverse table for reads.
        self._reverse_table[addr] = s

        return addr

    def read(self, addr: int) -> str:
        """
        What: Read a UTF-8 string from heap address `addr`.
        Why:  Converts heap-stored bytes back to a Python str for the
              oracle interpreter to work with.

        Args:
            addr: Heap address of a string (must have been created via
                  intern() or alloc_string()).

        Returns:
            The Python str representation.

        Raises:
            ValueError: If addr is NULL_PTR or not a valid string address.
        """
        if addr == NULL_PTR:
            raise ValueError("StringHeap.read: cannot read from null pointer")

        # What: Fast path via reverse table.
        if addr in self._reverse_table:
            return self._reverse_table[addr]

        # What: Slow path: read from heap bytes.
        byte_len = self._heap.read_word(addr)
        if byte_len == 0:
            return ""

        raw = self._heap.read_bytes(addr + STRING_HEADER_SIZE, byte_len)
        return raw.decode("utf-8")

    def string_len(self, addr: int) -> int:
        """
        What: Read the byte length of a heap-allocated string.
        Why:  Implements String::len() without reading the full content.
        """
        if addr == NULL_PTR:
            return 0
        return self._heap.read_word(addr)

    def free_string(self, addr: int) -> None:
        """
        What: Free a heap-allocated string at `addr`.
        Why:  Releases the memory. Interned strings are also removed from
              the intern table.

        Args:
            addr: Heap address of the string to free.
        """
        if addr == NULL_PTR:
            return

        # What: Compute total size from stored length.
        byte_len = self._heap.read_word(addr)
        total_size = STRING_HEADER_SIZE + byte_len

        # What: Remove from tables.
        if addr in self._reverse_table:
            s = self._reverse_table.pop(addr)
            if s in self._intern_table and self._intern_table[s] == addr:
                del self._intern_table[s]

        # What: Free the heap memory.
        self._heap.free(addr)

    def concat(self, addr_a: int, addr_b: int) -> int:
        """
        What: Concatenate two heap strings, returning a new heap address.
        Why:  String concatenation is a common operation in the self-compiler.
        """
        s_a = self.read(addr_a)
        s_b = self.read(addr_b)
        return self.alloc_string(s_a + s_b)

    def push_str(self, dest_addr: int, s: str) -> int:
        """
        What: Append a Python str to an existing heap string.
        Why:  Implements String::push_str(). Returns a NEW address since
              the existing allocation may not have room.

        Note: The old allocation at dest_addr is freed. Callers must
              update their pointer to the returned address.
        """
        existing = self.read(dest_addr)
        new_str = existing + s
        # What: Allocate new string with combined content.
        new_addr = self.alloc_string(new_str)
        # What: Free old string.
        self.free_string(dest_addr)
        return new_addr

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def interned_count(self) -> int:
        """What: Number of strings in the intern table."""
        return len(self._intern_table)

    def reset(self) -> None:
        """What: Clear all interned strings. Does NOT reset the underlying heap."""
        self._intern_table.clear()
        self._reverse_table.clear()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/runtime/string_heap.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs)
# exports: StringHeap, STRING_HEADER_SIZE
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
# Lines:      237
