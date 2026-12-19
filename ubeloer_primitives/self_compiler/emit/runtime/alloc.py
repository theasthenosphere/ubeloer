"""
UBELoER v4.0.0 Phase 2.19 -- Native Heap Allocator (Stage 0 Oracle)
=====================================================================
What: Python-backed bump+free-list heap allocator matching alloc.ub semantics.
      Uses mmap-backed memory (via syscalls.py Stage 0 oracle) to simulate
      the native allocator's behavior for testing.
Why:  Stage 0 cannot execute native alloc.ub code. This module provides
      identical API semantics over Python data structures, enabling full
      round-trip testing of alloc/free/realloc without native execution.

Design:
    - Backing store: Python bytearray (simulating mmap'd anonymous pages).
    - Bump pointer starts at offset 8 (null guard zone).
    - Free list: Python list of (offset, size) tuples.
    - Alignment: 16-byte default, enforced by rounding.
    - Minimum allocation: 8 bytes (WORD_SIZE).
    - No coalescing in MVP.

Owns: AllocRecord, NativeHeapAllocator
Depends on: __future__, dataclasses, typing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# What: Word size in bytes for the native heap (u64).
WORD_SIZE = 8

# What: Default heap size (4 MiB) -- matches alloc.ub DEFAULT_HEAP_SIZE.
DEFAULT_HEAP_SIZE = 4 * 1024 * 1024

# What: Minimum chunk size (4 KiB page).
MIN_CHUNK = 4096

# What: Default alignment (16 bytes for SSE compatibility).
DEFAULT_ALIGN = 16

# What: Null pointer value. Never returned by alloc.
NULL_PTR = 0


@dataclass
class AllocRecord:
    """
    What: Metadata for a single heap allocation.
    Why:  Enables leak detection, debugging, and size-aware free/realloc.
    """
    offset: int
    size: int
    alignment: int
    freed: bool = False


class NativeHeapAllocator:
    """
    What: Bump+free-list allocator simulating native alloc.ub over a bytearray.
    Why:  Stage 0 oracle for the native heap. Semantically equivalent to
          alloc.ub's init_heap/alloc/free/realloc, but implemented in Python
          for testability.

    Usage:
        heap = NativeHeapAllocator()
        heap.init_heap(4 * 1024 * 1024)
        ptr = heap.alloc(64, 16)
        heap.write(ptr, b'hello')
        data = heap.read(ptr, 5)
        heap.free(ptr)
    """

    def __init__(self) -> None:
        # What: Backing memory buffer (set by init_heap).
        self._memory: Optional[bytearray] = None
        # What: Bump pointer offset into _memory.
        self._bump: int = 0
        # What: Total arena size.
        self._size: int = 0
        # What: Free list -- (offset, size) tuples.
        self._free_list: List[Tuple[int, int]] = []
        # What: Allocation records for debugging + leak detection.
        self._allocations: Dict[int, AllocRecord] = {}
        # What: Total bytes currently allocated (not freed).
        self._bytes_allocated: int = 0
        # What: Whether init_heap has been called.
        self._initialized: bool = False

    def init_heap(self, size: int = DEFAULT_HEAP_SIZE) -> int:
        """
        What: Initialize the heap arena.
        Why:  Equivalent to alloc.ub::init_heap(). Must be called before any
              alloc/free calls.

        Args:
            size: Arena size in bytes (minimum MIN_CHUNK).

        Returns:
            Non-zero base address on success, 0 (NULL_PTR) on failure.
        """
        actual_size = max(size, MIN_CHUNK)
        self._memory = bytearray(actual_size)
        self._size = actual_size
        # What: Reserve first WORD_SIZE bytes as null guard zone.
        self._bump = WORD_SIZE
        self._free_list.clear()
        self._allocations.clear()
        self._bytes_allocated = 0
        self._initialized = True
        # What: Return base address (WORD_SIZE, since 0 is null).
        return WORD_SIZE

    def alloc(self, size: int, alignment: int = DEFAULT_ALIGN) -> int:
        """
        What: Allocate `size` bytes with given alignment.
        Why:  Equivalent to alloc.ub::alloc(). First-fit free-list, then bump.

        Args:
            size: Bytes to allocate (must be > 0).
            alignment: Required alignment (must be power of 2, >= DEFAULT_ALIGN).

        Returns:
            Non-zero offset on success, 0 (NULL_PTR) on failure.

        Raises:
            RuntimeError: If heap not initialized.
            ValueError: If size <= 0 or alignment invalid.
        """
        if not self._initialized:
            raise RuntimeError("NativeHeapAllocator: init_heap() not called")
        if size <= 0:
            raise ValueError(f"NativeHeapAllocator.alloc: size must be > 0, got {size}")

        align = max(alignment, DEFAULT_ALIGN)
        alloc_size = max(size, WORD_SIZE)

        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(
                f"NativeHeapAllocator.alloc: alignment must be power of 2, got {align}"
            )

        # What: Try free-list first (first-fit).
        addr = self._try_free_list(alloc_size, align)
        if addr is not None:
            self._record_alloc(addr, alloc_size, align)
            return addr

        # What: Bump-allocate with alignment.
        aligned = self._align_up(self._bump, align)
        end = aligned + alloc_size

        if end > self._size:
            # What: Out of heap space.
            return NULL_PTR

        self._bump = end
        self._record_alloc(aligned, alloc_size, align)
        return aligned

    def free(self, ptr: int) -> None:
        """
        What: Return a block to the free list.
        Why:  Equivalent to alloc.ub::free(). No coalescing in MVP.

        Args:
            ptr: Offset returned by alloc().

        Raises:
            ValueError: If ptr was never allocated or already freed.
        """
        if ptr == NULL_PTR:
            return

        if ptr not in self._allocations:
            raise ValueError(
                f"NativeHeapAllocator.free: offset {ptr} was never allocated"
            )
        record = self._allocations[ptr]
        if record.freed:
            raise ValueError(
                f"NativeHeapAllocator.free: offset {ptr} already freed (double-free)"
            )

        record.freed = True
        self._bytes_allocated -= record.size
        # What: Add to free list with known size.
        self._free_list.append((ptr, record.size))
        # What: Zero out freed memory (defense against use-after-free).
        self._memory[ptr:ptr + record.size] = b'\x00' * record.size

    def realloc(self, ptr: int, new_size: int) -> int:
        """
        What: Reallocate a block to a new size.
        Why:  Equivalent to alloc.ub::realloc(). Naive: alloc + copy + free.

        Args:
            ptr: Offset of existing allocation.
            new_size: Desired new size in bytes.

        Returns:
            New offset on success, NULL_PTR on failure.
        """
        if ptr == NULL_PTR:
            return self.alloc(new_size)

        if ptr not in self._allocations:
            raise ValueError(
                f"NativeHeapAllocator.realloc: offset {ptr} was never allocated"
            )

        old_record = self._allocations[ptr]
        if old_record.freed:
            raise ValueError(
                f"NativeHeapAllocator.realloc: offset {ptr} already freed"
            )

        new_ptr = self.alloc(new_size, old_record.alignment)
        if new_ptr == NULL_PTR:
            return NULL_PTR

        # What: Copy min(old_size, new_size) bytes.
        copy_size = min(old_record.size, new_size)
        self._memory[new_ptr:new_ptr + copy_size] = (
            self._memory[ptr:ptr + copy_size]
        )
        self.free(ptr)
        return new_ptr

    # -----------------------------------------------------------------
    # Memory access helpers (Stage 0 simulation of pointer dereference)
    # -----------------------------------------------------------------

    def read(self, offset: int, size: int) -> bytes:
        """
        What: Read `size` bytes from the heap at `offset`.
        Why:  Simulates native pointer dereference for testing.
        """
        self._bounds_check(offset, size, "read")
        return bytes(self._memory[offset:offset + size])

    def write(self, offset: int, data: bytes) -> None:
        """
        What: Write `data` bytes at heap `offset`.
        Why:  Simulates native pointer write for testing.
        """
        self._bounds_check(offset, len(data), "write")
        self._memory[offset:offset + len(data)] = data

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def bytes_allocated(self) -> int:
        """What: Total bytes currently allocated (not freed)."""
        return self._bytes_allocated

    def allocation_count(self) -> int:
        """What: Number of live (not freed) allocations."""
        return sum(1 for r in self._allocations.values() if not r.freed)

    def leak_check(self) -> List[AllocRecord]:
        """What: Return list of allocations never freed."""
        return [r for r in self._allocations.values() if not r.freed]

    def reset(self) -> None:
        """
        What: Reset heap to post-init state.
        Why:  Test isolation between runs.
        """
        if self._memory is not None:
            self._memory[:] = b'\x00' * len(self._memory)
        self._bump = WORD_SIZE
        self._free_list.clear()
        self._allocations.clear()
        self._bytes_allocated = 0

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _try_free_list(
        self, size: int, alignment: int
    ) -> Optional[int]:
        """
        What: First-fit search of the free list.
        Why:  Reuse freed memory before consuming bump space.
        """
        for i, (addr, block_size) in enumerate(self._free_list):
            aligned_addr = self._align_up(addr, alignment)
            usable = block_size - (aligned_addr - addr)
            if usable >= size:
                self._free_list.pop(i)
                # What: Return leftover to free list if substantial.
                remainder_start = aligned_addr + size
                remainder_size = block_size - (aligned_addr - addr) - size
                if remainder_size >= WORD_SIZE:
                    self._free_list.append((remainder_start, remainder_size))
                return aligned_addr
        return None

    def _record_alloc(self, offset: int, size: int, alignment: int) -> None:
        """What: Record allocation for debugging + leak detection."""
        self._allocations[offset] = AllocRecord(
            offset=offset, size=size, alignment=alignment
        )
        self._bytes_allocated += size

    @staticmethod
    def _align_up(addr: int, alignment: int) -> int:
        """What: Round `addr` up to next multiple of `alignment`."""
        return (addr + alignment - 1) & ~(alignment - 1)

    def _bounds_check(self, offset: int, size: int, op: str) -> None:
        """What: Verify [offset, offset+size) is within the heap."""
        if offset < 0 or offset + size > self._size:
            raise ValueError(
                f"NativeHeapAllocator.{op}: range [{offset}, {offset + size}) "
                f"out of bounds (heap size = {self._size})"
            )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/alloc.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs -- Stage 0 oracle)
# exports: NativeHeapAllocator, AllocRecord, WORD_SIZE, DEFAULT_HEAP_SIZE,
#          MIN_CHUNK, DEFAULT_ALIGN, NULL_PTR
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
# Lines:      327
