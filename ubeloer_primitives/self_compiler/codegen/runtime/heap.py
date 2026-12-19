"""
UBELoER v4.0.0 Phase 2.13b -- Heap Manager (Stage 0)
======================================================
What: Bump allocator + free-list heap manager over a Python bytearray.
      Provides alloc/free/read/write operations for the bytecode
      interpreter to manage non-primitive heap-allocated types.
Why:  The self-compiler needs heap allocation for String, Vec, structs,
      and enums. Stage 0 uses a Python bytearray as simulated memory;
      this can be swapped to a real OS-level allocator in Stage 1+.

Design:
    - Backing store is a bytearray (default 1 MiB, growable).
    - Bump pointer starts at 8 (address 0 is reserved as null).
    - Free list tracks (addr, size) pairs for reuse.
    - Alignment is enforced by rounding up the bump pointer.
    - Allocation metadata is tracked in a dict for debugging + leak detection.
    - Word size is 8 bytes (u64) throughout.

Owns: AllocationRecord, HeapManager
Depends on: __future__, dataclasses, typing, struct
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import struct

# What: Word size in bytes for the simulated heap (u64).
WORD_SIZE = 8

# What: Default heap size (1 MiB). Growable on demand.
DEFAULT_HEAP_SIZE = 1024 * 1024

# What: Null pointer address. Never returned by alloc.
NULL_PTR = 0


@dataclass
class AllocationRecord:
    """
    What: Metadata for a single heap allocation.
    Why:  Enables leak detection, debugging, and size-aware free.
    """
    addr: int
    size: int
    alignment: int
    freed: bool = False


class HeapManager:
    """
    What: Bump+free-list heap allocator for the bytecode interpreter.
    Why:  Stage 0 implementation over a Python bytearray. Provides the
          memory substrate for String, Vec, struct, and enum heap values.

    Usage:
        heap = HeapManager()
        addr = heap.alloc(64, 8)
        heap.write_word(addr, 42)
        val = heap.read_word(addr)
        heap.free(addr)
    """

    def __init__(self, initial_size: int = DEFAULT_HEAP_SIZE) -> None:
        # What: The backing memory buffer.
        self._memory: bytearray = bytearray(initial_size)
        # What: Bump pointer -- next free address.
        # Why:  Starts at WORD_SIZE to reserve address 0 as null.
        self._bump: int = WORD_SIZE
        # What: Free list -- (addr, size) pairs available for reuse.
        self._free_list: List[Tuple[int, int]] = []
        # What: Allocation records keyed by address for debugging.
        self._allocations: Dict[int, AllocationRecord] = {}
        # What: Total bytes currently allocated (excluding freed).
        self._bytes_allocated: int = 0

    # -----------------------------------------------------------------
    # Core allocation API
    # -----------------------------------------------------------------

    def alloc(self, size: int, alignment: int = WORD_SIZE) -> int:
        """
        What: Allocate `size` bytes with given alignment. Returns heap address.
        Why:  Central allocation entry point for all runtime types.

        Args:
            size: Number of bytes to allocate (must be > 0).
            alignment: Required alignment (must be power of 2).

        Returns:
            Non-zero heap address of the allocated block.

        Raises:
            ValueError: If size <= 0 or alignment is not a power of 2.
        """
        if size <= 0:
            raise ValueError(f"HeapManager.alloc: size must be > 0, got {size}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(
                f"HeapManager.alloc: alignment must be power of 2, got {alignment}"
            )

        # What: Try to reuse a free-list block first (best-fit).
        addr = self._try_free_list(size, alignment)
        if addr is not None:
            self._record_alloc(addr, size, alignment)
            return addr

        # What: Bump-allocate with alignment.
        addr = self._align_up(self._bump, alignment)
        end = addr + size

        # What: Grow the backing buffer if needed.
        if end > len(self._memory):
            self._grow(end)

        self._bump = end
        self._record_alloc(addr, size, alignment)
        return addr

    def free(self, addr: int) -> None:
        """
        What: Release a previously allocated block at `addr`.
        Why:  Returns memory to the free list for potential reuse.

        Args:
            addr: The address returned by a previous alloc() call.

        Raises:
            ValueError: If addr was not allocated or was already freed.
        """
        if addr not in self._allocations:
            raise ValueError(
                f"HeapManager.free: address {addr} was never allocated"
            )
        record = self._allocations[addr]
        if record.freed:
            raise ValueError(
                f"HeapManager.free: address {addr} was already freed (double-free)"
            )

        record.freed = True
        self._bytes_allocated -= record.size
        # What: Add to free list for reuse.
        self._free_list.append((addr, record.size))
        # What: Zero out freed memory (defense against use-after-free reads).
        self._memory[addr:addr + record.size] = b'\x00' * record.size

    # -----------------------------------------------------------------
    # Memory read/write API
    # -----------------------------------------------------------------

    def read_bytes(self, addr: int, size: int) -> bytes:
        """
        What: Read `size` bytes from heap address `addr`.
        Why:  Generic byte-level read for all heap types.
        """
        self._bounds_check(addr, size, "read_bytes")
        return bytes(self._memory[addr:addr + size])

    def write_bytes(self, addr: int, data: bytes) -> None:
        """
        What: Write `data` bytes starting at heap address `addr`.
        Why:  Generic byte-level write for all heap types.
        """
        size = len(data)
        self._bounds_check(addr, size, "write_bytes")
        self._memory[addr:addr + size] = data

    def read_word(self, addr: int) -> int:
        """
        What: Read a u64 (8-byte little-endian) word from address `addr`.
        Why:  The fundamental word-sized read for pointers, lengths, etc.
        """
        self._bounds_check(addr, WORD_SIZE, "read_word")
        return struct.unpack_from("<Q", self._memory, addr)[0]

    def write_word(self, addr: int, val: int) -> None:
        """
        What: Write a u64 (8-byte little-endian) word at address `addr`.
        Why:  The fundamental word-sized write for pointers, lengths, etc.
        """
        self._bounds_check(addr, WORD_SIZE, "write_word")
        # What: Handle negative values by treating as i64 -> u64.
        if val < 0:
            val = val & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", self._memory, addr, val)

    def read_i64(self, addr: int) -> int:
        """
        What: Read a signed i64 (8-byte little-endian) from address `addr`.
        Why:  Signed integer reads for discriminant tags and arithmetic.
        """
        self._bounds_check(addr, WORD_SIZE, "read_i64")
        return struct.unpack_from("<q", self._memory, addr)[0]

    def write_i64(self, addr: int, val: int) -> None:
        """
        What: Write a signed i64 (8-byte little-endian) at address `addr`.
        Why:  Signed integer writes for discriminant tags.
        """
        self._bounds_check(addr, WORD_SIZE, "write_i64")
        struct.pack_into("<q", self._memory, addr, val)

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def bytes_allocated(self) -> int:
        """What: Total bytes currently allocated (not freed)."""
        return self._bytes_allocated

    def allocation_count(self) -> int:
        """What: Number of live (not freed) allocations."""
        return sum(1 for r in self._allocations.values() if not r.freed)

    def leak_check(self) -> List[AllocationRecord]:
        """
        What: Return list of allocations that were never freed.
        Why:  Debugging aid for detecting memory leaks in compiled programs.
        """
        return [r for r in self._allocations.values() if not r.freed]

    def total_capacity(self) -> int:
        """What: Current size of the backing memory buffer."""
        return len(self._memory)

    def reset(self) -> None:
        """
        What: Reset the heap to initial state, clearing all allocations.
        Why:  Used between test runs to avoid leaking state.
        """
        self._memory[:] = b'\x00' * len(self._memory)
        self._bump = WORD_SIZE
        self._free_list.clear()
        self._allocations.clear()
        self._bytes_allocated = 0

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _try_free_list(self, size: int, alignment: int) -> Optional[int]:
        """
        What: Try to find a block in the free list that fits (best-fit).
        Why:  Reusing freed memory reduces fragmentation and heap growth.
        """
        best_idx = None
        best_waste = None

        for i, (addr, block_size) in enumerate(self._free_list):
            aligned_addr = self._align_up(addr, alignment)
            # What: Usable size accounting for alignment padding.
            usable = block_size - (aligned_addr - addr)
            if usable >= size:
                waste = usable - size
                if best_waste is None or waste < best_waste:
                    best_idx = i
                    best_waste = waste

        if best_idx is not None:
            addr, block_size = self._free_list.pop(best_idx)
            aligned_addr = self._align_up(addr, alignment)
            # What: If there's leftover space, put it back on the free list.
            remainder_start = aligned_addr + size
            remainder_size = block_size - (aligned_addr - addr) - size
            if remainder_size >= WORD_SIZE:
                self._free_list.append((remainder_start, remainder_size))
            return aligned_addr

        return None

    def _record_alloc(self, addr: int, size: int, alignment: int) -> None:
        """What: Record an allocation for debugging and leak detection."""
        self._allocations[addr] = AllocationRecord(
            addr=addr, size=size, alignment=alignment
        )
        self._bytes_allocated += size

    @staticmethod
    def _align_up(addr: int, alignment: int) -> int:
        """What: Round `addr` up to the next multiple of `alignment`."""
        return (addr + alignment - 1) & ~(alignment - 1)

    def _grow(self, min_size: int) -> None:
        """
        What: Double the backing buffer until it can hold `min_size` bytes.
        Why:  Geometric growth for amortized O(1) allocation.
        """
        new_size = len(self._memory)
        while new_size < min_size:
            new_size *= 2
        self._memory.extend(b'\x00' * (new_size - len(self._memory)))

    def _bounds_check(self, addr: int, size: int, op: str) -> None:
        """What: Verify that [addr, addr+size) is within the heap."""
        if addr < 0 or addr + size > len(self._memory):
            raise ValueError(
                f"HeapManager.{op}: address range [{addr}, {addr + size}) "
                f"out of bounds (heap size = {len(self._memory)})"
            )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/runtime/heap.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs)
# exports: HeapManager, AllocationRecord, WORD_SIZE, NULL_PTR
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
# Lines:      309
