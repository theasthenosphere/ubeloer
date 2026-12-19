"""
UBELoER v4.0.0 Phase 2.13b -- Vec Heap (Stage 0)
===================================================
What: Vec<T> construction, push, get, and growth on the bytecode heap.
      Wraps HeapManager to provide Vec-specific operations that mirror
      the stdlib Vec<T> semantics.
Why:  The self-compiler manipulates Vec<Token>, Vec<AstNode>, etc.
      extensively. These need to be heap-allocated values with O(1) amortized
      push and O(1) indexed access.

Design:
    - Vec header layout on heap (24 bytes total):
        [length: u64 (8 bytes)]
        [capacity: u64 (8 bytes)]
        [data_ptr: u64 (8 bytes)]  -- points to a separate data buffer
    - Data buffer: contiguous array of elements.
    - Elements are stored as word-sized (8-byte) values.
    - Growth policy: double capacity when len == capacity (min 4).
    - Element type is tracked in a Python-side metadata dict for the oracle.

Limitation (Stage 0):
    - All elements are stored as 8-byte words. Compound elements
      (structs, strings) are stored as heap pointers (u64).
    - No type-parameterized layout; element_size is always WORD_SIZE.
      Stage 1+ will support variable element sizes.

Owns: VecHeap
Depends on: __future__, typing, struct
"""

from __future__ import annotations
from typing import Dict, Optional, Tuple

from .heap import HeapManager, WORD_SIZE, NULL_PTR


# What: Size of the Vec header in bytes (length + capacity + data_ptr).
VEC_HEADER_SIZE = WORD_SIZE * 3  # 24 bytes

# What: Default initial capacity for new Vecs.
DEFAULT_VEC_CAPACITY = 4

# What: Offsets within the Vec header.
VEC_LEN_OFFSET = 0
VEC_CAP_OFFSET = WORD_SIZE
VEC_DATA_OFFSET = WORD_SIZE * 2


class VecHeap:
    """
    What: Vec<T> operations over the bytecode heap.
    Why:  Provides new/push/get/len operations that the interpreter dispatches
          when executing VEC_NEW, VEC_PUSH, VEC_GET, VEC_LEN opcodes.

    Usage:
        vec_heap = VecHeap(heap_manager)
        ptr = vec_heap.new_vec("i64", 4)
        vec_heap.vec_push(ptr, (42).to_bytes(8, 'little'))
        data = vec_heap.vec_get(ptr, 0)
    """

    def __init__(self, heap: HeapManager) -> None:
        # What: Underlying heap allocator.
        self._heap: HeapManager = heap
        # What: Metadata per Vec instance: vec_ptr -> (element_type, element_size).
        # Why:  The oracle interpreter needs type info for debugging; the heap
        #       itself is untyped.
        self._vec_meta: Dict[int, Tuple[str, int]] = {}

    # -----------------------------------------------------------------
    # Core API
    # -----------------------------------------------------------------

    def new_vec(self, element_type: str = "word",
                capacity: int = DEFAULT_VEC_CAPACITY,
                element_size: int = WORD_SIZE) -> int:
        """
        What: Allocate a new Vec on the heap with given initial capacity.
        Why:  Implements Vec::new() / Vec::with_capacity().

        Args:
            element_type: String tag for the element type (for debugging).
            capacity: Initial capacity in number of elements.
            element_size: Size of each element in bytes (default: WORD_SIZE).

        Returns:
            Heap address of the Vec header.
        """
        if capacity < 0:
            capacity = DEFAULT_VEC_CAPACITY

        # What: Allocate the header.
        header_addr = self._heap.alloc(VEC_HEADER_SIZE, WORD_SIZE)

        # What: Allocate the data buffer.
        data_size = capacity * element_size
        if data_size > 0:
            data_addr = self._heap.alloc(data_size, WORD_SIZE)
        else:
            data_addr = NULL_PTR

        # What: Write header fields.
        self._heap.write_word(header_addr + VEC_LEN_OFFSET, 0)
        self._heap.write_word(header_addr + VEC_CAP_OFFSET, capacity)
        self._heap.write_word(header_addr + VEC_DATA_OFFSET, data_addr)

        # What: Track metadata.
        self._vec_meta[header_addr] = (element_type, element_size)

        return header_addr

    def vec_push(self, vec_ptr: int, element_bytes: bytes) -> None:
        """
        What: Push an element onto the Vec, growing if needed.
        Why:  Implements Vec::push(). Amortized O(1) via capacity doubling.

        Args:
            vec_ptr: Heap address of the Vec header.
            element_bytes: Raw bytes of the element to push.
        """
        length = self._heap.read_word(vec_ptr + VEC_LEN_OFFSET)
        capacity = self._heap.read_word(vec_ptr + VEC_CAP_OFFSET)
        data_ptr = self._heap.read_word(vec_ptr + VEC_DATA_OFFSET)
        _, element_size = self._vec_meta.get(vec_ptr, ("word", WORD_SIZE))

        # What: Grow if at capacity.
        if length >= capacity:
            data_ptr = self._grow_vec(vec_ptr, length, capacity, element_size)

        # What: Write element at data_ptr + (length * element_size).
        offset = length * element_size
        self._heap.write_bytes(data_ptr + offset, element_bytes[:element_size])

        # What: Increment length.
        self._heap.write_word(vec_ptr + VEC_LEN_OFFSET, length + 1)

    def vec_push_word(self, vec_ptr: int, value: int) -> None:
        """
        What: Push a word-sized value onto the Vec.
        Why:  Convenience wrapper for the common case of pushing integers/pointers.
        """
        import struct
        element_bytes = struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF)
        self.vec_push(vec_ptr, element_bytes)

    def vec_get(self, vec_ptr: int, index: int) -> bytes:
        """
        What: Get the element at `index` as raw bytes.
        Why:  Implements Vec::get() / vec[index].

        Args:
            vec_ptr: Heap address of the Vec header.
            index: 0-based element index.

        Returns:
            Raw bytes of the element.

        Raises:
            IndexError: If index is out of bounds.
        """
        length = self._heap.read_word(vec_ptr + VEC_LEN_OFFSET)
        if index < 0 or index >= length:
            raise IndexError(
                f"VecHeap.vec_get: index {index} out of range [0, {length})"
            )

        data_ptr = self._heap.read_word(vec_ptr + VEC_DATA_OFFSET)
        _, element_size = self._vec_meta.get(vec_ptr, ("word", WORD_SIZE))
        offset = index * element_size
        return self._heap.read_bytes(data_ptr + offset, element_size)

    def vec_get_word(self, vec_ptr: int, index: int) -> int:
        """
        What: Get a word-sized element at `index` as an integer.
        Why:  Convenience wrapper for the common case.
        """
        import struct
        raw = self.vec_get(vec_ptr, index)
        return struct.unpack("<Q", raw)[0]

    def vec_set(self, vec_ptr: int, index: int, element_bytes: bytes) -> None:
        """
        What: Set the element at `index` to new bytes.
        Why:  Implements vec[index] = value.

        Raises:
            IndexError: If index is out of bounds.
        """
        length = self._heap.read_word(vec_ptr + VEC_LEN_OFFSET)
        if index < 0 or index >= length:
            raise IndexError(
                f"VecHeap.vec_set: index {index} out of range [0, {length})"
            )

        data_ptr = self._heap.read_word(vec_ptr + VEC_DATA_OFFSET)
        _, element_size = self._vec_meta.get(vec_ptr, ("word", WORD_SIZE))
        offset = index * element_size
        self._heap.write_bytes(data_ptr + offset, element_bytes[:element_size])

    def vec_len(self, vec_ptr: int) -> int:
        """
        What: Get the current length of the Vec.
        Why:  Implements Vec::len().
        """
        return self._heap.read_word(vec_ptr + VEC_LEN_OFFSET)

    def vec_capacity(self, vec_ptr: int) -> int:
        """
        What: Get the current capacity of the Vec.
        Why:  Implements Vec::capacity().
        """
        return self._heap.read_word(vec_ptr + VEC_CAP_OFFSET)

    def vec_free(self, vec_ptr: int) -> None:
        """
        What: Free a Vec and its data buffer.
        Why:  Implements Drop for Vec<T>.
        """
        data_ptr = self._heap.read_word(vec_ptr + VEC_DATA_OFFSET)
        if data_ptr != NULL_PTR:
            self._heap.free(data_ptr)
        self._heap.free(vec_ptr)
        if vec_ptr in self._vec_meta:
            del self._vec_meta[vec_ptr]

    # -----------------------------------------------------------------
    # Growth
    # -----------------------------------------------------------------

    def _grow_vec(self, vec_ptr: int, length: int, old_capacity: int,
                  element_size: int) -> int:
        """
        What: Double the Vec's capacity, copying existing data to a new buffer.
        Why:  Geometric growth for amortized O(1) push.

        Returns:
            The new data buffer address.
        """
        new_capacity = max(DEFAULT_VEC_CAPACITY, old_capacity * 2)
        new_data_size = new_capacity * element_size
        new_data_ptr = self._heap.alloc(new_data_size, WORD_SIZE)

        # What: Copy existing elements to the new buffer.
        old_data_ptr = self._heap.read_word(vec_ptr + VEC_DATA_OFFSET)
        if old_data_ptr != NULL_PTR and length > 0:
            old_data = self._heap.read_bytes(old_data_ptr, length * element_size)
            self._heap.write_bytes(new_data_ptr, old_data)
            # What: Free the old data buffer.
            self._heap.free(old_data_ptr)

        # What: Update header with new capacity and data pointer.
        self._heap.write_word(vec_ptr + VEC_CAP_OFFSET, new_capacity)
        self._heap.write_word(vec_ptr + VEC_DATA_OFFSET, new_data_ptr)

        return new_data_ptr

    # -----------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------

    def vec_count(self) -> int:
        """What: Number of tracked Vec instances."""
        return len(self._vec_meta)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/runtime/vec_heap.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs)
# exports: VecHeap, VEC_HEADER_SIZE, VEC_LEN_OFFSET, VEC_CAP_OFFSET, VEC_DATA_OFFSET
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
# Lines:      271
