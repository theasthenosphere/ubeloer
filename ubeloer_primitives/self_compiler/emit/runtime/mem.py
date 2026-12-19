"""
UBELoER v4.0.0 Phase 2.19 -- Memory Operations (Stage 0 Oracle)
=================================================================
What: Python-backed implementations of memcpy, memmove, memset, memcmp
      matching mem.ub semantics. Operates on bytearray buffers to simulate
      raw pointer memory operations.
Why:  Stage 0 cannot execute native pointer operations. These functions
      provide identical semantics for testing the runtime's memory layer
      over Python bytearrays.

Note: All functions take a bytearray (the heap) + offset instead of raw
      pointers. The offset-based API maps directly to the NativeHeapAllocator's
      backing store.

Owns: rt_memcpy, rt_memcpy_bytes, rt_memmove, rt_memset, rt_memcmp, rt_memcmp_bytes
Depends on: __future__
"""

from __future__ import annotations


def rt_memcpy(
    buf: bytearray, dst_offset: int, src_offset: int, n: int
) -> None:
    """
    What: Copy `n` bytes from src_offset to dst_offset within `buf`.
    Why:  Stage 0 oracle for mem.ub::memcpy(). Regions must not overlap.

    Args:
        buf: The backing memory (heap bytearray).
        dst_offset: Destination offset in buf.
        src_offset: Source offset in buf.
        n: Number of bytes to copy.

    Raises:
        ValueError: If ranges exceed buffer bounds.
    """
    _bounds_check(buf, dst_offset, n, "rt_memcpy/dst")
    _bounds_check(buf, src_offset, n, "rt_memcpy/src")
    # What: Use slice copy -- Python handles non-overlapping correctly.
    data = bytes(buf[src_offset:src_offset + n])
    buf[dst_offset:dst_offset + n] = data


def rt_memcpy_bytes(
    buf: bytearray, dst_offset: int, src: bytes
) -> None:
    """
    What: Copy external bytes into buf at dst_offset.
    Why:  Convenience for tests that inject data from Python bytes objects.

    Args:
        buf: The backing memory.
        dst_offset: Destination offset.
        src: Source bytes to copy in.
    """
    n = len(src)
    _bounds_check(buf, dst_offset, n, "rt_memcpy_bytes")
    buf[dst_offset:dst_offset + n] = src


def rt_memmove(
    buf: bytearray, dst_offset: int, src_offset: int, n: int
) -> None:
    """
    What: Copy `n` bytes handling overlap correctly.
    Why:  Stage 0 oracle for mem.ub::memmove(). Safe when dst and src
          regions overlap.

    Args:
        buf: The backing memory.
        dst_offset: Destination offset.
        src_offset: Source offset.
        n: Number of bytes to move.
    """
    _bounds_check(buf, dst_offset, n, "rt_memmove/dst")
    _bounds_check(buf, src_offset, n, "rt_memmove/src")

    if dst_offset <= src_offset:
        # What: Forward copy.
        for i in range(n):
            buf[dst_offset + i] = buf[src_offset + i]
    else:
        # What: Backward copy to handle overlap.
        for i in range(n - 1, -1, -1):
            buf[dst_offset + i] = buf[src_offset + i]


def rt_memset(
    buf: bytearray, offset: int, byte_val: int, n: int
) -> None:
    """
    What: Fill `n` bytes at `offset` with `byte_val`.
    Why:  Stage 0 oracle for mem.ub::memset().

    Args:
        buf: The backing memory.
        offset: Start offset.
        byte_val: Byte value (0-255) to fill with.
        n: Number of bytes to fill.
    """
    _bounds_check(buf, offset, n, "rt_memset")
    if byte_val < 0 or byte_val > 255:
        raise ValueError(
            f"rt_memset: byte_val must be 0-255, got {byte_val}"
        )
    buf[offset:offset + n] = bytes([byte_val]) * n


def rt_memcmp(
    buf: bytearray, a_offset: int, b_offset: int, n: int
) -> int:
    """
    What: Compare `n` bytes at two offsets. Returns 0 if equal,
          negative if a < b, positive if a > b at first difference.
    Why:  Stage 0 oracle for mem.ub::memcmp().

    Args:
        buf: The backing memory.
        a_offset: First region offset.
        b_offset: Second region offset.
        n: Number of bytes to compare.

    Returns:
        0 if regions are identical, otherwise (a[i] - b[i]) at first diff.
    """
    _bounds_check(buf, a_offset, n, "rt_memcmp/a")
    _bounds_check(buf, b_offset, n, "rt_memcmp/b")

    for i in range(n):
        av = buf[a_offset + i]
        bv = buf[b_offset + i]
        if av != bv:
            return av - bv
    return 0


def rt_memcmp_bytes(
    buf: bytearray, offset: int, expected: bytes
) -> int:
    """
    What: Compare heap region against external bytes.
    Why:  Convenience for tests verifying heap contents.

    Args:
        buf: The backing memory.
        offset: Heap offset to compare from.
        expected: Expected byte content.

    Returns:
        0 if equal, otherwise first-byte difference.
    """
    n = len(expected)
    _bounds_check(buf, offset, n, "rt_memcmp_bytes")

    for i in range(n):
        av = buf[offset + i]
        bv = expected[i]
        if av != bv:
            return av - bv
    return 0


def _bounds_check(buf: bytearray, offset: int, size: int, op: str) -> None:
    """
    What: Verify [offset, offset+size) is within buf.
    Why:  Catches out-of-bounds before silent corruption.
    """
    if offset < 0 or offset + size > len(buf):
        raise ValueError(
            f"{op}: range [{offset}, {offset + size}) out of bounds "
            f"(buffer size = {len(buf)})"
        )


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/mem.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs -- Stage 0 oracle)
# exports: rt_memcpy, rt_memcpy_bytes, rt_memmove, rt_memset, rt_memcmp,
#          rt_memcmp_bytes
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
# Lines:      182
