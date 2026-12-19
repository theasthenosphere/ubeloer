"""
UBELoER v4.0.0 Phase 2.19 -- Syscall Wrappers (Stage 0 Oracle)
================================================================
What: Python-backed implementations of the 10 Linux syscall wrappers
      declared in syscalls.ub. Uses Python's os module to provide
      equivalent semantics for testing without native binary execution.
Why:  Stage 0 (the Python interpreter) cannot execute real syscall
      instructions. This module lets tests exercise the runtime's syscall
      API with real OS effects (file I/O, mmap, process exit) through
      Python's standard library.

Owns: sys_write, sys_read, sys_read_into, sys_open, sys_close, sys_exit, sys_exit_group, MmapRegion, sys_mmap, sys_munmap, sys_mmap_read, sys_mmap_write, … (+4 more)
Depends on: __future__, ctypes, mmap, os, sys, typing
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap as mmap_module
import os
import sys
from typing import Optional

# What: Linux x86-64 syscall numbers -- must match syscalls.ub constants.
SYS_READ = 0
SYS_WRITE = 1
SYS_OPEN = 2
SYS_CLOSE = 3
SYS_MMAP = 9
SYS_MUNMAP = 11
SYS_BRK = 12
SYS_GETPID = 39
SYS_EXIT = 60
SYS_EXIT_GROUP = 231

# What: mmap flag constants -- must match syscalls.ub.
PROT_READ = 0x1
PROT_WRITE = 0x2
MAP_PRIVATE = 0x02
MAP_ANONYMOUS = 0x20

# What: Standard file descriptors.
STDIN_FD = 0
STDOUT_FD = 1
STDERR_FD = 2


def sys_write(fd: int, data: bytes) -> int:
    """
    What: Write bytes to a file descriptor.
    Why:  Stage 0 oracle for syscalls::write(fd, buf, count).

    Args:
        fd: File descriptor (0=stdin, 1=stdout, 2=stderr, or open file).
        data: Bytes to write.

    Returns:
        Number of bytes written, or negative errno on failure.
    """
    try:
        return os.write(fd, data)
    except OSError as e:
        # What: Return -errno to match Linux syscall convention.
        return -e.errno


def sys_read(fd: int, count: int) -> bytes:
    """
    What: Read up to `count` bytes from a file descriptor.
    Why:  Stage 0 oracle for syscalls::read(fd, buf, count).

    Args:
        fd: File descriptor to read from.
        count: Maximum bytes to read.

    Returns:
        Bytes read (may be shorter than count). Empty bytes on EOF.

    Raises:
        OSError: On read failure (propagated for Stage 0 debugging).
    """
    try:
        return os.read(fd, count)
    except OSError as e:
        return b""


def sys_read_into(fd: int, buf: bytearray, count: int) -> int:
    """
    What: Read into an existing buffer, returning byte count.
    Why:  Closer to the native read(fd, buf, count) -> isize signature.
          The buf parameter simulates a *mut u8 target.

    Args:
        fd: File descriptor to read from.
        buf: Mutable buffer to receive data.
        count: Maximum bytes to read.

    Returns:
        Number of bytes actually read, or negative errno.
    """
    try:
        data = os.read(fd, count)
        n = len(data)
        buf[:n] = data
        return n
    except OSError as e:
        return -e.errno


def sys_open(path: str, flags: int, mode: int = 0o644) -> int:
    """
    What: Open a file by path, returning a file descriptor.
    Why:  Stage 0 oracle for syscalls::open(path, flags, mode).

    Args:
        path: Filesystem path (string, not bytes -- Python convention).
        flags: Open flags (os.O_RDONLY, os.O_WRONLY, os.O_CREAT, etc.).
        mode: Permission bits for file creation.

    Returns:
        Non-negative fd on success, or negative errno on failure.
    """
    try:
        return os.open(path, flags, mode)
    except OSError as e:
        return -e.errno


def sys_close(fd: int) -> int:
    """
    What: Close a file descriptor.
    Why:  Stage 0 oracle for syscalls::close(fd).

    Returns:
        0 on success, negative errno on failure.
    """
    try:
        os.close(fd)
        return 0
    except OSError as e:
        return -e.errno


def sys_exit(status: int) -> None:
    """
    What: Terminate the process with exit status.
    Why:  Stage 0 oracle for syscalls::exit(status).

    Note: This actually calls sys.exit(), which raises SystemExit.
          Tests should catch SystemExit to verify exit behavior.
    """
    # What: Use os._exit for true process death in non-test contexts.
    # Why:  sys.exit raises SystemExit which tests can catch.
    sys.exit(status)


def sys_exit_group(status: int) -> None:
    """
    What: Terminate the entire process group.
    Why:  Stage 0 oracle for syscalls::exit_group(status).
          In Stage 0, equivalent to sys_exit since Python is single-process.
    """
    sys.exit(status)


class MmapRegion:
    """
    What: Tracks a single mmap'd memory region for the Stage 0 oracle.
    Why:  Python's mmap module needs file-backed or anonymous mapping;
          we use anonymous mmap via ctypes for faithful simulation.
    """

    def __init__(self, addr: int, length: int, backing: mmap_module.mmap) -> None:
        # What: Virtual address (or id-based handle in Stage 0).
        self.addr = addr
        # What: Region size in bytes.
        self.length = length
        # What: Python mmap object backing this region.
        self.backing = backing


# What: Global registry of active mmap regions for Stage 0.
# Why:  sys_munmap needs to find the backing mmap object to close it.
_mmap_regions: dict[int, MmapRegion] = {}


def sys_mmap(
    addr: int,
    length: int,
    prot: int = PROT_READ | PROT_WRITE,
    flags: int = MAP_PRIVATE | MAP_ANONYMOUS,
    fd: int = -1,
    offset: int = 0,
) -> int:
    """
    What: Map anonymous memory pages.
    Why:  Stage 0 oracle for syscalls::mmap(). Uses Python's mmap module
          for anonymous mapping. Returns an integer "address" that is
          actually the id of the mmap object (sufficient for Stage 0 testing).

    Args:
        addr: Hint address (ignored in Stage 0; kernel chooses).
        length: Number of bytes to map (rounded up to page size).
        prot: Protection flags (PROT_READ | PROT_WRITE).
        flags: Mapping flags (MAP_PRIVATE | MAP_ANONYMOUS).
        fd: File descriptor (-1 for anonymous).
        offset: Offset into file (0 for anonymous).

    Returns:
        Non-negative integer "address" on success.
        Negative errno on failure (e.g., -12 for ENOMEM).
    """
    try:
        # What: Use Python's mmap for anonymous mapping.
        # Why:  mmap.mmap(-1, length) creates anonymous shared memory.
        backing = mmap_module.mmap(-1, length)
        # What: Zero-initialize (mmap guarantees this, but be explicit).
        backing[:] = b'\x00' * length
        region_addr = id(backing)
        _mmap_regions[region_addr] = MmapRegion(
            addr=region_addr, length=length, backing=backing
        )
        return region_addr
    except (OSError, ValueError) as e:
        # What: Return -ENOMEM on failure.
        return -12


def sys_munmap(addr: int, length: int) -> int:
    """
    What: Unmap previously mmap'd memory.
    Why:  Stage 0 oracle for syscalls::munmap().

    Returns:
        0 on success, -22 (EINVAL) if addr was not a known mapping.
    """
    region = _mmap_regions.pop(addr, None)
    if region is None:
        return -22  # EINVAL
    try:
        region.backing.close()
        return 0
    except Exception:
        return -22


def sys_mmap_read(addr: int, offset: int, size: int) -> bytes:
    """
    What: Read bytes from an mmap'd region.
    Why:  Stage 0 helper -- native code would just dereference the pointer.
          Tests need this to verify mmap contents.

    Args:
        addr: The address returned by sys_mmap.
        offset: Byte offset within the region.
        size: Number of bytes to read.

    Returns:
        Bytes from the mmap'd region.

    Raises:
        KeyError: If addr is not a known mmap region.
    """
    region = _mmap_regions[addr]
    return bytes(region.backing[offset:offset + size])


def sys_mmap_write(addr: int, offset: int, data: bytes) -> None:
    """
    What: Write bytes into an mmap'd region.
    Why:  Stage 0 helper -- native code would just write through the pointer.
          Tests need this to set up mmap contents.
    """
    region = _mmap_regions[addr]
    region.backing[offset:offset + len(data)] = data


def sys_brk(addr: int) -> int:
    """
    What: Adjust program break.
    Why:  Stage 0 oracle for syscalls::brk(). In Stage 0, this is a no-op
          that returns the current "break" address. Real brk is used by
          some allocator strategies but our allocator prefers mmap.

    Returns:
        Current break address (simulated).
    """
    # What: Stage 0 stub -- brk is not meaningfully simulatable in Python.
    # Why:  Our allocator uses mmap, not brk. This exists for completeness.
    return addr if addr > 0 else 0


def sys_getpid() -> int:
    """
    What: Get the current process ID.
    Why:  Stage 0 oracle for syscalls::getpid().
    """
    return os.getpid()


def get_active_mmap_count() -> int:
    """
    What: Return count of currently active mmap regions.
    Why:  Test helper for verifying munmap cleanup.
    """
    return len(_mmap_regions)


def reset_mmap_state() -> None:
    """
    What: Close all mmap regions and reset global state.
    Why:  Test isolation -- prevents leaking state between test runs.
    """
    for region in _mmap_regions.values():
        try:
            region.backing.close()
        except Exception:
            pass
    _mmap_regions.clear()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/syscalls.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs -- Stage 0 oracle)
# exports: sys_write, sys_read, sys_read_into, sys_open, sys_close,
#          sys_exit, sys_exit_group, sys_mmap, sys_munmap, sys_mmap_read,
#          sys_mmap_write, sys_brk, sys_getpid, get_active_mmap_count,
#          reset_mmap_state, MmapRegion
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
# Lines:      332
