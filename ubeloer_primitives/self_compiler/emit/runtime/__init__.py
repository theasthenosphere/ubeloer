"""
UBELoER v4.0.0 Phase 2.19 -- Native Runtime Stubs
====================================================
What: Runtime foundation for native UBELoER binaries (Stage 1/2 ELFs).
      Provides syscall wrappers, heap allocator, panic handler, memory ops,
      and runtime initialization glue.
Why:  Native binaries cannot rely on Python -- they need direct Linux kernel
      communication via syscalls, their own allocator, and a structured panic
      path. This package provides both the .ub canonical specs AND Python
      Stage 0 oracles for testing.

Submodules:
    syscalls        -- Linux x86-64 syscall wrappers (10 syscalls)
    alloc           -- Bump+free-list heap allocator over mmap'd memory
    panic_runtime   -- Panic handler with message formatting + hook support
    mem             -- memcpy, memmove, memset, memcmp
    runtime_init    -- CRT0-called initialization (heap, panic hook, stdio)

Assembly:
    syscall_stubs.s -- Raw x86-64 syscall instruction entry points

Interface contracts:
    CRT0 (Pass 2.20): must call __ubeloer_runtime_init before __ubeloer_main.
    ELF writer (Pass 2.16): link syscall_stubs.o into .text, runtime .o into
        the executable. Symbol resolution via standard ELF relocation.

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .syscalls import (
    sys_write, sys_read, sys_open, sys_close,
    sys_exit, sys_exit_group,
    sys_mmap, sys_munmap, sys_brk,
    sys_getpid,
)
from .alloc import NativeHeapAllocator
from .panic_runtime import panic_with_message, set_panic_hook, take_panic_hook
from .mem import rt_memcpy, rt_memmove, rt_memset, rt_memcmp

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs)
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
# Lines:      46
