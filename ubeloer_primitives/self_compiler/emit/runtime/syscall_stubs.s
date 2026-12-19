# =============================================================================
# UBELoER v4.0.0 Phase 2.19 -- Raw x86-64 Syscall Stubs
# =============================================================================
# What: Minimal assembly entry points that execute the syscall instruction.
# Why:  The UBELoER .ub -> bytecode -> microop pipeline has no "raw syscall"
#       primitive at the .ub level. These stubs are the irreducible CPU-level
#       bridge between user-mode UBELoER code and the Linux kernel.
#
# Calling convention (System V AMD64 ABI):
#   Arguments in: rdi, rsi, rdx, rcx, r8, r9
#   First arg (rdi) is ALWAYS the syscall number.
#   Remaining args shift: rsi->rdi, rdx->rsi, rcx->rdx, r8->r10, r9->r8, stack->r9
#
# Linux syscall convention:
#   rax = syscall number
#   rdi, rsi, rdx, r10, r8, r9 = args 1-6
#   Return value in rax (negative = -errno)
#   Clobbers rcx and r11 (used by syscall instruction internally)
#
# Assembly: $ as --64 -o syscall_stubs.o syscall_stubs.s
# Link:     Linked into final ELF by Pass 2.16 ELF writer.
# =============================================================================

    .text

# -----------------------------------------------------------------------------
# __ubeloer_syscall0(number) -> result
# What: Zero-argument syscall.
# Why:  Used by getpid, etc.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall0
    .type   __ubeloer_syscall0, @function
__ubeloer_syscall0:
    mov     %rdi, %rax          # rax = syscall number
    syscall
    ret
    .size   __ubeloer_syscall0, . - __ubeloer_syscall0

# -----------------------------------------------------------------------------
# __ubeloer_syscall1(number, arg1) -> result
# What: One-argument syscall.
# Why:  Used by close, exit, exit_group, brk.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall1
    .type   __ubeloer_syscall1, @function
__ubeloer_syscall1:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    syscall
    ret
    .size   __ubeloer_syscall1, . - __ubeloer_syscall1

# -----------------------------------------------------------------------------
# __ubeloer_syscall2(number, arg1, arg2) -> result
# What: Two-argument syscall.
# Why:  Used by munmap.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall2
    .type   __ubeloer_syscall2, @function
__ubeloer_syscall2:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    mov     %rdx, %rsi          # rsi = arg2
    syscall
    ret
    .size   __ubeloer_syscall2, . - __ubeloer_syscall2

# -----------------------------------------------------------------------------
# __ubeloer_syscall3(number, arg1, arg2, arg3) -> result
# What: Three-argument syscall.
# Why:  Used by write, read, open.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall3
    .type   __ubeloer_syscall3, @function
__ubeloer_syscall3:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    mov     %rdx, %rsi          # rsi = arg2
    mov     %rcx, %rdx          # rdx = arg3
    syscall
    ret
    .size   __ubeloer_syscall3, . - __ubeloer_syscall3

# -----------------------------------------------------------------------------
# __ubeloer_syscall4(number, arg1, arg2, arg3, arg4) -> result
# What: Four-argument syscall.
# Why:  Placeholder; no current wrappers use exactly 4 args but future
#       syscalls (e.g., openat) may.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall4
    .type   __ubeloer_syscall4, @function
__ubeloer_syscall4:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    mov     %rdx, %rsi          # rsi = arg2
    mov     %rcx, %rdx          # rdx = arg3
    mov     %r8,  %r10          # r10 = arg4  (syscall uses r10, not rcx)
    syscall
    ret
    .size   __ubeloer_syscall4, . - __ubeloer_syscall4

# -----------------------------------------------------------------------------
# __ubeloer_syscall5(number, arg1, arg2, arg3, arg4, arg5) -> result
# What: Five-argument syscall.
# Why:  Placeholder for future use.
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall5
    .type   __ubeloer_syscall5, @function
__ubeloer_syscall5:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    mov     %rdx, %rsi          # rsi = arg2
    mov     %rcx, %rdx          # rdx = arg3
    mov     %r8,  %r10          # r10 = arg4
    mov     %r9,  %r8           # r8  = arg5
    syscall
    ret
    .size   __ubeloer_syscall5, . - __ubeloer_syscall5

# -----------------------------------------------------------------------------
# __ubeloer_syscall6(number, arg1, arg2, arg3, arg4, arg5, arg6) -> result
# What: Six-argument syscall (maximum for Linux).
# Why:  Used by mmap (6 args).
# Note: arg6 comes from the stack per System V ABI (7th parameter).
# -----------------------------------------------------------------------------
    .global __ubeloer_syscall6
    .type   __ubeloer_syscall6, @function
__ubeloer_syscall6:
    mov     %rdi, %rax          # rax = syscall number
    mov     %rsi, %rdi          # rdi = arg1
    mov     %rdx, %rsi          # rsi = arg2
    mov     %rcx, %rdx          # rdx = arg3
    mov     %r8,  %r10          # r10 = arg4
    mov     %r9,  %r8           # r8  = arg5
    mov     8(%rsp), %r9        # r9  = arg6 (from stack: return addr is at 0(%rsp))
    syscall
    ret
    .size   __ubeloer_syscall6, . - __ubeloer_syscall6

# -----------------------------------------------------------------------------
# __ubeloer_load_ptr(addr) -> value
# What: Load an 8-byte (64-bit) value from an arbitrary memory address.
# Why:  Pass 2.23a4 -- the UBELoER pointer dereference codegen is not yet
#       wired at the native level. This stub provides the primitive operation
#       needed to read argv[idx] from the argv pointer array. Once pointer
#       deref codegen lands (Pass 2.24), this stub becomes redundant.
# Args: rdi = address to read from
# Returns: rax = 8-byte value at that address
# -----------------------------------------------------------------------------
    .global __ubeloer_load_ptr
    .type   __ubeloer_load_ptr, @function
__ubeloer_load_ptr:
    mov     (%rdi), %rax
    ret
    .size   __ubeloer_load_ptr, . - __ubeloer_load_ptr

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/syscall_stubs.s
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs)
# exports: __ubeloer_syscall{0..6}, __ubeloer_load_ptr
# version: 0.2.0
