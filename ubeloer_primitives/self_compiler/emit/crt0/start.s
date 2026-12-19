# =============================================================================
# UBELoER v4.0.0 Phase 2.20 -- CRT0 Entry Point (_start)
# =============================================================================
# What: Minimal C runtime zero entry point for native UBELoER ELF64 binaries.
# Why:  The Linux kernel maps an ELF binary into memory and jumps to _start
#       (the e_entry address). The kernel does NOT call main() -- CRT0 bridges
#       that gap. It extracts argc/argv/envp from the initial stack layout,
#       stores them in globals for the argv API, aligns the stack per System V
#       ABI, calls the runtime init hook, calls main(), and exits with the
#       return value.
#
# Stack layout on entry (set up by the kernel's ELF loader):
#   rsp+0           argc        (8 bytes, integer)
#   rsp+8           argv[0]     (pointer to first argument string)
#   rsp+8+8*1       argv[1]
#   ...
#   rsp+8+8*argc    NULL        (argv terminator)
#   rsp+8+8*(argc+1) envp[0]   (pointer to first environment string)
#   ...
#                   NULL        (envp terminator)
#                   auxv[]      (auxiliary vector, key/value pairs)
#
# Contract with Pass 2.16 (ELF writer):
#   The ELF writer MUST set e_entry to the address of _start.
#   _start must be marked STB_GLOBAL, STT_FUNC in the symbol table.
#
# Contract with Pass 2.19 (runtime):
#   __ubeloer_runtime_init is called with no arguments before main().
#   It must initialize: heap allocator, panic handler, any thread-local
#   state. If it fails, it must call exit_group(127) itself -- it must
#   not return on failure.
#
# References:
#   - System V AMD64 ABI, section 3.4 (process initialization)
#   - Linux kernel fs/binfmt_elf.c create_elf_tables()
#   - glibc sysdeps/x86_64/start.S for comparison
# =============================================================================

    .section .text
    .global _start
    .type _start, @function

_start:
    # What: Clear the frame pointer to mark the deepest stack frame.
    # Why:  Debuggers and unwinders use rbp=0 as the stack-trace terminator.
    #       The System V ABI specifies this convention (section 3.4.1).
    xor     %ebp, %ebp

    # What: Extract argc from the stack.
    # Why:  The kernel places argc as the first 8-byte value at rsp on entry.
    mov     (%rsp), %rdi

    # What: Store argc in the global __ubeloer_argc for the argv API.
    # Why:  args_count() reads this; we save it before any stack manipulation.
    mov     %rdi, __ubeloer_argc(%rip)

    # What: Compute argv pointer (rsp + 8).
    # Why:  argv[0] starts immediately after argc on the initial stack.
    lea     8(%rsp), %rsi

    # What: Store argv pointer in the global __ubeloer_argv for the argv API.
    # Why:  arg_at() dereferences this to access individual argument strings.
    mov     %rsi, __ubeloer_argv(%rip)

    # What: Compute envp pointer: argv + (argc + 1) * 8.
    # Why:  envp starts right after the NULL terminator of the argv array.
    #       argc is still in rdi from above.
    lea     1(%rdi), %rax          # rax = argc + 1
    lea     (%rsi, %rax, 8), %rdx  # rdx = argv + (argc+1)*8 = &envp[0]

    # What: Store envp pointer in the global __ubeloer_envp.
    # Why:  env_get() walks this array to find environment variables.
    mov     %rdx, __ubeloer_envp(%rip)

    # What: Align the stack to a 16-byte boundary.
    # Why:  System V ABI requires 16-byte alignment before any CALL instruction.
    #       The kernel guarantees rsp is 16-byte aligned on entry, but after
    #       our reads above rsp is still at the original position. We force
    #       alignment defensively because __ubeloer_runtime_init or main may
    #       use SSE/AVX instructions that fault on misaligned stack.
    and     $-16, %rsp

    # What: Push a dummy 8-byte value if needed to maintain 16-byte alignment
    #       after the CALL pushes the return address (8 bytes).
    # Why:  CALL pushes 8 bytes, so the stack must be 16-byte aligned BEFORE
    #       the CALL, which means rsp mod 16 == 0 here. The `and $-16, %rsp`
    #       above ensures this. But we need the alignment to survive through
    #       main's call too. Sub 8 so after call's push we're aligned.
    sub     $8, %rsp

    # What: Call the runtime initialization function.
    # Why:  Initializes heap allocator, panic hooks, thread-local storage,
    #       and any other runtime state that main() depends on. If init fails,
    #       it must not return (must call exit_group itself).
    call    __ubeloer_runtime_init

    # What: Restore argc/argv into argument registers for main().
    # Why:  __ubeloer_runtime_init may have clobbered rdi/rsi (they are
    #       caller-saved per System V ABI). Reload from our globals.
    mov     __ubeloer_argc(%rip), %rdi
    lea     __ubeloer_argv(%rip), %rax
    mov     (%rax), %rsi

    # What: Call main().
    # Why:  This is the user's entry point. UBELoER main() returns i32.
    call    main

    # What: Use main's return value as the process exit code.
    # Why:  rax holds main()'s return value. Move it to rdi (arg1 for
    #       exit_group) and invoke the exit_group syscall to terminate
    #       all threads.
    mov     %eax, %edi             # exit code = (i32) main return value
    mov     $231, %eax             # __NR_exit_group = 231
    syscall

    # What: Unreachable trap instruction.
    # Why:  exit_group never returns. If somehow execution reaches here,
    #       hlt will raise SIGSEGV in user mode, giving a clear crash
    #       rather than silent UB.
    hlt

    .size _start, .-_start


# =============================================================================
# SECTION 2 -- Global storage for argc / argv / envp
# =============================================================================
# What: BSS globals that CRT0 writes and the argv API reads.
# Why:  After _start extracts the kernel-provided values, they must be
#       accessible to the UBELoER argv built-in functions. Placing them
#       in .bss means they take no space in the binary, just in memory.

    .section .bss
    .global __ubeloer_argc
    .global __ubeloer_argv
    .global __ubeloer_envp
    .align 8

__ubeloer_argc:
    .quad 0

__ubeloer_argv:
    .quad 0

__ubeloer_envp:
    .quad 0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/crt0/start.s
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.20 (CRT0 / entry point)
# symbols: _start, __ubeloer_argc, __ubeloer_argv, __ubeloer_envp
# contract-2.16: ELF writer sets e_entry = address of _start
# contract-2.19: __ubeloer_runtime_init called before main; must not return on failure
# version: 0.1.0
