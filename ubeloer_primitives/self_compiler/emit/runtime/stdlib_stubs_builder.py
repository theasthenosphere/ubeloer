"""
UBELoER v4.0.0 Phase 2.22e -- Stdlib Stubs Object Builder (Parameterized)
==========================================================================
What: Programmatically generates a relocatable .o file containing panic-on-call
      stubs for ALL unresolved __fn_-N stdlib extern function references found
      in the program object file.
Why:  GNU as cannot handle symbol names containing `-` (minus/hyphen) in source
      syntax, but ELF symbol tables support arbitrary bytes in symbol names.
      This module bypasses the assembler entirely, using the Pass 2.16 ELF writer
      to emit correct .o bytes with the exact symbol names the encoder produces.

Strategy (Pass 2.22e -- parameterized discovery):
    - When given program.o bytes, scans the ELF symbol table for SHN_UNDEF
      entries matching the __fn_-N pattern. This automatically covers all
      stdlib fn IDs produced by codegen/lower.py's negative-ID encoding,
      regardless of how many .ub files were compiled or which stdlib functions
      they reference.
    - Falls back to the legacy static list (IDs -2..-44) if no program.o is
      provided, for standalone testing / backwards compat.
    - One shared panic handler (__ubeloer_stdlib_unimplemented) that:
        1. Writes "stdlib fn not implemented\n" to stderr via SYS_write
        2. Exits with code 102 via SYS_exit_group
    - One 5-byte JMP rel32 stub per unresolved symbol, pointing to the handler.
    - All symbols are STB_GLOBAL STT_FUNC, satisfying the linker's PLT32 relocs.

Machine code layout in .text:
    [0x00..0x1F]  panic handler (32 bytes, padded)
    [0x20..0x24]  stub for first symbol (jmp rel32, 5 bytes)
    [0x25..0x29]  stub for second symbol (jmp rel32, 5 bytes)
    ...           (5 bytes each, N stubs)
    [after stubs] "stdlib fn not implemented\n" (26 bytes)

Owns: discover_unresolved_fn_symbols, build_stdlib_stubs_object, main
Depends on: __future__, os, re, struct, sys, typing, ubeloer_primitives
"""

from __future__ import annotations

import os
import re
import struct
import sys
from typing import Dict, List, Optional, Set, Tuple

# What: Set up import paths for sibling packages.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_EMIT_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.writer import ElfWriter
from ubeloer_primitives.self_compiler.emit.elf.section_builder import (
    make_text_section, make_rodata_section,
)
from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FUNC, STT_OBJECT,
    R_X86_64_PC32,
    SHN_UNDEF,
)


# =============================================================================
# SECTION 1 -- Symbol Discovery
# =============================================================================

# What: Regex for matching __fn_-N symbol names (negative stdlib fn IDs).
# Why:  The encoder (emit/x86_64/encoder.py) emits CALL_DIRECT targets as
#       __fn_<fn_id> where fn_id is negative for stdlib calls. We match
#       exactly that pattern to avoid false positives on user functions.
_FN_STUB_PATTERN = re.compile(r'^__fn_-\d+$')

# What: Legacy static list of 43 symbols from Pass 2.22c (IDs -2 through -44).
# Why:  Fallback when no program.o is available (standalone testing, CLI mode).
LEGACY_STUB_SYMBOLS: List[str] = [
    f"__fn_{n}" for n in range(-2, -45, -1)
]

# What: Human-readable name mapping for known stdlib fn IDs (documentation).
# Why:  Diagnostics and debug output can show the stdlib function each ID maps to.
#       This does NOT need to be exhaustive for stub generation to work -- stubs
#       are generated for ALL discovered symbols regardless of whether they appear
#       here. IDs not in this dict get a generic "stdlib fn (unknown)" label.
SYMBOL_NAMES: Dict[str, str] = {
    "__fn_-2": "ast::BinOp::Add",
    "__fn_-3": "MirBinOp::Add",
    "__fn_-4": "MirBinOp::Sub",
    "__fn_-5": "write (Display::fmt)",
    "__fn_-6": "MirBinOp::Div",
    "__fn_-7": "MirBinOp::Rem",
    "__fn_-8": "MirBinOp::BitAnd",
    "__fn_-9": "MirBinOp::BitOr",
    "__fn_-10": "MirBinOp::BitXor",
    "__fn_-11": "MirBinOp::Shl",
    "__fn_-12": "MirBinOp::Shr",
    "__fn_-13": "MirBinOp::Eq",
    "__fn_-14": "MirBinOp::Ne",
    "__fn_-15": "MirBinOp::Lt",
    "__fn_-16": "MirBinOp::Gt",
    "__fn_-17": "write (fmt::Write)",
    "__fn_-18": "MirBinOp::Ge",
    "__fn_-19": "push (Vec::push)",
    "__fn_-20": "ast::BinOp::Sub",
    "__fn_-21": "ast::BinOp::Mul",
    "__fn_-22": "ast::BinOp::Div",
    "__fn_-23": "ast::BinOp::Rem",
    "__fn_-24": "ast::BinOp::BitAnd",
    "__fn_-25": "ast::BinOp::BitOr",
    "__fn_-26": "ast::BinOp::BitXor",
    "__fn_-27": "ast::BinOp::Shl",
    "__fn_-28": "ast::BinOp::Shr",
    "__fn_-29": "ast::BinOp::Eq",
    "__fn_-30": "ast::BinOp::Ne",
    "__fn_-31": "ast::BinOp::Lt",
    "__fn_-32": "ast::BinOp::Gt",
    "__fn_-33": "ast::BinOp::Le",
    "__fn_-34": "ast::BinOp::Ge",
    "__fn_-35": "Some (Option::Some)",
    "__fn_-36": "ast::UnaryOp::Neg",
    "__fn_-37": "UnOp::Neg",
    "__fn_-38": "UnOp::Not",
    "__fn_-39": "ast::UnaryOp::Not",
    "__fn_-40": "Ty::Path",
    "__fn_-41": "clone",
    "__fn_-42": "String::new",
    "__fn_-43": "Ty::Ref",
    "__fn_-44": "as_ref",
}


def discover_unresolved_fn_symbols(
    program_o_bytes: bytes,
    exclude_symbols: Optional[Set[str]] = None,
) -> List[str]:
    """
    What: Scan an ELF relocatable object's symbol table for undefined function
          symbols that need stub definitions and return them as a sorted list.
    Why:  Pass 2.23b1 -- the encoder now emits actual function names (e.g.,
          "HashMap::new", "__ubeloer_syscall3") as relocation symbols instead of
          generic "__fn_-N" names. This function discovers ALL undefined symbols
          that need stubs (excluding those provided by other linked .o files).

    Args:
        program_o_bytes: Raw bytes of the compiled program.o ELF relocatable.
        exclude_symbols: Set of symbol names that are defined elsewhere (e.g.,
            in syscall_stubs.o, runtime_init.o, crt0.o) and do NOT need stubs.
            If None, falls back to legacy __fn_-N pattern matching only.

    Returns:
        Sorted list of symbol names that are SHN_UNDEF and need stub definitions.
        Sorted alphabetically for deterministic output.
    """
    from ubeloer_primitives.self_compiler.emit.linker.elf_reader import (
        read_object_bytes,
    )

    elf_obj = read_object_bytes(program_o_bytes, filename="program.o")

    # What: Collect all undefined symbols from program.o.
    # Why:  SHN_UNDEF (section_idx == 0) means the symbol is an external reference
    #       that the linker must resolve. We collect all non-empty names.
    unresolved: Set[str] = set()
    defined: Set[str] = set()
    for sym in elf_obj.symbols:
        if sym.section_idx == SHN_UNDEF and sym.name:
            unresolved.add(sym.name)
        elif sym.section_idx != SHN_UNDEF and sym.name:
            defined.add(sym.name)

    # What: Remove symbols that are defined within program.o itself.
    # Why:  Pass 2.24q81 — cross-module calls within program.o create SHN_UNDEF
    #       references (e.g., sample_compiler.ub calls Lexer::new from lexer.ub).
    #       But the same program.o also DEFINES Lexer::new (from the lexer module).
    #       Without this filter, stubs override the real compiled functions.
    unresolved -= defined

    # What: Remove Self::method symbols that have a real Type::method defined.
    # Why:  Pass 2.24q85 — compiled code calls Self::strip_number_suffix but
    #       the real function is Lexer::strip_number_suffix (defined in program.o).
    #       The linker resolves Self::X to the stub version. Fix: map Self::method
    #       to the existing defined Type::method.
    self_to_remove: Set[str] = set()
    defined_methods: Set[str] = set()
    for d in defined:
        if "::" in d:
            method = d.split("::", 1)[1]
            defined_methods.add(method)
    for u in list(unresolved):
        if u.startswith("Self::"):
            method = u[6:]
            if method in defined_methods:
                self_to_remove.add(u)
    unresolved -= self_to_remove

    # What: Remove symbols that are defined in other linked .o files.
    # Why:  Symbols like __ubeloer_syscall3, __ubeloer_load_ptr, _start,
    #       __ubeloer_runtime_init are provided by syscall_stubs.o, crt0.o,
    #       and runtime_init.o. They don't need stubs.
    if exclude_symbols:
        unresolved -= exclude_symbols

    # What: Also exclude well-known internal symbols that don't need stubs.
    # Why:  Symbols starting with "." or that are empty are ELF internals.
    unresolved = {s for s in unresolved if not s.startswith(".")}

    # What: Sort alphabetically for deterministic .o output.
    # Why:  Consistent ordering -> reproducible builds -> diffable artifacts.
    return sorted(unresolved)


# =============================================================================
# SECTION 1b -- Backwards-Compatible Alias
# =============================================================================

# What: STDLIB_STUB_SYMBOLS is the legacy name used by tests and the old builder.
# Why:  Tests may import this symbol. Keep it pointing to the static 43-entry list
#       so existing test assertions don't break. The actual stub generation now
#       uses discover_unresolved_fn_symbols() when program.o bytes are available.
STDLIB_STUB_SYMBOLS: List[str] = LEGACY_STUB_SYMBOLS


# =============================================================================
# SECTION 2 -- Machine Code Generation
# =============================================================================

def _build_panic_handler() -> Tuple[bytes, int]:
    """
    What: Generate x86-64 machine code for the shared panic handler.
    Why:  All N stubs jump here. The handler:
          1. Calls SYS_write(2, msg_ptr, 26) to print diagnostic to stderr.
          2. Calls SYS_exit_group(102) to terminate with distinct exit code.

    The message string is placed at the end of .text (after all stubs), reached
    via RIP-relative LEA. The displacement is patched by the caller once the
    full .text layout is known.

    Returns:
        Tuple of (machine code bytes padded to 32 bytes, LEA displacement offset).
    """
    code = bytearray()

    # mov $1, %eax          -- SYS_write (zero-extends to rax)
    code += b'\xb8\x01\x00\x00\x00'

    # mov $2, %edi          -- fd = stderr
    code += b'\xbf\x02\x00\x00\x00'

    # lea msg(%rip), %rsi   -- buf = message (RIP-relative, displacement patched later)
    # Encoding: REX.W + lea r64, [rip+disp32] = 48 8d 35 [disp32]
    code += b'\x48\x8d\x35'
    # What: Placeholder for RIP-relative displacement (4 bytes, patched below).
    lea_disp_offset = len(code)
    code += b'\x00\x00\x00\x00'

    # mov $26, %edx         -- count = 26 bytes ("stdlib fn not implemented\n")
    code += b'\xba\x1a\x00\x00\x00'

    # syscall
    code += b'\x0f\x05'

    # mov $231, %eax        -- SYS_exit_group
    code += b'\xb8\xe7\x00\x00\x00'

    # mov $102, %edi        -- exit code 102
    code += b'\xbf\x66\x00\x00\x00'

    # syscall
    code += b'\x0f\x05'

    # ud2 (unreachable safety trap)
    code += b'\x0f\x0b'

    # What: Pad to 32-byte alignment for clean stub offsets.
    while len(code) < 32:
        code += b'\xcc'  # INT3 padding

    return bytes(code), lea_disp_offset


def _build_stub(target_offset: int, stub_offset: int) -> bytes:
    """
    What: Generate a 5-byte JMP rel32 to the panic handler.
    Why:  Each stub is just an unconditional jump. The rel32 displacement
          is computed as: target - (stub + 5) [IP after the JMP instruction].

    Args:
        target_offset: Byte offset of __ubeloer_stdlib_unimplemented in .text.
        stub_offset: Byte offset of this stub in .text.

    Returns:
        5 bytes: E9 [rel32 little-endian]
    """
    # What: JMP rel32. IP at execution = stub_offset + 5.
    rel32 = target_offset - (stub_offset + 5)
    return b'\xe9' + struct.pack('<i', rel32)


# What: Noop stub size (must be fixed for offset calculation).
# Why:  xor eax, eax (2 bytes) + ret (1 byte) = 3 bytes total.
NOOP_STUB_SIZE = 3


def _build_noop_stub() -> bytes:
    """
    What: Generate a 3-byte no-op stub that returns 0 in RAX.
    Why:  Pass 2.23b1 -- for bootstrap closure, stdlib functions don't need
          real implementations yet. Returning 0 (null pointer / false / empty)
          allows the compile pipeline to proceed past build_keyword_table()
          without crashing. The caller (attempt_lex) ignores the return value
          and returns 0, allowing the binary to reach write_minimal_elf().

    Machine code:
        31 c0     xor eax, eax    ; RAX = 0 (zero-extends to 64-bit)
        c3        ret             ; return to caller

    Returns:
        3 bytes: xor eax,eax + ret
    """
    return b'\x31\xc0\xc3'


# =============================================================================
# SECTION 3 -- Object File Builder
# =============================================================================

def build_stdlib_stubs_object(
    program_o_bytes: Optional[bytes] = None,
    mode: str = "panic",
    exclude_symbols: Optional[Set[str]] = None,
    variant_tag_map: Optional[Dict[str, int]] = None,
) -> bytes:
    """
    What: Build a complete ELF64 relocatable .o file containing stubs for every
          unresolved symbol in the program object that needs a stub definition.
    Why:  The linker needs definitions for these symbols. This function produces
          the .o bytes ready to link alongside program.o, crt0.o, syscall_stubs.o,
          and runtime_init.o.

    Args:
        program_o_bytes: If provided, the raw bytes of program.o. The builder will
            scan its symbol table to discover the set of undefined externals.
            If None, falls back to the legacy 43-symbol static list (IDs -2..-44).
        mode: Stub behavior mode.
            "panic" -- stubs print diagnostic and exit 102 (original behavior).
            "noop"  -- stubs return 0 in RAX without side effects (Pass 2.23b1).
                       Allows bootstrap closure to proceed past stdlib calls that
                       don't need real implementations for the output to succeed.
        exclude_symbols: Set of symbol names defined in other .o files that should
            NOT get stubs (they have real implementations).
        variant_tag_map: Optional mapping from qualified enum variant constructor
            names (e.g., "TokenKind::Fn") to their positional discriminant index
            within their parent enum. Pass 2.24q72 -- unifies stub discriminant
            tags with MIR SwitchInt tags so match dispatch works for both same-file
            and cross-file enums. Symbols not in this map get sequential tags
            starting from 1000 (safe non-colliding range for non-variant stubs).

    Returns:
        Bytes of a valid ET_REL ELF64 object file.
    """
    # What: Determine which symbols need stubs.
    # Why:  Parameterized discovery from program.o is the primary path. The legacy
    #       static list is the fallback for standalone testing / CLI.
    if program_o_bytes is not None:
        discovered = discover_unresolved_fn_symbols(
            program_o_bytes, exclude_symbols=exclude_symbols)
        # What: Union with legacy list for safety -- ensure we never regress.
        # Why:  If the encoder produces a symbol that somehow doesn't appear in
        #       program.o's symtab (shouldn't happen, but defense in depth), the
        #       legacy symbols still get stubs.
        all_syms = set(discovered) | set(LEGACY_STUB_SYMBOLS)
        # What: Sort legacy __fn_-N names by numeric ID; real names sort last.
        # Why:  Pass 2.23b1b -- the encoder now emits real symbol names (e.g.,
        #       "HashMap::new") alongside legacy __fn_-N references. The old
        #       sort key assumed all names were __fn_-N and crashed on int().
        def _sort_key(name: str) -> tuple:
            parts = name.split("_")
            try:
                return (0, abs(int(parts[-1])))
            except ValueError:
                return (1, name)
        stub_symbols = sorted(all_syms, key=_sort_key)
    else:
        stub_symbols = list(LEGACY_STUB_SYMBOLS)

    writer = ElfWriter()

    if mode == "noop":
        # What: Tagged-cell mode -- stubs return pointers to unique static cells.
        # Why:  Pass 2.24d fix -- returning 0 (NULL) caused segfaults because callers
        #       dereference the return value with LOAD_MEM to read enum discriminant
        #       tags. Every enum variant constructor (TokenKind::Fn, Ok, Err, etc.)
        #       must return a valid pointer to a cell where field[0] = unique_tag.
        #       Each stub gets a unique tag based on its position in the list.
        #       Cell layout: [tag: u64, payload: u64] = 16 bytes.
        #       Stub code: lea rax, [rip+disp32]; ret = 8 bytes.
        #
        # EXCEPTION (Pass 2.24b): Allocator symbols get REDIRECT stubs (JMP to
        # the real allocator function) instead of noops.
        #
        # EXCEPTION (Pass 2.24c): P0 stdlib intrinsics get REDIRECT stubs to
        # assembly implementations in runtime_init.o.
        _ALLOC_REDIRECTS: Dict[str, str] = {
            "alloc::alloc": "__ubeloer_alloc",
            "alloc::realloc": "__ubeloer_realloc",
            "alloc::dealloc": "__ubeloer_free",
            # What: Box::new(x) -> identity (transparent thin-pointer Box). Fixes the
            #       front-end body-lowering keystone: unrouted, Box::new wrapped values
            #       in a 2-word cell the no-op Deref never unwrapped, dropping every
            #       boxed value. Now Box<T>==&T uniformly; pipeline reaches codegen.
            "Box::new": "__ubeloer_box_new",
            # What: Option/Box::as_deref -> identity. Completes the transparent-Box
            #       keystone: as_deref had no real symbol, so it fell to the generic
            #       weak stub (jmp __ubeloer_alloc_variant) which WRAPPED the receiver
            #       in a bogus {tag,payload} variant cell instead of unwrapping it.
            #       Every `tail.as_deref()` (block tail, if-else, return value) then
            #       returned garbage, dropping the value. Under the transparent model
            #       Box<T>==&T==ptr, so Option<Box<T>>::as_deref()==Option<&T> is identity.
            "as_deref": "__ubeloer_identity",
            "Option::as_deref": "__ubeloer_identity",
            # Pass 2.24c P0 intrinsics:
            "ptr::write": "__ubeloer_ptr_write",
            "ptr::read": "__ubeloer_ptr_read",
            "size_of": "__ubeloer_size_of",
            "hash": "__ubeloer_hash",
            "null_mut": "__ubeloer_null_mut",
            # R56 (#365-livenessloop ROOT): the name resolver strips the `std::`
            # prefix, so the symbol the compiler actually emits is the BARE
            # `mem::replace` (verified: nm shows weak `mem::replace` @0x523f68 as a
            # noop `jmp __ubeloer_alloc_variant` stub, NOT bound to the real
            # __ubeloer_mem_replace intrinsic @0x401239). Only `std::mem::replace`
            # was keyed, so the bare name fell through to the generic alloc_variant
            # weak stub. That stub returns a bogus {tag,payload} cell AND never
            # writes the new value back into *dest. HashMap::grow() does
            #   let old = std::mem::replace(&mut self.buckets, Vec::with_capacity(n))
            # then `for bucket in old { ... }`; the garbage cell's field-0 deref
            # SIGSEGVs at HashMap::grow+567 the very first time the keyword-table
            # HashMap grows in Lexer::new (the compiler's first HashMap). Mirror
            # the dual-key `mem::swap`/`std::mem::swap` pattern below.
            "mem::replace": "__ubeloer_mem_replace",
            "std::mem::replace": "__ubeloer_mem_replace",
            # What: q136 C3 -- real mem::swap intrinsic (was noop alloc_variant).
            # Why:  FnLowerer::lower_fn_body swaps populated Vecs into MirBody;
            #       without this, result is empty -> main emits no body.
            "mem::swap": "__ubeloer_mem_swap",
            "std::mem::swap": "__ubeloer_mem_swap",
            # What: q137 -- 24-byte Vec-width swap for lower_fn_body transfer.
            # Why:  Generic mem::swap is 8B (1 qword). Vec heap headers are
            #       24B {data,len,cap}. Only lower_fn_body's two Vec field
            #       swaps use this; isolates the 24B swap from smaller sites.
            "mem::swap_vec": "__ubeloer_vec_swap",
            "std::mem::swap_vec": "__ubeloer_vec_swap",
            "ptr::copy": "__ubeloer_ptr_copy",
            # Pass 2.24e: pointer arithmetic (Vec::push, Vec::get, iterators)
            "add": "__ubeloer_ptr_add",
            "sub": "__ubeloer_ptr_sub",
            "offset": "__ubeloer_ptr_offset",
            # Pass 2.24q53: byte-stride Vec<u8>::push intrinsic
            "Vec::push_byte": "__ubeloer_vec_push_byte",
            "push_byte": "__ubeloer_vec_push_byte",
            # Pass 2.24q59: Vec function replacements -- assembly intrinsics that
            # replace the compiled generic Vec functions (which have the deref bug
            # in clone and the size_of=8 mismatch in grow/with_capacity).
            "Vec::clone_bytes": "__ubeloer_vec_clone_bytes",
            "clone_bytes": "__ubeloer_vec_clone_bytes",
            # Pass 2.24q59: Vec functions are JMP-patched in program.o directly
            # (see builder.py Phase 2.6). These redirects are fallbacks for any
            # bare-name references that slip through as unresolved stubs.
            "Vec::clone": "__ubeloer_vec_clone",
            "Vec::with_capacity": "__ubeloer_vec_with_capacity",
            "Vec::grow": "__ubeloer_vec_grow",
            # Pass 2.24q55: byte-bulk-copy Vec<u8>::extend_from_slice intrinsic
            "Vec::extend_from_slice": "__ubeloer_vec_extend_bytes",
            "extend_from_slice": "__ubeloer_vec_extend_bytes",
            # Pass 2.24q101: word-bulk-copy Vec<T>::extend_from_slice intrinsic
            # (for Vec<usize> and other 8-byte-stride element types)
            "Vec::extend_from_slice_words": "__ubeloer_vec_extend_words",
            "extend_from_slice_words": "__ubeloer_vec_extend_words",
            # Pass 2.24q61: stride-8 array -> Vec<u8> copy (for &[u8; N] arguments)
            "Vec::extend_from_array": "__ubeloer_vec_extend_array",
            "extend_from_array": "__ubeloer_vec_extend_array",
            # Pass 2.24q56: type-qualified to_le_bytes intrinsics (ELF emission)
            "u16::to_le_bytes": "__ubeloer_u16_to_le_bytes",
            "u32::to_le_bytes": "__ubeloer_u32_to_le_bytes",
            "u64::to_le_bytes": "__ubeloer_u64_to_le_bytes",
            "i16::to_le_bytes": "__ubeloer_u16_to_le_bytes",
            "i32::to_le_bytes": "__ubeloer_u32_to_le_bytes",
            "i64::to_le_bytes": "__ubeloer_u64_to_le_bytes",
            "usize::to_le_bytes": "__ubeloer_u64_to_le_bytes",
            "isize::to_le_bytes": "__ubeloer_u64_to_le_bytes",
            # Pass 2.24q56: bare to_le_bytes fallback (unqualified calls from
            # pack_i32/pack_u32/pack_i64 in instructions.ub where receiver type
            # may not resolve). Default to 8-byte (u64) width -- callers that
            # index individual bytes[0..3] will still read correct values.
            "to_le_bytes": "__ubeloer_u64_to_le_bytes",
            "as_bytes": "__ubeloer_as_bytes",
            "str::as_bytes": "__ubeloer_as_bytes",
            "String::as_bytes": "__ubeloer_as_bytes",
            "len": "__ubeloer_dual_len",
            "str::len": "__ubeloer_str_len",
            "String::len": "__ubeloer_str_len",
            "replace": "__ubeloer_identity",
            "str::replace": "__ubeloer_identity",
            "String::replace": "__ubeloer_identity",
            "starts_with": "__ubeloer_false",
            "str::starts_with": "__ubeloer_false",
            "parse": "__ubeloer_parse_i128",
            "map_err": "__ubeloer_identity",
            "Result::map_err": "__ubeloer_identity",
            # Pass 2.24q93: String stubs — in UBELoER memory model, String = &str = data-segment ptr
            "String::from": "__ubeloer_identity",
            "String::new": "__ubeloer_string_new",
            "String::clone": "__ubeloer_identity",
            # Phase 0 string-runtime: push_str = binary concat (returns new string).
            # Why:  Bump allocator can't grow in place, so push_str(a, b) -> new [a+b].
            #       The write-back (recv = concat(recv, arg)) is handled in mir/lower.py.
            "push_str": "__ubeloer_str_concat",
            "String::push_str": "__ubeloer_str_concat",
            # L1 string-literal output: String::push(char) appends a single byte
            # to the [u32_len][content][NUL] layout, returning a NEW string (bump
            # allocator can't grow in place). The write-back (recv = result) is
            # handled in mir/lower.py, exactly like push_str. The push->String::push
            # dispatch (vs the Vec<u8> stride-8 __ubeloer_vec_push) is in mir/lower.py.
            "String::push": "__ubeloer_string_push",
            # Phase 0 string-runtime: as_str = identity (String IS its own &str).
            # Why:  Data-segment format string layout [u32_len][content] is the same
            #       type for both String and &str. No conversion needed.
            "as_str": "__ubeloer_identity",
            "String::as_str": "__ubeloer_identity",
            "str::as_str": "__ubeloer_identity",
            # Phase 0 string-runtime: to_string on ints -> __ubeloer_int_to_str.
            # Why:  __ubeloer_int_to_str already exists (q185) and produces the
            #       [u32_len][ascii_digits] format. Reuse it for explicit .to_string().
            "to_string": "__ubeloer_int_to_str",
            "usize::to_string": "__ubeloer_int_to_str",
            "i32::to_string": "__ubeloer_int_to_str",
            "u32::to_string": "__ubeloer_int_to_str",
            "i64::to_string": "__ubeloer_int_to_str",
            "u64::to_string": "__ubeloer_int_to_str",
            "is_empty": "__ubeloer_is_empty",
            "Vec::is_empty": "__ubeloer_is_empty",
            "String::is_empty": "__ubeloer_string_is_empty",
            "unwrap": "__ubeloer_unwrap",
            "Option::unwrap": "__ubeloer_unwrap",
            "Result::unwrap": "__ubeloer_unwrap",
            # What: expect is semantically unwrap + panic message (message ignored in Stage 1).
            # Why:  offset_of calls .expect() which had no symbol → fell through to garbage 1145.
            "expect": "__ubeloer_expect",
            "Option::expect": "__ubeloer_expect",
            "Result::expect": "__ubeloer_expect",
            "unwrap_or": "__ubeloer_unwrap_or",
            "Option::unwrap_or": "__ubeloer_unwrap_or",
            "unwrap_or_default": "__ubeloer_unwrap_or_default",
            "contains_key": "__ubeloer_hashmap_contains_key",
            "HashMap::contains_key": "__ubeloer_hashmap_contains_key",
            "format": "__ubeloer_format",
            "assert": "__ubeloer_assert",
            "get_function_bytes": "__ubeloer_get_function_bytes",
            "copy_from_slice": "__ubeloer_copy_from_slice",
            # Pass 2.24q93: SectionMeta trait methods — read struct fields directly
            "sec_flags": "__ubeloer_sec_flags",
            "sec_type": "__ubeloer_sec_type",
            "sec_data_len": "__ubeloer_sec_data_len",
            "sec_bss_size": "__ubeloer_sec_bss_size",
            # Pass 2.24q93: HashMap keys → Vec + Vec sort intrinsics
            "HashMap::keys_collect": "__ubeloer_hashmap_keys_collect",
            "keys_collect": "__ubeloer_hashmap_keys_collect",
            "Vec::sort": "__ubeloer_vec_sort",
            "sort": "__ubeloer_vec_sort",
            "Vec::new": "__ubeloer_vec_new",
            "Vec::push": "__ubeloer_vec_push",
            "push": "__ubeloer_vec_push",
            # What: q146 -- Vec::pop -> real intrinsic returning Option{Some|None}.
            # Why:  pop had no redirect and fell to the generic noop alloc_variant
            #       stub. The codegen's LinearScanAllocator builds free_regs then
            #       does free_regs.pop().unwrap(); the stub returned a {tag=1145}
            #       cell, unwrap passed it through, and reg_for deref'd it so every
            #       local mapped to register 1145 -- binary ops collapsed to the LHS
            #       (40+2 -> 40). Real pop restores correct register allocation.
            "Vec::pop": "__ubeloer_vec_pop",
            "pop": "__ubeloer_vec_pop",
            "Vec::len": "__ubeloer_vec_len",
            "Ok": "__ubeloer_ok_ctor",
            "Result::Ok": "__ubeloer_ok_ctor",
            "Err": "__ubeloer_err_ctor",
            "Result::Err": "__ubeloer_err_ctor",
            "Some": "__ubeloer_some_ctor",
            "Option::Some": "__ubeloer_some_ctor",
            # What: q138 deep-copy variant ctors for struct-payload MopOperand variants.
            # Why:  Generic alloc_variant stores payload POINTER as-is. For Reg/Mem,
            #       payload is a stack-local PhysReg that dangles after map_instruction
            #       returns. Dedicated ctors heap-copy the PhysReg so the variant cell
            #       owns its data. Fixes SIGSEGV in encode_fn -> reg_index (cls=garbage).
            "MopOperand::Reg": "__ubeloer_mopoperand_reg_ctor",
            "MopOperand::Mem": "__ubeloer_mopoperand_mem_ctor",
            "microop::MopOperand::Reg": "__ubeloer_mopoperand_reg_ctor",
            "microop::MopOperand::Mem": "__ubeloer_mopoperand_mem_ctor",
            "mom_microop::MopOperand::Reg": "__ubeloer_mopoperand_reg_ctor",
            "mom_microop::MopOperand::Mem": "__ubeloer_mopoperand_mem_ctor",
            # Pass 2.24m2: char-class + Option/Result discriminant intrinsics
            "is_ascii_alphabetic": "__ubeloer_is_ascii_alphabetic",
            "is_ascii_digit": "__ubeloer_is_ascii_digit",
            "is_whitespace": "__ubeloer_is_whitespace",
            # Pass 2.24q1: fix symbol-name mismatch -- codegen emits the full
            # "is_ascii_whitespace" / "is_ascii_alphanumeric" names, not the
            # shortened forms. Without these entries the symbols resolve to
            # tagged-cell noop stubs (always-truthy pointers), causing infinite
            # loops in the lexer's identifier/whitespace scanning.
            "is_ascii_whitespace": "__ubeloer_is_whitespace",
            "is_ascii_alphanumeric": "__ubeloer_is_ascii_alphanumeric",
            "Option::is_some": "__ubeloer_is_some",
            "is_some": "__ubeloer_is_some",
            "Option::is_none": "__ubeloer_is_none",
            "is_none": "__ubeloer_is_none",
            "Result::is_ok": "__ubeloer_is_ok",
            "is_ok": "__ubeloer_is_ok",
            "Result::is_err": "__ubeloer_is_err",
            "is_err": "__ubeloer_is_err",
            # Pass 2.24e: bare method name -> qualified method name redirects.
            # Why:  The codegen emits method calls with bare names (e.g., "push"
            #       for tokens.push(tok)). The compiled method definitions have
            #       qualified names (e.g., "Vec::push"). Without redirects, bare
            #       names resolve to tagged-cell noop stubs (return static addr).
            # IMPORTANT: Ambiguous names (insert, get, clear, iter) must
            #   route to the type used on the CRITICAL PATH (Lexer/Parser).
            #   - insert: HashMap::insert (build_keyword_table uses HashMap)
            #   - get: HashMap::get (keyword lookup) -- Vec indexing uses VEC_GET opcode
            #   - clone: 16-byte shallow copy (Pass 2.24q88)
            "clone": "__ubeloer_clone",
            "regfile_for_target": "__ubeloer_identity",
            "int_arg_regs": "X86_64RegFile::int_arg_regs",
            "float_arg_regs": "X86_64RegFile::float_arg_regs",
            "return_reg": "X86_64RegFile::return_reg",
            "float_return_reg": "X86_64RegFile::float_return_reg",
            "caller_saved_regs": "X86_64RegFile::caller_saved_regs",
            # Pass 2.24e: bare method name -> qualified method name redirects.
            # Why:  The codegen emits method calls with bare names (e.g., "push"
            #       for tokens.push(tok)). The compiled method definitions have
            #       qualified names (e.g., "Vec::push"). Without redirects, bare
            #       names resolve to tagged-cell noop stubs (return static addr).
            # NOTE: Arg order for chained field-method calls (self.field.method(arg))
            #   is swapped vs direct calls (self.method(arg)). This is a codegen bug
            #   in the parallel-move resolver (Pass 2.24f). Simple redirects work for
            #   direct calls; chained calls will still have wrong arg order.
            # Pass 2.24q100 — bare push must resolve to the actual runtime helper, not
            # to a Vec::push symbol that may not be linked. The previous Vec::push redirect
            # only worked when no caller actually invoked it.
            "push": "__ubeloer_vec_push",
            # Pass 2.24q78: Removed 6 redirects to nonexistent external symbols.
            # Vec::pop/extend/iter/remove + HashMap::get/get_mut/insert/clear
            # don't exist as standalone globals -- they're compiled inline into
            # program.o. These now fall through to tagged-cell noop stubs like
            # the other 635 stubs. When the compiled code calls these methods,
            # it resolves them through the fn_registry (real compiled functions
            # in program.o), not through these stubs.
            # Pass 2.24q86: HashMap intrinsics now exist as real assembly.
            "HashMap::new": "__ubeloer_hashmap_new",
            "HashMap::insert": "__ubeloer_smart_insert",
            "HashMap::get": "__ubeloer_hashmap_get",
            # Pass 2.24q88: String::from and from = identity (text already valid data-segment str)
            "String::from": "__ubeloer_identity",
            "from": "__ubeloer_identity",
            # Pass 2.24q87: bare "get" needed for Lexer keyword lookup.
            # Uses smart dispatch: checks if rdi is a HashMap (cap==256) before
            # routing to hashmap_get. Non-HashMap .get() calls return None sentinel.
            "get": "__ubeloer_smart_get",
            # Pass 2.24q87: bare "insert" uses smart dispatch like "get".
            "insert": "__ubeloer_smart_insert",
            # Pass 2.24q180: HashMap::remove was unimplemented -> noop stub returned
            # garbage; regalloc spill path .remove().unwrap() then SIGSEGV'd at 5+
            # locals. bare "remove" smart-dispatches (HashMap cap==256 -> real remove,
            # else None). Vec::remove still a follow-up (returns None for non-HashMaps).
            "HashMap::remove": "__ubeloer_hashmap_remove",
            "remove": "__ubeloer_smart_remove",
        }

        # What: Placeholder -- swap redirects disabled (see Pass 2.24f).
        # Why:  Arg swap is NOT universal: direct method calls have correct order,
        #       only chained field-access method calls have swapped args. A simple
        #       xchg wrapper breaks direct calls. Proper fix requires codegen changes.
        _SWAP_REDIRECTS: Dict[str, str] = {}

        # What: TAGGED_STUB_SIZE = 15 bytes per stub: mov rsi,rdi (3) + lea rdi,[rip+disp32] (7) + jmp rel32 (5).
        # Why:  Pass 2.24q88 — allocating stubs preserve data-carrying variant payloads.
        TAGGED_STUB_SIZE = 15  # mov rsi,rdi + lea rdi,[rip+disp32] + jmp __ubeloer_alloc_variant
        CELL_SIZE = 16         # [tag: u64, payload: u64]

        # What: Count non-redirect stubs for data section sizing.
        # Why:  Three categories: (1) plain JMP redirects, (2) XCHG+JMP swap
        #       redirects, (3) tagged-cell noop stubs for everything else.
        _ALL_REDIRECTS = {**_ALLOC_REDIRECTS, **_SWAP_REDIRECTS}
        noop_stubs = [s for s in stub_symbols if s not in _ALL_REDIRECTS]
        redirect_stubs = [s for s in stub_symbols if s in _ALLOC_REDIRECTS]
        swap_stubs = [s for s in stub_symbols if s in _SWAP_REDIRECTS]

        # What: Build .rodata section with tagged cells (one per noop stub).
        # Why:  Each cell is 16 bytes: [unique_tag, 0]. The tag is either:
        #       (a) the enum variant's positional index from variant_tag_map
        #           (matches MIR SwitchInt tags from _resolve_pattern_variant_tag),
        #       (b) a sequential value starting from 1000 for non-variant symbols
        #           (safe non-colliding range since real enum indices are small).
        #       Pass 2.24q72: prior code used 1000+idx for ALL stubs including
        #       variant constructors. SwitchInt compared against 0..N indices from
        #       enum_variants, never matching 1000+idx. This dual-domain bug caused
        #       all match arms to fall to otherwise -> segfault for cross-file enums.
        _vtm = variant_tag_map or {}
        _non_variant_counter = 0
        rodata = bytearray()
        cell_offsets: Dict[str, int] = {}
        for _idx, sym in enumerate(noop_stubs):
            cell_offsets[sym] = len(rodata)
            if sym in _vtm:
                # What: Enum variant constructor -- use positional index from enum_variants.
                # Why:  Must match what _resolve_pattern_variant_tag returns for SwitchInt.
                tag_value = _vtm[sym]
            else:
                # What: Non-variant symbol -- use 1000+ range to avoid collision.
                # Why:  These are never matched against by SwitchInt; tag value is
                #       only used for truthiness checks (non-zero = truthy pointer).
                tag_value = 1000 + _non_variant_counter
                _non_variant_counter += 1
            rodata += struct.pack('<Q', tag_value)   # tag
            rodata += struct.pack('<Q', 0)           # payload (unused for unit variants)

        # What: Build .text section with stub code.
        text_data = bytearray()
        stub_offsets: Dict[str, int] = {}
        redirect_relocs: List[Tuple[int, str]] = []

        for sym in stub_symbols:
            stub_offsets[sym] = len(text_data)
            if sym in _SWAP_REDIRECTS:
                # What: XCHG + JMP stub (8 bytes) -- swap rdi/rsi then jump.
                # Why:  Pass 2.24e workaround for codegen arg-order bug.
                #       48 87 fe = xchg %rdi,%rsi (3 bytes)
                #       e9 XX XX XX XX = jmp rel32 (5 bytes)
                text_data += b'\x48\x87\xfe'        # xchg %rdi, %rsi
                redirect_relocs.append((len(text_data) + 1, _SWAP_REDIRECTS[sym]))
                text_data += b'\xe9\x00\x00\x00\x00'  # jmp rel32 placeholder
            elif sym in _ALLOC_REDIRECTS:
                # What: JMP rel32 stub (5 bytes) with relocation to real function.
                redirect_relocs.append((len(text_data) + 1, _ALLOC_REDIRECTS[sym]))
                text_data += b'\xe9\x00\x00\x00\x00'
            else:
                # What: MOV RSI,RDI (3) + LEA RDI,[RIP+disp32] (7) + JMP rel32 (5) = 15 bytes.
                # Why:  Pass 2.24q88 — allocating variant constructor. Moves the caller's
                #       argument to RSI (payload), loads cell address into RDI (tag source),
                #       then tail-calls __ubeloer_alloc_variant which allocates {tag, payload}.
                text_data += b'\x48\x89\xfe'      # mov rsi, rdi (payload = arg)
                text_data += b'\x48\x8d\x3d'      # lea rdi, [rip+disp32] (cell addr)
                text_data += b'\x00\x00\x00\x00'  # disp32 placeholder
                text_data += b'\xe9'               # jmp rel32
                text_data += b'\x00\x00\x00\x00'  # rel32 placeholder (alloc_variant)

        # What: Patch LEA displacements.
        # Why:  In a relocatable .o, .text starts at virtual offset 0 and .rodata
        #       is separate. We need R_X86_64_PC32 relocations from .text into
        #       .rodata for each LEA instruction. The linker will patch the actual
        #       displacement at link time.
        #
        #       Strategy: Add .text and .rodata sections to the ELF writer, then
        #       add one R_X86_64_PC32 relocation per tagged-cell stub pointing from
        #       the LEA's disp32 field into the .rodata section at the cell offset.
        #       Addend = cell_offset - 4 (for the RIP displacement calculation:
        #       final_addr = S + A - P, where S = .rodata base, A = cell_offset - 4,
        #       P = reloc position in .text).

        # What: Add .text section.
        text_sec = make_text_section(bytes(text_data))
        text_idx = writer.add_section(text_sec)

        # What: Add .rodata section with the tagged cells.
        rodata_sec = make_rodata_section(bytes(rodata))
        rodata_idx = writer.add_section(rodata_sec)

        # What: Add a symbol for .rodata section (needed for relocations).
        rodata_sym_idx = writer.add_symbol(
            name=".rodata",
            section_idx=rodata_idx,
            offset=0,
            size=0,
            binding=STB_LOCAL,
            type_=STT_OBJECT,
        )

        # What: Add the shared panic handler symbol (points to first stub for compat).
        writer.add_symbol(
            name="__ubeloer_stdlib_unimplemented",
            section_idx=text_idx,
            offset=0,
            size=TAGGED_STUB_SIZE,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )

        # What: Add all stub symbols as WEAK definitions.
        # Why:  q129 root cause — a noop stub named e.g. `lower_fn_body` (a bare
        #       name emitted when cross-file type inference fails) was shadowing
        #       the REAL compiled `FnLowerer::lower_fn_body` in program.o because
        #       the final `ld` ran with --allow-multiple-definition (first-wins).
        #       The stub returned {tag=0x4AE, ...}, which the caller read as a
        #       MirBody → body.locals=0x4AE=1198 → SIGSEGV. STB_WEAK makes the
        #       linker ALWAYS prefer program.o's strong real definition when one
        #       exists, falling back to the stub only for genuinely-unresolved
        #       symbols — order-independent, so it also removes the dependency on
        #       deterministic source ordering for correctness.
        for sym in stub_symbols:
            if sym in _SWAP_REDIRECTS:
                stub_size = 8  # xchg(3) + jmp(5)
            elif sym in _ALLOC_REDIRECTS:
                stub_size = 5
            else:
                stub_size = TAGGED_STUB_SIZE
            writer.add_symbol(
                name=sym,
                section_idx=text_idx,
                offset=stub_offsets[sym],
                size=stub_size,
                binding=STB_WEAK,
                type_=STT_FUNC,
            )

        # What: Add relocations for allocating variant stubs.
        # Why:  Each stub has: mov rsi,rdi (3) + lea rdi,[rip+disp32] (7) + jmp rel32 (5).
        #       LEA disp32 at stub_offset+6 → .rodata cell.
        #       JMP rel32 at stub_offset+11 → __ubeloer_alloc_variant.
        from ubeloer_primitives.self_compiler.emit.elf.elf_types import R_X86_64_PC32
        alloc_variant_sym_idx = writer.add_symbol(
            name="__ubeloer_alloc_variant",
            section_idx=-1, offset=0, size=0,
            binding=STB_GLOBAL, type_=STT_FUNC,
        )
        from ubeloer_primitives.self_compiler.emit.elf.elf_types import R_X86_64_PLT32
        for sym in noop_stubs:
            lea_disp_offset = stub_offsets[sym] + 6  # After "48 89 fe  48 8d 3d"
            writer.add_relocation(
                section_idx=text_idx,
                offset=lea_disp_offset,
                sym_idx=rodata_sym_idx,
                type_=R_X86_64_PC32,
                addend=cell_offsets[sym] - 4,
            )
            jmp_offset = stub_offsets[sym] + 11  # After lea (10 bytes) + jmp opcode (1)
            writer.add_relocation(
                section_idx=text_idx,
                offset=jmp_offset,
                sym_idx=alloc_variant_sym_idx,
                type_=R_X86_64_PLT32,
                addend=-4,
            )

        # What: Add undefined symbols for redirect targets + relocations.
        from ubeloer_primitives.self_compiler.emit.elf.elf_types import R_X86_64_PLT32
        redirect_target_sym_idx: Dict[str, int] = {}
        for offset, target_name in redirect_relocs:
            if target_name not in redirect_target_sym_idx:
                idx = writer.add_symbol(
                    name=target_name,
                    section_idx=-1,
                    offset=0,
                    size=0,
                    binding=STB_GLOBAL,
                    type_=STT_FUNC,
                )
                redirect_target_sym_idx[target_name] = idx
            writer.add_relocation(
                section_idx=text_idx,
                offset=offset,
                sym_idx=redirect_target_sym_idx[target_name],
                type_=R_X86_64_PLT32,
                addend=-4,
            )

        return writer.build_relocatable()

    # What: Panic mode (original behavior) -- stubs jump to panic handler.
    # Why:  Default mode for development diagnostics. When a stdlib function is
    #       called that has no implementation, the binary prints a message and
    #       exits with code 102, clearly signaling which pass needs work.

    # What: Build the panic handler machine code.
    handler_code, lea_disp_offset = _build_panic_handler()
    handler_size = len(handler_code)  # 32 bytes

    # What: Build per-symbol JMP stubs.
    stubs_code = bytearray()
    stub_offsets_panic: Dict[str, int] = {}

    for sym in stub_symbols:
        offset = handler_size + len(stubs_code)
        stub_offsets_panic[sym] = offset
        stubs_code += _build_stub(0, offset)  # What: target = 0 (handler at offset 0)

    # What: Append the panic message string at the end of .text.
    # Why:  The LEA in the handler uses RIP-relative addressing to load this.
    msg = b"stdlib fn not implemented\n"
    msg_offset = handler_size + len(stubs_code)

    # What: Patch the LEA displacement in the handler.
    # Why:  LEA instruction is at handler[lea_disp_offset..lea_disp_offset+4].
    #       RIP at time of LEA execution = lea_disp_offset + 4 (after the disp32).
    #       Displacement = msg_offset - (lea_disp_offset + 4)
    handler_code_mut = bytearray(handler_code)
    lea_rip = lea_disp_offset + 4
    disp = msg_offset - lea_rip
    struct.pack_into('<i', handler_code_mut, lea_disp_offset, disp)

    # What: Concatenate all .text content.
    text_data = bytes(handler_code_mut) + bytes(stubs_code) + msg

    # What: Add .text section.
    text_sec = make_text_section(text_data)
    text_idx = writer.add_section(text_sec)

    # What: Add the shared panic handler symbol.
    writer.add_symbol(
        name="__ubeloer_stdlib_unimplemented",
        section_idx=text_idx,
        offset=0,
        size=handler_size,
        binding=STB_GLOBAL,
        type_=STT_FUNC,
    )

    # What: Add all stub symbols.
    for sym in stub_symbols:
        writer.add_symbol(
            name=sym,
            section_idx=text_idx,
            offset=stub_offsets_panic[sym],
            size=5,  # What: Each stub is exactly 5 bytes (JMP rel32).
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )

    return writer.build_relocatable()


# =============================================================================
# SECTION 4 -- CLI Entry Point
# =============================================================================

def main() -> None:
    """
    What: CLI entry point for standalone testing.
    Why:  Allows running `python3 -m ...stdlib_stubs_builder` to verify
          the .o generation works and inspect the output.
    """
    o_bytes = build_stdlib_stubs_object()
    print(f"stdlib_stubs.o: {len(o_bytes)} bytes")
    print(f"  Symbols: __ubeloer_stdlib_unimplemented + {len(LEGACY_STUB_SYMBOLS)} stubs (legacy mode)")

    # What: Optionally write to file for inspection with readelf.
    out_path = "/tmp/ubeloer_stdlib_stubs_test.o"
    with open(out_path, "wb") as f:
        f.write(o_bytes)
    print(f"  Written to: {out_path}")
    print(f"  Inspect with: readelf -s {out_path}")


if __name__ == "__main__":
    main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/stdlib_stubs_builder.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.24q1 (char-class runtime stub hijack fix)
# exports: build_stdlib_stubs_object, discover_unresolved_fn_symbols,
#          STDLIB_STUB_SYMBOLS, LEGACY_STUB_SYMBOLS, SYMBOL_NAMES
# version: 0.5.0
# changelog:
#   0.2.0 -- Pass 2.22e: parameterized discovery from program.o, noop mode
#   0.3.0 -- Pass 2.24c: add redirect stubs for P0 intrinsics
#   0.4.0 -- Pass 2.24d: replace xor-eax-ret noops with tagged-cell LEA stubs.
#            Each stub returns a pointer to a unique .rodata cell [tag, 0] so
#            callers that dereference the return value to read enum discriminant
#            tags don't crash on NULL. R_X86_64_PC32 relocations link .text LEAs
#            to .rodata cells.
#   0.5.0 -- Pass 2.24q1: fix symbol-name mismatch for is_ascii_whitespace and
#            is_ascii_alphanumeric. Codegen emits full "is_ascii_*" names but
#            redirect map only had shortened forms ("is_whitespace"). Added
#            correct entries + new __ubeloer_is_ascii_alphanumeric intrinsic.
#            Stage 1 exit: 124 (timeout/infinite loop) -> 139 (segfault in later
#            pipeline stage). Lexer no longer hangs.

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
# Lines:      986
