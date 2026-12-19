# =============================================================================
# UBELoER v4.0.0 Phase 2.22 -- Native Stdlib Stubs (Panic-on-Call)
# =============================================================================
# What: This file is NOT assembled by GNU as directly. Symbols with `-` in
#       their names cannot be expressed in AT&T assembly syntax. Instead,
#       stdlib_stubs_builder.py generates the .o bytes programmatically using
#       the Pass 2.16 ELF writer, with correct symbol names like __fn_-2.
#
# This file serves as human-readable documentation of the stub layout.
# The actual machine code is: jmp __ubeloer_stdlib_unimplemented (5 bytes).
# The panic handler writes "stdlib fn not implemented\n" to stderr then exits 102.
#
# See: emit/runtime/stdlib_stubs_builder.py for the actual .o generator.
# =============================================================================
#
# Strategy: All 43 stubs jump to a shared panic handler that writes a
#           diagnostic message to stderr (fd 2) and exits with code 102.
#
# Symbol mapping (from codegen negative fn_id const table):
#   __fn_-2  => ast::BinOp::Add       __fn_-3  => MirBinOp::Add
#   __fn_-4  => MirBinOp::Sub         __fn_-5  => write (Display::fmt)
#   __fn_-6  => MirBinOp::Div         __fn_-7  => MirBinOp::Rem
#   __fn_-8  => MirBinOp::BitAnd      __fn_-9  => MirBinOp::BitOr
#   __fn_-10 => MirBinOp::BitXor      __fn_-11 => MirBinOp::Shl
#   __fn_-12 => MirBinOp::Shr         __fn_-13 => MirBinOp::Eq
#   __fn_-14 => MirBinOp::Ne          __fn_-15 => MirBinOp::Lt
#   __fn_-16 => MirBinOp::Gt          __fn_-17 => write (fmt::Write)
#   __fn_-18 => MirBinOp::Ge          __fn_-19 => push (Vec::push)
#   __fn_-20 => ast::BinOp::Sub       __fn_-21 => ast::BinOp::Mul
#   __fn_-22 => ast::BinOp::Div       __fn_-23 => ast::BinOp::Rem
#   __fn_-24 => ast::BinOp::BitAnd    __fn_-25 => ast::BinOp::BitOr
#   __fn_-26 => ast::BinOp::BitXor    __fn_-27 => ast::BinOp::Shl
#   __fn_-28 => ast::BinOp::Shr       __fn_-29 => ast::BinOp::Eq
#   __fn_-30 => ast::BinOp::Ne        __fn_-31 => ast::BinOp::Lt
#   __fn_-32 => ast::BinOp::Gt        __fn_-33 => ast::BinOp::Le
#   __fn_-34 => ast::BinOp::Ge        __fn_-35 => Some
#   __fn_-36 => ast::UnaryOp::Neg     __fn_-37 => UnOp::Neg
#   __fn_-38 => UnOp::Not             __fn_-39 => ast::UnaryOp::Not
#   __fn_-40 => Ty::Path              __fn_-41 => clone
#   __fn_-42 => String::new           __fn_-43 => Ty::Ref
#   __fn_-44 => as_ref
#
# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/stdlib_stubs.s
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.22 (B3 fix -- stdlib link stubs, documentation only)
# version: 0.1.0
