"""
UBELoER v4.0.0 Phase 2.17 -- x86-64 Instruction Encoder Package
================================================================
What: x86-64 machine code encoder for the UBELoER microop instruction set.
      Translates MicroopFn/MicroopModule/MicroopCrate objects into raw .text
      bytes suitable for embedding in an ELF .text section.
Why:  UBELoER strict closure requires native binary emission. The microop layer
      (Phase 2.5) defined hardware-level instructions; this package materializes
      them into actual x86-64 machine code bytes. The ELF writer (Phase 2.16)
      consumes our output.

Exports:
    modrm          -- ModR/M and SIB byte encoders, register mapping
    rex            -- REX prefix encoder
    instructions   -- Per-instruction byte emitters (mov, add, jmp, etc.)
    encoder        -- Microop-to-machine dispatcher: encode_microop, encode_fn

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .modrm import encode_modrm, encode_sib, reg_index
from .rex import encode_rex, needs_rex
from .encoder import encode_microop, encode_fn, TextRelocation, RelocationKind


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/x86_64/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.17 (x86-64 instruction encoder)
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
# Lines:      32
