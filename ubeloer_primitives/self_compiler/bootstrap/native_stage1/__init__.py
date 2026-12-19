"""
UBELoER v4.0.0 Phase 2.21 -- Native Stage 1 Builder Package
=============================================================
What: End-to-end pipeline that compiles .ub source files through Stage 0
      (Python) and emits a real native x86-64 ELF executable -- the first
      true Stage 1 binary.
Why:  Passes 2.16-2.20 built the individual pipeline stages (ELF writer,
      encoder, linker, runtime, CRT0). This package integrates them into a
      single build_native_stage1() call that produces a runnable binary.

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .builder import build_native_stage1

# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/bootstrap/native_stage1/__init__.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.21 (native Stage 1 integration)
# exports: build_native_stage1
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
# Lines:      22
