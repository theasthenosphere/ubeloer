"""
UBELoER v4.0.0 Phase 2.20 -- argc/argv/envp Built-in API (Stage 0 Python)
==========================================================================
What: Python implementations of the process argument and environment access
      built-ins declared in argv.ub. These run in the Stage 0 bytecode
      interpreter and simulate reading from __ubeloer_argc/__ubeloer_argv/
      __ubeloer_envp globals that CRT0's _start sets at process startup.
Why:  Before native binaries are fully self-hosted, the bytecode interpreter
      needs these built-ins to test argument-handling logic. In native mode,
      these functions compile to direct reads from the BSS globals; in Stage 0,
      they delegate to Python's sys.argv and os.environ.

Design:
    - Stage 0 (interpreter): uses sys.argv / os.environ as the backing store.
    - Stage 1+ (native): compiled from argv.ub declarations, reads BSS globals.
    - The API surface is identical in both modes; only the backing store differs.

Interface:
    args_count() -> int
    arg_at(idx: int) -> Optional[str]
    env_get(name: str) -> Optional[str]
    args_all() -> List[str]
    program_name() -> Optional[str]

    set_argv(args: List[str]) -> None   -- test injection hook
    set_envp(env: Dict[str, str]) -> None  -- test injection hook

Owns: args_count, arg_at, env_get, args_all, program_name, set_argv, set_envp, reset
Depends on: __future__, os, sys, typing
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

# =============================================================================
# SECTION 1 -- Internal State
# =============================================================================

# What: Module-level state mirroring the CRT0 BSS globals.
# Why:  In Stage 0, we don't have real BSS globals. These Python variables
#       serve the same purpose. Default to sys.argv / os.environ.
_argc: Optional[int] = None
_argv: Optional[List[str]] = None
_envp: Optional[Dict[str, str]] = None


def _get_argv() -> List[str]:
    """
    What: Return the current argv list.
    Why:  Lazily defaults to sys.argv if no test injection has occurred.
    """
    if _argv is not None:
        return _argv
    return sys.argv


def _get_envp() -> Dict[str, str]:
    """
    What: Return the current envp dict.
    Why:  Lazily defaults to os.environ if no test injection has occurred.
    """
    if _envp is not None:
        return _envp
    return dict(os.environ)


# =============================================================================
# SECTION 2 -- Public API (matches argv.ub declarations)
# =============================================================================

def args_count() -> int:
    """
    What: Return the number of command-line arguments (argc).
    Why:  Maps to reading __ubeloer_argc in native mode.
    """
    if _argc is not None:
        return _argc
    return len(_get_argv())


def arg_at(idx: int) -> Optional[str]:
    """
    What: Return the command-line argument at index idx, or None if out of bounds.
    Why:  Maps to reading __ubeloer_argv[idx] in native mode.
          Bounds-checked: returns None for negative or too-large indices.
    """
    argv = _get_argv()
    if idx < 0 or idx >= len(argv):
        return None
    return argv[idx]


def env_get(name: str) -> Optional[str]:
    """
    What: Return the value of environment variable `name`, or None if unset.
    Why:  Maps to walking __ubeloer_envp in native mode. In Stage 0, this
          is a dict lookup on os.environ.
    """
    envp = _get_envp()
    return envp.get(name)


def args_all() -> List[str]:
    """
    What: Return all command-line arguments as a list of strings.
    Why:  Convenience for iteration without repeated arg_at calls.
    """
    return list(_get_argv())


def program_name() -> Optional[str]:
    """
    What: Return argv[0] (the program name), or None if argv is empty.
    Why:  Convenience shorthand for arg_at(0).
    """
    return arg_at(0)


# =============================================================================
# SECTION 3 -- Test Injection Hooks
# =============================================================================

def set_argv(args: List[str]) -> None:
    """
    What: Override the argv list for testing purposes.
    Why:  Tests need to simulate different argument vectors without modifying
          sys.argv, which affects the entire process.
    """
    global _argc, _argv
    _argv = list(args)
    _argc = len(args)


def set_envp(env: Dict[str, str]) -> None:
    """
    What: Override the envp dict for testing purposes.
    Why:  Tests need to simulate different environment variables without
          modifying os.environ, which affects the entire process.
    """
    global _envp
    _envp = dict(env)


def reset() -> None:
    """
    What: Reset argv/envp overrides back to system defaults.
    Why:  Test cleanup to avoid cross-test contamination.
    """
    global _argc, _argv, _envp
    _argc = None
    _argv = None
    _envp = None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/crt0/argv.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.20 (CRT0 / entry point)
# exports: args_count, arg_at, env_get, args_all, program_name,
#          set_argv, set_envp, reset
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
# Lines:      164
