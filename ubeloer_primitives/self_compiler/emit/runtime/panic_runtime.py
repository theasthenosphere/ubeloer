"""
UBELoER v4.0.0 Phase 2.19 -- Panic Handler (Stage 0 Oracle)
=============================================================
What: Python-backed panic handler matching panic_runtime.ub semantics.
      Writes structured panic messages to stderr and terminates with
      exit code 101.
Why:  Stage 0 testing needs to verify panic message format and exit
      behavior without executing native code. Tests catch SystemExit
      and capture stderr to validate output.

Exit code: 101 (matches stdlib/panic/panic.ub and panic_runtime.ub).
Output format: "thread 'main' panicked at '<msg>' at <file>:<line>:<col>\\n"

Owns: set_panic_hook, take_panic_hook, panic_with_message, reset_panic_state
Depends on: __future__, sys, typing
"""

from __future__ import annotations

import sys
from typing import Callable, Optional

# What: Panic exit code -- must match panic_runtime.ub PANIC_EXIT_CODE.
PANIC_EXIT_CODE = 101

# What: Global panic hook storage.
# Why:  Equivalent to panic_runtime.ub's __PANIC_HOOK static.
_panic_hook: Optional[Callable] = None


def set_panic_hook(hook: Callable) -> None:
    """
    What: Install a custom panic hook.
    Why:  Stage 0 oracle for panic_runtime.ub::set_panic_hook().
          The hook receives (msg, file, line, col) before default behavior.

    Args:
        hook: Callable(msg: str, file: str, line: int, col: int) -> None.
    """
    global _panic_hook
    _panic_hook = hook


def take_panic_hook() -> Optional[Callable]:
    """
    What: Retrieve and clear the current panic hook.
    Why:  Stage 0 oracle for panic_runtime.ub::take_panic_hook().
          "Take" semantics -- prevents re-entrance.

    Returns:
        The previously installed hook, or None if none was set.
    """
    global _panic_hook
    hook = _panic_hook
    _panic_hook = None
    return hook


def panic_with_message(
    msg: str,
    file: str = "<unknown>",
    line: int = 0,
    col: int = 0,
) -> None:
    """
    What: Core panic entry point. Writes diagnostic to stderr, then exits 101.
    Why:  Stage 0 oracle for panic_runtime.ub::__panic_with_message().

    Output format:
        thread 'main' panicked at '<msg>' at <file>:<line>:<col>

    Args:
        msg: Panic message string.
        file: Source file where panic occurred.
        line: Line number in source file.
        col: Column number in source file.

    Raises:
        SystemExit(101): Always. Tests should catch this.
    """
    # What: Invoke and clear panic hook if installed.
    hook = take_panic_hook()
    if hook is not None:
        try:
            hook(msg, file, line, col)
        except Exception:
            # What: Hook failure must not prevent panic completion.
            pass

    # What: Write formatted panic message to stderr.
    # Why:  Matches the exact format from panic_runtime.ub.
    panic_msg = f"thread 'main' panicked at '{msg}' at {file}:{line}:{col}\n"
    sys.stderr.write(panic_msg)
    sys.stderr.flush()

    # What: Terminate with panic exit code.
    sys.exit(PANIC_EXIT_CODE)


def reset_panic_state() -> None:
    """
    What: Clear panic hook state.
    Why:  Test isolation between runs.
    """
    global _panic_hook
    _panic_hook = None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/panic_runtime.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs -- Stage 0 oracle)
# exports: panic_with_message, set_panic_hook, take_panic_hook,
#          reset_panic_state, PANIC_EXIT_CODE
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
# Lines:      115
