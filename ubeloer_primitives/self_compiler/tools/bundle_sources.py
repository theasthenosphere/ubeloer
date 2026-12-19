#!/usr/bin/env python3
"""
UBELoER -- Increment A Bundler (Round 6b, throwaway-class tool)
==============================================================
What: Deterministically concatenate the 43 self-compiler `.ub` sources, in the
      EXACT `collect_bundle()` order of tools/build_full_native.py, into a single
      `/tmp/bundle.ub` so the UNCHANGED canonical native binary `sb` can ingest
      the whole compiler as ONE crate (Option A of native_multifile_driver_plan.md).
Why:  The native `sb` already compiles ONE `.ub` crate -> ELF through the full
      pipeline, and `emit/elf/crate_to_elf.ub` is already a single-crate name-based
      linker. Flat-concatenating the 43 modules collapses cross-module resolution
      into intra-crate name resolution the existing linker handles -- with ZERO
      change to the compiler. This bundler is the only new code Increment A needs.

      It NEVER writes over a `.ub` SOURCE (output is /tmp). Deterministic byte
      concat in sorted order => reproducible symbol layout (closure prerequisite).

Usage:
    python3 tools/bundle_sources.py [out.ub] [--strip-use]
      out.ub       default /tmp/bundle.ub
      --compact    blank generated metadata comments (automatic above native source limit)
      --strip-use  neutralize `use crate::`/`use std::`/`use self::` lines
                   (single- AND multi-line `{ ... }` blocks). Default: keep them
                   (sb tolerates/ignores `use` lines; A0 confirmed).

Owns: collect_bundle, main
Depends on: __future__, sys, pathlib
"""

from __future__ import annotations

import sys
from pathlib import Path

# Anchor in-tree, independent of cwd (agent cwd resets between calls).
_THIS = Path(__file__).resolve()
_SELF_COMPILER_DIR = _THIS.parent.parent  # .../self_compiler

# Mirror tools/build_full_native.py EXACTLY (collect_bundle order is load-bearing).
_DRIVER_MAIN = _SELF_COMPILER_DIR / "bootstrap" / "native_stage1" / "sample_compiler.ub"
_BUNDLE_DIRS = (
    "lexer", "parser", "mir", "codegen", "mom",
    "emit/x86_64", "emit/elf", "emit/crt0", "emit/runtime",
)
# borrow_check_bridge.ub: orphan WIP (0 .ub callers) importing the never-ported
# .ub ownership module, so it constructs undefined structs and false-trips §A
# name-resolution soundness checks (GOAL §D6). Kept in sync with
# tools/build_full_native.py and test_stage1_binary.py _BUNDLE_SKIP.
_BUNDLE_SKIP = {"__main__.ub", "sample_exit42.ub", "borrow_check_bridge.ub"}


def collect_bundle() -> list[Path]:
    files: list[Path] = [_DRIVER_MAIN]
    for d in _BUNDLE_DIRS:
        for ub in sorted((_SELF_COMPILER_DIR / d).glob("*.ub")):
            if ub.name not in _BUNDLE_SKIP:
                files.append(ub)
    return files


def _strip_description_blocks(text: str) -> str:
    """Blank out every `[description] ... [/description]` block.

    A2 finding: these doc blocks contain backtick/bracket free-text (e.g.
    `[0u8; N]`, `const X: i32 = 1 + 2`). The native lexer enters description
    free-text mode for the FIRST one (file start) but lexes a mid-stream
    `[description]` as CODE, choking on the bracketed body => exit 40. Since
    they are pure documentation (not code), blank them all. Line count preserved.
    """
    out: list[str] = []
    in_desc = False
    for line in text.split("\n"):
        st = line.strip()
        if not in_desc and st == "[description]":
            in_desc = True
            out.append("")
            continue
        if in_desc:
            out.append("")
            if st == "[/description]":
                in_desc = False
            continue
        out.append(line)
    return "\n".join(out)


def _strip_manifest_header(text: str) -> str:
    """Blank the LoER manifest header at the TOP of a module.

    Third case alongside the `#`-blanking and `[description]`-stripping above,
    and it exists for exactly the same reason: the native lexer's
    `_skip_manifest_header()` (lexer/lexer.py) runs ONCE at OFFSET 0, but the
    bundler prepends a `// ===== BUNDLE MODULE 00 =====` banner before the first
    module. The skip loop therefore sees `/`, stops immediately, and module 00's
    manifest header (`!executable:`, `!name:`, `@version:`, `*author:`) tokenizes
    as SOURCE.

    Until parse_crate was made loud, the resulting two parse errors were SILENTLY
    DISCARDED -- an item failed, at least one other item succeeded, and the error
    was dropped on the floor. No code was lost (item count is 62 either way; the
    swallowed lines are pure metadata), but the compiler was being fed garbage
    tokens and saying nothing.

    ONLY THE LEADING REGION IS TOUCHED. `!`, `@`, `*`, `~`, `>` are also real
    sigil CODE prefixes (`!kind :`, `@ret ::`), so blanking them everywhere would
    destroy the body. Scanning stops at the first line that is not a header line.

    The predicate MIRRORS the lexer: a manifest sigil line is `<sigil><letter>` or
    `<sigil><space>`, which is what distinguishes `!name` from an operator like
    `!=`. Keep the two in sync -- a divergence here reappears as tokens the
    parser cannot explain. Line count is preserved.
    """
    sigils = ("#", "!", "@", "*", "?", "~", ">")
    out: list[str] = []
    in_header = True
    for line in text.split("\n"):
        if not in_header:
            out.append(line)
            continue
        st = line.strip()
        if st == "":
            out.append(line)
            continue
        is_manifest = (
            st[0] in sigils and (len(st) == 1 or st[1].isalpha() or st[1] == " ")
        ) or st.startswith("[")
        if is_manifest:
            out.append("")
            continue
        in_header = False
        out.append(line)
    return "\n".join(out)


def _strip_use_lines(text: str) -> str:
    """Neutralize `use ...;` statements, including multi-line `use ... { ... };`.

    A use statement begins at column 0 with `use ` and ends at the first line
    whose stripped content ends with `;`. We replace each such line with blank
    lines (preserving line count so any error line numbers still line up).
    """
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("use ") or line == "use" or line.startswith("use\t"):
            # consume until a line ending in ';'
            while i < n:
                cur = lines[i]
                out.append("")  # blank placeholder
                if cur.rstrip().endswith(";"):
                    i += 1
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _compact_comment_lines(text: str) -> str:
    """Blank generated file-metadata comments, preserving line numbers.

    Broad comment removal changed the seed compiler result in a probe.
    Only compact the known metadata blocks emitted in these compiler sources.
    """
    import re
    pattern = r"(?m)^// \[UBELoER\] — File Metadata\n(?://[^\n]*\n)*"
    return re.sub(pattern, lambda match: "\n" * match.group().count("\n"), text)


def main() -> int:
    out_path = Path(sys.argv[1]).resolve() if (len(sys.argv) > 1 and not sys.argv[1].startswith("--")) else Path("/tmp/bundle.ub")
    strip_use = "--strip-use" in sys.argv

    # Protect source trees while allowing the shared workspace scratch surface.
    scratch_roots = (Path("/tmp").resolve(), (Path.home() / "Workspace/scratch").resolve())
    if not any(out_path.is_relative_to(root) for root in scratch_roots):
        print(f"ERROR: bundle output must be in a scratch directory: {out_path}", file=sys.stderr)
        return 3

    sources = collect_bundle()
    missing = [s for s in sources if not s.exists()]
    if missing:
        print("ERROR: missing sources:", *[str(m) for m in missing], sep="\n  ", file=sys.stderr)
        return 2

    parts: list[str] = []
    for idx, src in enumerate(sources):
        rel = src.relative_to(_SELF_COMPILER_DIR)
        text = src.read_text()
        # ROOT-CAUSE FIX (A0/A2 finding): each file begins with a
        #   `# UBELoER v4.0.0 — ...` header line containing a multibyte em-dash
        #   (U+2014). The native lexer's `#`-comment skip handles such a line at
        #   FILE START but NOT mid-stream (mid-body multibyte em-dash in a `#`
        #   line => lex error / exit 40). Concatenation injects 42 such lines
        #   mid-stream. Neutralize every `#`-prefixed line (pure header/sigil
        #   comment, no code) by blanking it. Line count preserved.
        text = "\n".join(("" if ln.startswith("#") else ln) for ln in text.split("\n"))
        # A2 finding: mid-stream [description] doc blocks lex as code and choke.
        text = _strip_description_blocks(text)
        # The banner below defeats the lexer's offset-0 manifest skip; blank the
        # header here instead. See _strip_manifest_header.
        text = _strip_manifest_header(text)
        if strip_use:
            text = _strip_use_lines(text)
        # A boundary comment per module (// line-comments are inert; aids diagnosis).
        parts.append(f"// ===== BUNDLE MODULE {idx:02d}: {rel} =====")
        parts.append(text)
        if not text.endswith("\n"):
            parts.append("")  # ensure newline separation between files

    bundle = "\n".join(parts) + "\n"
    # The native driver reads at most 4 MiB minus its length prefix. Full-line
    # metadata comments are blanked while preserving line numbers.
    max_source_bytes = 4194300
    if len(bundle.encode()) > max_source_bytes or "--compact" in sys.argv:
        bundle = _compact_comment_lines(bundle)
    if len(bundle.encode()) > max_source_bytes:
        print("ERROR: bundle exceeds native compiler source limit", file=sys.stderr)
        return 4
    out_path.write_text(bundle)

    print(f"bundled {len(sources)} sources -> {out_path}")
    print(f"  strip_use      = {strip_use}")
    print(f"  bundle bytes   = {len(bundle)}")
    print(f"  bundle lines   = {bundle.count(chr(10))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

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
# Lines:      211
