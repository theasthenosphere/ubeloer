#!/usr/bin/env python3
"""
UBELoER v4.0.0 -- Durable Full Native Self-Compiler Build Wrapper
=================================================================
What: Reconstructs and builds THE canonical native self-compiler ELF
      (`sb_canonical.elf`) from the compiler's own ~42 `.ub` source files
      plus the argv-driven driver-main `sample_compiler.ub`. Writes the ELF
      to a DURABLE in-tree path (NOT /tmp, which is volatile across reboots).
Why:  The prior build artifacts (`/tmp/sb_q335ref.elf`, `/tmp/build_nostub.py`)
      lived in /tmp and were wiped. This script is the durable, in-tree
      replacement so the canonical binary can always be regenerated from the
      committed source. The binary is the fixed point of the bootstrap: Stage 0
      (Python) compiles these `.ub` modules into native code, and the resulting
      ELF can in turn compile new `.ub` source (argv[1]) into a new ELF (argv[2]).

      CRITICAL: builds with UBELOER_NO_ELF_STUB=1 set. This is the "nostub" the
      wiped `build_nostub.py` was named for -- it disables the hand-written
      Python ELF-emit fallback stub in builder.py and forces the build to use
      the REAL compiled `crate_to_elf_executable` from emit/elf/crate_to_elf.ub.
      Without it the binary would silently bypass the .ub ELF writer.

Usage:
    python3 tools/build_full_native.py [output.elf]
    # default output: bootstrap/native_stage1/output/sb_canonical.elf

Owns: collect_bundle, main
Depends on: __future__, os, sys, pathlib, ubeloer_primitives, subprocess, tempfile
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


# =============================================================================
# SECTION 0 -- Deterministic Build (PYTHONHASHSEED pin, #143 bit-identity)
# =============================================================================

# What: Pin PYTHONHASHSEED=0 by re-execing self once if it isn't already set.
# Why:  Stage-0 codegen (builder.py) has hash-order-dependent set/dict iteration,
#       so without a fixed hash seed two builds of BYTE-IDENTICAL source produce
#       DIFFERENT sb_canonical binaries (proven 2026-06-03: md5 differs unseeded,
#       identical with PYTHONHASHSEED=0). A non-deterministic compiler build makes
#       SHA256(stage2)==SHA256(stage3) bit-identity (#143) impossible and makes any
#       single-build output verification unreliable. The hash seed is fixed at
#       interpreter startup and cannot be changed afterward, so re-exec the process
#       with it pinned. The guard short-circuits after the first re-exec (seed=="0"),
#       so it runs at most once. os.execv inherits the current (now-modified) env,
#       preserving UBELOER_NO_ELF_STUB and all other build flags.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)


# =============================================================================
# SECTION 0.5 -- py-stage0 FROZEN-LANE GUARD (2026-10-04policy)
# =============================================================================

# What: Fail loudly unless the operator explicitly opts into the frozen py lane.
# Why:  Since 2026-09-17 the compiler's authoritative source of truth is the .ub
#       tree (sigil-native). mir/lower.py + friends kept compiling, but the py
#       lineage never got the landed .ub-era intrinsics and marshalling rules
#       (volatile_read8 etc. did not exist; sys_write marshalling drifts on
#       slot-id vs value). A py-built canon ASSEMBLES fine but compiles ANY input
#       into a binary that stack-exhausts (evidence: 2026-10-02 terminale diagnosis,
#       /tmp-archive "boot_probe" chain) — i.e. this path SILENTLY PRODUCES
#       BROKEN COMPILERS. Per the crucible discipline, a dead lane must be
#       marked unusable, not quietly trusted. The lane is FROZEN, not deleted:
#       the mir/lower.py repair campaign is a real, deliverable thing (see
#       autopilot queue), and it resumes only via UBELOER_ALLOW_PY_STAGE0=1.
if os.environ.get("UBELOER_ALLOW_PY_STAGE0") != "1":
    print(
        "ubeloer: py-stage0 lane is FROZEN (--2026-10-04): py-built canons produce broken binaries.\n"
        "  Fix is running through mir/lower.py resync; do not build production artifacts from this path.\n"
        "  Research/debug only: rerun with UBELOER_ALLOW_PY_STAGE0=1 in the environment.",
        file=sys.stderr,
    )
    sys.exit(64)


# =============================================================================
# SECTION 1 -- Path + Environment Setup
# =============================================================================

# What: Resolve this script's location to anchor all paths in-tree.
# Why:  Must work regardless of caller cwd; the bundle is globbed relative to
#       the self_compiler root, not the invocation directory.
_THIS_FILE = Path(__file__).resolve()
_SELF_COMPILER_DIR = _THIS_FILE.parent.parent          # .../self_compiler
_PRIMITIVES_DIR = _SELF_COMPILER_DIR.parent            # .../ubeloer_primitives
_DIRECTIVES_DIR = _PRIMITIVES_DIR.parent               # .../src/directives

# What: Make the directives root importable so the builder package resolves.
# Why:  builder.py is addressed as ubeloer_primitives.self_compiler.bootstrap...
if str(_DIRECTIVES_DIR) not in sys.path:
    sys.path.insert(0, str(_DIRECTIVES_DIR))

# What: Force the real .ub ELF writer instead of the Python stub fallback.
# Why:  This is the load-bearing "nostub" flag. builder.py line ~1684 only
#       substitutes its hand-written ELF stub for crate_to_elf_executable when
#       this var is UNSET. The canonical post-#335 binary is built with it set.
os.environ["UBELOER_NO_ELF_STUB"] = "1"

from ubeloer_primitives.self_compiler.bootstrap.native_stage1.builder import (
    build_native_stage1,
)


# =============================================================================
# SECTION 2 -- Canonical Bundle Definition
# =============================================================================

# What: The argv-driven driver-main. Reads argv[1] (<src.ub>), runs the full
#       compile pipeline, writes the output ELF to argv[2].
# Why:  build_native_stage1 SKIPS __main__.ub, so the runnable entry main lives
#       here (uses extern __ubeloer_argv + a thin main() -> do_compile_and_emit).
_DRIVER_MAIN = _SELF_COMPILER_DIR / "bootstrap" / "native_stage1" / "sample_compiler.ub"

# What: Directories whose *.ub form the full compiler (lexer..emit/runtime).
# Why:  Mirrors the canonical bundle used by the test harness
#       (test_stage1_binary.py _BUNDLE_DIRS) so the native binary resolves
#       pipeline_lex/parse/mir/codegen/mom to real compiled symbols rather than
#       linker no-op stubs.
_BUNDLE_DIRS = (
    "lexer", "parser", "mir", "codegen", "mom",
    "emit/x86_64", "emit/elf", "emit/crt0", "emit/runtime",
)

# What: Files excluded from the bundle.
# Why:  __main__.ub is an alternate (stub-laden) entry that build_native_stage1
#       skips anyway; sample_exit42.ub is a CRT0 test sample, not compiler code.
#       borrow_check_bridge.ub is ORPHAN WIP: zero .ub callers (its pub fns
#       borrow_check_mir/borrow_check_crate are referenced by no .ub), and it
#       {use}-imports ASTBinding/ASTUse/ASTBorrow/ASTAssign/ASTReturn/BindingState
#       from an ownership module that was NEVER ported to .ub (exists only in
#       Python, ubeloer_primitives/ownership/). Bundling it makes the compiler
#       construct undefined structs via struct_decl_order_ops' positional fallback,
#       which FALSE-TRIPS name-resolution soundness checks (§A undef-struct-lit &
#       the wider tier; see GOAL §D6). Skipped until the ownership module is ported
#       to .ub and the bridge is wired up; the file is kept on disk for that work.
#       Keep this set in sync with tools/bundle_sources.py and test_stage1_binary.py.
_BUNDLE_SKIP = {"__main__.ub", "sample_exit42.ub", "borrow_check_bridge.ub"}

# What: Default durable output path for the canonical binary.
# Why:  In-tree, survives reboot (unlike the old /tmp/sb_q335ref.elf).
_DEFAULT_OUTPUT = (
    _SELF_COMPILER_DIR / "bootstrap" / "native_stage1" / "output" / "sb_canonical.elf"
)


def collect_bundle() -> list[Path]:
    """
    What: Build the deterministic, sorted list of .ub source files for the
          canonical native self-compiler.
    Why:  Source order can affect symbol layout / bit-identity, so the order
          must be reproducible. Driver-main first, then every bundle-dir file
          in sorted (path) order, skipping the excluded names.
    """
    files: list[Path] = [_DRIVER_MAIN]
    for bundle_dir in _BUNDLE_DIRS:
        for ub in sorted((_SELF_COMPILER_DIR / bundle_dir).glob("*.ub")):
            if ub.name not in _BUNDLE_SKIP:
                files.append(ub)
    return files


# =============================================================================
# SECTION 3 -- Build Entry Point
# =============================================================================

def main() -> int:
    """
    What: Collect the bundle, build the canonical ELF, report result.
    Why:  Single durable command to regenerate the canonical self-compiler.
    """
    output_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else _DEFAULT_OUTPUT

    # What: Source-clobber guard (#329 round-1 safety). Refuse a `.ub` output path.
    # Why:  A mistyped/swapped argv could point the ELF output at a `.ub` SOURCE
    #       file and overwrite it (a sweep clobbered token.ub on 2026-06-18).
    #       build_native_stage1 also guards this, but fail fast here at the CLI
    #       edge before creating directories or doing any work.
    if str(output_path).endswith(".ub"):
        print(
            f"ERROR: refusing to write ELF output to a .ub SOURCE path: {output_path}",
            file=sys.stderr,
        )
        return 3

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sources = collect_bundle()

    missing = [s for s in sources if not s.exists()]
    if missing:
        print("ERROR: missing source file(s):", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 2

    print("=" * 64)
    print("UBELoER canonical native self-compiler build (nostub)")
    print("=" * 64)
    print(f"UBELOER_NO_ELF_STUB = {os.environ.get('UBELOER_NO_ELF_STUB')}")
    print(f"driver-main         = {_DRIVER_MAIN.relative_to(_SELF_COMPILER_DIR)}")
    print(f"bundle file count   = {len(sources)}")
    print(f"output              = {output_path}")
    print("=" * 64)

    result = build_native_stage1(
        ub_source_files=sources,
        output_path=output_path,
        verbose=True,
    )

    print("=" * 64)
    print(result.summary())
    print("=" * 64)
    # What: consult the ERROR LIST, not just `success` + "a file exists".
    # Why:  this gate is the NEST of the builder.py queen (see the note at
    #       build_native_stage1's Finalize). `output_path.exists()` proves BYTES
    #       WERE WRITTEN, not that every module made it in -- a build that dropped
    #       a module still produces a file, so file-existence can never witness
    #       completeness. The error count was already on screen one line above
    #       (result.summary()) and this gate did not read it.
    #       Checked here TOO, not only in the builder: a caller must not have to
    #       trust that an upstream flag was computed correctly to avoid shipping a
    #       partial compiler. Belt-and-braces is deliberate on a self-host path.
    errs = list(getattr(result, "errors", []) or [])
    if errs:
        print(f"BUILD FAILED: {len(errs)} error(s) -- REFUSING to report success",
              file=sys.stderr)
        for e in errs[:20]:
            print(f"  {e}", file=sys.stderr)
        if len(errs) > 20:
            print(f"  ... and {len(errs) - 20} more", file=sys.stderr)
        return 1
    if result.success and output_path.exists():
        os.chmod(str(output_path), 0o755)
        print(f"OK: wrote {output_path.stat().st_size} bytes to {output_path}")
        _loud_sink_enumerate(output_path, sources)
        return 0
    print("BUILD FAILED", file=sys.stderr)
    return 1


# =============================================================================
# SECTION 4 -- @loud-sink Enumeration (make the silent noop sink LOUD)
# =============================================================================

def _loud_sink_enumerate(canon_elf: Path, sources: list[Path]) -> None:
    """
    What: After the canon build, enumerate the UNWIRED-helper class that the
          native ELF emitter binds to its terminal noop stub, and print it to
          stderr (so it lands in the build log).
    Why:  emit/elf/crate_to_elf.ub's crate_to_elf_executable routes every Call
          target with NO emitter body to a 3-byte noop (`xor eax,eax; ret` -> 0).
          In a SELF-CONTAINED ELF (no external linker) that silence HID real bugs:
          pow10 (R152), chars()/next() (R165), and -- as the ud2-trap experiment
          proved -- a REACHABLE unwired call on the type-inference path (stage2
          SIGILL'd at infer_path -> an unwired helper). We cannot print from inside
          that enormous function (any added call/Vec trips the Stage-0
          branch-reindex/spill bug and hangs its own self-compile), and we cannot
          hard-trap (the reachable unwired set is NON-empty, so ud2 breaks the
          self-host). So the .ub emitter instead EXPORTS the noop stub under the
          symbol `__ubeloer_loud_sink_noop`; every unwired helper co-locates at that
          address in the symtab. Here we compile the canonical bundle with the
          just-built canon and list every co-located symbol -- the whole unwired
          CLASS surfaces in ONE build, permanently (mechanism (a) of
          behavior_loud_sink_diagnostic.loer). Best-effort + non-fatal: a hiccup
          here never fails the build.
    """
    import subprocess
    import tempfile

    # The enumeration recompiles the full bundle with canon (~tens of seconds), so
    # it is OPT-IN: set UBELOER_LOUD_SINK=1 to surface the list. It always prints a
    # one-line pointer so the mechanism is discoverable even when not run.
    if os.environ.get("UBELOER_LOUD_SINK") != "1":
        print("LOUD-SINK: enumeration available -- rebuild with UBELOER_LOUD_SINK=1 "
              "to list every unwired helper bound to the noop stub "
              "(symbol __ubeloer_loud_sink_noop).", file=sys.stderr)
        return

    marker = "__ubeloer_loud_sink_noop"
    try:
        with tempfile.TemporaryDirectory(prefix="loudsink_") as td:
            bundle_ub = Path(td) / "bundle.ub"
            probe_elf = Path(td) / "probe.elf"

            # Reuse the canonical bundler to fold all sources into one .ub.
            bundler = _SELF_COMPILER_DIR / "tools" / "bundle_sources.py"
            rc = subprocess.run(
                [sys.executable, str(bundler), str(bundle_ub)],
                env={**os.environ, "PYTHONHASHSEED": "0"},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
            ).returncode
            if rc != 0 or not bundle_ub.exists():
                print("LOUD-SINK: (skipped -- bundle step unavailable)", file=sys.stderr)
                return

            # Compile the bundle with canon -> a natively-emitted ELF whose symtab
            # carries the loud_sink marker and the co-located unwired symbols.
            subprocess.run(
                [str(canon_elf), str(bundle_ub), str(probe_elf)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
            )
            if not probe_elf.exists():
                print("LOUD-SINK: (skipped -- canon could not emit probe ELF)", file=sys.stderr)
                return

            out = subprocess.run(
                ["readelf", "-sW", str(probe_elf)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
            ).stdout.decode("utf-8", "replace")

            # Find the marker's address, then every symbol sharing it.
            noop_addr = None
            rows = []
            for line in out.splitlines():
                f = line.split()
                if len(f) < 8 or ":" not in f[0]:
                    continue
                addr, name = f[1], f[7]
                rows.append((addr, name))
                if name == marker:
                    noop_addr = addr
            if noop_addr is None:
                print("LOUD-SINK: (no __ubeloer_loud_sink_noop symbol -- emitter "
                      "predates the loud-sink marker?)", file=sys.stderr)
                return

            unwired = sorted({n for a, n in rows if a == noop_addr and n != marker})

            print("=" * 64, file=sys.stderr)
            print(f"LOUD-SINK: noop-stub @ {noop_addr} -- {len(unwired)} unwired "
                  f"symbol(s) silently bound (each returns 0 if CALLED):",
                  file=sys.stderr)
            for n in unwired:
                print(f"LOUD-SINK: unwired symbol -> noop stub: {n}", file=sys.stderr)
            print("LOUD-SINK: a Call to ANY of these returns 0 with no emitter body. "
                  "If a future helper is added to the compiler and its body is not "
                  "wired in crate_to_elf_executable, it appears HERE instead of "
                  "silently miscompiling. See behavior_loud_sink_diagnostic.loer.",
                  file=sys.stderr)
            print("=" * 64, file=sys.stderr)
    except Exception as e:  # diagnostic only -- never fail the build
        print(f"LOUD-SINK: enumeration skipped ({type(e).__name__}: {e})",
              file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/tools/build_full_native.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.24 (native self-host bootstrap)
# purpose: durable in-tree reconstruction of the wiped /tmp build_nostub.py
# bundle: sample_compiler.ub (driver-main) + 42 compiler .ub = 43 sources
# env: UBELOER_NO_ELF_STUB=1 (force real crate_to_elf.ub ELF writer, no stub)
# output: bootstrap/native_stage1/output/sb_canonical.elf (durable, not /tmp)
# version: 1.0.0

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
# Lines:      340
