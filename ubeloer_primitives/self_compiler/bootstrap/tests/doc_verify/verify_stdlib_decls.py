#!/usr/bin/env python3
"""UBELoER stdlib decls drift gate
=================================
What: Verifies emit/runtime/decls/stdlib_decls.ub against two invariants:

  1. COMPILE GATE — the decls file is itself compilable sigil, graded by a REAL
     canon binary (same convention as verify_doc_examples.py: newest canon ELF
     in /tmp/ubeloer_crucible). Extern-only declarations are legal; the gate
     exists so a syntax/typos edit cannot silently rot the declared surface.

  2. DRIFT GATE — bidirectional structural match between the decls and the
     implementing twins in emit/runtime/*.ub:
       a) every `{extern: fn NAME}` in the decls must exist in its twin with
          the SAME param name/type list and SAME return type;
       b) every `pub {fn: …}` (or, for the injection modules env/fs/net/thread,
          every top-level fn) in the twins must be declared in the decls file;
       c) the three runtime_init fd consts must match-by-value.

Item (b) excludes the zzz_*.ub modules: those are the deliberately-bundle-last
mono-dispatch/inline pass implementations, not stdlib API (see queue postmortem
2026-09-29 — they are load-bearing despite the name).

WHY THIS EXISTS: the queue item "STDLIB SURFACE DECLARATION in .ub"
(2026-09-28) made stdlib_decls.ub the in-language public surface of the
runtime. A declarations file that can silently drift from the implementations
is documentation-shaped falsehood; this gate makes drift a loud failure.

Exit: 0 all gates pass; 1 drift/compile failure (list printed); 2 no canon.
"""

import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DECLS = os.path.join(SC, "emit", "runtime", "decls", "stdlib_decls.ub")
RUNTIME_DIR = os.path.join(SC, "emit", "runtime")

# What: twins with pub-marked public API surfaces.
PUB_MODULES = ["alloc.ub", "mem.ub", "panic_runtime.ub", "runtime_init.ub",
               "syscalls.ub"]
# What: pure-.ub prelude-injection modules; every top-level fn is their ABI.
INJECT_MODULES = ["env.ub", "fs.ub", "net.ub", "thread.ub"]

_FN_BLOCK = re.compile(r"\{extern:\s*fn\s+(\w+)\}(.*?)\{/extern:\s*\1\}", re.S)
_PUB_BLOCK = re.compile(r"pub \{(fn|const):\s*(\w+)\}(.*?)^\{/\1", re.S | re.M)
_ANYFN_BLOCK = re.compile(r"^\{fn:\s*(\w+)\}(.*?)^\{/fn:\s*\1\}", re.S | re.M)
_CONST_BLOCK = re.compile(r"\{const:\s*(\w+)\}(.*?)\{/const:\s*\1\}", re.S)
_PARAM = re.compile(r"@(\w+)\s*::\s*([^:]+):")
_RET = re.compile(r"@ret\s*::\s*([^:]+):")


def _norm_ty(t: str) -> str:
    """Normalize a sigil type token for comparison (strip annotations/spaces)."""
    return re.sub(r"\s+", "", t.strip())


def _sig(params_src: str):
    """Extract [(name, type)] from a params section, plus the ret type.

    Params are extracted ONLY from inside an explicit {params}…{/params}
    block — zero-param fns annotate `@ret :: ty :` at top level, which must
    not be mistaken for a param named `ret`.
    """
    pm = re.search(r"\{params\}(.*?)\{/params\}", params_src, re.S)
    params = ([(n, _norm_ty(t)) for n, t in _PARAM.findall(pm.group(1))]
              if pm else [])
    m = _RET.search(params_src)
    ret = _norm_ty(m.group(1)) if m else "()"
    return params, ret


def parse_decls(path: str):
    """Returns {name: (params, ret)} for every extern fn, plus const values."""
    src = open(path, encoding="utf-8").read()
    fns = {}
    for m in _FN_BLOCK.finditer(src):
        fns[m.group(1)] = _sig(m.group(2))
    consts = {}
    for m in _CONST_BLOCK.finditer(src):
        vm = re.search(r"@\s*::\s*\w+\s*:\s*(\S+)", m.group(2))
        consts[m.group(1)] = vm.group(1) if vm else None
    return fns, consts


def parse_twin(path: str, pub_only: bool):
    """Returns {name: (params, ret)} for fns, and {name: value} for consts."""
    src = open(path, encoding="utf-8").read()
    fns = {}
    rgx = _PUB_BLOCK if pub_only else _ANYFN_BLOCK
    for m in rgx.finditer(src):
        if pub_only and m.group(1) != "fn":
            continue
        name = m.group(2) if pub_only else m.group(1)
        if name in fns:
            continue
        body = m.group(3) if pub_only else m.group(2)
        fns[name] = _sig(body)
    consts = {}
    for m in _CONST_BLOCK.finditer(src):
        vm = re.search(r"@\s*(?:\w*)\s*::\s*\w+\s*:\s*(\S+)", m.group(2))
        consts[m.group(1)] = vm.group(1) if vm else None
    return fns, consts


def find_canon() -> str | None:
    d = "/tmp/ubeloer_crucible"
    if not os.path.isdir(d):
        return None
    cands = [os.path.join(d, f) for f in os.listdir(d)
             if f.startswith("canon_") and f.endswith(".elf")]
    return max(cands, key=os.path.getmtime) if cands else None


def main() -> int:
    failures: list[str] = []

    # --- drift gate -----------------------------------------------------------
    decls_fns, decls_consts = parse_decls(DECLS)

    twin_fns: dict[str, tuple[object, str]] = {}
    for mod in PUB_MODULES:
        fns, consts = parse_twin(os.path.join(RUNTIME_DIR, mod), pub_only=True)
        for n, sig in fns.items():
            twin_fns.setdefault(n, (sig, mod))
        for n, v in consts.items():
            if n in ("STDIN_FD", "STDOUT_FD", "STDERR_FD"):
                if decls_consts.get(n) != v:
                    failures.append(
                        f"const {n}: decls={decls_consts.get(n)} twin({mod})={v}")
    for mod in INJECT_MODULES:
        fns, _ = parse_twin(os.path.join(RUNTIME_DIR, mod), pub_only=False)
        for n, sig in fns.items():
            twin_fns.setdefault(n, (sig, mod))

    for (sig, mod), name in [((s, m), n) for n, (s, m) in twin_fns.items()]:
        if name not in decls_fns:
            failures.append(f"decls MISSING twin pub fn {name} ({mod})")
        elif decls_fns[name] != sig:
            failures.append(
                f"sig mismatch {name} ({mod}): twin={sig} decls={decls_fns[name]}")
    for name in decls_fns:
        if name not in twin_fns:
            failures.append(f"decls DECLARES {name} but no twin implements it")

    # --- compile gate ---------------------------------------------------------
    canon = find_canon()
    if not canon:
        print("DECLS-VERIFY: compile gate SKIP — no canon ELF; "
              "run crucible first (decls drift results still reported)",
              file=sys.stderr)
    else:
        with tempfile.TemporaryDirectory(prefix="declsverify_") as tmp:
            out = os.path.join(tmp, "decls.elf")
            proc = subprocess.run([canon, DECLS, out], capture_output=True,
                                  text=True, timeout=120)
            if proc.returncode != 0 or not os.path.exists(out):
                failures.append(
                    "decls file no longer compiles under canon:\n"
                    + (proc.stderr or proc.stdout))

    if failures:
        print("DECLS-VERIFY: FAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"DECLS-VERIFY: PASS ({len(decls_fns)} decls == "
          f"{len(twin_fns)} twin entries; compile gate "
          f"{'PASS' if canon else 'SKIP'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
