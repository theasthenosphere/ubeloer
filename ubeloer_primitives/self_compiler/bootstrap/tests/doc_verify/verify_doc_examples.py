#!/usr/bin/env python3
"""
Doc-example verification: compile every ```sigil block in LANGUAGE_REFERENCE.md.

WHY THIS EXISTS. Measured 2026-07-26: the manual holds 249 sigil blocks and
NOTHING in this repository compiled them. Four documented claims had drifted, and
three of the four were the DOCUMENTATION HALF of deliberate soundness tightenings
-- `mut` advisory -> enforced, un-annotated literals no longer widening, bool no
longer coercing to int. Each made the manual's own example illegal. Each left the
commit gate GREEN, because the gate does not read this file.

So this axis is NOT for catching typos. Its target is the half of every language
change that currently has no gate at all.

SCOPE, derived from measurement rather than guessed:
  - It does NOT re-check error/exit codes. Those are already pinned by the 106-row
    reject corpus and were the ONLY documented claims that had not drifted -- the
    ones a gate already covered. Re-checking them is duplicated work.
  - It DOES check behavioural claims about ACCEPTED programs. All four drifts were
    of that shape, and specifically claims about IMPLICIT behaviour: what the
    compiler does when you do NOT say something (no annotation, no `mut`, relying
    on a coercion). Those are where a soundness tightening strands the docs.

TWO REQUIREMENTS, both learned from the first measurement, without which this
axis ships a ~5% false-failure rate on day one and gets ignored:

  1. MULTI-VARIANT FENCES. 7 of the 12 first-pass failures were one fence showing
     TWO variants of a program side by side. That is a legitimate documentation
     shape, not a broken example. Detected here by counting `main` definitions;
     such blocks are reported as SKIP(multi-variant), never as failures.

  2. DELIBERATE REJECTIONS. The manual documents refusals too, so an example that
     fails to compile may be correct. Marked with `<!-- sigil: expect-reject -->`
     on the line before the fence; those INVERT -- a compile is the failure.

Exit: 0 clean, 1 discrepancies found (advisory), 2 harness failure.
NON-BLOCKING by design, like the [9/9] mirror axis. Promote only if its
false-positive rate earns it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

_THIS = os.path.dirname(os.path.abspath(__file__))
# doc_verify -> tests -> bootstrap -> self_compiler (THREE levels).
# Got this wrong three times this session on identically-nested harness dirs;
# the failure is loud (FileNotFoundError) but wastes a run each time.
_SELF_COMPILER = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
_DOC = os.path.join(_SELF_COMPILER, "docs", "LANGUAGE_REFERENCE.md")

_FENCE = re.compile(r"(?:<!-- sigil:([^>]*)-->\s*\n)?```sigil\n(.*?)```", re.S)
_MAIN = re.compile(r"\{fn: main\}|fn\s+main\s*\(")


def find_canon() -> str | None:
    """What: newest canon ELF from the crucible scratch dir.
    Why:  the doc examples must be graded by a REAL compiler, not by stage-0 --
          stage-0 has essentially no diagnostic layer and is more permissive, so
          'stage-0 accepted it' is not evidence the language accepts it."""
    d = "/tmp/ubeloer_crucible"
    if not os.path.isdir(d):
        return None
    cands = [os.path.join(d, f) for f in os.listdir(d)
             if f.startswith("canon_") and f.endswith(".elf")]
    return max(cands, key=os.path.getmtime) if cands else None


def main() -> int:
    canon = find_canon()
    if not canon:
        print("DOC-VERIFY: SKIP — no canon ELF in /tmp/ubeloer_crucible "
              "(run the crux first); reporting nothing rather than a false clean.",
              file=sys.stderr)
        return 2

    text = open(_DOC, encoding="utf-8").read()
    total = compiled = skipped = 0
    failures: list[tuple[int, str, str]] = []

    with tempfile.TemporaryDirectory(prefix="docverify_") as tmp:
        for idx, m in enumerate(_FENCE.finditer(text)):
            markers = (m.group(1) or "").lower()
            body = m.group(2)
            total += 1
            line_no = text[:m.start()].count("\n") + 1

            # requirement 1 -- a fence showing two variants is documentation, not a bug
            if len(_MAIN.findall(body)) > 1:
                skipped += 1
                continue
            if "fragment" in markers or not _MAIN.search(body):
                skipped += 1
                continue

            expect_reject = "expect-reject" in markers
            src = os.path.join(tmp, f"d{idx:03d}.ub")
            out = os.path.join(tmp, f"d{idx:03d}.elf")
            open(src, "w", encoding="utf-8").write(body)
            proc = subprocess.run([canon, src, out], capture_output=True,
                                  text=True, timeout=60)
            ok = proc.returncode == 0 and os.path.exists(out)
            compiled += 1

            # requirement 2 -- a documented refusal INVERTS the verdict
            if expect_reject and ok:
                failures.append((line_no, "compiled but marked expect-reject",
                                 body.strip().splitlines()[0][:60]))
            elif not expect_reject and not ok:
                err = ""
                for ln in (proc.stdout + proc.stderr).splitlines():
                    if "error" in ln:
                        err = ln.strip()[:90]
                        break
                failures.append((line_no, err or "compile failed",
                                 body.strip().splitlines()[0][:60]))

    print(f"DOC-VERIFY: {compiled} compiled, {len(failures)} discrepancy, "
          f"{skipped} skipped (fragments / multi-variant), {total} fences seen")
    for line_no, why, head in failures:
        print(f"    LANGUAGE_REFERENCE.md:{line_no}  {why}\n        | {head}")
    if failures:
        print("    NOTE: a discrepancy is a QUESTION, not a defect — the example may "
              "need updating, or the language may have drifted. Read both.")
        return 1
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verify Sigil examples in the language reference.")
    parser.add_argument("--compiler", help="Compiler executable, or omit to find the latest canon")
    args = parser.parse_args()
    if args.compiler:
        compiler = os.path.abspath(args.compiler)
        if not os.path.isfile(compiler) or not os.access(compiler, os.X_OK):
            parser.error("compiler must be an executable file")
        find_canon = lambda: compiler
    raise SystemExit(main())
