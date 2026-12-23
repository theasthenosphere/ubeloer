#!/usr/bin/env bash
# Self-host differential corpus runner.
#
# Compiles every prog in progs/ with a given UBELoER compiler ELF, runs the
# result, and compares BOTH the exit code (vs manifest.tsv) AND — when a
# per-prog `progs/<name>.out` sidecar exists — the captured stdout bytes (vs
# that sidecar). Prints a PASS/FAIL table and a TOTAL-DIFFS count.
#
# Usage:
#   run_corpus.sh <compiler.elf> [<scratch_dir>]
#
# Typical self-host checks:
#   # regression: a freshly built canonical must match the manifest (0 diffs)
#   run_corpus.sh /tmp/canon.elf
#   # differential vs a reference compiler (e.g. old vs new canonical):
#   run_corpus.sh /tmp/new_canon.elf   # then diff its table against the old one
#
# Oracle (correctness):  ACTUAL exit == manifest EXPECT, AND — if the sidecar
#   exists — the program's stdout is BYTE-IDENTICAL to progs/<name>.out. A
#   mismatch on EITHER axis folds into TOTAL-DIFFS. Progs with no sidecar are
#   judged on exit code ONLY (backward-compatible: all 486 legacy progs are
#   untouched — no manifest schema change).
# Parity (self-host):  the emitted table carries an OUT column = a short md5 of
#   the captured stdout bytes. crucible_cycle.sh diffs the canon-vs-stage2
#   ACTUAL *and* OUT columns, so both producers must emit byte-identical stdout
#   (differential equivalence extended from exit code to output).
#
# Exit: 0 if TOTAL-DIFFS==0, else 1.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPILER="${1:?usage: run_corpus.sh <compiler.elf> [scratch_dir]}"
SCRATCH="${2:-/tmp/selfhost_corpus_run}"
MAN="$HERE/manifest.tsv"
mkdir -p "$SCRATCH"
[ -x "$COMPILER" ] || { echo "FATAL: compiler not executable: $COMPILER" >&2; exit 2; }

diffs=0; n=0
# COLUMN ORDER IS LOad-BEARING. CERR/PERR are inserted BEFORE OK, not appended
# after it, for two independent reasons:
#   - crucible_cycle.sh's parity awk reads $1,$3,$4 (PROG/ACTUAL/OUT) by INDEX,
#     so nothing may shift left of $4.
#   - tools/corpus_quiet.sh selects failures with $NF=="NO", i.e. the LAST field,
#     so OK must stay last. Appending after OK would have silently broken its
#     failure reporting — the exact class of quiet breakage this axis exists for.
printf '%-14s %8s %8s %14s %13s %13s %4s\n' PROG EXPECT ACTUAL OUT CERR PERR OK
printf '%-14s %8s %8s %14s %13s %13s %4s\n' ---- ------ ------ --- ---- ---- --
while IFS=$'\t' read -r name expect; do
  [ -z "$name" ] && continue
  src="$HERE/progs/$name.ub"
  out="$SCRATCH/$name.elf"
  cap="$SCRATCH/$name.stdout"
  cerr="$SCRATCH/$name.cerr"
  perr="$SCRATCH/$name.perr"
  # What: Capture the COMPILER's stderr instead of discarding it.
  # Why:  It was `2>&1` into /dev/null, so compiler DIAGNOSTICS were invisible to
  #       every gate axis. Demonstrated consequence (2026-07-20): on one tree,
  #       canon emitted 0 bytes of stderr while stage2 emitted a 102-byte
  #       unresolved-path warning — a real canon!=stage2 behavioural divergence —
  #       and CANON-vs-STAGE2 stayed 0 because nothing ever looked.
  # Remove any stale ELF from an earlier run first: a refused compile leaves the
  # old binary in place, and `timeout "$out"` would then report the PREVIOUS
  # run's exit code as if this compiler had produced it (masked regressions).
  rm -f "$out"
  "$COMPILER" "$src" "$out" >/dev/null 2>"$cerr"
  chmod +x "$out" 2>/dev/null
  # What: Capture stdout to a file (byte-exact; command substitution would strip
  #       trailing newlines and mangle binary output). Program stderr is now
  #       captured too — it was `2>/dev/null`, so a program writing to stderr was
  #       invisible to both the oracle and parity.
  timeout 10 "$out" >"$cap" 2>"$perr"; actual=$?
  # What: Short md5 of the stdout bytes -> the OUT column (canon-vs-stage2 parity).
  outmd5=$(md5sum <"$cap" 2>/dev/null | cut -c1-12)
  # What: Short md5s of compiler stderr and program stderr -> CERR/PERR columns.
  # Why:  These are REPORTED, not folded into TOTAL-DIFFS. A brand-new dimension
  #       over 1517x2 programs will have a legitimate baseline nobody has looked
  #       at yet; promoting it to blocking before that baseline is understood
  #       would paint the gate red and block the work that fixes it. Same staging
  #       the W^X axis used: observe first, block second.
  # NORMALISE THE SCRATCH PATH OUT BEFORE HASHING. Each producer runs in its own
  # scratch dir (canonrun_$TS vs s2run_$TS), and when compilation is REFUSED there
  # is no binary, so `timeout` itself writes
  #   timeout: failed to run command '<scratch>/<name>.elf': No such file or directory
  # The md5 then differs between producers purely because the PATH differs — a
  # harness artifact, not a behavioural divergence. Measured: it produced 3 false
  # PERR divergences (cmodcollide, refusesplitany, extendrange) on the first run.
  # This is precisely why the dimension is reported before it is enforced.
  cerrmd5=$(sed "s|$SCRATCH/||g" "$cerr" 2>/dev/null | md5sum | cut -c1-12)
  perrmd5=$(sed "s|$SCRATCH/||g" "$perr" 2>/dev/null | md5sum | cut -c1-12)
  n=$((n+1))
  ok=YES
  [ "$actual" = "$expect" ] || ok=NO
  # What: Sidecar stdout oracle -- byte-exact when progs/<name>.out is present.
  if [ -f "$HERE/progs/$name.out" ]; then
    cmp -s "$cap" "$HERE/progs/$name.out" || ok=NO
  fi
  [ "$ok" = YES ] || diffs=$((diffs+1))
  printf '%-14s %8s %8s %14s %13s %13s %4s\n' "$name" "$expect" "$actual" "$outmd5" "$cerrmd5" "$perrmd5" "$ok"
done < "$MAN"
echo "----"
echo "PROGS=$n  TOTAL-DIFFS=$diffs"
[ "$diffs" = 0 ]
