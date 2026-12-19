#!/usr/bin/env bash
# run_reject.sh <compiler.elf>
#
# The REJECT-INVALID axis: programs in reject/ are INVALID and should NOT compile.
# Compares each program's compile result against reject_manifest.tsv:
#   status = reject           -> the compiler MUST reject it (compile fails / no output).
#                                PASS if rejected, FAIL if accepted (a regression).
#   status = xfail-permissive -> a KNOWN soundness gap: the compiler currently ACCEPTS
#                                this invalid program (it has no semantic-validation pass).
#                                XFAIL if still accepted (expected), XPASS if now rejected
#                                (progress — a validation pass started catching it).
#
# Exit 0 iff every `reject` case is still rejected (no soundness regression). XPASS is
# good news (tighten the manifest by promoting that row to `reject`).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
COMPILER="${1:?usage: run_reject.sh <compiler.elf>}"
[ -x "$COMPILER" ] || { echo "FATAL: compiler not executable: $COMPILER" >&2; exit 2; }
MAN="$HERE/reject_manifest.tsv"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
pass=0; fail=0; xfail=0; xpass=0
while IFS=$'\t' read -r name status category desc; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue;; esac
  src="$HERE/reject/$name.ub"
  out="$TMP/$name.elf"
  [ -f "$src" ] || { echo "MISSING SRC: $name"; fail=$((fail+1)); continue; }
  "$COMPILER" "$src" "$out" >/dev/null 2>&1
  if [ -f "$out" ]; then accepted=1; else accepted=0; fi
  if [ "$status" = "reject" ]; then
    if [ "$accepted" -eq 0 ]; then pass=$((pass+1));
    else fail=$((fail+1)); echo "FAIL [accepted invalid, should reject] $name ($category): $desc"; fi
  else # xfail-permissive
    if [ "$accepted" -eq 1 ]; then xfail=$((xfail+1));
    else xpass=$((xpass+1)); echo "XPASS [now rejected — promote to 'reject'] $name ($category): $desc"; fi
  fi
done < "$MAN"
echo "REJECT-CORPUS: enforced-reject ${pass} pass / ${fail} fail  |  permissive-gaps ${xfail} xfail / ${xpass} xpass"
[ "$fail" -eq 0 ]
