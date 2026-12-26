#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  inventory)
    python3 tools/test_corpus_inventory.py
    python3 ubeloer_primitives/self_compiler/bootstrap/tests/selfhost_corpus/check_inventory.py --require-git-tracked
    python3 tools/check_native_surface_inventory.py
    python3 tools/check_release_contract.py
    ;;
  proof)
    python3 tools/test_ubeloer_antt.py
    python3 tools/test_annotated_verifier.py
    python3 tools/test_ubeloer_compile.py
    python3 tools/test_ubeloer_build.py
    python3 tools/test_language_contract.py
    ;;
  *) echo "Usage: bash tools/ci_check.sh inventory|proof" >&2; exit 2 ;;
esac
