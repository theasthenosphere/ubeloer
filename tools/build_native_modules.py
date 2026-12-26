#!/usr/bin/env python3
"""Bundle UBELoER source modules into a single compilation unit."""
import argparse
from pathlib import Path
import subprocess
import re

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "native_inference": ["ubeloer_primitives/native_inference/inference.ub",
                         "ubeloer_primitives/native_inference/llama2.ub"],
    "native_ledger": ["ubeloer_primitives/native_ledger/sha256.ub",
                      "ubeloer_primitives/native_ledger/ledger.ub"],
    "native_blocks": ["ubeloer_primitives/native_blocks/header.ub"],
    "native_merkle": ["ubeloer_primitives/native_merkle/merkle.ub"],
    "native_crypto": ["ubeloer_primitives/native_crypto/hmac_hkdf.ub",
                      "ubeloer_primitives/native_crypto/chacha_poly.ub",
                      "ubeloer_primitives/native_crypto/rsa_verify.ub",
                      "ubeloer_primitives/native_crypto/ed25519.ub"],
    "native_transactions": ["ubeloer_primitives/native_transactions/transfer.ub"],
    "native_chain": ["ubeloer_primitives/native_chain/state.ub"],
    "native_hashes": ["ubeloer_primitives/native_hashes/sponge.ub"],
}


def bundle(entry: Path, os_target: bool = False) -> str:
    parts = []
    for name, files in MODULES.items():
        source = "\n".join((ROOT / f).read_text() for f in files)
        # The current compiler resolves module-qualified calls reliably.
        # Qualify sibling calls when embedding standalone source in a module.
        functions = re.findall(r"\bfn\s+(\w+)\s*\(", source)
        pattern = r"(?<![\w:])(?<!fn )\b(" + "|".join(map(re.escape, functions)) + r")(?=\s*\()"
        source = re.sub(pattern, lambda match: name + "::" + match.group(1), source)
        parts.append(f"mod {name} {{\n{source}\n}}\n")
    parts.append(entry.read_text())
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("entry", type=Path)
    p.add_argument("--source-out", type=Path, required=True)
    p.add_argument("--os", action="store_true", help="emit native OS-target ELF without an OS SDK")
    p.add_argument("--compiler", type=Path)
    p.add_argument("--binary-out", type=Path)
    a = p.parse_args()
    if bool(a.compiler) != bool(a.binary_out):
        p.error("--compiler and --binary-out must be supplied together")
    a.source_out.write_text(bundle(a.entry, a.os))
    if a.compiler:
        subprocess.run([str(a.compiler.resolve()), str(a.source_out), str(a.binary_out)] + (["--os"] if a.os else []), check=True)


if __name__ == "__main__":
    main()
