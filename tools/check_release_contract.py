#!/usr/bin/env python3
"""Verify the published seed and the supported release contract."""
import json
from pathlib import Path
import os
import sys

from ubeloer_compile import default_compiler, validate_linux_elf

ROOT = Path(__file__).resolve().parents[1]


def main():
    try:
        contract = json.loads((ROOT / "docs/release-contract.json").read_text())
        expected = {"contract_version": 1, "target": "linux-x86_64",
                    "artifact_format": "elf64", "diagnostics_schema_version": 1,
                    "build_manifest_schema_version": 1}
        if contract != expected:
            raise ValueError("Unsupported release contract")
        seed = default_compiler()
        if not os.access(seed, os.X_OK):
            raise ValueError("Selected seed is not executable")
        validate_linux_elf(seed)
    except (OSError, ValueError, TypeError) as error:
        print(f"release contract error: {error}", file=sys.stderr)
        return 1
    print(f"RELEASE-CONTRACT: v1 {seed.name} checksum and ELF valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
