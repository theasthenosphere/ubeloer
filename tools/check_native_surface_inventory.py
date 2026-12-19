#!/usr/bin/env python3
"""Require new public native APIs to have a named test call."""
import json
from pathlib import Path
import re

from build_native_modules import MODULES, ROOT


def main():
    modules = MODULES
    baseline = json.loads((ROOT/"ubeloer_primitives/native_surface_baseline.json").read_text())
    tests = "\n".join(p.read_text() for p in (
        ROOT/"tools/test_native_modules.py", ROOT/"tools/test_north_star_modules.py",
        ROOT/"tools/test_north_star_extensions.py",
    ))
    errors = []
    for name, files in modules.items():
        source = "\n".join((ROOT/f).read_text() for f in files)
        public = set(re.findall(r"\bpub\s+fn\s+(\w+)\s*\(", source))
        previous = set(baseline.get(name, []))
        for fn in sorted(previous - public):
            errors.append(f"removed public API {name}::{fn}")
        for fn in sorted(public - previous):
            if not re.search(r"\b" + re.escape(name + "::" + fn) + r"\s*\(", tests):
                errors.append(f"new public API lacks a named test call: {name}::{fn}")
    for name in sorted(set(baseline) - set(modules)):
        errors.append(f"baseline module missing from bundle: {name}")
    if errors:
        raise SystemExit("NATIVE-INVENTORY: FAIL\n" + "\n".join(errors))
    print(f"NATIVE-INVENTORY: {len(modules)} modules checked")


if __name__ == "__main__":
    main()
