#!/usr/bin/env python3
"""Build a trusted source with a declared input inventory and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

from ubeloer_compile import default_compiler


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError("Inputs must be relative paths without '..'")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Input missing or outside project: {name}")
    return path


def build(manifest, output):
    manifest = manifest.resolve()
    root = manifest.parent
    config = tomllib.loads(manifest.read_text())
    if set(config) != {"schema_version", "entry", "inputs"} or config["schema_version"] != 1:
        raise ValueError("Expected schema_version=1, entry and inputs")
    names = config["inputs"]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("inputs must be a nonempty list of paths")
    paths = [input_file(root, name) for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate input")
    entry = input_file(root, config["entry"])
    if entry not in paths:
        raise ValueError("Entry must be included in inputs")
    output = output.absolute()
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Output directory must be new and its parent must exist")
    compiler = default_compiler()
    hashes = {name: digest(path) for name, path in sorted(zip(names, paths))}
    with tempfile.TemporaryDirectory(prefix=".ubeloer-release-", dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        artifact = stage / "program"
        command = [sys.executable, str(Path(__file__).with_name("ubeloer_compile.py")),
                   str(entry), "-o", str(artifact), "--compiler", str(compiler),
                   "--diagnostics-format", "json"]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Compilation failed: {result.stdout or result.stderr}")
        if hashes != {name: digest(path) for name, path in sorted(zip(names, paths))}:
            raise ValueError("Inputs changed during compilation")
        record = {"schema_version": 1, "target": "linux-x86_64",
                  "entry": config["entry"], "inputs": hashes,
                  "compiler_sha256": digest(compiler), "artifact_sha256": digest(artifact)}
        (stage / "build.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(build(args.manifest, args.output))
    except (OSError, ValueError, TypeError) as error:
        print(f"build error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
