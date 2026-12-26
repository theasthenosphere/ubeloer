#!/usr/bin/env python3
"""Compile a trusted UBELoER source file with source-size and output guards."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
COMPILER_ROOT = ROOT / "ubeloer_primitives/self_compiler"
MAX_SOURCE_BYTES = 16777212


def default_compiler():
    relative = (COMPILER_ROOT / "tools/CURRENT_SEED").read_text().strip()
    path = (COMPILER_ROOT / relative).resolve()
    if not path.is_relative_to(COMPILER_ROOT.resolve()):
        raise ValueError("Invalid compiler path in CURRENT_SEED")
    sums = path.parent / "SHA256SUMS"
    entries = dict(line.split(maxsplit=1)[::-1] for line in sums.read_text().splitlines() if line.strip())
    expected = entries.get(path.name)
    if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Compiler checksum does not match SHA256SUMS")
    return path


def validate_linux_elf(path):
    """Check the executable header and load segments before publishing output."""
    size = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(64)
        if len(header) != 64 or header[:7] != b"\x7fELF\x02\x01\x01":
            raise ValueError("Compiler output is not a little-endian ELF64 executable")
        fields = struct.unpack("<16sHHIQQQIHHHHHH", header)
        _, kind, machine, version, entry, phoff, _, _, ehsize, phsize, phnum, _, _, _ = fields
        if kind not in (2, 3) or machine != 62 or version != 1 or ehsize != 64:
            raise ValueError("Compiler output is not an x86-64 ELF executable")
        if phsize != 56 or not 0 < phnum <= 4096 or phoff < 64 or phoff + phsize * phnum > size:
            raise ValueError("Compiler output has an invalid ELF program header table")
        f.seek(phoff)
        executable_entry = False
        for _ in range(phnum):
            ptype, flags, offset, address, _, filesz, memsz, _ = struct.unpack("<IIQQQQQQ", f.read(56))
            if ptype != 1:
                continue
            if filesz > memsz or offset + filesz > size:
                raise ValueError("Compiler output has an invalid ELF load segment")
            if flags & 1 and address <= entry < address + filesz:
                executable_entry = True
        if not executable_entry:
            raise ValueError("Compiler output has no file-backed executable entry point")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--compiler", type=Path, help="Use a separately trusted compiler")
    p.add_argument("--force", action="store_true", help="Replace an existing output")
    p.add_argument("--timeout", type=int, default=180, help="Compiler timeout in seconds")
    a = p.parse_args()
    try:
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("The bundled native compiler requires Linux x86-64")
        src = a.source.resolve()
        out = a.output.absolute()
        if not src.is_file():
            raise ValueError("Source file does not exist")
        if src == out.resolve():
            raise ValueError("Output must differ from the source")
        if src.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"Source exceeds the native limit of {MAX_SOURCE_BYTES} bytes")
        if out.exists() and not a.force:
            raise ValueError("Output exists. Use --force to replace it")
        if not out.parent.is_dir():
            raise ValueError("Output directory does not exist")
        if a.timeout <= 0:
            raise ValueError("Timeout must be positive")
        compiler = a.compiler.resolve() if a.compiler else default_compiler()
        if not compiler.is_file() or not os.access(compiler, os.X_OK):
            raise ValueError("Compiler is missing or not executable")
        with tempfile.TemporaryDirectory(prefix=".ubeloer-build-", dir=out.parent) as tmp:
            binary = Path(tmp) / "program"
            result = subprocess.run([str(compiler), str(src), str(binary)], timeout=a.timeout)
            if result.returncode:
                return result.returncode if result.returncode > 0 else 1
            if not binary.is_file():
                raise ValueError("Compiler produced no output")
            validate_linux_elf(binary)
            binary.chmod(0o755)
            if a.force:
                os.replace(binary, out)
            else:
                os.link(binary, out)
        print(out)
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        print("ubeloer-compile:", e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
