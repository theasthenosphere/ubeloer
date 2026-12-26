#!/usr/bin/env python3
"""Compile a trusted UBELoER source file with source-size and output guards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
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


class BuildError(Exception):
    def __init__(self, code, phase, message, exit_code=1):
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.exit_code = exit_code


def build(a, compiler_output):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise BuildError("U1001", "platform", "The bundled native compiler requires Linux x86-64")
    src = a.source.resolve()
    out = a.output.absolute()
    if not src.is_file():
        raise BuildError("U1002", "input", "Source file does not exist")
    if src == out.resolve():
        raise BuildError("U1004", "output", "Output must differ from the source")
    if src.stat().st_size > MAX_SOURCE_BYTES:
        raise BuildError("U1003", "input", f"Source exceeds the native limit of {MAX_SOURCE_BYTES} bytes")
    if out.exists() and not a.force:
        raise BuildError("U1004", "output", "Output exists. Use --force to replace it")
    if not out.parent.is_dir():
        raise BuildError("U1004", "output", "Output directory does not exist")
    if a.timeout <= 0:
        raise BuildError("U1006", "configuration", "Timeout must be positive")
    try:
        compiler = a.compiler.resolve() if a.compiler else default_compiler()
        if not compiler.is_file() or not os.access(compiler, os.X_OK):
            raise ValueError("Compiler is missing or not executable")
    except (OSError, ValueError) as e:
        raise BuildError("U1005", "compiler-configuration", str(e)) from e
    with tempfile.TemporaryDirectory(prefix=".ubeloer-build-", dir=out.parent) as tmp:
        binary = Path(tmp) / "program"
        try:
            result = subprocess.run([str(compiler), str(src), str(binary)], timeout=a.timeout,
                                    capture_output=True, text=True, errors="replace")
        except subprocess.TimeoutExpired as e:
            for key, value in (("stdout", e.stdout), ("stderr", e.stderr)):
                compiler_output[key] = value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
            raise BuildError("U2002", "compile", "Compiler timed out") from e
        compiler_output.update(stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)
        if result.returncode:
            match = re.search(r"\bE\d{4}\b", result.stderr)
            code = match.group(0) if match else "U2001"
            if not match and "aggregate equality is unsupported" in result.stderr:
                code = "U2101"
            message = next((line.strip() for line in result.stderr.splitlines()
                            if "error" in line.lower()), f"Compiler exited with status {result.returncode}")
            raise BuildError(code, "compile", message,
                             result.returncode if result.returncode > 0 else 1)
        if not binary.is_file():
            raise BuildError("U2003", "artifact", "Compiler produced no output")
        try:
            validate_linux_elf(binary)
        except ValueError as e:
            raise BuildError("U2003", "artifact", str(e)) from e
        binary.chmod(0o755)
        if a.force:
            os.replace(binary, out)
        else:
            os.link(binary, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--compiler", type=Path, help="Use a separately trusted compiler")
    p.add_argument("--force", action="store_true", help="Replace an existing output")
    p.add_argument("--timeout", type=int, default=180, help="Compiler timeout in seconds")
    p.add_argument("--diagnostics-format", choices=("human", "json"), default="human",
                   help="Format for build results and diagnostics (default: human)")
    a = p.parse_args()
    compiler_output = {"stdout": "", "stderr": "", "exit_code": None}
    report = {"schema_version": 1, "status": "error", "output": None,
              "diagnostics": [], "compiler_output": compiler_output}
    try:
        out = build(a, compiler_output)
        report.update(status="ok", output=str(out))
        exit_code = 0
    except BuildError as e:
        report["diagnostics"].append({"code": e.code, "severity": "error",
                                      "phase": e.phase, "message": str(e)})
        exit_code = e.exit_code
    except OSError as e:
        report["diagnostics"].append({"code": "U3001", "severity": "error",
                                      "phase": "io", "message": str(e)})
        exit_code = 1
    if a.diagnostics_format == "json":
        print(json.dumps(report, ensure_ascii=True))
    else:
        print(compiler_output["stdout"], end="", file=sys.stdout)
        print(compiler_output["stderr"], end="", file=sys.stderr)
        if exit_code:
            for diagnostic in report["diagnostics"]:
                print(f"ubeloer-compile: {diagnostic['message']}", file=sys.stderr)
        else:
            print(report["output"])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
