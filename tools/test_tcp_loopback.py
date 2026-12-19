#!/usr/bin/env python3
"""Compile the Sigil TCP example and check a loopback request and response."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ubeloer_primitives/self_compiler/docs/examples/e4_tcp_client.ub"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(compiler, scratch):
    source = SOURCE.read_text()
    if source.count("buf 8071 127 0 0 1") != 1:
        raise ValueError("Expected one loopback address in example")
    errors = []
    received = []
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.settimeout(15)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        source = source.replace("buf 8071 127 0 0 1", f"buf {port} 127 0 0 1")

        def serve():
            try:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(10)
                    request = b""
                    while len(request) < 5:
                        part = conn.recv(5 - len(request))
                        if not part:
                            break
                        request += part
                    received.append(request)
                    conn.sendall(b"PONG\n")
            except OSError as exc:
                errors.append(str(exc))

        with tempfile.TemporaryDirectory(prefix="tcp-", dir=scratch) as tmp:
            src, binary = Path(tmp) / "client.ub", Path(tmp) / "client.elf"
            src.write_text(source)
            subprocess.run([str(compiler), str(src), str(binary)], check=True, timeout=60)
            binary.chmod(0o700)
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                result = subprocess.run([str(binary)], capture_output=True, timeout=15)
            finally:
                thread.join(timeout=16)
            if thread.is_alive() or errors or received != [b"PING\n"]:
                raise RuntimeError(f"Server exchange failed: {received!r} {errors!r}")
            if (result.returncode, result.stdout, result.stderr) != (5, b"PONG\n", b""):
                raise RuntimeError(f"Client mismatch: {result.returncode}, {result.stdout!r}, {result.stderr!r}")
    return {"passed": True, "scope": "Sigil TCP client, IPv4 loopback, one request and reply",
            "compiler_sha256": digest(compiler),
            "inputs": {str(p.relative_to(ROOT)): digest(p) for p in (SOURCE, Path(__file__).resolve())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = run(args.compiler.resolve(strict=True), args.scratch.resolve(strict=True))
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print("TCP-LOOPBACK: request, response and exit passed")


if __name__ == "__main__":
    main()
