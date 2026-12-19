#!/usr/bin/env python3
"""Check native byte encodings and crypto primitives against independent vectors."""
import argparse
import hashlib
import hmac
from pathlib import Path
import struct
import subprocess
import tempfile

from build_native_modules import bundle
from test_native_modules import words
from test_north_star_modules import bytevec


def generate():
    cases = []
    def add(name, body):
        cases.append((name, f"fn {name}() -> bool {{\n{body}\n}}"))

    # RFC 8439 section 2.3.2 block function.
    key = bytes(range(32))
    nonce = bytes.fromhex("000000090000004a00000000")
    stream = bytes.fromhex(
        "10f1e7e4d13b5915500fdd1fa32071c4"
        "c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2"
        "b5129cd1de164eb9cbd083e8a2503c4e")
    add("chacha_vector", f"""
{bytevec("key", key)}
{bytevec("nonce", nonce)}
{bytevec("expected", stream)}
{bytevec("zero", bytes(64))}
match native_crypto::chacha20_block(&key, &nonce, 1) {{
    Some(out) => {{
        if out.len() != 64 {{ return false; }}
        let mut i: usize = 0;
        while i < 64 {{ if out[i] != expected[i] {{ return false; }} i = i + 1; }}
    }}, None => {{ return false; }},
}}
match native_crypto::chacha20_crypt(&key, &nonce, 1, &zero) {{
    Some(out) => {{
        if out.len() != 64 {{ return false; }}
        let mut i: usize = 0;
        while i < 64 {{ if out[i] != expected[i] {{ return false; }} i = i + 1; }}
    }}, None => {{ return false; }},
}}
true
""")
    add("chacha_bounds", f"""
{bytevec("key", key)}
{bytevec("nonce", nonce)}
{bytevec("long", bytes(65))}
let empty: Vec<u8> = Vec::new();
native_crypto::chacha20_block(&empty, &nonce, 0).is_none() &&
native_crypto::chacha20_crypt(&key, &empty, 0, &empty).is_none() &&
native_crypto::chacha20_crypt(&key, &nonce, 4294967295u32, &long).is_none()
""")
    key, msg = bytes(range(100)), b"independent hmac oracle"
    expected = hmac.digest(key, msg, "sha256")
    add("hmac_bytes", f"""
{bytevec("key", key)}
{bytevec("msg", msg)}
let expected: [u32; 8] = {words(expected)};
let digest = native_crypto::hmac_sha256(&key, &msg);
let bytes = native_ledger::ledger_digest_bytes(&digest);
{bytevec("expected_bytes", expected)}
if bytes.len() != 32 {{ return false; }}
let mut i: usize = 0;
while i < 32 {{ if bytes[i] != expected_bytes[i] {{ return false; }} i = i + 1; }}
native_ledger::ledger_equal(&digest, &expected)
""")
    left, right = hashlib.sha256(b"left").digest(), hashlib.sha256(b"right").digest()
    expected = hashlib.sha256(b"\x01" + left + right).digest()
    add("merkle_node", f"""
let left: [u32; 8] = {words(left)};
let right: [u32; 8] = {words(right)};
let expected: [u32; 8] = {words(expected)};
let result = native_merkle::merkle_node(&left, &right);
native_ledger::ledger_equal(&result, &expected)
""")
    payload = b"UBEL-XFER-v1\0" + struct.pack(">5Q", 0x1234, 2, 7, 9, 100)
    add("transfer_encoding", f"""
{bytevec("expected", payload)}
let payload = native_transactions::transfer_payload(2, 7, 4660, 9, 100);
if payload.len() != expected.len() {{ return false; }}
let mut i: usize = 0;
while i < expected.len() {{ if payload[i] != expected[i] {{ return false; }} i = i + 1; }}
true
""")
    names = [name for name, _ in cases]
    main = "fn main() -> i32 {\n" + "\n".join(
        f"if !{name}() {{ return {i+1}; }}" for i, name in enumerate(names)) + "\n0\n}"
    return "\n".join(source for _, source in cases) + "\n" + main, names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", required=True, type=Path)
    a = p.parse_args()
    source, names = generate()
    with tempfile.TemporaryDirectory() as tmp:
        src, binary = Path(tmp)/"probe.ub", Path(tmp)/"probe.elf"
        src.write_text(source)
        src.write_text(bundle(src))
        subprocess.run([str(a.compiler.resolve()), str(src), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], timeout=30)
        if result.returncode:
            raise SystemExit(f"Encoding case {result.returncode} failed")
    print(f"Passed {len(names)} native encoding cases")


if __name__ == "__main__":
    main()
