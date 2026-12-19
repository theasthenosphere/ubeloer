#!/usr/bin/env python3
"""Compile native modules and check against independent Python oracles."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from build_native_modules import bundle


def vec(name, values, typ="f64"):
    lines = [f"let mut {name}: Vec<{typ}> = Vec::new();"]
    lines += [f"{name}.push({v});" for v in values]
    return "\n".join(lines)


def words(digest):
    return "[" + ",".join(str(x) for x in struct.unpack(">8I", digest)) + "]"


def generate():
    cases = []
    for length in (0, 1, 3, 55, 56, 63, 64, 65, 119, 120, 255, 1024, 4096):
        expected = words(hashlib.sha256(bytes((i * 37 + 11) % 256 for i in range(length))).digest())
        cases.append(f"""
fn hash_{length}() -> bool {{
    let mut msg: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < {length} {{ msg.push(((i * 37 + 11) % 256) as u8); i = i + 1; }}
    let h = native_ledger::sha256(&msg);
    let expected: [u32; 8] = {expected};
    native_ledger::ledger_equal(&h, &expected)
}}
""")
    previous = bytes(32)
    expected = hashlib.sha256(b"UBEL-LEDGER-v1\0" + struct.pack(">Q", 0) + previous
                              + struct.pack(">Q", 3) + b"abc").digest()
    cases.append(f"""
fn ledger_case() -> bool {{
    let zero: [u32; 8] = [0; 8];
    let mut msg: Vec<u8> = Vec::new();
    msg.push(97); msg.push(98); msg.push(99);
    let h = native_ledger::ledger_digest(0, &zero, &msg);
    let expected: [u32; 8] = {words(expected)};
    if !native_ledger::ledger_equal(&h, &expected) {{ return false; }}
    let mut stream = native_ledger::ledger_encode(0, &zero, &msg);
    let mut second_msg: Vec<u8> = Vec::new();
    second_msg.push(42);
    let second_head = native_ledger::ledger_digest(1, &h, &second_msg);
    let prefix = native_ledger::ledger_encode(0, &zero, &msg);
    if native_ledger::ledger_verify_head(&prefix, &second_head) {{ return false; }}
    let second_bytes = native_ledger::ledger_encode(1, &h, &second_msg);
    native_ledger::ledger_append_bytes(&mut stream, &second_bytes);
    if !native_ledger::ledger_verify_head(&stream, &second_head) {{ return false; }}
    stream[48] = 0;
    if native_ledger::ledger_verify(&stream) {{ return false; }}
    stream[48] = 97;
    stream[47] = 255;
    if native_ledger::ledger_verify(&stream) {{ return false; }}
    let mut truncated: Vec<u8> = Vec::new();
    truncated.push(0); truncated.push(1);
    if native_ledger::ledger_verify(&truncated) {{ return false; }}
    true
}}
""")
    rng = random.Random(417)
    for case in range(12):
        x = [rng.uniform(-4, 4) for _ in range(5)]
        w = [rng.uniform(-3, 3) for _ in range(20)]
        b = [rng.uniform(-2, 2) for _ in range(4)]
        logits = [b[r] + sum(w[r*5+c]*x[c] for c in range(5)) for r in range(4)]
        e = [math.exp(v-max(logits)) for v in logits]
        expected = [v/sum(e) for v in e]
        literals = lambda a: [f"{v:.12f}" for v in a]
        checks = "\n".join(f"if p[{i}] < {v-1e-8:.12f} || p[{i}] > {v+1e-8:.12f} {{ return false; }}"
                           for i, v in enumerate(expected))
        cases.append(f"""
fn inference_{case}() -> bool {{
    {vec("x", literals(x))}
    {vec("w", literals(w))}
    {vec("b", literals(b))}
    match native_inference::infer_dense(&x, &w, &b) {{
        Some(logits) => {{
            match native_inference::infer_softmax(&logits) {{
                Some(p) => {{ {checks} true }},
                None => false,
            }}
        }},
        None => false,
    }}
}}
""")
    for case in range(6):
        q = [rng.uniform(-2, 2) for _ in range(12)]
        k = [rng.uniform(-2, 2) for _ in range(12)]
        v = [rng.uniform(-2, 2) for _ in range(12)]
        expected = []
        for t in range(4):
            scores = [sum(q[t*3+c]*k[j*3+c] for c in range(3))/math.sqrt(3) for j in range(t+1)]
            weights = [math.exp(x-max(scores)) for x in scores]
            weights = [x/sum(weights) for x in weights]
            expected += [sum(weights[j]*v[j*3+c] for j in range(t+1)) for c in range(3)]
        checks = "\n".join(f"if out[{i}] < {x-1e-8:.12f} || out[{i}] > {x+1e-8:.12f} {{ return false; }}"
                           for i, x in enumerate(expected))
        literals = lambda a: [f"{x:.12f}" for x in a]
        cases.append(f"""
fn attention_{case}() -> bool {{
    {vec("q", literals(q))}
    {vec("k", literals(k))}
    {vec("v", literals(v))}
    match native_inference::infer_causal_attention(&q, &k, &v, 3) {{
        Some(out) => {{ {checks} true }},
        None => false,
    }}
}}
""")
    keccak_vectors = json.loads((Path(__file__).resolve().parents[1] /
        "ubeloer_primitives/native_hashes/keccak_vectors.json").read_text())
    for length, keccak_hex in keccak_vectors.items():
        n = int(length)
        data = bytes((i * 37 + 11) % 256 for i in range(n))
        for method, digest in (("sha3_256", hashlib.sha3_256(data).digest()),
                               ("keccak_256", bytes.fromhex(keccak_hex))):
            expected = ", ".join(str(b) for b in digest)
            cases.append(f"""
fn {method}_{n}() -> bool {{
    let mut msg: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < {n} {{ msg.push(((i * 37 + 11) % 256) as u8); i = i + 1; }}
    let result = native_hashes::{method}(&msg);
    let expected: [u8; 32] = [{expected}];
    if result.len() != 32 {{ return false; }}
    let mut j: usize = 0;
    while j < 32 {{ if result[j] != expected[j] {{ return false; }} j = j + 1; }}
    true
}}
""")
    for case in range(4):
        dim, ff, tokens = 3, 4, 3
        x = [rng.uniform(-1, 1) for _ in range(dim*tokens)]
        w = [rng.uniform(-0.6, 0.6) for _ in range(4*dim*dim+2*dim*ff)]
        def norm(row):
            mean = sum(row)/len(row)
            scale = math.sqrt(sum((v-mean)**2 for v in row)/len(row)+1e-5)
            return [(v-mean)/scale for v in row]
        def linear(rows, off, outdim):
            return [[sum(v*w[off+r*len(row)+c] for c, v in enumerate(row))
                     for r in range(outdim)] for row in rows]
        rows = [x[i*dim:(i+1)*dim] for i in range(tokens)]
        normed = [norm(row) for row in rows]
        sq = dim*dim
        q, k, v = (linear(normed, off, dim) for off in (0, sq, 2*sq))
        attn = []
        for t in range(tokens):
            scores = [sum(a*b for a,b in zip(q[t], k[j]))/math.sqrt(dim) for j in range(t+1)]
            probs = [math.exp(z-max(scores)) for z in scores]
            probs = [z/sum(probs) for z in probs]
            attn.append([sum(probs[j]*v[j][c] for j in range(t+1)) for c in range(dim)])
        projected = linear(attn, 3*sq, dim)
        residual = [[a+b for a,b in zip(row, p)] for row,p in zip(rows,projected)]
        up = linear([norm(row) for row in residual], 4*sq, ff)
        down = linear([[max(0,z) for z in row] for row in up], 4*sq+dim*ff, dim)
        expected = [a+b for row,d in zip(residual,down) for a,b in zip(row,d)]
        checks = "\n".join(f"if out[{i}] < {z-1e-8:.12f} || out[{i}] > {z+1e-8:.12f} {{ return false; }}"
                           for i,z in enumerate(expected))
        literals = lambda a: [f"{z:.12f}" for z in a]
        cases.append(f"""
fn transformer_{case}() -> bool {{
    {vec("x", literals(x))}
    {vec("w", literals(w))}
    match native_inference::infer_transformer_block(&x, &w, {dim}, {ff}, 0.00001) {{
        Some(out) => {{ {checks} true }},
        None => false,
    }}
}}
""")
    cases.append("""
fn inference_pipeline() -> bool {
    let mut ids: Vec<usize> = Vec::new(); ids.push(1); ids.push(0);
    let mut table: Vec<f64> = Vec::new();
    table.push(1.0); table.push(2.0); table.push(3.0); table.push(4.0);
    match native_inference::infer_token_embeddings(&ids, &table, 2) {
        Some(hidden) => {
            if hidden[0] != 3.0 || hidden[3] != 2.0 { return false; }
            match native_inference::infer_last_logits(&hidden, &table, 2) {
                Some(logits) => {
                    if logits[0] != 5.0 || logits[1] != 11.0 { return false; }
                },
                None => { return false; },
            }
        },
        None => { return false; },
    }
    ids.push(2);
    match native_inference::infer_token_embeddings(&ids, &table, 2) {
        Some(_) => { return false; },
        None => {},
    }
    true
}
""")
    names = [f"hash_{n}" for n in (0, 1, 3, 55, 56, 63, 64, 65, 119, 120, 255, 1024, 4096)]
    names += ["ledger_case", "inference_pipeline"] + [f"inference_{i}" for i in range(12)] + [f"attention_{i}" for i in range(6)]
    names += [f"{method}_{n}" for n in keccak_vectors for method in ("sha3_256", "keccak_256")]
    names += [f"transformer_{i}" for i in range(4)]
    cases.append("fn main() -> i32 {\n" + "\n".join(
        f"if !{name}() {{ return {i+1}; }}" for i, name in enumerate(names)) + "\n0\n}")
    return "\n".join(cases), names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compiler", type=Path, required=True)
    a = p.parse_args()
    entry, names = generate()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source, binary = root / "test.ub", root / "test.elf"
        source.write_text(entry)
        source.write_text(bundle(source))
        subprocess.run([str(a.compiler.resolve()), str(source), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], timeout=30)
        if result.returncode:
            name = names[result.returncode-1] if 1 <= result.returncode <= len(names) else "unknown"
            raise SystemExit(f"Native probe failed: {name} (exit {result.returncode})")
        # The legacy compiler probe had a SHA3 padding error at rate-1.
        legacy = (Path(__file__).resolve().parents[1] /
            "ubeloer_primitives/self_compiler/docs/probe_battery/CP35_keccak256.ub").read_text()
        legacy = legacy.replace("fn main()", "fn original_main()")
        checks = []
        for n in (0, 1, 135, 136, 271, 272):
            digest = hashlib.sha3_256(bytes((i*37+11) % 256 for i in range(n))).digest()
            checks.append(f"""
fn legacy_{n}() -> bool {{
    let mut v: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < {n} {{ v.push(((i*37+11)%256) as u8); i = i + 1; }}
    let h = sha3_256(&v);
    let expected: [u8;32] = [{",".join(map(str, digest))}];
    let mut j: usize = 0;
    while j < 32 {{ if h[j] != expected[j] {{ return false; }} j = j + 1; }}
    true
}}
""")
        legacy += "\n".join(checks) + "\nfn main() -> i32 { " + " ".join(
            f"if !legacy_{n}() {{ return 1; }}" for n in (0, 1, 135, 136, 271, 272)) + " 0 }"
        source.write_text(legacy)
        subprocess.run([str(a.compiler.resolve()), str(source), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        subprocess.run([str(binary)], check=True, timeout=30)
    print(f"Passed {len(names)} native oracle cases plus 6 legacy SHA3 regressions")


if __name__ == "__main__":
    main()
