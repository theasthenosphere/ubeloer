#!/usr/bin/env python3
"""Compile native cache and block-transition tests against independent oracles."""
import argparse
import hashlib
import hmac
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from build_native_modules import bundle, ROOT
from test_native_modules import vec, words


def state_root(chain_id, balances, nonces):
    body = b"UBEL-STATE-v1\0" + struct.pack(">QQ", chain_id, len(balances))
    body += b"".join(struct.pack(">QQ", b, n) for b, n in zip(balances, nonces))
    return hashlib.sha256(body).digest()


def generate():
    cases = []
    rng = random.Random(47122)
    for case, (dim, heads, ff, layers, tokens) in enumerate(
            ((4, 2, 3, 2, 4), (6, 3, 5, 2, 3), (4, 1, 4, 1, 5), (4, 4, 2, 3, 3))):
        x = [f"{rng.uniform(-1, 1):.12f}" for _ in range(dim*tokens)]
        weights = [f"{rng.uniform(-0.5, 0.5):.12f}"
                   for _ in range(layers*(4*dim*dim+2*dim*ff))]
        cases.append((f"cache_{case}", f"""
{vec("x", x)}
{vec("weights", weights)}
match native_inference::infer_multihead_stack(&x, &weights, {dim}, {heads}, {ff}, {layers}, 0.00001) {{
    Some(full) => {{
        let mut k: Vec<f64> = Vec::new();
        let mut v: Vec<f64> = Vec::new();
        let mut t: usize = 0;
        while t < {tokens} {{
            let mut row: Vec<f64> = Vec::new();
            let mut c: usize = 0;
            while c < {dim} {{ row.push(x[t*{dim}+c]); c = c+1; }}
            match native_inference::infer_cached_stack_step(&row, &weights, &mut k, &mut v,
                    {dim}, {heads}, {ff}, {layers}, 0.00001) {{
                Some(out) => {{
                    if out.len() != {dim} {{ return false; }}
                    c = 0;
                    while c < {dim} {{
                        let delta: f64 = out[c] - full[t*{dim}+c];
                        if delta < -0.00000001 || delta > 0.00000001 {{ return false; }}
                        c = c+1;
                    }}
                }},
                None => {{ return false; }},
            }}
            t = t+1;
        }}
        let old: usize = k.len();
        if old != {tokens*dim*layers} || v.len() != old {{ return false; }}
        match native_inference::infer_cached_stack_step(&x, &weights, &mut k, &mut v,
                {dim}, 0, {ff}, {layers}, 0.00001) {{
            Some(_) => {{ return false; }}, None => {{}},
        }}
        k.len() == old && v.len() == old
    }},
    None => false,
}}
"""))
    # Compare cached generation against full-prefix recomputation at each step.
    dim, ff, layers, vocab, prompt, steps = 4, 3, 2, 5, 3, 4
    total = prompt + steps
    floats = lambda n: [f"{rng.uniform(-0.5, 0.5):.12f}" for _ in range(n)]
    cases.append(("greedy_generation", f"""
{vec("ids", [2, 0, 3], "usize")}
{vec("embeddings", floats(vocab*dim))}
{vec("weights", floats(layers*(4*dim*dim+2*dim*ff)))}
{vec("head", floats(vocab*dim))}
{vec("positions", floats(total*dim))}
match native_inference::infer_generate_greedy(&ids, &embeddings, &weights, &head,
        &positions, 4, 2, 3, 2, 4, 0.00001) {{
    Some(generated) => {{
        if generated.len() != 4 {{ return false; }}
        let mut prefix: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < ids.len() {{ prefix.push(ids[i]); i = i+1; }}
        let mut t: usize = 0;
        while t < 4 {{
            match native_inference::infer_token_embeddings(&prefix, &embeddings, 4) {{
                Some(mut x) => {{
                    let mut j: usize = 0;
                    while j < x.len() {{ x[j] = x[j] + positions[j]; j = j+1; }}
                    match native_inference::infer_multihead_stack(&x, &weights, 4, 2, 3, 2, 0.00001) {{
                        Some(hidden) => {{
                            match native_inference::infer_last_logits(&hidden, &head, 4) {{
                                Some(logits) => {{
                                    match native_inference::infer_argmax(&logits) {{
                                        Some(next) => {{
                                            if next != generated[t] {{ return false; }}
                                            prefix.push(next);
                                        }},
                                        None => {{ return false; }},
                                    }}
                                }},
                                None => {{ return false; }},
                            }}
                        }},
                        None => {{ return false; }},
                    }}
                }},
                None => {{ return false; }},
            }}
            t = t+1;
        }}
        true
    }},
    None => false,
}}
"""))
    cases.append(("fork_choice", """
let a: [u32; 8] = [0; 8];
let mut b: [u32; 8] = [0; 8];
b[7] = 1;
native_chain::chain_prefer_tip(4, &a, 3, &b) &&
native_chain::chain_prefer_tip(4, &a, 4, &b) &&
!native_chain::chain_prefer_tip(4, &b, 4, &a) &&
!native_chain::chain_prefer_tip(4, &a, 4, &a) &&
!native_chain::chain_prefer_tip(3, &a, 4, &b)
"""))
    # A zero-weight block leaves the embedding unchanged. Compute the
    # expected greedy sequence independently using integer dot products.
    emb = [4, -4, 8, 2, -3, 6, 2, -1, 7, 1, -2, 4]
    head_codes = [1, 2, 3, 4, -4, 2, 0, 1, 2, -2, 1, 3]
    blob = (b"UBELM8\0\1" + struct.pack(">6I", 4, 2, 3, 1, 3, 4) +
            bytes(x % 256 for x in emb + [0]*(4*4*4+2*3*4) + head_codes))
    expected = []
    token = 1
    for _ in range(4):
        logits = [sum(emb[token*4+c]*head_codes[r*4+c] for c in range(4)) for r in range(3)]
        token = max(range(3), key=lambda r: logits[r])
        expected.append(token)
    checks = "\n".join(f"if out[{i}] != {v} {{ return false; }}" for i, v in enumerate(expected))
    cases.append(("q8_generation", f"""
{vec("ids", [1], "usize")}
{vec("blob", list(blob), "u8")}
let mut positions: Vec<f64> = Vec::new();
let mut i: usize = 0;
while i < 20 {{ positions.push(0.0); i = i+1; }}
match native_inference::infer_model_q8_generate(&ids, &blob, &positions, 4, 0.00001) {{
    Some(out) => {{ if out.len() != 4 {{ return false; }} {checks} }},
    None => {{ return false; }},
}}
blob[0] = 0;
match native_inference::infer_model_q8_generate(&ids, &blob, &positions, 4, 0.00001) {{
    Some(_) => false, None => true,
}}
"""))
    chain_id = 99
    key = bytes(range(32))
    initial_b, initial_n = [50, 2, 8], [7, 0, 1]
    next_b, next_n = [38, 14, 8], [8, 0, 1]
    root = state_root(chain_id, next_b, next_n)
    parent = bytes(range(32))
    tag = hmac.digest(key, b"UBEL-XFER-v1\0"+struct.pack(">5Q", chain_id, 0, 1, 7, 12), "sha256")
    head = hashlib.sha256(b"UBEL-BLOCK-v1\0"+struct.pack(">QQ", chain_id, 4)+parent+root+
                          struct.pack(">QQ", 101, 123)).digest()
    cases.append(("chain_transition", f"""
{vec("b", initial_b, "u64")}
{vec("n", initial_n, "u64")}
{vec("key", list(key), "u8")}
let parent: [u32; 8] = {words(parent)};
let root: [u32; 8] = {words(root)};
let expected_head: [u32; 8] = {words(head)};
let tag: [u32; 8] = {words(tag)};
let target: [u32; 8] = [4294967295u32; 8];
let impossible: [u32; 8] = [0; 8];
let bad_root: [u32; 8] = [0; 8];
match native_chain::chain_state_root(99, &b, &n) {{
    Some(h) => {{ let expected: [u32; 8] = {words(state_root(chain_id, initial_b, initial_n))};
        if !native_ledger::ledger_equal(&h, &expected) {{ return false; }} }},
    None => {{ return false; }},
}}
match native_chain::chain_apply_block(&mut b, &mut n, 99, 3, 100, &parent,
        4, 101, &bad_root, 123, &target, 0, 1, 7, 12, &key, &tag) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
match native_chain::chain_apply_block(&mut b, &mut n, 99, 3, 100, &parent,
        4, 101, &root, 123, &impossible, 0, 1, 7, 12, &key, &tag) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
match native_chain::chain_apply_block(&mut b, &mut n, 99, 3, 100, &parent,
        4, 100, &root, 123, &target, 0, 1, 7, 12, &key, &tag) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
if b[0] != 50 || b[1] != 2 || n[0] != 7 {{ return false; }}
match native_chain::chain_apply_block(&mut b, &mut n, 99, 3, 100, &parent,
        4, 101, &root, 123, &target, 0, 1, 7, 12, &key, &tag) {{
    Some(h) => {{ if !native_ledger::ledger_equal(&h, &expected_head) {{ return false; }} }},
    None => {{ return false; }},
}}
match native_chain::chain_apply_block(&mut b, &mut n, 99, 3, 100, &parent,
        4, 101, &root, 123, &target, 0, 1, 7, 12, &key, &tag) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
b[0] == 38 && b[1] == 14 && b[2] == 8 && n[0] == 8 && n[1] == 0 && n[2] == 1
"""))
    rsa = json.loads((ROOT / "ubeloer_primitives/native_crypto/rsa_vectors.json").read_text())
    cases.append(("rsa_block", f"""
{vec("b", initial_b, "u64")}
{vec("n", initial_n, "u64")}
{vec("modulus", list(bytes.fromhex(rsa["modulus"])), "u8")}
{vec("signature", list(bytes.fromhex(rsa["transfer_signature"])), "u8")}
let parent: [u32; 8] = {words(parent)};
let root: [u32; 8] = {words(root)};
let target: [u32; 8] = [4294967295u32; 8];
match native_chain::chain_apply_block_rsa(&mut b, &mut n, 100, 3, 100, &parent,
        4, 101, &root, 123, &target, 0, 1, 7, 12, &modulus, &signature) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
if b[0] != 50 || b[1] != 2 || n[0] != 7 {{ return false; }}
match native_chain::chain_apply_block_rsa(&mut b, &mut n, 99, 3, 100, &parent,
        4, 101, &root, 123, &target, 0, 1, 7, 12, &modulus, &signature) {{
    Some(h) => {{ let expected: [u32; 8] = {words(head)};
        if !native_ledger::ledger_equal(&h, &expected) {{ return false; }} }},
    None => {{ return false; }},
}}
b[0] == 38 && b[1] == 14 && n[0] == 8
"""))
    checkpoint = (b"UBEL-CKPT-v1\0" + struct.pack(">QQQ", 99, 4, 101) + head +
                  struct.pack(">Q", len(next_b)) +
                  b"".join(struct.pack(">QQ", b, n) for b, n in zip(next_b, next_n)))
    checkpoint_hash = hashlib.sha256(checkpoint).digest()
    cases.append(("checkpoint", f"""
{vec("b", next_b, "u64")}
{vec("n", next_n, "u64")}
let head: [u32; 8] = {words(head)};
let trusted: [u32; 8] = {words(checkpoint_hash)};
{vec("expected_bytes", list(checkpoint), "u8")}
match native_chain::chain_checkpoint_encode(99, 4, 101, &head, &b, &n) {{
    Some(encoded) => {{
        if encoded.len() != expected_bytes.len() {{ return false; }}
        let mut i: usize = 0;
        while i < encoded.len() {{ if encoded[i] != expected_bytes[i] {{ return false; }} i = i+1; }}
    }},
    None => {{ return false; }},
}}
let mut output_b: Vec<u64> = Vec::new();
let mut output_n: Vec<u64> = Vec::new();
let mut output_head: [u32; 8] = [0; 8];
match native_chain::chain_checkpoint_load(&expected_bytes, 100, &trusted, &mut output_head,
        &mut output_b, &mut output_n) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
expected_bytes[expected_bytes.len()-1] = 9;
match native_chain::chain_checkpoint_load(&expected_bytes, 99, &trusted, &mut output_head,
        &mut output_b, &mut output_n) {{
    Some(_) => {{ return false; }}, None => {{}},
}}
if output_b.len() != 0 || output_n.len() != 0 {{ return false; }}
expected_bytes[expected_bytes.len()-1] = 1;
match native_chain::chain_checkpoint_load(&expected_bytes, 99, &trusted, &mut output_head,
        &mut output_b, &mut output_n) {{
    Some(meta) => {{ if meta[0] != 4 || meta[1] != 101 {{ return false; }} }},
    None => {{ return false; }},
}}
native_ledger::ledger_equal(&head, &output_head) && output_b.len() == 3 &&
output_n.len() == 3 && output_b[0] == 38 && output_b[1] == 14 && output_n[0] == 8
"""))
    names = [name for name, _ in cases]
    source = "\n".join(f"fn {name}() -> bool {{\n{body}\n}}" for name, body in cases)
    source += "\nfn main() -> i32 {\n"
    source += "\n".join(f"if !{name}() {{ return {i+1}; }}" for i, name in enumerate(names))
    return source+"\n0\n}", names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", type=Path, required=True)
    a = p.parse_args()
    source_text, names = generate()
    with tempfile.TemporaryDirectory() as tmp:
        source, binary = Path(tmp)/"test.ub", Path(tmp)/"test.elf"
        source.write_text(source_text)
        source.write_text(bundle(source))
        subprocess.run([str(a.compiler.resolve()), str(source), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], timeout=60)
        if result.returncode:
            name = names[result.returncode-1] if 1 <= result.returncode <= len(names) else "unknown"
            raise SystemExit(f"Failed {name}: {result.returncode}")
    print(f"Passed {len(names)} north-star extension cases")


if __name__ == "__main__":
    main()
