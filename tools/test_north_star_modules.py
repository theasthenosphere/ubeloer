#!/usr/bin/env python3
"""Compile and execute independent oracles for the native capability surfaces."""
import argparse
import hashlib
import hmac
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from build_native_modules import bundle, ROOT
from test_native_modules import vec, words


def bytevec(name, data):
    return vec(name, list(data), "u8")


def generate():
    tests = []
    def add(name, body):
        tests.append((name, f"fn {name}() -> bool {{\n{body}\n}}\n"))
    rng = random.Random(9127)
    for case, (tokens, dim, heads) in enumerate(((3, 4, 2), (4, 6, 3), (3, 4, 1), (2, 4, 4))):
        q, k, v = [[rng.uniform(-2, 2) for _ in range(tokens * dim)] for _ in range(3)]
        width = dim // heads
        expected = []
        for t in range(tokens):
            for h in range(heads):
                scores = [sum(q[t*dim+h*width+c]*k[j*dim+h*width+c] for c in range(width))
                          / math.sqrt(width) for j in range(t+1)]
                e = [math.exp(s-max(scores)) for s in scores]
                expected.extend(sum(e[j]*v[j*dim+h*width+c] for j in range(t+1))/sum(e)
                                for c in range(width))
        literals = lambda a: [f"{v:.12f}" for v in a]
        checks = "\n".join(f"if out[{i}] < {v-1e-8:.12f} || out[{i}] > {v+1e-8:.12f} {{ return false; }}"
                           for i, v in enumerate(expected))
        add(f"heads_{case}", f"""
{vec("q", literals(q))}
{vec("k", literals(k))}
{vec("v", literals(v))}
match native_inference::infer_multihead_causal_attention(&q, &k, &v, {dim}, {heads}) {{
    Some(out) => {{ {checks} true }},
    None => false,
}}
""")
    add("invalid_heads", """
let mut x: Vec<f64> = Vec::new(); x.push(1.0); x.push(2.0); x.push(3.0);
match native_inference::infer_multihead_causal_attention(&x, &x, &x, 3, 2) {
    Some(_) => false, None => true,
}
""")
    blob = b"UBELQ8\0\1" + struct.pack(">III", 2, 3, 4) + bytes((128, 255, 0, 1, 4, 127))
    add("q8_valid", f"""
{bytevec("blob", blob)}
{vec("x", ["1.0", "2.0", "-1.0"])}
{vec("bias", ["0.5", "-0.5"])}
match native_inference::infer_q8_dense(&x, &blob, &bias) {{
    Some(y) => y[0] == -32.0 && y[1] == -30.0,
    None => false,
}}
""")
    add("q8_invalid", f"""
{bytevec("blob", blob)}
{vec("x", ["1.0", "2.0", "-1.0"])}
{vec("bias", ["0.5", "-0.5"])}
blob[19] = 0;
match native_inference::infer_q8_dense(&x, &blob, &bias) {{
    Some(_) => false, None => true,
}}
""")
    for i, (key, msg) in enumerate(((b"\x0b"*20,b"Hi There"), (b"Jefe",b"what do ya want for nothing?"),
                                     (b"\xaa"*131,b"Test Using Larger Than Block-Size Key - Hash Key First"),
                                     (b"", b""), (bytes(range(64)),bytes(range(256))))):
        expected = words(hmac.digest(key, msg, "sha256"))
        add(f"hmac_{i}", f"""
{bytevec("key", key)}
{bytevec("msg", msg)}
let expected: [u32; 8] = {expected};
if !native_crypto::hmac_sha256_verify(&key, &msg, &expected) {{ return false; }}
expected[0] = expected[0] ^ 1;
!native_crypto::hmac_sha256_verify(&key, &msg, &expected)
""".replace("let expected:", "let mut expected:"))
    salt, ikm, info = bytes(range(13)), b"\x0b"*22, bytes(range(0xf0,0xfa))
    prk = hmac.digest(salt, ikm, "sha256")
    t1 = hmac.digest(prk, info+b"\x01", "sha256")
    okm = (t1+hmac.digest(prk, t1+info+b"\x02", "sha256"))[:42]
    add("hkdf_rfc5869", f"""
{bytevec("salt", salt)}
{bytevec("ikm", ikm)}
{bytevec("info", info)}
{bytevec("expected", okm)}
match native_crypto::hkdf_sha256(&salt, &ikm, &info, 42) {{
    Some(out) => {{
        if out.len() != 42 {{ return false; }}
        let mut i: usize = 0;
        while i < 42 {{ if out[i] != expected[i] {{ return false; }} i = i + 1; }}
        true
    }}, None => false,
}}
""")
    add("hkdf_bounds", """
let empty: Vec<u8> = Vec::new();
match native_crypto::hkdf_sha256(&empty, &empty, &empty, 8161) {
    Some(_) => false, None => true,
}
""")
    key = bytes(range(32))
    payload = b"UBEL-XFER-v1\0" + struct.pack(">QQQQQ", 99, 0, 1, 7, 12)
    tag = words(hmac.digest(key, payload, "sha256"))
    add("transfer_state", f"""
{bytevec("key", key)}
let mut balances: Vec<u64> = Vec::new(); balances.push(50); balances.push(2);
let mut nonces: Vec<u64> = Vec::new(); nonces.push(7); nonces.push(0);
let tag: [u32; 8] = {tag};
if native_transactions::transfer_apply(&mut balances, &mut nonces, 0, 1, 99, 7, 13, &key, &tag) {{ return false; }}
if balances[0] != 50 || balances[1] != 2 || nonces[0] != 7 {{ return false; }}
if native_transactions::transfer_apply(&mut balances, &mut nonces, 0, 1, 100, 7, 12, &key, &tag) {{ return false; }}
if !native_transactions::transfer_apply(&mut balances, &mut nonces, 0, 1, 99, 7, 12, &key, &tag) {{ return false; }}
if native_transactions::transfer_apply(&mut balances, &mut nonces, 0, 1, 99, 7, 12, &key, &tag) {{ return false; }}
balances[0] == 38 && balances[1] == 14 && nonces[0] == 8
""")
    # Independently calculate a two-layer, multi-head decoder in Python.
    dim, heads, ff, layers = 4, 2, 5, 2
    rng = random.Random(782)
    embeddings = [rng.uniform(-1, 1) for _ in range(4*dim)]
    weights = [rng.uniform(-0.5, 0.5) for _ in range(layers*(4*dim*dim+2*dim*ff))]
    head = [rng.uniform(-1, 1) for _ in range(4*dim)]
    ids = [2, 0, 3]
    rows = [embeddings[i*dim:(i+1)*dim] for i in ids]
    block_size = 4*dim*dim+2*dim*ff
    def norm(row):
        mean = sum(row)/len(row)
        scale = math.sqrt(sum((v-mean)**2 for v in row)/len(row)+1e-5)
        return [(v-mean)/scale for v in row]
    for layer in range(layers):
        w = weights[layer*block_size:(layer+1)*block_size]
        def linear(inputs, offset, width):
            return [[sum(v*w[offset+r*len(row)+c] for c,v in enumerate(row))
                     for r in range(width)] for row in inputs]
        square = dim*dim
        q,k,v = [linear([norm(row) for row in rows], off, dim) for off in (0,square,2*square)]
        attn = []
        width = dim//heads
        for t in range(len(rows)):
            result = []
            for h in range(heads):
                start = h*width
                scores = [sum(q[t][start+c]*k[j][start+c] for c in range(width))/math.sqrt(width)
                          for j in range(t+1)]
                exp = [math.exp(s-max(scores)) for s in scores]
                result += [sum(exp[j]*v[j][start+c] for j in range(t+1))/sum(exp) for c in range(width)]
            attn.append(result)
        proj = linear(attn, 3*square, dim)
        residual = [[a+b for a,b in zip(row,p)] for row,p in zip(rows,proj)]
        up = linear([norm(row) for row in residual], 4*square, ff)
        down = linear([[max(0,z) for z in row] for row in up], 4*square+dim*ff, dim)
        rows = [[a+b for a,b in zip(row,d)] for row,d in zip(residual,down)]
    expected = [sum(rows[-1][c]*head[r*dim+c] for c in range(dim)) for r in range(4)]
    lits = lambda a: [f"{v:.12f}" for v in a]
    checks = "\n".join(f"if out[{i}] < {v-1e-8:.12f} || out[{i}] > {v+1e-8:.12f} {{ return false; }}"
                       for i,v in enumerate(expected))
    add("decoder_stack", f"""
{vec("ids", ids, "usize")}
{vec("embeddings", lits(embeddings))}
{vec("weights", lits(weights))}
{vec("head", lits(head))}
match native_inference::infer_next_logits(&ids, &embeddings, &weights, &head, 4, 2, 5, 2, 0.00001) {{
    Some(out) => {{ {checks} true }}, None => false,
}}
""")
    def sha(b):
        return hashlib.sha256(b).digest()
    def leaf(b):
        return sha(b"\0"+struct.pack(">Q",len(b))+b)
    def root_and_proof(leaves, index):
        level = list(leaves)
        proof = b""
        while len(level) > 1:
            sibling = index ^ 1
            if sibling >= len(level):
                sibling = index
            proof += level[sibling]
            if len(level) % 2:
                level.append(level[-1])
            level = [sha(b"\1"+level[i]+level[i+1]) for i in range(0,len(level),2)]
            index //= 2
        tree = level[0] if level else sha(b"\2")
        return sha(b"\3"+struct.pack(">Q",len(leaves))+tree), proof
    for count in (0, 1, 2, 3, 5, 8):
        payloads = [bytes((i, i+1, i+2)) for i in range(count)]
        leaves = list(map(leaf, payloads))
        index = max(0, count-1)
        root, proof = root_and_proof(leaves, index)
        body = bytevec("leaves", b"".join(leaves)) + "\n"
        body += f"""
let root: [u32; 8] = {words(root)};
match native_merkle::merkle_root(&leaves) {{
    Some(found) => {{ if !native_ledger::ledger_equal(&found, &root) {{ return false; }} }},
    None => {{ return false; }},
}}
"""
        if count:
            body += f"""
{bytevec("payload", payloads[index])}
let expected_leaf: [u32; 8] = {words(leaves[index])};
let actual_leaf = native_merkle::merkle_leaf(&payload);
if !native_ledger::ledger_equal(&expected_leaf, &actual_leaf) {{ return false; }}
{bytevec("expected_proof", proof)}
match native_merkle::merkle_proof(&leaves, {index}) {{
    Some(mut found) => {{
        if found.len() != expected_proof.len() {{ return false; }}
        let mut i: usize = 0;
        while i < found.len() {{ if found[i] != expected_proof[i] {{ return false; }} i = i + 1; }}
        if !native_merkle::merkle_verify(&actual_leaf, {index}, {count}, &found, &root) {{ return false; }}
        if native_merkle::merkle_verify(&actual_leaf, {index}, {count+1}, &found, &root) {{ return false; }}
        if found.len() > 0 {{
            found[0] = found[0] ^ 1;
            if native_merkle::merkle_verify(&actual_leaf, {index}, {count}, &found, &root) {{ return false; }}
        }}
    }}, None => {{ return false; }},
}}
"""
        add(f"merkle_{count}", body + "\ntrue")
    # A quantized model with zero block weights reduces to its residual and head.
    dim, ff, vocab = 4, 3, 3
    embedding_codes = [4, -4, 8, 2, -3, 6, 2, -1, 7, 1, -2, 4]
    head_codes = [1, 2, 3, 4, -4, 2, 0, 1, 2, -2, 1, 3]
    block_size = 4*dim*dim+2*dim*ff
    model = (b"UBELM8\0\1" + struct.pack(">IIIIII", dim, 2, ff, 1, vocab, 4)
             + bytes(x % 256 for x in embedding_codes + [0]*block_size + head_codes))
    expected = [sum(embedding_codes[dim+c]*head_codes[r*dim+c]/16 for c in range(dim))
                for r in range(vocab)]
    checks = " ".join(f"if out[{i}] < {v-1e-8:.10f} || out[{i}] > {v+1e-8:.10f} {{ return false; }}"
                      for i,v in enumerate(expected))
    add("model_q8", f"""
{bytevec("model", model)}
{vec("ids", [2, 1], "usize")}
match native_inference::infer_model_q8_next(&ids, &model, 0.00001) {{
    Some(out) => {{ {checks} true }}, None => false,
}}
""")
    add("model_q8_invalid", f"""
{bytevec("model", model)}
{vec("ids", [0], "usize")}
model[31] = 0;
match native_inference::infer_model_q8_next(&ids, &model, 0.00001) {{
    Some(_) => false, None => true,
}}
""")
    parent, root = bytes(range(32)), bytes(reversed(range(32)))
    header = b"UBEL-BLOCK-v1\0" + struct.pack(">QQ", 99, 12) + parent + root + struct.pack(">QQ", 12345, 678)
    digest = hashlib.sha256(header).digest()
    add("block_header", f"""
let parent: [u32; 8] = {words(parent)};
let root: [u32; 8] = {words(root)};
let expected: [u32; 8] = {words(digest)};
let actual = native_blocks::block_header_hash(99, 12, &parent, &root, 12345, 678);
if !native_ledger::ledger_equal(&actual, &expected) {{ return false; }}
let all: [u32; 8] = [4294967295; 8];
let zero: [u32; 8] = [0; 8];
if !native_blocks::block_meets_target(&actual, &expected) {{ return false; }}
if native_blocks::block_meets_target(&actual, &zero) {{ return false; }}
if !native_blocks::block_validate(99, 12, &parent, &root, 12345, 678, 12, &parent, &all) {{ return false; }}
!native_blocks::block_validate(99, 12, &parent, &root, 12345, 678, 13, &parent, &all)
""")
    vectors = json.loads((ROOT/"ubeloer_primitives/native_crypto/aead_vectors.json").read_text())
    for i, vector in enumerate(vectors):
        key, nonce, aad, plaintext, sealed = [bytes.fromhex(vector[n])
            for n in ("key", "nonce", "aad", "plaintext", "sealed")]
        add(f"aead_{i}", f"""
{bytevec("key", key)}
{bytevec("nonce", nonce)}
{bytevec("aad", aad)}
{bytevec("plaintext", plaintext)}
{bytevec("sealed", sealed)}
match native_crypto::aead_seal(&key, &nonce, &aad, &plaintext) {{
    Some(actual) => {{
        if actual.len() != sealed.len() {{ return false; }}
        let mut i: usize = 0;
        while i < sealed.len() {{ if actual[i] != sealed[i] {{ return false; }} i = i + 1; }}
    }}, None => {{ return false; }},
}}
match native_crypto::aead_open(&key, &nonce, &aad, &sealed) {{
    Some(actual) => {{
        if actual.len() != plaintext.len() {{ return false; }}
        let mut i: usize = 0;
        while i < plaintext.len() {{ if actual[i] != plaintext[i] {{ return false; }} i = i + 1; }}
    }}, None => {{ return false; }},
}}
sealed[0] = sealed[0] ^ 1;
match native_crypto::aead_open(&key, &nonce, &aad, &sealed) {{
    Some(_) => false, None => true,
}}
""")
    # Independent big-integer Poly1305 oracle, including carry and padding boundaries.
    poly_rng = random.Random(2515)
    for i, length in enumerate((0, 1, 15, 16, 17, 31, 32, 33, 64, 255, 1024)):
        key = bytes([255])*32 if i % 3 == 0 else poly_rng.randbytes(32)
        message = bytes([255])*length if i % 3 == 0 else poly_rng.randbytes(length)
        r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
        acc = 0
        for offset in range(0, len(message), 16):
            block = message[offset:offset+16]
            acc = ((acc + int.from_bytes(block + b"\x01", "little")) * r) % ((1 << 130) - 5)
        tag = ((acc + int.from_bytes(key[16:], "little")) % (1 << 128)).to_bytes(16, "little")
        add(f"poly_{i}", f"""
{bytevec("key", key)}
{bytevec("message", message)}
{bytevec("expected", tag)}
match native_crypto::poly1305_tag(&key, &message) {{
    Some(actual) => {{
        let mut i: usize = 0;
        while i < 16 {{ if actual[i] != expected[i] {{ return false; }} i = i + 1; }}
        true
    }}, None => false,
}}
""")
    rsa = json.loads((ROOT/"ubeloer_primitives/native_crypto/rsa_vectors.json").read_text())
    modulus, message, signature = [bytes.fromhex(rsa[n]) for n in ("modulus","message","signature")]
    add("rsa_valid", f"""
{bytevec("modulus", modulus)}
{bytevec("message", message)}
{bytevec("signature", signature)}
if !native_crypto::rsa2048_verify_sha256(&modulus, &signature, &message) {{ return false; }}
message[0] = message[0] ^ 1;
!native_crypto::rsa2048_verify_sha256(&modulus, &signature, &message)
""")
    for i, sig in enumerate(rsa["invalid_signatures"]):
        add(f"rsa_invalid_{i}", f"""
{bytevec("modulus", modulus)}
{bytevec("message", message)}
{bytevec("signature", bytes.fromhex(sig))}
!native_crypto::rsa2048_verify_sha256(&modulus, &signature, &message)
""")
    add("rsa_bounds", f"""
{bytevec("modulus", modulus)}
{bytevec("message", message)}
!native_crypto::rsa2048_verify_sha256(&modulus, &modulus, &message)
""")
    add("rsa_transfer", f"""
{bytevec("modulus", modulus)}
{bytevec("signature", bytes.fromhex(rsa["transfer_signature"]))}
let mut balances: Vec<u64> = Vec::new(); balances.push(50); balances.push(2);
let mut nonces: Vec<u64> = Vec::new(); nonces.push(7); nonces.push(0);
if native_transactions::transfer_apply_rsa(&mut balances, &mut nonces, 0, 1, 100, 7, 12, &modulus, &signature) {{ return false; }}
if !native_transactions::transfer_apply_rsa(&mut balances, &mut nonces, 0, 1, 99, 7, 12, &modulus, &signature) {{ return false; }}
if native_transactions::transfer_apply_rsa(&mut balances, &mut nonces, 0, 1, 99, 7, 12, &modulus, &signature) {{ return false; }}
balances[0] == 38 && balances[1] == 14 && nonces[0] == 8
""")
    names = [n for n, _ in tests]
    main = "fn main() -> i32 {\n" + "\n".join(
        f"if !{n}() {{ return {i+1}; }}" for i, n in enumerate(names)) + "\n0\n}"
    return "\n".join(s for _, s in tests) + main, names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compiler", required=True, type=Path)
    a = p.parse_args()
    source_text, names = generate()
    with tempfile.TemporaryDirectory() as tmp:
        source, binary = Path(tmp)/"probe.ub", Path(tmp)/"probe.elf"
        source.write_text(source_text)
        source.write_text(bundle(source))
        subprocess.run([str(a.compiler.resolve()), str(source), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], timeout=60)
        if result.returncode:
            name = names[result.returncode-1] if 1 <= result.returncode <= len(names) else "unknown"
            raise SystemExit(f"Failed {name}: {result.returncode}")
    print(f"Passed {len(names)} north-star capability oracle cases")


if __name__ == "__main__":
    main()
