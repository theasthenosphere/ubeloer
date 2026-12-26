#!/usr/bin/env python3
"""Compile native cache and block-transition tests against independent oracles."""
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


def state_root(chain_id, balances, nonces):
    body = b"UBEL-STATE-v1\0" + struct.pack(">QQ", chain_id, len(balances))
    body += b"".join(struct.pack(">QQ", b, n) for b, n in zip(balances, nonces))
    return hashlib.sha256(body).digest()


def close(var, expected, tol=1e-6):
    return "\n".join(
        f"if {var}[{i}] < {v - tol:.12f} || {var}[{i}] > {v + tol:.12f} {{ return false; }}"
        for i, v in enumerate(expected)
    )


def bvec(name, data):
    return f"let mut {name}: Vec<u8> = Vec::new();\n" + "\n".join(f"{name}.push({b}u8);" for b in data)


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
    # Llama-2 external format, RoPE, RMSNorm, SwiGLU, BPE, GQA KV-cache, and top-p sampling
    rms_x = [1.0, -2.0, 3.0, 0.5]
    rms_w = [1.0, 0.5, 1.5, 2.0]
    rms_inv = 1.0 / math.sqrt(sum(v*v for v in rms_x)/len(rms_x) + 1e-5)
    rms_exp = [rms_w[i] * rms_inv * rms_x[i] for i in range(4)]
    silu_exp = 0.5 / (1.0 + math.exp(-0.5))
    q_in = [1.0, 2.0, 3.0, 4.0]
    k_in = [0.5, -0.5]
    fcr0, fci0 = math.cos(2.0), math.sin(2.0)
    q0_exp = q_in[0]*fcr0 - q_in[1]*fci0
    q1_exp = q_in[0]*fci0 + q_in[1]*fcr0
    k0_exp = k_in[0]*fcr0 - k_in[1]*fci0
    k1_exp = k_in[0]*fci0 + k_in[1]*fcr0
    cases.append(("llama2_primitives_and_f32", f"""
let f1: f64 = native_inference::infer_f32_bits_to_f64(1065353216u32);
let fn05: f64 = native_inference::infer_f32_bits_to_f64(3204448256u32);
let fsub: f64 = native_inference::infer_f32_bits_to_f64(1u32);
if f1 != 1.0 || fn05 != -0.5 || fsub <= 0.0 || fsub > 1e-44 {{ return false; }}
let s0: f64 = native_inference::infer_silu(0.5);
if s0 < {silu_exp-1e-9:.12f} || s0 > {silu_exp+1e-9:.12f} {{ return false; }}
if native_inference::infer_silu(-81.0) != 0.0 {{ return false; }}
{vec("rx", ["1.0", "-2.0", "3.0", "0.5"])}
{vec("rw", ["1.0", "0.5", "1.5", "2.0"])}
match native_inference::infer_rmsnorm(&rx, &rw, 0, 0.00001) {{
    Some(out) => {{
        if out.len() != 4 {{ return false; }}
        {close("out", rms_exp, 1e-9)}
    }},
    None => {{ return false; }},
}}
if native_inference::infer_rmsnorm(&rx, &rw, 0, 0.0).is_some() {{ return false; }}
{vec("qv", ["1.0", "2.0", "3.0", "4.0"])}
{vec("kv", ["0.5", "-0.5"])}
if !native_inference::infer_rope_apply(&mut qv, &mut kv, 4, 2, 2, 2) {{ return false; }}
if qv[0] < {q0_exp-1e-9:.12f} || qv[0] > {q0_exp+1e-9:.12f} {{ return false; }}
if qv[1] < {q1_exp-1e-9:.12f} || qv[1] > {q1_exp+1e-9:.12f} {{ return false; }}
if kv[0] < {k0_exp-1e-9:.12f} || kv[0] > {k0_exp+1e-9:.12f} {{ return false; }}
if kv[1] < {k1_exp-1e-9:.12f} || kv[1] > {k1_exp+1e-9:.12f} {{ return false; }}
if native_inference::infer_rope_apply(&mut qv, &mut kv, 4, 2, 3, 2) {{ return false; }}
{vec("logits", ["0.1", "2.5", "-1.0", "0.4"])}
let mut rng: u64 = 1337u64;
match native_inference::infer_sample_top_p(&logits, 0.0, 0.9, &mut rng) {{
    Some(t) => {{ if t != 1 {{ return false; }} }},
    None => {{ return false; }},
}}
match native_inference::infer_sample_top_p(&logits, 0.8, 0.9, &mut rng) {{
    Some(t) => t < 4,
    None => false,
}}
"""))
    # Build a small deterministic llama2.c binary checkpoint + tokenizer.bin for oracle tests
    l_dim, l_hid, l_lay, l_h, l_kvh, l_seq = 4, 8, 1, 2, 1, 6
    l_kvdim = (l_dim * l_kvh) // l_h
    l_pieces = [
        (0.0, b"<unk>"), (0.0, b"<s>"), (0.0, b"</s>"),
        (-1.0, b"h"), (-1.0, b"i"), (5.0, b"hi"),
    ]
    l_vocab = len(l_pieces)
    l_tok_blob = bytearray(struct.pack("<i", 5))
    for sc, b in l_pieces:
        l_tok_blob += struct.pack("<fi", sc, len(b)) + b
    l_base_n = (
        l_vocab * l_dim + l_lay * l_dim + l_lay * l_dim * l_dim
        + 2 * l_lay * l_dim * l_kvdim + l_lay * l_dim * l_dim
        + l_lay * l_dim + 2 * l_lay * l_dim * l_hid + l_lay * l_hid * l_dim + l_dim
    )
    l_w = [struct.unpack("<f", struct.pack("<f", (((i * 17 + 3) % 19) - 9) * 0.05))[0] for i in range(l_base_n)]
    l_model_blob = bytearray(struct.pack("<7i", l_dim, l_hid, l_lay, l_h, l_kvh, l_vocab, l_seq))
    for val in l_w:
        l_model_blob += struct.pack("<f", val)
    # Python oracle forward at token=1, pos=0
    l_off_rms_att = l_vocab * l_dim
    l_off_wq = l_off_rms_att + l_dim
    l_off_wk = l_off_wq + l_dim * l_dim
    l_off_wv = l_off_wk + l_dim * l_kvdim
    l_off_wo = l_off_wv + l_dim * l_kvdim
    l_off_rms_ffn = l_off_wo + l_dim * l_dim
    l_off_w1 = l_off_rms_ffn + l_dim
    l_off_w2 = l_off_w1 + l_dim * l_hid
    l_off_w3 = l_off_w2 + l_hid * l_dim
    l_off_rms_fin = l_off_w3 + l_dim * l_hid
    def _l_rms(xv, off):
        inv = 1.0 / math.sqrt(sum(v*v for v in xv)/len(xv) + 1e-5)
        return [l_w[off+i] * (inv * xv[i]) for i in range(len(xv))]
    def _l_mm(xv, off, n, d):
        return [sum(l_w[off+i*n+j]*xv[j] for j in range(n)) for i in range(d)]
    lx = l_w[l_dim:2*l_dim]
    lxb = _l_rms(lx, l_off_rms_att)
    lv = _l_mm(lxb, l_off_wv, l_dim, l_kvdim)
    # At pos=0, softmax([score]) = [1.0], so both GQA heads output lv[0..2]
    latt = lv + lv
    lxb2 = _l_mm(latt, l_off_wo, l_dim, l_dim)
    lx = [lx[i] + lxb2[i] for i in range(l_dim)]
    lxf = _l_rms(lx, l_off_rms_ffn)
    lhb = _l_mm(lxf, l_off_w1, l_dim, l_hid)
    lhb2 = _l_mm(lxf, l_off_w3, l_dim, l_hid)
    lhb = [(lhb[i]/(1.0+math.exp(-lhb[i]))) * lhb2[i] for i in range(l_hid)]
    lffn = _l_mm(lhb, l_off_w2, l_hid, l_dim)
    lx = [lx[i] + lffn[i] for i in range(l_dim)]
    l_logits_exp = _l_mm(_l_rms(lx, l_off_rms_fin), 0, l_dim, l_vocab)
    cases.append(("llama2_config_weights_bpe_forward_generate", f"""
{bvec("mblob", l_model_blob)}
{bvec("tblob", l_tok_blob)}
let cfg = match native_inference::infer_llama2_parse_config(&mblob) {{
    Some(c) => c, None => {{ return false; }},
}};
if cfg.len() != 8 || cfg[0] != 4 || cfg[4] != 1 || cfg[5] != 6 || cfg[7] != 1 {{ return false; }}
let weights = match native_inference::infer_llama2_load_weights(&mblob, &cfg) {{
    Some(w) => w, None => {{ return false; }},
}};
// Adversarial: NaN weight must be rejected
let mut bad_blob: Vec<u8> = Vec::new();
let mut bi: usize = 0;
while bi < mblob.len() {{ bad_blob.push(mblob[bi]); bi = bi + 1; }}
bad_blob[28] = 0u8; bad_blob[29] = 0u8; bad_blob[30] = 192u8; bad_blob[31] = 127u8;
if native_inference::infer_llama2_load_weights(&bad_blob, &cfg).is_some() {{ return false; }}
let mut vocab: Vec<String> = Vec::new();
let mut scores: Vec<f64> = Vec::new();
if !native_inference::infer_bpe_load(&tblob, 6, &mut vocab, &mut scores) {{ return false; }}
let enc = native_inference::infer_bpe_encode("hi", &vocab, &scores, true);
if enc.len() != 2 || enc[0] != 1 || enc[1] != 5 {{ return false; }}
let mut kc: Vec<f64> = Vec::new();
let mut vc: Vec<f64> = Vec::new();
let mut ki: usize = 0;
while ki < 12 {{ kc.push(0.0); vc.push(0.0); ki = ki + 1; }}
match native_inference::infer_llama2_forward(1, 0, &cfg, &weights, &mut kc, &mut vc) {{
    Some(out) => {{
        if out.len() != 6 {{ return false; }}
        {close("out", l_logits_exp, 1e-6)}
    }},
    None => {{ return false; }},
}}
match native_inference::infer_llama2_generate(&mblob, &tblob, "hi", 4, 0.0, 0.9, 1337u64) {{
    Some(txt) => txt.len() >= 2 && &txt[0..2] == "hi",
    None => false,
}}
"""))
    # Llama2 BPE dummy prefix, raw UTF-8 vocab fidelity (2/3/4-byte + malformed), and <0xHH> byte-fallback decode
    utf8_pieces = [
        (0.0, b"<unk>"),
        (0.0, b"<s>"),
        (0.0, b"</s>"),
        (-1.0, b" "),
        (-1.0, b"O"),
        (-1.0, b"n"),
        (-1.0, b"c"),
        (-1.0, b"e"),
        (-0.5, b" O"),
        (-0.4, b" On"),
        (-0.3, b" Onc"),
        (-0.2, b" Once"),
        (-1.0, b"\xc3\xa9"),              # 2-byte UTF-8: U+00E9 'é'
        (-1.0, b"\xe2\x80\x9c"),          # 3-byte UTF-8: U+201C '“' (exact tok512.bin case)
        (-1.0, b"\xf0\x9f\x98\x80"),      # 4-byte UTF-8: U+1F600 '😀'
        (-1.0, b"<0x0A>"),                # byte-fallback newline
        (-1.0, b"<0xE2>"),                # byte-fallback UTF-8 byte 0
        (-1.0, b"<0x80>"),                # byte-fallback UTF-8 byte 1
        (-1.0, b"<0x9C>"),                # byte-fallback UTF-8 byte 2
        (-1.0, b"A\xffB"),                # malformed UTF-8 -> A + U+FFFD (EF BF BD) + B
    ]
    u_tok_blob = bytearray(struct.pack("<i", 8))
    for sc, pc in utf8_pieces:
        u_tok_blob.extend(struct.pack("<fi", sc, len(pc)))
        u_tok_blob.extend(pc)
    cases.append(("llama2_bpe_utf8_prefix_and_byte_fallback", f"""
{bvec("utblob", u_tok_blob)}
let mut vocab: Vec<String> = Vec::new();
let mut scores: Vec<f64> = Vec::new();
if !native_inference::infer_bpe_load(&utblob, 20, &mut vocab, &mut scores) {{ return false; }}
// 1. Dummy prefix: empty -> [1], nonempty "Once" -> [1, 11] (" Once"), leading space " Once" -> [1, 3, 11]
let e_empty = native_inference::infer_bpe_encode("", &vocab, &scores, true);
if e_empty.len() != 1 || e_empty[0] != 1 {{ return false; }}
let e_once = native_inference::infer_bpe_encode("Once", &vocab, &scores, true);
if e_once.len() != 2 || e_once[0] != 1 || e_once[1] != 11 {{ return false; }}
let e_lead = native_inference::infer_bpe_encode(" Once", &vocab, &scores, true);
if e_lead.len() != 3 || e_lead[0] != 1 || e_lead[1] != 3 || e_lead[2] != 11 {{ return false; }}
// 2. BOS leading-space strip on decode: prev=1 strips single space, prev!=1 preserves it
let d_bos = native_inference::infer_bpe_decode_piece(&vocab, 1, 11);
if d_bos.len() != 4 || d_bos[0] != 79u8 || d_bos[1] != 110u8 || d_bos[2] != 99u8 || d_bos[3] != 101u8 {{ return false; }}
let d_mid = native_inference::infer_bpe_decode_piece(&vocab, 4, 11);
if d_mid.len() != 5 || d_mid[0] != 32u8 || d_mid[1] != 79u8 {{ return false; }}
// 3. Raw UTF-8 vocab fidelity: 2-byte, 3-byte (tok512.bin), 4-byte, and malformed -> U+FFFD
let b2 = vocab[12].as_bytes();
if b2.len() != 2 || b2[0] != 195u8 || b2[1] != 169u8 {{ return false; }}
let b3 = vocab[13].as_bytes();
if b3.len() != 3 || b3[0] != 226u8 || b3[1] != 128u8 || b3[2] != 156u8 {{ return false; }}
let b4 = vocab[14].as_bytes();
if b4.len() != 4 || b4[0] != 240u8 || b4[1] != 159u8 || b4[2] != 152u8 || b4[3] != 128u8 {{ return false; }}
let bm = vocab[19].as_bytes();
if bm.len() != 5 || bm[0] != 65u8 || bm[1] != 239u8 || bm[2] != 191u8 || bm[3] != 189u8 || bm[4] != 66u8 {{ return false; }}
// 4. <0xHH> byte-fallback decoding
let bf_nl = native_inference::infer_bpe_decode_piece(&vocab, 4, 15);
if bf_nl.len() != 1 || bf_nl[0] != 10u8 {{ return false; }}
let bf0 = native_inference::infer_bpe_decode_piece(&vocab, 4, 16);
let bf1 = native_inference::infer_bpe_decode_piece(&vocab, 16, 17);
let bf2 = native_inference::infer_bpe_decode_piece(&vocab, 17, 18);
bf0.len() == 1 && bf0[0] == 226u8 && bf1.len() == 1 && bf1[0] == 128u8 && bf2.len() == 1 && bf2[0] == 156u8
"""))
    # FIPS 180-4 SHA-512 + RFC 8032 Ed25519 + Ed25519-authenticated transfer & block transition
    sha512_abc = hashlib.sha512(b"abc").digest()
    rfc_seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    rfc_pk1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    rfc_sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    rfc_seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    rfc_pk2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
    rfc_sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    ed_root1 = state_root(77, [75, 25], [1, 0])
    cases.append(("ed25519_rfc8032_and_chain_block", f"""
{bvec("abc", b"abc")}
{bvec("exp_sha512", sha512_abc)}
let got_sha512: Vec<u8> = native_crypto::sha512(&abc);
if got_sha512.len() != 64 {{ return false; }}
let mut si: usize = 0;
while si < 64 {{ if got_sha512[si] != exp_sha512[si] {{ return false; }} si = si + 1; }}
{bvec("seed1", rfc_seed1)}
{bvec("exp_pk1", rfc_pk1)}
{bvec("exp_sig1", rfc_sig1)}
let pk1: Vec<u8> = match native_crypto::ed25519_public_key(&seed1) {{ Some(v) => v, None => {{ return false; }} }};
let empty: Vec<u8> = Vec::new();
let sig1: Vec<u8> = match native_crypto::ed25519_sign(&seed1, &empty) {{ Some(v) => v, None => {{ return false; }} }};
let mut i: usize = 0;
while i < 32 {{ if pk1[i] != exp_pk1[i] {{ return false; }} i = i + 1; }}
i = 0;
while i < 64 {{ if sig1[i] != exp_sig1[i] {{ return false; }} i = i + 1; }}
if !native_crypto::ed25519_verify(&pk1, &empty, &sig1) {{ return false; }}
{bvec("seed2", rfc_seed2)}
{bvec("exp_pk2", rfc_pk2)}
{bvec("exp_sig2", rfc_sig2)}
{bvec("msg2", b"r")}
let pk2: Vec<u8> = match native_crypto::ed25519_public_key(&seed2) {{ Some(v) => v, None => {{ return false; }} }};
let sig2: Vec<u8> = match native_crypto::ed25519_sign(&seed2, &msg2) {{ Some(v) => v, None => {{ return false; }} }};
i = 0;
while i < 32 {{ if pk2[i] != exp_pk2[i] {{ return false; }} i = i + 1; }}
i = 0;
while i < 64 {{ if sig2[i] != exp_sig2[i] {{ return false; }} i = i + 1; }}
if !native_crypto::ed25519_verify(&pk2, &msg2, &sig2) {{ return false; }}
// Transfer and atomic block transition authenticated by Ed25519
let mut b_t: Vec<u64> = Vec::new(); b_t.push(100u64); b_t.push(0u64);
let mut n_t: Vec<u64> = Vec::new(); n_t.push(0u64); n_t.push(0u64);
let xp = native_transactions::transfer_payload(0, 1, 77u64, 0u64, 25u64);
let xsig: Vec<u8> = match native_crypto::ed25519_sign(&seed1, &xp) {{ Some(v) => v, None => {{ return false; }} }};
if !native_transactions::transfer_apply_ed25519(&mut b_t, &mut n_t, 0, 1, 77u64, 0u64, 25u64, &pk1, &xsig) {{ return false; }}
if b_t[0] != 75 || b_t[1] != 25 || n_t[0] != 1 {{ return false; }}
let mut b_c: Vec<u64> = Vec::new(); b_c.push(100u64); b_c.push(0u64);
let mut n_c: Vec<u64> = Vec::new(); n_c.push(0u64); n_c.push(0u64);
let prev_h: [u32; 8] = [0u32; 8];
let target: [u32; 8] = [4294967295u32; 8];
let root: [u32; 8] = {words(ed_root1)};
match native_chain::chain_apply_block_ed25519(&mut b_c, &mut n_c, 77u64, 0u64, 100u64, &prev_h,
        1u64, 101u64, &root, 0u64, &target, 0, 1, 0u64, 25u64, &pk1, &xsig) {{
    Some(_) => b_c[0] == 75 && b_c[1] == 25 && n_c[0] == 1,
    None => false,
}}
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
