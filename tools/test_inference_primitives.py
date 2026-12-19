#!/usr/bin/env python3
"""Check inference primitives against independent scalar Python calculations."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile

from build_native_modules import bundle
from test_native_modules import vec


def close_vector(values, tolerance=1e-8):
    return "\n".join(
        f"if out[{i}] < {v-tolerance:.12f} || out[{i}] > {v+tolerance:.12f} {{ return false; }}"
        for i, v in enumerate(values))


def generate():
    cases = []
    def add(name, body):
        cases.append((name, f"fn {name}() -> bool {{\n{body}\n}}"))

    add("exp_bounds", """
if native_inference::infer_exp_negative(-81.0) != 0.0 { return false; }
if native_inference::infer_exp_negative(0.0) != 1.0 { return false; }
""" + "\n".join(
        f"{{ let value: f64 = native_inference::infer_exp_negative({x:.3f}); "
        f"if value < {math.exp(x)-1e-10:.12f} || value > {math.exp(x)+1e-10:.12f} "
        "{ return false; } }" for x in (-20.0, -2.0, -0.125)) + "\ntrue")
    add("relu_values", f"""
{vec("x", ["-3.0", "0.0", "2.5"])}
let out = native_inference::infer_relu(&x);
out.len() == 3 && out[0] == 0.0 && out[1] == 0.0 && out[2] == 2.5
""")
    x, epsilon = [1.0, 2.0, 5.0], 0.00001
    mean = sum(x) / len(x)
    variance = sum((v-mean)**2 for v in x) / len(x)
    expected = [(v-mean) / math.sqrt(variance+epsilon) for v in x]
    add("norm_values", f"""
{vec("x", [f"{v:.1f}" for v in x])}
match native_inference::infer_layer_norm(&x, 0.00001) {{
    Some(out) => {{ if out.len() != 3 {{ return false; }}
{close_vector(expected)}
true }},
    None => false,
}}
""")
    add("norm_invalid", """
let empty: Vec<f64> = Vec::new();
let mut one: Vec<f64> = Vec::new(); one.push(1.0);
native_inference::infer_layer_norm(&empty, 0.1).is_none() &&
native_inference::infer_layer_norm(&one, 0.0).is_none()
""")
    x, w1, b1, w2, b2 = [1.0, 2.0], [1.0, -1.0, 0.5, 1.0], [0.0, 0.5], [1.0, 2.0, -1.0, 0.5], [0.0, 0.25]
    dense = lambda inp, w, b: [b[i] + sum(w[i*len(inp)+j]*v for j, v in enumerate(inp))
                               for i in range(len(b))]
    logits = dense([max(0.0, v) for v in dense(x, w1, b1)], w2, b2)
    exps = [math.exp(v-max(logits)) for v in logits]
    expected = [v/sum(exps) for v in exps]
    add("mlp_values", "\n".join(vec(name, [f"{v:.3f}" for v in values]) for name, values in
                                 (("x",x),("w1",w1),("b1",b1),("w2",w2),("b2",b2))) + f"""
match native_inference::infer_mlp(&x, &w1, &b1, &w2, &b2) {{
    Some(out) => {{ if out.len() != 2 {{ return false; }}
{close_vector(expected)}
true }},
    None => false,
}}
""")
    add("mlp_invalid", """
let empty: Vec<f64> = Vec::new();
native_inference::infer_mlp(&empty, &empty, &empty, &empty, &empty).is_none()
""")
    # Identity attention projections, zero feed-forward weights, two tokens.
    x = [1.0, 3.0, 2.0, 0.0]
    rows = []
    for t in range(2):
        row = x[t*2:t*2+2]
        mean = sum(row)/2
        scale = math.sqrt(sum((v-mean)**2 for v in row)/2+epsilon)
        rows.append([(v-mean)/scale for v in row])
    expected = []
    for t in range(2):
        scores = [sum(a*b for a,b in zip(rows[t], rows[j]))/math.sqrt(2) for j in range(t+1)]
        exp = [math.exp(v-max(scores)) for v in scores]
        expected.extend(x[2*t+c] + sum(exp[j]*rows[j][c] for j in range(t+1))/sum(exp)
                        for c in range(2))
    weights = [1.0, 0.0, 0.0, 1.0]*4 + [0.0]*8
    add("block_values", f"""
{vec("x", [f"{v:.1f}" for v in x])}
{vec("weights", [f"{v:.1f}" for v in weights])}
match native_inference::infer_multihead_block(&x, &weights, 2, 1, 2, 0.00001) {{
    Some(out) => {{ if out.len() != 4 {{ return false; }}
{close_vector(expected)}
true }},
    None => false,
}}
""")
    add("block_invalid", """
let mut x: Vec<f64> = Vec::new(); x.push(1.0);
let empty: Vec<f64> = Vec::new();
native_inference::infer_multihead_block(&x, &empty, 2, 1, 2, 0.00001).is_none() &&
native_inference::infer_multihead_block(&x, &empty, 2, 0, 2, 0.00001).is_none()
""")
    names = [name for name, _ in cases]
    main = "fn main() -> i32 {\n" + "\n".join(
        f"if !{name}() {{ return {i+1}; }}" for i, name in enumerate(names)) + "\n0\n}"
    return "\n".join(source for _, source in cases) + "\n" + main, names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", type=Path, required=True)
    args = p.parse_args()
    source, names = generate()
    with tempfile.TemporaryDirectory() as tmp:
        path, binary = Path(tmp)/"probe.ub", Path(tmp)/"probe.elf"
        path.write_text(source)
        path.write_text(bundle(path))
        subprocess.run([str(args.compiler.resolve()), str(path), str(binary)], check=True, timeout=120)
        binary.chmod(0o700)
        result = subprocess.run([str(binary)], timeout=30)
        if result.returncode:
            name = names[result.returncode-1] if 1 <= result.returncode <= len(names) else "unknown"
            raise SystemExit(f"Failed {name}: {result.returncode}")
    print(f"Passed {len(names)} inference primitive cases")


if __name__ == "__main__":
    main()
