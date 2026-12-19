#!/usr/bin/env python3
"""Inventory candidate language-feature coverage in the self-host corpus.

Patterns are lexical discovery aids. A match does not prove semantic coverage.
"""
import argparse
import json
from pathlib import Path
import re
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "ubeloer_primitives/self_compiler/bootstrap/tests/selfhost_corpus"

# Feature, Rust-like pattern, Sigil pattern. An empty pattern means no mapping
# has been defined for that surface. Shared library methods use the same regex.
FEATURES = {
    "line comments": (r"//", r"//"),
    "integer literals": (r"\b\d+(?:i|u)(?:8|16|32|64|128|size)\b", r"\b\d+\b"),
    "floating literals": (r"\b\d+\.\d+", r"\b\d+\.\d+"),
    "boolean literals": (r"\b(?:true|false)\b", r"\b(?:true|false)\b"),
    "character literals": (r"'[^'\n]'", r"'[^'\n]'"),
    "byte literals": (r"\bb'[^'\n]+'", r"\bb'[^'\n]+'"),
    "string literals": (r'"', r'"'),
    "integer arithmetic": (r"\w\s*[+*/%\-]\s*\w", r"\((?:add|sub|mul|div|rem)\b"),
    "bitwise": (r"\w\s*[&|^]\s*\w", r"\((?:bitand|bitor|bitxor)\b"),
    "shifts": (r"<<|>>", r"\((?:shl|shr)\b"),
    "comparisons": (r"==|!=|<=|>=|(?<![<\-])<(?![<=])", r"\((?:eq|ne|lt|le|gt|ge)\b"),
    "short circuit": (r"&&|\|\|", r"\((?:and|or)\b"),
    "casts": (r"\bas\s+(?:[iu]\d+|[iu]size|f\d+)", r"\(cast\b"),
    "compound assignment": (r"(?:\+|-|\*|/|%|<<|>>|&|\||\^)=", r"!(?:add|sub|mul|div|rem|bitand|bitor|bitxor)_set\b"),
    "indexing": (r"\w\s*\[", r"\(index\b"),
    "ranges": (r"\d+\s*\.\.=|\w\s*\.\.", r"\((?:range|range_inclusive)\b"),
    "if else": (r"\bif\b[\s\S]*?\belse\b", r"\{else\}"),
    "while": (r"\bwhile\b", r"!kind\s*:\s*while\b"),
    "loop": (r"\bloop\s*\{", r"!kind\s*:\s*loop\b"),
    "break": (r"\bbreak\b", r"!break\b"),
    "continue": (r"\bcontinue\b", r"!continue\b"),
    "for": (r"\bfor\s+\w+\s+in\b", r"!kind\s*:\s*for\b"),
    "match": (r"\bmatch\b", r"!kind\s*:\s*match\b"),
    "if let": (r"\bif\s+let\b", r"!kind\s*:\s*iflet\b"),
    "while let": (r"\bwhile\s+let\b", r"!kind\s*:\s*whilelet\b"),
    "function": (r"\bfn\s+\w+\s*\(", r"\{fn:\s*\w+"),
    "return": (r"\breturn\b", r"!return\s*:"),
    "struct": (r"\bstruct\s+\w+", r"\{struct:\s*\w+"),
    "methods impl": (r"\bimpl(?:\s|<)", r"\{impl:"),
    "enum": (r"\benum\s+\w+", r"\{enum:"),
    "tuple": (r"\(\s*i\d+\s*,", r"\(tuple\b"),
    "fixed array": (r"\[\s*(?:i\d+|u\d+|f\d+)\s*;\s*\d+", r"\[\s*(?:i\d+|u\d+|f\d+)\s*;\s*\d+"),
    "references": (r"&(?:mut\s+)?\w+", r"\(ref(?:mut)?\b|::\s*&"),
    "mutable references": (r"&mut\s+\w+", r"&mut\s+|\(refmut\b"),
    "generics": (r"\bfn\s+\w+\s*<", r"\{fn:\s*\w+\s*<"),
    "traits": (r"\btrait\s+\w+", r"\{trait:"),
    "dynamic dispatch": (r"\bdyn\s+\w+", r"\bdyn\s+\w+"),
    "closures": (r"\|[^|\n]*\|\s*\w", r"\{closure:|\(closure\b"),
    "function pointers": (r"\bfn\s*\([^)]*\)\s*->", r"\bfn\s*\([^)]*\)\s*->"),
    "option": (r"\b(?:Option|Some|None)\b", r"\b(?:Option|Some|None)\b"),
    "result": (r"\b(?:Result|Ok|Err)\b", r"\b(?:Result|Ok|Err)\b"),
    "try operator": (r"\?", r"\?"),
    "printing": (r"\b(?:println|print|eprintln)!\s*\(", r"\(mac\s+(?:println|print|eprintln)\b"),
    "vectors": (r"\bVec\s*::\s*(?:new|with_capacity)|\.push\(", r"\bVec::new|\(call\s+\w+\s+push"),
    "strings": (r"\bString\s*::|\.push_str\(", r"\bString::|\(call\s+\w+\s+push_str"),
    "hash map": (r"\bHashMap\b", r"\bHashMap\b"),
    "hash set": (r"\bHashSet\b", r"\bHashSet\b"),
    "iterators": (r"\.(?:iter|into_iter|map|filter|fold)\(", r"\(call\s+\w+\s+(?:iter|into_iter|map|filter|fold)\b"),
    "box": (r"\bBox\s*(?:::|<)", r"\bBox::|\bBox<"),
    "floating math": (r"\.(?:sqrt|exp|ln|sin|cos|abs)\(", r"\(call\s+\w+\s+(?:sqrt|exp|ln|sin|cos|abs)\b"),
    "threads": (r"\b(?:thread|Thread)::|\bthread_spawn\b", r"\b(?:thread|Thread)::|\bthread_spawn\b"),
    "atomics": (r"\bAtomic\w*|\b(?:__ubeloer_)?atomic_\w+", r"\bAtomic\w*|\b(?:__ubeloer_)?atomic_\w+"),
    "file I/O": (r"\b(?:File|fs)::|\b(?:open|read_to_string)\(", r"\b(?:File|fs)::|\b(?:open|read_to_string)\b"),
    "sockets": (r"\b(?:TcpStream|TcpListener|UdpSocket|ub_net_\w+)\b", r"\b(?:TcpStream|TcpListener|UdpSocket|ub_net_\w+)\b"),
    "unsafe": (r"\bunsafe\s*\{", r"\bunsafe\b|\{unsafe:"),
    "raw memory": (r"\b(?:__ubeloer_volatile_\w+|\w+\s+as\s+\*(?:mut|const))\b", r"__ubeloer_volatile_\w+"),
    "modules": (r"\bmod\s+\w+", r"\{mod:\s*\w+"),
    "extern": (r"\bextern\b", r"\{extern:"),
    "assertions": (r"\b(?:assert|assert_eq|assert_ne)!\s*\(", r"\(mac\s+(?:assert|assert_eq|assert_ne)\b"),
    "simd intrinsics": (r"\b(?:__ubeloer_)?(?:vadd\w*|vsub\w*|vmul\w*|simd_\w+)\b", r"\b(?:__ubeloer_)?(?:vadd\w*|vsub\w*|vmul\w*|simd_\w+)\b"),
}

# More specific library and machine surfaces. These are discovery patterns,
# including shared spellings, and should be reviewed alongside their examples.
FEATURES.update({
    "signed widths": (r"\bi(?:8|16|32|64|128|size)\b", r"\bi(?:8|16|32|64|128|size)\b"),
    "unsigned widths": (r"\bu(?:8|16|32|64|128|size)\b", r"\bu(?:8|16|32|64|128|size)\b"),
    "wide integers": (r"\b[ui](?:128|256|512)\b", r"\b[ui](?:128|256|512)\b"),
    "float widths": (r"\bf(?:32|64)\b", r"\bf(?:32|64)\b"),
    "wrapping arithmetic": (r"\.wrapping_(?:add|sub|mul)\(", r"\bwrapping_(?:add|sub|mul)\b"),
    "checked arithmetic": (r"\.checked_(?:add|sub|mul|div)\(", r"\bchecked_(?:add|sub|mul|div)\b"),
    "saturating arithmetic": (r"\.saturating_(?:add|sub|mul)\(", r"\bsaturating_(?:add|sub|mul)\b"),
    "labeled loops": (r"'[A-Za-z_]\w*:\s*(?:loop|while|for)\b", r"!label\s*:"),
    "match guards": (r"\bif\s+[^{}\n]+=>", r"!guard\s*:"),
    "or patterns": (r"\b\w+\s*\|\s*\w+\s*=>", r"\bOr\("),
    "destructuring": (r"\blet\s+(?:\(|\w+\s*\{)", r"!pat\s*:"),
    "associated types": (r"\btype\s+\w+\s*;", r"\{type:"),
    "trait bounds": (r"\b\w+\s*:\s*\w+\s*\+", r"\{bounds\}"),
    "where clauses": (r"\bwhere\s+\w+", r"\{where\}"),
    "explicit lifetimes (undocumented)": (r"&'\w+|<'\w+", r"@lifetime\b|&'\w+"),
    "array repetition": (r"\[[^\]\n]+;\s*\d+\]", r"\(repeat\b"),
    "tuple field access": (r"\.\d+\b", r"\(field\s+[^)]*\s+\d+\)"),
    "method calls": (r"\.\w+\(", r"\(call\s+"),
    "vec indexing": (r"\w+\[\w+\]", r"\(index\s+"),
    "vec pop": (r"\.pop\(", r"\bpop\b"),
    "vec resize": (r"\.(?:resize|reserve|truncate|clear)\(", r"\b(?:resize|reserve|truncate|clear)\b"),
    "string slicing": (r"\[[^\]\n]*\.\.[^\]\n]*\]", r"\(slice\b"),
    "string bytes": (r"\.(?:as_bytes|into_bytes)\(", r"\b(?:as_bytes|into_bytes)\b"),
    "string search": (r"\.(?:find|contains|starts_with|ends_with|replace|split)\(", r"\b(?:find|contains|starts_with|ends_with|replace|split)\b"),
    "map insertion": (r"\.insert\(", r"\binsert\b"),
    "map lookup": (r"\.(?:get|get_mut|contains_key)\(", r"\b(?:get|get_mut|contains_key)\b"),
    "iterator map": (r"\.map\(", r"\bmap\b"),
    "iterator filter": (r"\.filter\(", r"\bfilter\b"),
    "iterator fold": (r"\.(?:fold|reduce)\(", r"\b(?:fold|reduce)\b"),
    "option helpers": (r"\.(?:unwrap|unwrap_or|is_some|is_none|and_then)\(", r"\b(?:unwrap|unwrap_or|is_some|is_none|and_then)\b"),
    "result helpers": (r"\.(?:is_ok|is_err|unwrap_err|map_err)\(", r"\b(?:is_ok|is_err|unwrap_err|map_err)\b"),
    "formatted debug": (r"\{:\?\}", r"\{:\?\}"),
    "file helpers": (r"\b(?:read_to_string|write_all|read_exact)\b", r"\b(?:read_to_string|write_all|read_exact)\b"),
    "network TCP": (r"\b(?:TcpStream|TcpListener)\b", r"\b(?:TcpStream|TcpListener)\b"),
    "network UDP": (r"\bUdpSocket\b", r"\bUdpSocket\b"),
    "system calls": (r"\b__ubeloer_syscall\d+\b", r"\b__ubeloer_syscall\d+\b"),
    "thread spawn": (r"\b(?:std::)?thread::spawn\b", r"\bthread::spawn\b"),
    "thread join": (r"\b(?:std::)?thread::join\b", r"\bthread::join\b"),
    "atomic fetch-add": (r"\b__ubeloer_atomic_fadd\b", r"\b__ubeloer_atomic_fadd\b"),
    "packed f64 SIMD": (r"\b__ubeloer_v(?:add|sub|mul|div)pd\b", r"\b__ubeloer_v(?:add|sub|mul|div)pd\b"),
    "packed integer SIMD": (r"\b__ubeloer_vp\w+\b", r"\b__ubeloer_vp\w+\b"),
    "foreign declarations": (r'extern\s+"[^"]*"\s*\{', r"\{extern:"),
})

def code_only(source):
    # Preserve comment markers only for the dedicated comment feature.
    return re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*',
                  lambda m: '""' if m.group().startswith('"') else " ", source)

def audit():
    manifest = [line.split("\t") for line in (CORPUS / "manifest.tsv").read_text().splitlines() if line]
    tags = [line.split("\t") for line in (CORPUS / "manifest_tagged.tsv").read_text().splitlines() if line][1:]
    sources = {name: (CORPUS / "progs" / (name + ".ub")).read_text() for name, _ in manifest}
    stripped = {name: code_only(s) for name, s in sources.items()}
    results = {}
    for feature, patterns in FEATURES.items():
        forms = {}
        for form, pattern in zip(("rust_like", "sigil"), patterns):
            if not pattern:
                forms[form] = {"candidates": 0, "examples": []}
                continue
            haystack = sources if feature in ("line comments", "string literals", "formatted debug") else stripped
            hits = sorted(name for name, source in haystack.items() if re.search(pattern, source))
            forms[form] = {"candidates": len(hits), "examples": hits[:8]}
        results[feature] = forms
    stdout = sum((CORPUS / "progs" / (name + ".out")).exists() for name in sources)
    return {"programs": len(sources), "stdout_sidecars": stdout,
            "exit_only": len(sources)-stdout,
            "reject_programs": len(list((CORPUS / "reject").glob("*.ub"))),
            "families": dict(Counter(r[2] for r in tags)),
            "features": results,
            "warning": "Lexical candidates only. Shared syntax, comments and names can produce false positives. Counts do not establish behavior, parity, or rejection coverage."}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path)
    p.add_argument("--markdown", type=Path)
    a = p.parse_args()
    report = audit()
    if a.json:
        a.json.write_text(json.dumps(report, indent=2)+"\n")
    lines = ["# Language corpus coverage inventory", "",
             f"Programs {report['programs']}. Stdout sidecars {report['stdout_sidecars']}. "
             f"Exit-only {report['exit_only']}. Reject programs {report['reject_programs']}.",
             "", report["warning"], "",
             "| Capability | Rust-like candidates | Sigil candidates |",
             "|---|---:|---:|"]
    for name, forms in report["features"].items():
        lines.append(f"| {name} | {forms['rust_like']['candidates']} | {forms['sigil']['candidates']} |")
    rendered = "\n".join(lines)+"\n"
    if a.markdown:
        a.markdown.write_text(rendered)
    print(rendered, end="")

if __name__ == "__main__":
    main()
