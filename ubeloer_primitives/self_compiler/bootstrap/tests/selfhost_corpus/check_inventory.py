#!/usr/bin/env python3
"""Check positive, stdout and rejection corpus inventories."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess


FAMILIES = frozenset({
    'casts',
    'closures',
    'collections',
    'control-flow',
    'errors',
    'ffi',
    'floats',
    'format',
    'generics',
    'integers',
    'io-modules',
    'iterators',
    'memory',
    'misc',
    'patterns-match',
    'real-program',
    'security',
    'self-host-vm',
    'strings',
    'threads',
    'types-traits',
})
KINDS = frozenset({
    'boundary',
    'control-pair',
    'control-twin',
    'decouple-invariant',
    'feature',
    'paired-control',
    'real-program',
    'regression-twin',
    'security-repro',
    'self-host',
    'semantic',
    'tri-representational',
    'tri-representational-twin',
})


def read_rows(path, columns, header=False):
    rows = {}
    lines = path.read_text().splitlines()
    if header:
        if not lines or lines[0].split("\t") != ["name", "oracle", "family", "kind", "stdout", "subject"]:
            raise ValueError(f"{path.name}: unexpected header")
        lines = lines[1:]
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != columns or not fields[0] or fields[0] in rows:
            raise ValueError(f"{path.name}: malformed or duplicate row {line!r}")
        rows[fields[0]] = fields
    return rows


def check(root):
    manifest = read_rows(root / "manifest.tsv", 2)
    tags = read_rows(root / "manifest_tagged.tsv", 6, header=True)
    rejects = read_rows(root / "reject_manifest.tsv", 4)
    programs = {p.stem for p in (root / "progs").glob("*.ub")}
    sidecars = {p.stem for p in (root / "progs").glob("*.out")}
    invalids = {p.stem for p in (root / "reject").glob("*.ub")}
    if not programs or programs != set(manifest) or programs != set(tags):
        raise ValueError("program, manifest and tagged inventories differ")
    if sidecars - programs:
        raise ValueError(f"orphan stdout sidecars: {sorted(sidecars-programs)}")
    if invalids != set(rejects):
        raise ValueError("reject programs and reject manifest differ")
    for name, fields in manifest.items():
        if not fields[1].isdigit() or not 0 <= int(fields[1]) <= 255:
            raise ValueError(f"{name}: invalid exit oracle")
        tag = tags[name]
        if tag[1] != fields[1] or not all(tag[i].strip() for i in (2, 3, 5)):
            raise ValueError(f"{name}: inconsistent oracle or missing classification")
        if tag[2] not in FAMILIES or tag[3] not in KINDS:
            raise ValueError(f"{name}: unknown family or kind")
        out = root / "progs" / (name + ".out")
        expected = ("Y" if out.stat().st_size else "EMPTY") if name in sidecars else ""
        if tag[4] != expected:
            raise ValueError(f"{name}: stdout label {tag[4]!r}, expected {expected!r}")
    for name, row in rejects.items():
        if row[1] not in ("reject", "xfail-permissive") or not row[2] or not row[3].strip():
            raise ValueError(f"{name}: invalid reject classification")
    return len(programs)


def git_tracking(root):
    top = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True).strip()
    top = Path(top)
    files = [p for folder in ("progs", "reject") for p in (root/folder).iterdir()
             if p.suffix in (".ub", ".out")]
    tracked = set(subprocess.check_output(["git", "-C", str(top), "ls-files", "--",
                  str(root.relative_to(top))], text=True).splitlines())
    return sorted(str(p.relative_to(top)) for p in files if str(p.relative_to(top)) not in tracked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--git", action="store_true", help="also report files absent from the Git index")
    parser.add_argument("--require-git-tracked", action="store_true")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        print(f"CORPUS-INVENTORY: {check(root)} registered and classified")
        if args.git or args.require_git_tracked:
            missing = git_tracking(root)
            print(f"GIT-UNTRACKED: {len(missing)}")
            for name in missing:
                print(name)
            if missing and args.require_git_tracked:
                raise SystemExit(1)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"CORPUS-INVENTORY: FAIL — {error}")
