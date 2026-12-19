#!/usr/bin/env python3
"""
gen_fmt_f64_blob.py -- derive BOTH runtime mirrors of the shortest-round-trip
f64 renderer from ONE compiled object file.

What: Compiles emit/runtime/fmt_f64_shortest.c, proves the resulting .text is a
      FLAT, POSITION-INDEPENDENT, RELOCATION-FREE blob, and emits it twice:
        canon  -> bootstrap/native_stage1/fmt_f64_blob_data.py  (bytes + entry off)
        stage2 -> emit/elf/crate_to_elf.ub  (spliced `text_data push N` chunks)

Why:  canon and stage2 must emit BYTE-IDENTICAL machine code or the self-host
      parity axis breaks. Hand-maintaining ~3.8 KB of machine code in two
      different languages is not a thing a human or an agent can keep in sync,
      so neither side is hand-written: both are generated here, in one run, from
      one `bytes` object. Mirror identity is then not a review property, it is a
      construction property -- there is only ever one byte sequence.

      `--check` re-derives everything and re-parses BOTH emitted mirrors back
      into byte lists, asserting canon == stage2 == freshly compiled .text. That
      is the standing regression guard; run it after touching the .c file.

THE RELOCATION-FREEDOM REQUIREMENT IS LOAD-BEARING, NOT COSMETIC. A blob with
relocations could not be emitted as flat bytes by either side -- it would need
the linker's patch machinery replicated in .ub. This script therefore REFUSES to
emit anything if the object gains a relocation, an undefined symbol, a
data/bss section, or a rip-relative operand. If that check fires, the .c file
introduced an external dependency (a libc call gcc synthesised, a big switch's
jump table, or a float/string constant landing in .rodata) and the fix belongs
in the .c file, not here. This is also why Dragon4 was chosen over Ryu: Ryu
needs a ~10 KB power-of-5 table, which is .rodata, which is relocations.

Owns: die, compile_blob, render_canon, render_stage2, parse_canon, parse_stage2, splice, main
Depends on: __future__, argparse, hashlib, re, shutil, subprocess, sys, tempfile, pathlib
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SC = HERE.parent.parent                      # self_compiler/
CSRC = HERE / "fmt_f64_shortest.c"
CANON_OUT = SC / "bootstrap" / "native_stage1" / "fmt_f64_blob_data.py"
STAGE2_SRC = SC / "emit" / "elf" / "crate_to_elf.ub"

ENTRY_SYM = "fmt_f64_str"
RUNTIME_SYM = "__ubeloer_fmt_f64_str"

# Pinned so the emitted bytes depend only on the .c file and the gcc version,
# never on ambient CFLAGS. -fno-pic/-fomit-frame-pointer keep the code flat;
# -ffreestanding stops gcc assuming libc; -fno-stack-protector avoids a %fs
# canary reference (an implicit external dependency).
CFLAGS = [
    "-O2", "-ffreestanding", "-fno-pic", "-fno-stack-protector",
    "-fomit-frame-pointer", "-fno-asynchronous-unwind-tables",
    "-fno-jump-tables",
]

# Each generated .ub chunk fn pushes at most this many bytes. The existing
# hand-written runtime bodies in crate_to_elf.ub are 20-160 statements; one
# 3800-statement function would be far outside anything this compiler has been
# shown to lower correctly, so the blob is split into same-sized pieces.
CHUNK = 256

BEGIN_MARK = "// ==== BEGIN GENERATED fmt_f64 BLOB (gen_fmt_f64_blob.py) ===="
END_MARK = "// ==== END GENERATED fmt_f64 BLOB ===="


def die(msg: str) -> "None":
    print(f"gen_fmt_f64_blob: FATAL: {msg}", file=sys.stderr)
    sys.exit(2)


def compile_blob() -> tuple[bytes, int, str]:
    """Compile the .c and return (text_bytes, entry_offset, gcc_version).

    Every property the two mirrors depend on is asserted HERE, at the point the
    bytes are produced, rather than trusted from a comment in the .c file.
    """
    if not CSRC.exists():
        die(f"missing source {CSRC}")
    gccv = subprocess.run(["gcc", "--version"], capture_output=True, text=True,
                          check=True).stdout.splitlines()[0].strip()
    with tempfile.TemporaryDirectory() as td:
        obj = Path(td) / "fmt_f64.o"
        r = subprocess.run(["gcc", *CFLAGS, "-c", str(CSRC), "-o", str(obj)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            die(f"gcc failed:\n{r.stderr}")

        # --- flatness proof -------------------------------------------------
        rel = subprocess.run(["readelf", "-r", str(obj)],
                             capture_output=True, text=True, check=True).stdout
        if "There are no relocations in this file." not in rel:
            die("object HAS RELOCATIONS -- the blob is no longer flat.\n"
                "The .c file grew an external dependency (libc helper, jump\n"
                "table, or a .rodata constant). Fix it in the .c file.\n" + rel)

        undef = subprocess.run(["nm", "-u", str(obj)],
                               capture_output=True, text=True, check=True).stdout
        if undef.strip():
            die(f"object has UNDEFINED SYMBOLS:\n{undef}")

        secs = subprocess.run(["readelf", "-SW", str(obj)],
                              capture_output=True, text=True, check=True).stdout
        for name in (".data", ".bss", ".rodata", ".data.rel.ro"):
            m = re.search(rf"\]\s+{re.escape(name)}\s+\S+\s+\S+\s+\S+\s+([0-9a-f]+)",
                          secs)
            if m and int(m.group(1), 16) != 0:
                die(f"section {name} is non-empty ({int(m.group(1), 16)} bytes) "
                    "-- the blob would need a data segment")

        dis = subprocess.run(["objdump", "-d", str(obj)],
                             capture_output=True, text=True, check=True).stdout
        if "(%rip)" in dis:
            die("object contains RIP-RELATIVE operands -- it references data "
                "outside .text and cannot be relocated by flat copy")

        # --- extract --------------------------------------------------------
        text = subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.text",
             str(obj), str(Path(td) / "text.bin")],
            capture_output=True, text=True)
        if text.returncode != 0:
            die(f"objcopy failed:\n{text.stderr}")
        blob = (Path(td) / "text.bin").read_bytes()

        syms = subprocess.run(["readelf", "-sW", str(obj)],
                              capture_output=True, text=True, check=True).stdout
        entry = None
        for line in syms.splitlines():
            f = line.split()
            if len(f) >= 8 and f[7] == ENTRY_SYM:
                entry = int(f[1], 16)
        if entry is None:
            die(f"entry symbol {ENTRY_SYM} not found in the object")
        if entry >= len(blob):
            die(f"entry offset {entry} outside .text ({len(blob)} bytes)")

    if not blob:
        die("empty .text")
    return blob, entry, gccv


# --------------------------------------------------------------------------
# canon mirror: a plain data module imported by builder.py
# --------------------------------------------------------------------------
def render_canon(blob: bytes, entry: int, gccv: str, sha: str) -> str:
    hexs = blob.hex()
    lines = [hexs[i:i + 96] for i in range(0, len(hexs), 96)]
    body = "\n".join(f'    "{ln}"' for ln in lines)
    return f'''"""
GENERATED FILE -- DO NOT EDIT BY HAND.
Produced by emit/runtime/gen_fmt_f64_blob.py from emit/runtime/fmt_f64_shortest.c.
Re-generate with:  python3 emit/runtime/gen_fmt_f64_blob.py
Verify both mirrors agree with:  python3 emit/runtime/gen_fmt_f64_blob.py --check

What: The canon-side half of the shortest-round-trip f64 renderer. builder.py
      turns BLOB into `.byte` directives; emit/elf/crate_to_elf.ub pushes the
      SAME bytes on the stage2 side. Both come from this one generator run, so
      they cannot drift.
Why:  see gen_fmt_f64_blob.py. The blob is relocation-free, so "emit it" means
      "copy these bytes" on both sides -- no linker machinery in .ub.

ENTRY_OFF is NOT zero: gcc lays the static bignum helpers ahead of the entry
point, and they are reached by .text-internal rel32 calls. The whole .text must
be emitted contiguously and the runtime symbol bound at base + ENTRY_OFF.

toolchain: {gccv}
sha256(.text): {sha}
"""

ENTRY_SYM = "{RUNTIME_SYM}"
ENTRY_OFF = {entry}
BLOB = bytes.fromhex(
{body}
)

assert len(BLOB) == {len(blob)}, "blob length changed without regeneration"
assert 0 <= ENTRY_OFF < len(BLOB), "entry offset outside blob"
'''


# --------------------------------------------------------------------------
# stage2 mirror: generated .ub spliced between markers in crate_to_elf.ub
# --------------------------------------------------------------------------
def render_stage2(blob: bytes, entry: int, gccv: str, sha: str) -> str:
    chunks = [blob[i:i + CHUNK] for i in range(0, len(blob), CHUNK)]
    out: list[str] = []
    a = out.append

    a(BEGIN_MARK)
    a("// GENERATED -- DO NOT EDIT BY HAND. Regenerate:")
    a("//   python3 emit/runtime/gen_fmt_f64_blob.py")
    a("// Source: emit/runtime/fmt_f64_shortest.c   toolchain: " + gccv)
    a("// sha256(.text): " + sha)
    a("//")
    a("// The stage2 half of the shortest-round-trip f64 renderer. The canon half")
    a("// is bootstrap/native_stage1/fmt_f64_blob_data.py; BOTH are emitted by the")
    a("// same generator run from the same bytes, which is what guarantees the two")
    a("// sides are byte-identical rather than merely intended to be.")
    a("//")
    a("// Split into " + str(len(chunks)) + " chunk fns of <= " + str(CHUNK) + " pushes: the hand-written")
    a("// runtime bodies in this file are 20-160 statements, and a single")
    a("// " + str(len(blob)) + "-statement function is far outside the size this compiler has been")
    a("// demonstrated to lower correctly. Chunk order IS byte order.")
    a("//")
    a("// The entry symbol is bound at off + " + str(entry) + ", NOT at off: gcc places the")
    a("// static bignum helpers ahead of the entry point and reaches them with")
    a("// .text-internal rel32 calls, so the whole blob must be emitted contiguously.")

    for ci, ch in enumerate(chunks):
        a("{fn: emit_fmt_f64_chunk_" + str(ci) + "}")
        a("  {params}")
        a("    @text_data :: &mut Vec<u8> :")
        a("  {/params}")
        for b in ch:
            a("  !do : (call text_data push " + str(b) + ")")
        a("{/fn: emit_fmt_f64_chunk_" + str(ci) + "}")

    a("{fn: emit_fmt_f64_body}")
    a("  {params}")
    a("    @text_data :: &mut Vec<u8> :")
    a("    @fn_offsets :: &mut HashMap<String, (usize, usize)> :")
    a("  {/params}")
    a("  @ret :: (usize, usize) :")
    # 16-align BEFORE taking off, matching emit_int_to_str_body. The blob's
    # internal rel32 calls are self-relative so alignment is not required for
    # correctness, but keeping every runtime body 16-aligned keeps the text
    # layout identical to what the canon assembler produces.
    a("  {flow: stmt}")
    a("    !kind : while")
    a("    !cond : (ne (rem (call text_data len) 16) 0)")
    a("    {body}")
    a("      !do : (call text_data push NOP_BYTE)")
    a("    {/body}")
    a("  {/flow: stmt}")
    a("  @off :: usize : (call text_data len)")
    for ci in range(len(chunks)):
        a("  !do : (fcall emit_fmt_f64_chunk_" + str(ci) + " (refmut text_data))")
    a("  {flow: stmt}")
    a("    !kind : while")
    a("    !cond : (ne (rem (call text_data len) 16) 0)")
    a("    {body}")
    a("      !do : (call text_data push NOP_BYTE)")
    a("    {/body}")
    a("  {/flow: stmt}")
    a("  @len :: usize : (sub (call text_data len) off)")
    # The symbol resolves to the ENTRY, not to the blob base.
    a("  @entry_off :: usize : (add off " + str(entry) + ")")
    a("  @entry_len :: usize : (sub len " + str(entry) + ")")
    a('  !do : (call fn_offsets insert (fcall String::from "' + RUNTIME_SYM + '") (tuple entry_off entry_len))')
    a("  ~result (tuple off len)")
    a("{/fn: emit_fmt_f64_body}")
    a(END_MARK)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# re-parse the emitted mirrors back to bytes (the identity cross-check)
# --------------------------------------------------------------------------
PUSH_RE = re.compile(r"^\s*!do : \(call text_data push (\d+)\)\s*$")
CHUNK_OPEN_RE = re.compile(r"^\{fn: emit_fmt_f64_chunk_(\d+)\}\s*$")


def parse_canon(text: str) -> tuple[bytes, int]:
    m = re.search(r"BLOB = bytes\.fromhex\(\n(.*?)\n\)", text, re.S)
    if not m:
        die("cannot find BLOB in the canon mirror")
    hexs = "".join(re.findall(r'"([0-9a-f]*)"', m.group(1)))
    e = re.search(r"^ENTRY_OFF = (\d+)$", text, re.M)
    if not e:
        die("cannot find ENTRY_OFF in the canon mirror")
    return bytes.fromhex(hexs), int(e.group(1))


def parse_stage2(text: str) -> tuple[bytes, int]:
    seg = text.split(BEGIN_MARK)
    if len(seg) != 2:
        die("stage2 mirror markers missing or duplicated")
    body = seg[1].split(END_MARK)[0]
    chunks: dict[int, bytearray] = {}
    cur = None
    for line in body.splitlines():
        mo = CHUNK_OPEN_RE.match(line)
        if mo:
            cur = int(mo.group(1))
            chunks[cur] = bytearray()
            continue
        if line.startswith("{/fn: emit_fmt_f64_chunk_"):
            cur = None
            continue
        mp = PUSH_RE.match(line)
        if mp and cur is not None:
            v = int(mp.group(1))
            if not 0 <= v <= 255:
                die(f"stage2 push value {v} out of byte range")
            chunks[cur].append(v)
    if not chunks:
        die("stage2 mirror contains no chunks")
    if sorted(chunks) != list(range(len(chunks))):
        die("stage2 chunk indices are not contiguous from 0")
    blob = b"".join(bytes(chunks[i]) for i in sorted(chunks))
    e = re.search(r"@entry_off :: usize : \(add off (\d+)\)", body)
    if not e:
        die("cannot find entry offset in the stage2 mirror")
    return blob, int(e.group(1))


def splice(path: Path, generated: str) -> None:
    text = path.read_text()
    if BEGIN_MARK in text:
        pre = text.split(BEGIN_MARK)[0]
        post = text.split(END_MARK, 1)[1].lstrip("\n")
        text = pre + generated + post
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += generated
    path.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify the two committed mirrors agree with a fresh "
                         "compile; emit nothing, exit 1 on mismatch")
    args = ap.parse_args()

    for tool in ("gcc", "readelf", "objdump", "objcopy", "nm"):
        if shutil.which(tool) is None:
            die(f"required tool not on PATH: {tool}")

    blob, entry, gccv = compile_blob()
    sha = hashlib.sha256(blob).hexdigest()

    if args.check:
        if not CANON_OUT.exists():
            die("canon mirror missing -- run without --check first")
        cb, ce = parse_canon(CANON_OUT.read_text())
        sb, se = parse_stage2(STAGE2_SRC.read_text())
        ok = True
        if cb != sb:
            ok = False
            n = min(len(cb), len(sb))
            first = next((i for i in range(n) if cb[i] != sb[i]), n)
            print(f"MIRROR MISMATCH: canon {len(cb)} B vs stage2 {len(sb)} B, "
                  f"first differing byte at offset {first}", file=sys.stderr)
        if ce != se:
            ok = False
            print(f"ENTRY MISMATCH: canon {ce} vs stage2 {se}", file=sys.stderr)
        if cb != blob:
            ok = False
            print(f"STALE MIRRORS: committed bytes differ from a fresh compile "
                  f"of {CSRC.name} (committed sha {hashlib.sha256(cb).hexdigest()}, "
                  f"fresh sha {sha}). Re-run the generator.", file=sys.stderr)
        if ce != entry:
            ok = False
            print(f"STALE ENTRY: committed {ce}, fresh {entry}", file=sys.stderr)
        if not ok:
            return 1
        print(f"fmt_f64 blob OK: {len(blob)} bytes, entry +{entry}, "
              f"canon == stage2 == fresh compile, sha256 {sha[:16]}")
        return 0

    CANON_OUT.write_text(render_canon(blob, entry, gccv, sha))
    splice(STAGE2_SRC, render_stage2(blob, entry, gccv, sha))

    # Immediately read BOTH back and prove they round-trip to the same bytes.
    # Emitting without this check would let a formatting bug in either renderer
    # ship a silently divergent mirror -- exactly the failure this file exists
    # to make impossible.
    cb, ce = parse_canon(CANON_OUT.read_text())
    sb, se = parse_stage2(STAGE2_SRC.read_text())
    if not (cb == sb == blob and ce == se == entry):
        die("post-write round-trip FAILED: the emitted mirrors do not re-parse "
            "to the compiled bytes. Nothing may be trusted; investigate before "
            "building.")
    print(f"wrote {CANON_OUT.relative_to(SC)} and spliced "
          f"{STAGE2_SRC.relative_to(SC)}")
    print(f"  {len(blob)} bytes, entry +{entry}, "
          f"{(len(blob) + CHUNK - 1) // CHUNK} chunks, sha256 {sha[:16]}")
    print(f"  toolchain: {gccv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# [UBELoER] — File Metadata
# Author:     eta235
# Project:    UBELoER — self-hosting native x86-64/ELF compiler for Sigil
# Version:    1.0.0
# Updated:    2026-07-25
# Status:     active
# Role:       Python stage-0 / tooling
# Stability:  stable
# ErrorModel: TODO — refuse-loudly vs propagate; state it explicitly
# Depends:    see 'Depends on' in the top docstring
# Exposes:    see 'Owns' in the top docstring
# Lines:      393
