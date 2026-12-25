# Self-host differential corpus

**1583 small `.ub` programs**, each with a known-correct exit-code oracle, run as
the 0-regression / differential-parity gate for the native self-hosting compiler,
plus 111 enforced rejects and one known permissive gap in `reject/`.
Every crux round compiles the whole corpus with both `canon` and `stage2` and
asserts the results match each oracle *and* each other (`TOTAL-DIFFS=0`,
`CANON-vs-STAGE2=0`).

## Files
- `progs/*.ub` — the programs (Rust-syntax `.ub`; tiny, one construct each).
- `manifest.tsv` — `name<TAB>expected_exit`. The oracle: exit codes derived from
  the canonical (Python-Stage-0-built) reference compiler. **This is the gate the
  runner checks.**
- `manifest_tagged.tsv` — **the labeled index**: `name · oracle · family · kind ·
  stdout · subject`. One row per prog, every prog classified (see taxonomy below).
  Regenerate with the `corpus-organize` workflow if progs are added in bulk; for a
  handful, append rows by hand.
- `progs/<name>.out` — optional byte-exact stdout sidecar. The `stdout`
  column is `Y` for nonempty sidecars, `EMPTY` for empty sidecars, and blank
  when stdout is unchecked. There are 617 sidecars and 966 exit-only programs.
- `run_corpus.sh <compiler.elf>` — compile+run every prog, compare to
  `manifest.tsv` (+ `.out` when present), print a table + `TOTAL-DIFFS`; exit 0 iff
  0 diffs.

## Taxonomy (manifest_tagged.tsv)

**family** — which capability the prog exercises (one of):
`control-flow · integers · floats · strings · collections · iterators ·
types-traits · generics · closures · errors · memory · io-modules ·
patterns-match · casts · self-host-vm · security · real-program · misc`

**kind** — the prog's role in the suite (one of):
- `semantic` — canonical single-feature test (one example per feature)
- `regression-twin` — guards a specific fixed bug (usually carries a REGRESSION/FIX comment)
- `boundary` — edge/adversarial input (overflow, NaN, empty, MIN/MAX)
- `control-pair` — a `*_ctrl` baseline paired with a differential test
- `security-repro` — an OOB / overflow / exploit reproduction
- `real-program` — a full north-star program (sha256, merkle, pow, blockchain, mlp, attention, softmax, quicksort, vm)
- `tri-representational` — a `*_sigil` / `*_rust` twin of the same program
- `self-host` — compiler-self / VM harness

### Current distribution

The manifests are authoritative. Generate counts directly:

```bash
awk -F'\t' 'NR>1{print $3}' manifest_tagged.tsv | sort | uniq -c | sort -rn
awk -F'\t' 'NR>1{print $4}' manifest_tagged.tsv | sort | uniq -c | sort -rn
python3 check_inventory.py --require-git-tracked
```

The inventory gate checks positive and reject manifests, duplicate names,
stdout sidecars and labels, and required classifications. The Git option also
checks that source and sidecar files are in the Git index.

## Navigating the corpus
```
# all iterator tests:               awk -F'\t' '$3=="iterators"' manifest_tagged.tsv
# every regression twin:            awk -F'\t' '$4=="regression-twin"' manifest_tagged.tsv
# boundary tests for integers:      awk -F'\t' '$3=="integers"&&$4=="boundary"' manifest_tagged.tsv
# what does prog "hmget" verify:    awk -F'\t' '$1=="hmget"{print $6}' manifest_tagged.tsv
# families with thin coverage:      cut -f3 manifest_tagged.tsv | sort | uniq -c | sort -n
```

## Adding a test
1. Write `progs/<name>.ub` (a leading `// ...` comment stating intent is expected).
2. Add `name<TAB>expected_exit` to `manifest.tsv` (oracle = the KNOWN-CORRECT value,
   never the current possibly-buggy output).
3. Add `name<TAB>oracle<TAB>family<TAB>kind<TAB>stdout<TAB>subject` to `manifest_tagged.tsv`. Use `Y`, `EMPTY`, or a blank stdout field as described above.
4. If the prog prints, add `progs/<name>.out` with the exact expected stdout.

## Reject-invalid axis (`reject/` + `run_reject.sh`)
Programs that are INVALID and must NOT compile. `reject_manifest.tsv` tags each
`name<TAB>status<TAB>category<TAB>desc`:
- `reject` — the compiler MUST reject it; the runner FAILs if it's accepted.
- `xfail-permissive` — a **known soundness gap**: the compiler currently *accepts*
  this invalid program (it has no semantic-validation pass). Tracked, not a hard
  fail; flips to XPASS (progress) if a future validation pass starts rejecting it.

```
bash run_reject.sh <compiler.elf>
# HEAD: enforced-reject 4 pass / 0 fail | permissive-gaps 8 xfail / 0 xpass
```
**Finding (2026-07-15):** the compiler is fully permissive — it rejects only
parse errors + undefined-function calls, and silently ACCEPTS undefined variables,
type mismatches, wrong arg counts, unknown types/fields, and duplicate definitions
(they compile to garbage or crash at runtime). By-design for a bootstrap compiler
that only compiles its own known-good source, but a real gap for a general
language. Closing these `xfail-permissive` rows needs a **semantic-validation pass**
(name resolution + type/arity checking) — a roadmap capability, not a quick fix.

## Growth frontier (remaining axes at/near zero)
- **crash/ICE robustness** (0): inputs that previously crashed the *compiler* —
  guards that it now errors gracefully.
- **opt-level torture** (0/1078 enrolled): run the corpus at every optimization
  level, not just the default.

## History
- **#385 field-index class** (V1 wall): `shape` (77), `repro`/`repro2`/`repro3` (198),
  `r4`–`r7` — struct-field mis-resolution that defaulted ambiguous reads to field 0.
- **V1 (R82, b18c231):** native closure compiles `trivial.ub` → exits 7.
- **V2:** full-bundle byte-identical self-host — now closed (deep fixpoint s3≡s4≡s5).


## Native capability coverage

The `ns_*` programs exercise integer and floating-point arithmetic, vector
layout, OS ABI ranges, cryptographic operations and block validation. Their
stdout and exit codes are checked by the standard corpus runner. The inventory
check blocks unregistered programs and mismatched oracle entries. The tagged
manifest records their subjects.

The crucible also runs `tools/test_native_modules.py` and
`tools/test_north_star_modules.py` against canon and stage2. Deep mode
runs the same oracle suites against stage4. These tests compile the actual
bundled native modules and compare their results with independent oracles.
A failure blocks the crucible token. When adding a capability, add an
independent oracle and boundary cases to the native suite, and add small
standalone programs to this corpus when the language feature needs coverage.
QEMU and physical hardware tests remain separate platform gates.

The preflight also checks public native API additions against
`native_surface_baseline.json`. New APIs need a named call in the native
oracle tests or OS smoke programs. The baseline records the existing API
surface and does not certify that every existing function has a direct test.
Update the baseline after adding tested APIs so future removals are caught.
Update it deliberately when removing or renaming an API.

### Declared scalar arrays

`reprscalararray` covers direct scalar-array fields in `repr(C)` and
`repr(packed)` structs, including indexed writes and value copies.
`reprnestedarray` covers indexed writes and value copies through nested
declared structs, including packed parents.

### Declared arrays of structs

`reprstructarray` covers contiguous struct elements, multiple strides,
packed parents, indexed field writes, nested array fields, and value copies.
`recursive_array_repr` rejects by-value layout cycles. The independent
C-layout audit also checks array sizes, alignment, offsets, and field values.
