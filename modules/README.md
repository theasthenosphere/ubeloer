# UBELoER Source-Level Capability Modules

UBELoER replaces opaque external libraries (such as libc or LLVM bitcode) with
**source-level capability modules** resolved natively by the compiler via `mod <name>;`
(`<dir>/<name>.ub` or `<dir>/<name>/mod.ub`).

## Design Principles

1. **Inspectable source in the program graph**: Importing a module brings its
   native `.ub` source directly into the AST/MIR pipeline so whole-program
   analysis, inlining, and lowering operate across module boundaries.
2. **Pure vs. effectful separation**:
   - **Pure modules** (`core`, `math`, `data`): deterministic, side-effect-free
     computation suitable for AnTT numerical/semantic verification.
   - **Effectful modules** (`io`): explicit OS/syscall capability boundaries
     (filesystem, console, processes, network) so capabilities are auditable
     from imports alone.
3. **No external C linking**: Everything compiles to native x86-64/ELF through
   UBELoER's self-hosted backend.

## Capability annotations (classification — not yet a hard gate)

Modules carry an explicit source-boundary capability comment (`pure`, `io`,
etc.). Today this is an auditable classification; the compiler does not yet
perform transitive effect enforcement through the call graph. AnTT numerical
verification is a separate concern from effect classification.

## Layout

- `core/mod.ub` — pure integer & utility primitives (`abs_i64`, `min_i64`, `max_i64`, `clamp_i64`, `gcd_i64`)
- `math/mod.ub` — pure deterministic math helpers (`abs_f64`, `clamp_f64`, `lerp_f64`, `approx_eq_f64`, `pow_i64`)
- `data/mod.ub` — pure byte/text parsing helpers (`is_digit_u8`, `is_ws_u8`, `parse_i64_ascii`)
- `io/mod.ub` — effectful I/O capability helpers (`capability_tag`, `exit_code_ok`)
- `std/iter/mod.ub` — native stored split/chars iterator source module (`next()`, `collect()`, `count()`)
- `std/json/mod.ub` — native JSON parser source module (`json::parse`, `get`, `at`, `as_i32`, `as_i64`, `as_f64`, `as_bool`, `as_str`, `is_ok`)
- `std/regex/mod.ub` — native regex matcher source module (`regex::Regex::new`, `is_match`; literals, `.`, `^`/`$`, escapes, classes, `*`/`+`/`?`)
- `smoke_test.ub` — native multi-module import smoke test

The standard source modules (`std::iter`, `std::json`, `std::regex`, and the
`std::fs` file runtime) are embedded in the compiler and injected as ordinary
source text ahead of the user crate when referenced; they are parsed, lowered,
and emitted through the same native pipeline as user code.
