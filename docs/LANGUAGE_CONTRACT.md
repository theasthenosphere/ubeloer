# Language and release contract

The machine-readable release contract is in [release-contract.json](release-contract.json).
The inventory gate checks the selected seed checksum, executable mode and ELF
format against the supported contract.

Contract version 1 covers the Linux x86-64 native seed selected by
`ubeloer_primitives/self_compiler/tools/CURRENT_SEED`. The seed checksum is
recorded beside the binary. The [language reference](../ubeloer_primitives/self_compiler/docs/LANGUAGE_REFERENCE.md)
contains the detailed syntax and operator behavior.

## Values and comparisons

Scalar comparisons and string value comparisons are supported. User-defined
enums compare discriminants only. Match explicitly to compare payloads.
Option and Result comparisons and whole-array, tuple, vector and struct
comparisons are unsupported. Compare individual fields or elements instead.
The current compiler rejects detected whole arrays, tuples and vectors during
lowering. Struct comparisons may still silently give incorrect results. Projected expressions and inferred types may not carry enough type
information for this check, so this is not a complete type-safety guarantee.

## Library behavior

The native string surface uses UTF-8. Byte length and Unicode scalar count
are distinct. Regex supports the subset described in the language reference,
including alternation and grouping. Vector membership checks values.
The corpus and native oracle suites provide regression coverage for these
behaviors. Consult the reference before relying on other library operations.

## Builds and compatibility

The supported bundled target is Linux x86-64 ELF. The build wrapper validates
the output header and load segments. Its JSON diagnostic schema is version 1.
Native diagnostics do not yet provide structured source spans.

The build manifest records the compiler, declared inputs and output hashes.
Declare every input used to produce the entry source. The tool does not
discover imports or generate a bundle. Identical inputs and compiler should
produce identical artifacts on the supported target. The build contract tests
check this property for a small program.

A seed promotion requires updating the checksum, checking the bootstrap
fixpoint, running the self-host and reject corpora, and running the inventory
and proof gates. Changes to language behavior or diagnostic schema should be
documented alongside regression tests. No stable cross-version binary ABI or
OS syscall ABI is promised by this contract.
