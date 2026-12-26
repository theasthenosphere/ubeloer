# UBELoER

UBELoER is a self-hosting language compiler that emits native x86-64 ELF programs.
The compiler supports an OS target. Operating systems and their SDKs are separate projects.
GEODE is maintained separately.

## Bootstrap

Verify the Linux x86-64 RC2 seed from its directory.

```sh
cd ubeloer_primitives/self_compiler/bootstrap/seeds
sha256sum -c SHA256SUMS
```

The seed accepts a source path and an output path. Run it only on trusted source.

## Compile a trusted program

On Linux x86-64, use the checksum-pinned compiler wrapper from the repository
root. Set the output path to a writable location in your workspace.

```sh
python3 tools/ubeloer_compile.py path/to/program.ub -o path/to/program
```

The wrapper checks the seed checksum, enforces the native source-size limit,
and validates the generated x86-64 ELF before publishing it. Existing output
is preserved unless `--force` is supplied. Use `--compiler` only for a
separately trusted compiler. This wrapper does not sandbox source or output.

For build tools and editors, request a JSON result.

```sh
python3 tools/ubeloer_compile.py path/to/program.ub -o path/to/program --diagnostics-format json
```

The wrapper writes one JSON object to stdout with `schema_version` 1,
`status` (`ok` or `error`), `output`, `diagnostics`, and
`compiler_output`. Diagnostics contain a code, severity, phase and message.
The compiler's original stdout, stderr and exit code are retained in
`compiler_output`. The process exit status is nonzero on failure. Native
error codes are preserved when present. Wrapper errors use `U1001`–`U1006`
for platform, input and configuration errors, `U2001`–`U2003` for compile,
timeout and artifact errors, `U2101` for unsupported aggregate equality,
and `U3001` for I/O errors. Argument parsing
errors still use the standard command-line usage message. Source spans are
not yet available in this wrapper format.

## Reproducible builds

Create a `build.toml` next to the trusted entry source.

```toml
schema_version = 1
entry = "main.ub"
inputs = ["main.ub"]
```

Run `python3 tools/ubeloer_build.py path/to/build.toml -o path/to/new-release`.
The new directory contains `program` and a versioned `build.json` with
input, compiler and artifact hashes. List all inputs used to create the entry
source. Existing output directories are preserved. See the
[language contract](docs/LANGUAGE_CONTRACT.md) for compatibility and limitations.

## Verification

From the repository root run

```sh
bash tools/ci_check.sh inventory
python3 -m pip install --require-hashes --only-binary=:all: -r tools/ci-requirements.txt
bash tools/ci_check.sh proof
```

The full self-host corpus requires Linux x86-64 and additional resources.
See the language reference under `ubeloer_primitives/self_compiler/docs/`.
The optional Python bootstrap lane is frozen.

## License

UBELoER project code and documentation use Apache License 2.0.
See LICENSE and NOTICE. Third-party material retains its own terms.

## Native and corpus checks

On Linux x86-64, set `SCRATCH` to an existing writable scratch directory and
`TMPDIR` to the same directory. From the repository root run

```sh
SEED="$PWD/ubeloer_primitives/self_compiler/bootstrap/seeds/rc2.seed"
CORPUS=ubeloer_primitives/self_compiler/bootstrap/tests/selfhost_corpus
bash "$CORPUS/run_corpus.sh" "$SEED" "$SCRATCH/corpus"
bash "$CORPUS/run_reject.sh" "$SEED"
python3 tools/test_native_modules.py --compiler "$SEED"
python3 tools/test_north_star_modules.py --compiler "$SEED"
python3 tools/test_annotated_native.py --compiler "$SEED"
```

The reject suite records one known permissive case. The AnTT translator
supports a restricted subset of annotated programs. Its checks do not establish
correctness of the whole compiler.

For a compiler rebuild, bundle the source and pass it to the seed. This can
require substantial memory and several minutes on a Linux x86-64 machine.

```sh
python3 ubeloer_primitives/self_compiler/tools/bundle_sources.py "$SCRATCH/compiler.ub" --compact
"$SEED" "$SCRATCH/compiler.ub" "$SCRATCH/next-compiler"
sha256sum "$SEED" "$SCRATCH/next-compiler"
```

The native cryptographic modules are reference implementations. They have not
been reviewed for side channels and are unsuitable for production secrets.
