# UBELoER Phase 2.21 -- Native Stage 1 Binary

## Pipeline Diagram

```
.ub source file(s)
    |
    v
[Stage 0 Python]  lexer.py -> parser.py -> mir/lower.py -> codegen/lower.py
    |
    v
BytecodeCrate  (flat register-based instruction stream)
    |
    v
[Pass 2.5 MOM adapter]  adapter.py: lower_bytecode_to_microops()
    |
    v
MicroopCrate  (hardware-level microops, physical registers, frame layouts)
    |
    v
[Pass 2.17 Encoder]  encoder.py: encode_fn() -- two-pass label resolution
    |
    v
.text bytes + TextRelocation list  (per MicroopFn)
    |
    v
[Pass 2.16 ELF Writer]  crate_to_elf.py: crate_to_elf_relocatable()
    |
    v
program.o  (ET_REL ELF64, .text + .rodata + .symtab + .rela.text)
    |
    +--- [Pass 2.20 CRT0]  crt0_builder.py -> crt0.o  (_start entry point)
    |
    +--- [Pass 2.19 Runtime]  syscall_stubs.s -> syscall_stubs.o
    |                         runtime_init.s -> runtime_init.o
    |
    v
[System Linker /usr/bin/ld]  --static -e _start
    |
    v
stage1.elf  (ET_EXEC ELF64, runnable native binary)
```

## How to Build

```bash
# From the repository root:

# Default build (uses bundled sample_compiler.ub):
python3 -m ubeloer_primitives.self_compiler.bootstrap.native_stage1 \
    --output /tmp/stage1.elf

# Custom source:
python3 -m ubeloer_primitives.self_compiler.bootstrap.native_stage1 \
    --source path/to/my_program.ub \
    --output /tmp/my_program.elf
```

## How to Verify

```bash
# 1. Run it:
/tmp/stage1.elf
echo $?  # Should print 5

# 2. Inspect with readelf:
readelf -a /tmp/stage1.elf

# 3. Check symbols:
readelf -s /tmp/stage1.elf | grep -E "main|_start|runtime_init"

# 4. Disassemble:
objdump -d /tmp/stage1.elf | head -60
```

## Known Limitations (Pass 2.21)

1. **Compilation is Python**: The .ub source is compiled through Stage 0
   (Python lexer/parser/MIR/codegen). Only execution is native.

2. **Partial compiler**: sample_compiler.ub is a token counter, not a full
   compiler. It proves the pipeline works end-to-end but cannot compile
   UBELoER source into bytecode by itself.

3. **No argv access**: main() returns a deterministic value (5) because
   the bytecode/MOM pipeline does not yet emit global variable access
   patterns needed to read __ubeloer_argc/__ubeloer_argv from CRT0.

4. **No-op runtime init**: __ubeloer_runtime_init is a `ret` stub. The
   full runtime (heap allocator, panic handler) requires compiling
   alloc.ub and panic_runtime.ub to native code.

5. **System linker dependency**: Uses /usr/bin/ld for the final link.
   Pass 2.18's Python linker is functional but the system ld handles
   GNU-as-produced relocations more robustly.

6. **Encoder coverage**: Some microop patterns may trigger the UD2 trap
   fallback if the encoder does not handle them. The builder reports
   these as encoder_failures in the BuildResult.

## Pass 2.22 Target

Pass 2.22 closes the self-hosting loop:
- Compile the FULL self-compiler .ub sources (lexer.ub, parser.ub,
  mir/*.ub, codegen/*.ub, mom/*.ub) into a single Stage 1 binary
- Run `./stage1.elf self_compiler.ub` to produce a Stage 2 binary
- Verify Stage 2 is bit-identical to Stage 1 (bootstrap convergence)

## File Inventory

| File | Purpose |
|------|---------|
| `__init__.py` | Package init, exports `build_native_stage1` |
| `__main__.py` | CLI driver |
| `builder.py` | Core build pipeline |
| `sample_compiler.ub` | Minimal test program (token counter) |
| `README.md` | This file |
| `tests/test_stage1_binary.py` | 17 end-to-end tests |
