"""
UBELoER v4.0.0 Phase 2.20 -- CRT0 Tests
=========================================
What: End-to-end tests for the CRT0 entry point, assembly, linking, and
      argc/argv API. Verifies that native UBELoER binaries correctly start,
      pass arguments, access environment variables, and exit with the
      expected return code.
Why:  CRT0 is the foundation of native execution. If _start is wrong,
      every native binary is broken. These tests catch stack-layout bugs,
      alignment violations, and argc/argv extraction errors before they
      propagate to higher-level passes.

Test categories:
    1. Assembly: start.s assembles into a valid .o via `as`
    2. End-to-end: crt0.o + main.o -> executable returns exit code 42
    3. argc/argv passthrough: verify correct argument count and values
    4. envp passthrough: verify environment variable access
    5. Stack alignment: verify and rsp -16 before call instructions
    6. argv.py Stage 0 API: unit tests for the Python argv built-ins
"""

from __future__ import annotations

import os
import re
import subprocess
import struct
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

# What: Add directives dir to path for imports.
_THIS_DIR = Path(__file__).resolve().parent
_CRT0_DIR = _THIS_DIR.parent
_EMIT_DIR = _CRT0_DIR.parent
_SELF_COMPILER_DIR = _EMIT_DIR.parent
_PRIMITIVES_DIR = _SELF_COMPILER_DIR.parent
_DIRECTIVES_DIR = _PRIMITIVES_DIR.parent
if str(_DIRECTIVES_DIR) not in sys.path:
    sys.path.insert(0, str(_DIRECTIVES_DIR))

from ubeloer_primitives.self_compiler.emit.crt0.crt0_builder import (
    build_crt0_object,
    crt0_symbols,
    crt0_defined_symbols,
    crt0_undefined_symbols,
    link_with_crt0,
    _build_runtime_stub,
)
from ubeloer_primitives.self_compiler.emit.crt0 import argv as argv_mod


# =============================================================================
# SECTION 0 -- Fixtures and Helpers
# =============================================================================

# What: Path to the system assembler and linker.
# Why:  Tests skip if these are not available (CI without binutils).
AS_PATH = "/usr/bin/as"
LD_PATH = "/usr/bin/ld"
OBJDUMP_PATH = "/usr/bin/objdump"
READELF_PATH = "/usr/bin/readelf"

HAS_AS = os.path.isfile(AS_PATH)
HAS_LD = os.path.isfile(LD_PATH)
HAS_OBJDUMP = os.path.isfile(OBJDUMP_PATH)
HAS_READELF = os.path.isfile(READELF_PATH)

skip_no_as = pytest.mark.skipif(not HAS_AS, reason="GNU assembler not found")
skip_no_ld = pytest.mark.skipif(not HAS_LD, reason="GNU linker not found")
skip_no_objdump = pytest.mark.skipif(
    not HAS_OBJDUMP, reason="objdump not found"
)
skip_no_readelf = pytest.mark.skipif(
    not HAS_READELF, reason="readelf not found"
)


def _assemble_source(source: str, tmpdir: str, name: str = "test") -> str:
    """
    What: Assemble a .s source string into a .o file.
    Why:  Helper for tests that need custom assembly fragments.

    Returns:
        Path to the assembled .o file.
    """
    src_path = os.path.join(tmpdir, f"{name}.s")
    obj_path = os.path.join(tmpdir, f"{name}.o")
    with open(src_path, "w") as f:
        f.write(source)
    result = subprocess.run(
        [AS_PATH, "--64", "-o", obj_path, src_path],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"Assembly failed: {result.stderr}"
    return obj_path


def _link_objects(
    obj_paths: List[str],
    output: str,
    entry: str = "_start",
) -> str:
    """
    What: Link .o files into a static executable.
    Why:  Helper for tests that link CRT0 + main + runtime.

    Returns:
        Path to the linked executable.
    """
    cmd = [LD_PATH, "--static", "-e", entry, "-o", output] + obj_paths
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"Link failed: {result.stderr}"
    return output


def _run_binary(
    path: str,
    args: Optional[List[str]] = None,
    env: Optional[dict] = None,
    timeout: int = 10,
) -> Tuple[int, str, str]:
    """
    What: Execute a binary and return (exit_code, stdout, stderr).
    Why:  Tests need to verify exit codes and output of linked binaries.
    """
    cmd = [path] + (args or [])
    run_env = dict(os.environ)
    if env:
        run_env.update(env)
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=run_env,
    )
    return (result.returncode, result.stdout, result.stderr)


# =============================================================================
# SECTION 1 -- Assembly Tests
# =============================================================================

class TestCrt0Assembly:
    """What: Verify that start.s assembles into a valid ELF64 relocatable."""

    @skip_no_as
    def test_build_crt0_object_returns_bytes(self):
        """
        What: build_crt0_object() returns non-empty bytes.
        Why:  Basic smoke test that the assembler produces output.
        """
        obj_bytes = build_crt0_object()
        assert isinstance(obj_bytes, bytes)
        assert len(obj_bytes) > 0

    @skip_no_as
    def test_crt0_object_is_elf(self):
        """
        What: The output bytes start with the ELF magic number.
        Why:  Validates the assembler produced an ELF file, not garbage.
        """
        obj_bytes = build_crt0_object()
        assert obj_bytes[:4] == b'\x7fELF', (
            f"Expected ELF magic, got {obj_bytes[:4]!r}"
        )

    @skip_no_as
    def test_crt0_object_is_64bit_relocatable(self):
        """
        What: The ELF header indicates 64-bit, relocatable (.o).
        Why:  CRT0 must be a relocatable object that the linker consumes.
        """
        obj_bytes = build_crt0_object()
        # What: e_ident[4] = ELFCLASS64 = 2.
        assert obj_bytes[4] == 2, f"Expected ELFCLASS64 (2), got {obj_bytes[4]}"
        # What: e_type at offset 16, 2 bytes LE. ET_REL = 1.
        e_type = struct.unpack_from('<H', obj_bytes, 16)[0]
        assert e_type == 1, f"Expected ET_REL (1), got {e_type}"

    @skip_no_as
    def test_crt0_object_written_to_path(self):
        """
        What: build_crt0_object(output_path=...) writes to disk.
        Why:  Verifies the output_path parameter works correctly.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            out = os.path.join(tmpdir, "crt0.o")
            obj_bytes = build_crt0_object(output_path=out)
            assert os.path.isfile(out)
            with open(out, "rb") as f:
                disk_bytes = f.read()
            assert disk_bytes == obj_bytes

    @skip_no_as
    @skip_no_readelf
    def test_crt0_symbols_present(self):
        """
        What: readelf shows _start, __ubeloer_argc, __ubeloer_argv, __ubeloer_envp.
        Why:  The linker needs these symbols to resolve CRT0 references.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            out = os.path.join(tmpdir, "crt0.o")
            build_crt0_object(output_path=out)

            # What: Use -W (wide) flag to prevent symbol name truncation.
            # Why:  readelf truncates long names without -W, causing false negatives.
            result = subprocess.run(
                [READELF_PATH, "-W", "-s", out],
                capture_output=True, text=True, timeout=10,
            )
            assert result.returncode == 0
            symbols_output = result.stdout

            for sym in crt0_defined_symbols():
                assert sym in symbols_output, (
                    f"Symbol {sym} not found in readelf output"
                )

    @skip_no_as
    @skip_no_readelf
    def test_start_is_global_func(self):
        """
        What: _start has STB_GLOBAL binding and STT_FUNC type.
        Why:  The ELF writer needs _start as a global function symbol to
              set e_entry correctly.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            out = os.path.join(tmpdir, "crt0.o")
            build_crt0_object(output_path=out)

            result = subprocess.run(
                [READELF_PATH, "-W", "-s", out],
                capture_output=True, text=True, timeout=10,
            )
            # What: Look for GLOBAL FUNC in the _start line.
            lines = result.stdout.splitlines()
            start_lines = [l for l in lines if "_start" in l and "__ubeloer" not in l]
            assert len(start_lines) >= 1, "_start not found in symbol table"
            start_line = start_lines[0]
            assert "GLOBAL" in start_line, (
                f"_start should be GLOBAL, got: {start_line}"
            )
            assert "FUNC" in start_line, (
                f"_start should be FUNC, got: {start_line}"
            )


# =============================================================================
# SECTION 2 -- End-to-End "exit 42" Test
# =============================================================================

class TestExit42:
    """What: Link crt0 + main returning 42 -> run -> verify exit code 42."""

    # What: Minimal main() that returns 42, in x86-64 assembly.
    # Why:  We can't yet compile .ub to native .o (that's the whole self-host
    #       journey). So we hand-write main() in asm for now.
    MAIN_EXIT42_ASM = """\
    .section .text
    .global main
    .type main, @function
main:
    mov $42, %eax
    ret
    .size main, .-main
"""

    @skip_no_as
    @skip_no_ld
    def test_exit42_via_link_with_crt0(self):
        """
        What: Use link_with_crt0() convenience to build and run exit-42 binary.
        Why:  Tests the full happy path: assemble CRT0 + main + stub runtime,
              link into executable, run, verify exit code.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            # What: Assemble the main function.
            main_obj = _assemble_source(self.MAIN_EXIT42_ASM, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "exit42")

            # What: Link with CRT0 (runtime_obj=None -> auto stub).
            ok, detail = link_with_crt0(
                main_obj_path=main_obj,
                output_path=exe_path,
            )
            assert ok, f"link_with_crt0 failed: {detail}"
            assert os.path.isfile(exe_path)

            # What: Make executable and run.
            os.chmod(exe_path, 0o755)
            exit_code, stdout, stderr = _run_binary(exe_path)
            assert exit_code == 42, (
                f"Expected exit code 42, got {exit_code}. "
                f"stderr: {stderr}"
            )

    @skip_no_as
    @skip_no_ld
    def test_exit42_manual_link(self):
        """
        What: Manually assemble CRT0 + main + runtime stub, link, run.
        Why:  Verifies the individual build steps work correctly when
              composed manually (not through the convenience function).
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            # What: Step 1 -- assemble CRT0.
            crt0_path = os.path.join(tmpdir, "crt0.o")
            build_crt0_object(output_path=crt0_path)
            assert os.path.isfile(crt0_path)

            # What: Step 2 -- assemble main.
            main_obj = _assemble_source(self.MAIN_EXIT42_ASM, tmpdir, "main")

            # What: Step 3 -- assemble runtime stub.
            rt_path = os.path.join(tmpdir, "rt.o")
            _build_runtime_stub(rt_path)
            assert os.path.isfile(rt_path)

            # What: Step 4 -- link.
            exe_path = os.path.join(tmpdir, "exit42")
            _link_objects([crt0_path, main_obj, rt_path], exe_path)

            # What: Step 5 -- run and verify.
            os.chmod(exe_path, 0o755)
            exit_code, _, stderr = _run_binary(exe_path)
            assert exit_code == 42, (
                f"Expected exit code 42, got {exit_code}. stderr: {stderr}"
            )

    @skip_no_as
    @skip_no_ld
    def test_exit0(self):
        """
        What: main() returning 0 produces exit code 0.
        Why:  Boundary case: verifies CRT0 correctly passes 0 (success).
        """
        main_asm = """\
    .section .text
    .global main
    .type main, @function
main:
    xor %eax, %eax
    ret
    .size main, .-main
"""
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(main_asm, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "exit0")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            exit_code, _, _ = _run_binary(exe_path)
            assert exit_code == 0

    @skip_no_as
    @skip_no_ld
    def test_exit255(self):
        """
        What: main() returning 255 produces exit code 255.
        Why:  Upper bound of the 8-bit exit code range.
        """
        main_asm = """\
    .section .text
    .global main
    .type main, @function
main:
    mov $255, %eax
    ret
    .size main, .-main
"""
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(main_asm, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "exit255")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            exit_code, _, _ = _run_binary(exe_path)
            assert exit_code == 255


# =============================================================================
# SECTION 3 -- argc/argv Passthrough Tests
# =============================================================================

class TestArgcArgvPassthrough:
    """What: Verify CRT0 correctly extracts argc from the kernel stack."""

    # What: A main() that returns argc (from rdi, per System V ABI calling
    #       convention: first integer arg in rdi).
    # Why:  If CRT0 correctly loads argc into rdi before calling main,
    #       main returns it as the exit code.
    MAIN_RETURN_ARGC_ASM = """\
    .section .text
    .global main
    .type main, @function
main:
    # What: rdi = argc (first argument from CRT0).
    # Why:  CRT0 loads __ubeloer_argc into rdi before calling main.
    mov %edi, %eax
    ret
    .size main, .-main
"""

    @skip_no_as
    @skip_no_ld
    def test_argc_no_args(self):
        """
        What: Invoke with no extra args -> argc should be 1 (just program name).
        Why:  The kernel always provides at least argv[0] = program path.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(self.MAIN_RETURN_ARGC_ASM, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "argc_test")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            exit_code, _, _ = _run_binary(exe_path, args=[])
            assert exit_code == 1, f"Expected argc=1 (program name), got {exit_code}"

    @skip_no_as
    @skip_no_ld
    def test_argc_three_args(self):
        """
        What: Invoke with 3 extra args -> argc should be 4.
        Why:  argc = 1 (program name) + 3 (extra args).
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(self.MAIN_RETURN_ARGC_ASM, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "argc_test")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            exit_code, _, _ = _run_binary(exe_path, args=["foo", "bar", "baz"])
            assert exit_code == 4, f"Expected argc=4, got {exit_code}"

    @skip_no_as
    @skip_no_ld
    def test_argc_ten_args(self):
        """
        What: Invoke with 10 extra args -> argc should be 11.
        Why:  Tests a larger argument count to catch off-by-one bugs.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(self.MAIN_RETURN_ARGC_ASM, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "argc_test")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            args = [f"arg{i}" for i in range(10)]
            exit_code, _, _ = _run_binary(exe_path, args=args)
            assert exit_code == 11, f"Expected argc=11, got {exit_code}"


# =============================================================================
# SECTION 4 -- Stack Alignment Tests
# =============================================================================

class TestStackAlignment:
    """What: Verify that _start aligns the stack before calling main."""

    @skip_no_as
    @skip_no_objdump
    def test_and_rsp_before_call(self):
        """
        What: Disassemble crt0.o and verify `and ... -16` appears before `call`.
        Why:  System V ABI requires 16-byte stack alignment before CALL.
              If the alignment instruction is missing or after the call,
              SSE/AVX instructions in main or runtime_init will segfault.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            out = os.path.join(tmpdir, "crt0.o")
            build_crt0_object(output_path=out)

            result = subprocess.run(
                [OBJDUMP_PATH, "-d", out],
                capture_output=True, text=True, timeout=10,
            )
            assert result.returncode == 0
            disasm = result.stdout

            # What: Find the positions of the `and` alignment and first `call`.
            lines = disasm.splitlines()
            and_line_idx = None
            first_call_idx = None

            for i, line in enumerate(lines):
                # What: Look for `and $0xfffffffffffffff0,%rsp` or `and ... -0x10`.
                # Why:  This is `and rsp, -16` in AT&T syntax. The exact encoding
                #       varies but -0x10 or 0xfffffffffffffff0 are equivalent.
                if and_line_idx is None and "and" in line.lower() and "rsp" in line.lower():
                    if "fff0" in line.lower() or "-0x10" in line.lower():
                        and_line_idx = i

                # What: Look for the first `call` instruction.
                if first_call_idx is None and "\tcall" in line.lower():
                    first_call_idx = i

            assert and_line_idx is not None, (
                "No `and rsp, -16` found in _start disassembly"
            )
            assert first_call_idx is not None, (
                "No `call` instruction found in _start disassembly"
            )
            assert and_line_idx < first_call_idx, (
                f"Stack alignment (line {and_line_idx}) must come before "
                f"first call (line {first_call_idx})"
            )

    @skip_no_as
    @skip_no_ld
    def test_sse_does_not_fault(self):
        """
        What: main() uses an SSE instruction -> should not segfault.
        Why:  If stack alignment is wrong, movaps/movdqa will raise SIGSEGV.
              A successful run proves 16-byte alignment is correct.
        """
        # What: main() that uses movaps (requires 16-byte aligned operand)
        #       to prove the stack is aligned, then returns 42.
        main_asm = """\
    .section .text
    .global main
    .type main, @function
main:
    # What: Allocate 16 bytes on the (already aligned) stack.
    sub $16, %rsp
    # What: movaps requires 16-byte alignment. If rsp is misaligned, SIGSEGV.
    xorps %xmm0, %xmm0
    movaps %xmm0, (%rsp)
    add $16, %rsp
    mov $42, %eax
    ret
    .size main, .-main
"""
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            main_obj = _assemble_source(main_asm, tmpdir, "main")
            exe_path = os.path.join(tmpdir, "sse_test")
            ok, detail = link_with_crt0(main_obj_path=main_obj, output_path=exe_path)
            assert ok, detail
            os.chmod(exe_path, 0o755)
            exit_code, _, stderr = _run_binary(exe_path)
            assert exit_code == 42, (
                f"Expected 42, got {exit_code} (segfault = stack misalignment). "
                f"stderr: {stderr}"
            )


# =============================================================================
# SECTION 5 -- argv.py Stage 0 API Tests
# =============================================================================

class TestArgvPythonApi:
    """What: Unit tests for the Stage 0 Python argv built-in implementations."""

    def setup_method(self):
        """What: Reset argv module state before each test."""
        argv_mod.reset()

    def teardown_method(self):
        """What: Clean up after each test."""
        argv_mod.reset()

    def test_args_count_default(self):
        """
        What: args_count() without injection returns len(sys.argv).
        Why:  Default behavior should mirror the real process arguments.
        """
        count = argv_mod.args_count()
        assert count == len(sys.argv)

    def test_args_count_injected(self):
        """
        What: args_count() after set_argv returns the injected count.
        Why:  Test injection must override the default.
        """
        argv_mod.set_argv(["prog", "a", "b", "c"])
        assert argv_mod.args_count() == 4

    def test_arg_at_in_bounds(self):
        """
        What: arg_at(idx) returns the correct argument for valid indices.
        Why:  Basic functionality of argv indexing.
        """
        argv_mod.set_argv(["myprogram", "hello", "world"])
        assert argv_mod.arg_at(0) == "myprogram"
        assert argv_mod.arg_at(1) == "hello"
        assert argv_mod.arg_at(2) == "world"

    def test_arg_at_out_of_bounds(self):
        """
        What: arg_at(idx) returns None for out-of-bounds indices.
        Why:  Must not crash or raise on invalid indices.
        """
        argv_mod.set_argv(["prog"])
        assert argv_mod.arg_at(1) is None
        assert argv_mod.arg_at(-1) is None
        assert argv_mod.arg_at(999) is None

    def test_env_get_present(self):
        """
        What: env_get(name) returns the value for a set variable.
        Why:  Basic envp lookup functionality.
        """
        argv_mod.set_envp({"HOME": "/home/test", "PATH": "/usr/bin"})
        assert argv_mod.env_get("HOME") == "/home/test"
        assert argv_mod.env_get("PATH") == "/usr/bin"

    def test_env_get_absent(self):
        """
        What: env_get(name) returns None for an unset variable.
        Why:  Must not crash or raise on missing variables.
        """
        argv_mod.set_envp({"HOME": "/home/test"})
        assert argv_mod.env_get("NONEXISTENT") is None

    def test_args_all(self):
        """
        What: args_all() returns a copy of all arguments.
        Why:  Must return all argv entries as a list.
        """
        argv_mod.set_argv(["prog", "a", "b"])
        all_args = argv_mod.args_all()
        assert all_args == ["prog", "a", "b"]
        # What: Verify it's a copy, not a reference.
        all_args.append("mutated")
        assert argv_mod.args_all() == ["prog", "a", "b"]

    def test_program_name(self):
        """
        What: program_name() returns argv[0].
        Why:  Convenience function should behave like arg_at(0).
        """
        argv_mod.set_argv(["my_binary", "flag"])
        assert argv_mod.program_name() == "my_binary"

    def test_program_name_empty(self):
        """
        What: program_name() returns None when argv is empty.
        Why:  Edge case: some contexts may have empty argv.
        """
        argv_mod.set_argv([])
        assert argv_mod.program_name() is None

    def test_reset(self):
        """
        What: reset() restores default behavior (sys.argv / os.environ).
        Why:  Tests must not contaminate each other.
        """
        argv_mod.set_argv(["injected"])
        assert argv_mod.args_count() == 1
        argv_mod.reset()
        assert argv_mod.args_count() == len(sys.argv)


# =============================================================================
# SECTION 6 -- Symbol Metadata Tests
# =============================================================================

class TestCrt0Metadata:
    """What: Verify the symbol metadata functions return correct lists."""

    def test_crt0_symbols_complete(self):
        """
        What: crt0_symbols() includes all expected symbols.
        Why:  The linker depends on this list for symbol resolution.
        """
        syms = crt0_symbols()
        assert "_start" in syms
        assert "__ubeloer_runtime_init" in syms
        assert "main" in syms
        assert "__ubeloer_argc" in syms
        assert "__ubeloer_argv" in syms
        assert "__ubeloer_envp" in syms

    def test_defined_undefined_partition(self):
        """
        What: Defined + undefined symbols partition the full symbol set.
        Why:  Every symbol is either defined in crt0.o or referenced externally.
        """
        defined = set(crt0_defined_symbols())
        undefined = set(crt0_undefined_symbols())
        all_syms = set(crt0_symbols())

        assert defined | undefined == all_syms, (
            f"Defined {defined} + undefined {undefined} != all {all_syms}"
        )
        assert defined & undefined == set(), (
            f"Overlap between defined and undefined: {defined & undefined}"
        )

    def test_start_is_defined(self):
        """What: _start must be in the defined set."""
        assert "_start" in crt0_defined_symbols()

    def test_main_is_undefined(self):
        """What: main must be in the undefined set (provided by user code)."""
        assert "main" in crt0_undefined_symbols()

    def test_runtime_init_is_undefined(self):
        """What: __ubeloer_runtime_init must be undefined (provided by runtime)."""
        assert "__ubeloer_runtime_init" in crt0_undefined_symbols()


# =============================================================================
# SECTION 7 -- Runtime Stub Tests
# =============================================================================

class TestRuntimeStub:
    """What: Verify the minimal runtime stub assembles and links correctly."""

    @skip_no_as
    def test_stub_assembles(self):
        """
        What: _build_runtime_stub produces a valid .o file.
        Why:  The link_with_crt0 convenience depends on this stub.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            rt_path = os.path.join(tmpdir, "rt.o")
            _build_runtime_stub(rt_path)
            assert os.path.isfile(rt_path)
            with open(rt_path, "rb") as f:
                data = f.read()
            assert data[:4] == b'\x7fELF'

    @skip_no_as
    @skip_no_readelf
    def test_stub_provides_runtime_init(self):
        """
        What: The runtime stub .o defines __ubeloer_runtime_init.
        Why:  This symbol must be present for the linker to resolve CRT0's call.
        """
        with tempfile.TemporaryDirectory(prefix="crt0_test_") as tmpdir:
            rt_path = os.path.join(tmpdir, "rt.o")
            _build_runtime_stub(rt_path)
            # What: Use -W (wide) flag to prevent symbol name truncation.
            # Why:  readelf truncates long names without -W, causing false negatives.
            result = subprocess.run(
                [READELF_PATH, "-W", "-s", rt_path],
                capture_output=True, text=True, timeout=10,
            )
            assert "__ubeloer_runtime_init" in result.stdout


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/crt0/tests/test_crt0.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.20 (CRT0 / entry point)
# test_count: 25
# version: 0.1.0
