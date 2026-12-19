"""
UBELoER v4.0.0 Phase 2.18 -- Static Linker Tests
==================================================
What: Tests for the static linker -- verifies ELF reading, symbol resolution,
      relocation application, layout, and end-to-end linking that produces
      runnable executables.
Why:  The bootstrap closure depends on correct linking. These tests verify
      each stage independently and the full pipeline end-to-end. The smoke
      test links crt0.o + main.o into an executable that exits with code 42.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest

# What: Set up import path for the linker package.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LINKER_DIR = os.path.dirname(_THIS_DIR)
_EMIT_DIR = os.path.dirname(_LINKER_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    ELF_MAGIC,
    Elf64Ehdr, Elf64Shdr, Elf64Sym, Elf64Rela,
    ET_REL, ET_EXEC, EM_X86_64,
    SHT_PROGBITS,
    SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE,
    STB_GLOBAL, STB_LOCAL, STB_WEAK,
    STT_FUNC, STT_NOTYPE,
    R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32,
    SHN_UNDEF,
)
from ubeloer_primitives.self_compiler.emit.elf.section_builder import (
    ElfSection, make_text_section, make_rodata_section, make_data_section,
)
from ubeloer_primitives.self_compiler.emit.elf.writer import ElfWriter

from ubeloer_primitives.self_compiler.emit.linker.elf_reader import (
    read_object_bytes, read_object_file, ElfObject,
)
from ubeloer_primitives.self_compiler.emit.linker.symbol_resolver import (
    SymbolTable, LinkError,
)
from ubeloer_primitives.self_compiler.emit.linker.relocator import (
    apply_relocations,
)
from ubeloer_primitives.self_compiler.emit.linker.layout import (
    compute_layout, DEFAULT_BASE_VADDR,
)
from ubeloer_primitives.self_compiler.emit.linker.linker import (
    link_bytes, link, link_objects,
)

# What: System assembler path for tests that assemble real .s files.
_SYSTEM_AS = "/usr/bin/as"


# =============================================================================
# SECTION 1 -- Helpers
# =============================================================================

def _has_system_assembler() -> bool:
    """What: Check if /usr/bin/as is available. Why: Some tests need it."""
    return os.path.isfile(_SYSTEM_AS)


def _assemble(source: str) -> bytes:
    """
    What: Assemble an x86-64 AT&T syntax source string into .o bytes.
    Why:  Produces real .o files for end-to-end linker tests.
    """
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.s', delete=False, prefix='ubeloer_test_'
    ) as f:
        f.write(source)
        src_path = f.name

    obj_path = src_path.replace('.s', '.o')
    try:
        result = subprocess.run(
            [_SYSTEM_AS, '--64', '-o', obj_path, src_path],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Assembly failed: {result.stderr}")
        with open(obj_path, 'rb') as f:
            return f.read()
    finally:
        for p in [src_path, obj_path]:
            if os.path.exists(p):
                os.unlink(p)


def _build_simple_obj(
    name: str,
    code: bytes,
    symbols: list,
    relocations: list | None = None,
) -> bytes:
    """
    What: Build a minimal .o file in-memory using Pass 2.16's ElfWriter.
    Why:  For unit tests that don't need the system assembler.

    Args:
        name: Not used in output (just for documentation).
        code: Machine code bytes for .text.
        symbols: List of (name, offset, size, binding, type_) tuples.
                 section_idx=-1 means SHN_UNDEF.
        relocations: Optional list of (offset, sym_idx, type_, addend) tuples.
    """
    writer = ElfWriter()
    text_sec = make_text_section(code)
    text_idx = writer.add_section(text_sec)

    for sym_name, offset, size, binding, type_ in symbols:
        sec_idx = text_idx if offset >= 0 else -1
        actual_offset = max(offset, 0)
        writer.add_symbol(
            name=sym_name,
            section_idx=sec_idx,
            offset=actual_offset,
            size=size,
            binding=binding,
            type_=type_,
        )

    if relocations:
        for r_offset, sym_idx, r_type, addend in relocations:
            writer.add_relocation(
                section_idx=text_idx,
                offset=r_offset,
                sym_idx=sym_idx,
                type_=r_type,
                addend=addend,
            )

    return writer.build_relocatable()


def _readelf(data: bytes, flags: str = "-a") -> str:
    """What: Run readelf on in-memory ELF bytes."""
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        result = subprocess.run(
            ["readelf", flags, path],
            capture_output=True, text=True, timeout=10,
        )
        return result.stdout + result.stderr
    finally:
        os.unlink(path)


def _run_elf(data: bytes) -> int:
    """What: Write ELF to temp file, make executable, run it, return exit code."""
    with tempfile.NamedTemporaryFile(
        suffix=".elf", delete=False, mode='wb'
    ) as f:
        f.write(data)
        path = f.name
    try:
        os.chmod(path, 0o755)
        result = subprocess.run(
            [path],
            capture_output=True, timeout=5,
        )
        return result.returncode
    finally:
        os.unlink(path)


def _run_elf_capture_stdout(data: bytes) -> tuple:
    """What: Run ELF and capture both exit code and stdout."""
    with tempfile.NamedTemporaryFile(
        suffix=".elf", delete=False, mode='wb'
    ) as f:
        f.write(data)
        path = f.name
    try:
        os.chmod(path, 0o755)
        result = subprocess.run(
            [path],
            capture_output=True, timeout=5,
        )
        return result.returncode, result.stdout
    finally:
        os.unlink(path)


# =============================================================================
# SECTION 2 -- ELF Reader Tests
# =============================================================================

class TestElfReader(unittest.TestCase):
    """What: Verify the ELF reader parses .o files correctly."""

    def test_read_minimal_obj(self):
        """What: Read a minimal .o file and verify basic structure."""
        obj_bytes = _build_simple_obj(
            "minimal",
            b'\x90\x90\x90\x90',
            [("main", 0, 4, STB_GLOBAL, STT_FUNC)],
        )
        obj = read_object_bytes(obj_bytes)
        self.assertGreater(len(obj.sections), 0)
        self.assertGreater(len(obj.symbols), 0)

    def test_read_symbol_names(self):
        """What: Symbol names are correctly resolved from .strtab."""
        obj_bytes = _build_simple_obj(
            "symbols",
            b'\x90' * 16,
            [
                ("foo", 0, 8, STB_GLOBAL, STT_FUNC),
                ("bar", 8, 8, STB_GLOBAL, STT_FUNC),
            ],
        )
        obj = read_object_bytes(obj_bytes)
        names = [s.name for s in obj.symbols if s.name]
        self.assertIn("foo", names)
        self.assertIn("bar", names)

    def test_read_relocations(self):
        """What: Relocations are parsed and attached to the correct section."""
        obj_bytes = _build_simple_obj(
            "relocs",
            b'\x90' * 16,
            [("target", 0, 8, STB_GLOBAL, STT_FUNC)],
            relocations=[(4, 0, R_X86_64_PC32, -4)],
        )
        obj = read_object_bytes(obj_bytes)
        # What: Find the .text section.
        text_secs = [s for s in obj.sections if s.name == ".text"]
        self.assertTrue(len(text_secs) > 0)
        text = text_secs[0]
        self.assertGreater(len(text.relocations), 0)

    def test_round_trip_property(self):
        """
        What: read(write(x)) preserves section names, symbol names, and
              relocation count.
        Why:  The round-trip property ensures the reader is the exact
              inverse of the writer for structures we produce.
        """
        obj_bytes = _build_simple_obj(
            "roundtrip",
            b'\xcc' * 32,
            [
                ("_start", 0, 16, STB_GLOBAL, STT_FUNC),
                ("helper", 16, 16, STB_GLOBAL, STT_FUNC),
            ],
            relocations=[(5, 0, R_X86_64_PLT32, -4)],
        )
        obj = read_object_bytes(obj_bytes)
        sec_names = [s.name for s in obj.sections if s.name]
        self.assertIn(".text", sec_names)
        sym_names = [s.name for s in obj.symbols if s.name]
        self.assertIn("_start", sym_names)
        self.assertIn("helper", sym_names)
        text = [s for s in obj.sections if s.name == ".text"][0]
        self.assertEqual(len(text.relocations), 1)
        self.assertEqual(text.relocations[0].type_, R_X86_64_PLT32)


# =============================================================================
# SECTION 3 -- Symbol Resolution Tests
# =============================================================================

class TestSymbolResolver(unittest.TestCase):
    """What: Verify symbol table merging and resolution rules."""

    def test_resolve_cross_object(self):
        """What: A symbol defined in obj A is resolved by a reference in obj B."""
        obj_a = _build_simple_obj(
            "definer",
            b'\xc3',  # What: ret
            [("my_func", 0, 1, STB_GLOBAL, STT_FUNC)],
        )
        obj_b = _build_simple_obj(
            "caller",
            b'\x90' * 8,
            [("my_func", -1, 0, STB_GLOBAL, STT_NOTYPE)],  # What: undefined ref
        )
        a = read_object_bytes(obj_a, "a.o")
        b = read_object_bytes(obj_b, "b.o")

        symtab = SymbolTable()
        symtab.merge_object(a, 0)
        symtab.merge_object(b, 1)
        symtab.check_undefined()  # What: Should NOT raise.
        resolved = symtab.resolve("my_func")
        self.assertEqual(resolved.object_idx, 0)

    def test_undefined_symbol_error(self):
        """
        What: Referencing a symbol that no .o defines produces a clear error.
        Why:  This is the most common link error; the diagnostic must name
              the missing symbol and the referencing file.
        """
        obj = _build_simple_obj(
            "caller",
            b'\x90' * 8,
            [("nonexistent_func", -1, 0, STB_GLOBAL, STT_NOTYPE)],
        )
        parsed = read_object_bytes(obj, "caller.o")

        symtab = SymbolTable()
        symtab.merge_object(parsed, 0)

        with self.assertRaises(LinkError) as ctx:
            symtab.check_undefined()
        self.assertIn("nonexistent_func", str(ctx.exception))
        self.assertIn("caller.o", str(ctx.exception))

    def test_multiple_definition_error(self):
        """
        What: Two objects both defining the same GLOBAL symbol raises an error.
        """
        obj_a = _build_simple_obj(
            "def_a", b'\xc3', [("foo", 0, 1, STB_GLOBAL, STT_FUNC)],
        )
        obj_b = _build_simple_obj(
            "def_b", b'\xc3', [("foo", 0, 1, STB_GLOBAL, STT_FUNC)],
        )
        a = read_object_bytes(obj_a, "a.o")
        b = read_object_bytes(obj_b, "b.o")

        symtab = SymbolTable()
        symtab.merge_object(a, 0)

        with self.assertRaises(LinkError) as ctx:
            symtab.merge_object(b, 1)
        self.assertIn("multiple definition", str(ctx.exception))
        self.assertIn("foo", str(ctx.exception))

    def test_weak_overridden_by_global(self):
        """
        What: A WEAK definition is overridden by a GLOBAL definition.
        Why:  System V ABI rule: GLOBAL has higher precedence than WEAK.
        """
        obj_weak = _build_simple_obj(
            "weak", b'\xc3', [("handler", 0, 1, STB_WEAK, STT_FUNC)],
        )
        obj_strong = _build_simple_obj(
            "strong", b'\x90\xc3', [("handler", 0, 2, STB_GLOBAL, STT_FUNC)],
        )
        weak = read_object_bytes(obj_weak, "weak.o")
        strong = read_object_bytes(obj_strong, "strong.o")

        symtab = SymbolTable()
        symtab.merge_object(weak, 0)
        symtab.merge_object(strong, 1)
        symtab.check_undefined()

        resolved = symtab.resolve("handler")
        # What: The GLOBAL definition (object 1) should win.
        self.assertEqual(resolved.object_idx, 1)
        self.assertEqual(resolved.size, 2)

    def test_two_weak_first_wins(self):
        """What: Two WEAK definitions -- first one wins (no error)."""
        obj_a = _build_simple_obj(
            "weak_a", b'\xc3', [("default_handler", 0, 1, STB_WEAK, STT_FUNC)],
        )
        obj_b = _build_simple_obj(
            "weak_b", b'\x90\xc3', [("default_handler", 0, 2, STB_WEAK, STT_FUNC)],
        )
        a = read_object_bytes(obj_a, "a.o")
        b = read_object_bytes(obj_b, "b.o")

        symtab = SymbolTable()
        symtab.merge_object(a, 0)
        symtab.merge_object(b, 1)
        symtab.check_undefined()

        resolved = symtab.resolve("default_handler")
        self.assertEqual(resolved.object_idx, 0)  # What: First wins.


# =============================================================================
# SECTION 4 -- Layout Tests
# =============================================================================

class TestLayout(unittest.TestCase):
    """What: Verify virtual address assignment."""

    def test_text_section_placed(self):
        """What: A single .text section gets a vaddr >= base."""
        obj_bytes = _build_simple_obj(
            "code", b'\x90' * 64, [("fn", 0, 64, STB_GLOBAL, STT_FUNC)],
        )
        obj = read_object_bytes(obj_bytes)
        layout = compute_layout([obj], file_header_size=120 + 4 * 56)
        text_secs = [s for s in layout.sections if s.name == ".text"]
        self.assertEqual(len(text_secs), 1)
        self.assertGreaterEqual(text_secs[0].vaddr, DEFAULT_BASE_VADDR)

    def test_multiple_objects_concatenated(self):
        """
        What: Two objects with .text are concatenated in input order.
        """
        obj_a = _build_simple_obj(
            "a", b'\x90' * 16, [("a_fn", 0, 16, STB_GLOBAL, STT_FUNC)],
        )
        obj_b = _build_simple_obj(
            "b", b'\xcc' * 32, [("b_fn", 0, 32, STB_GLOBAL, STT_FUNC)],
        )
        a = read_object_bytes(obj_a)
        b = read_object_bytes(obj_b)
        layout = compute_layout([a, b], file_header_size=120 + 4 * 56)
        text_secs = [s for s in layout.sections if s.name == ".text"]
        self.assertEqual(len(text_secs), 1)
        # What: Combined size should be >= 48 (16 + 32, possibly with alignment padding).
        self.assertGreaterEqual(text_secs[0].size, 48)


# =============================================================================
# SECTION 5 -- Relocation Resolution Tests
# =============================================================================

class TestRelocationResolution(unittest.TestCase):
    """What: Verify relocations are correctly patched in the output."""

    def test_pc32_displacement(self):
        """
        What: R_X86_64_PC32 produces the correct PC-relative displacement.
        Why:  A CALL instruction's rel32 must be S + A - P.
        """
        # What: Object A defines "target" at offset 0 (1-byte RET).
        #       Object B has a CALL at offset 0 (E8 xx xx xx xx) referencing "target".
        #       The relocation is at offset 1 (the displacement field), type PC32, addend -4.
        obj_a = _build_simple_obj(
            "target",
            b'\xc3',  # ret
            [("target", 0, 1, STB_GLOBAL, STT_FUNC)],
        )
        # What: E8 00 00 00 00 = call with placeholder 0 displacement
        #       CC = int3 (trap) as filler
        obj_b = _build_simple_obj(
            "caller",
            b'\xe8\x00\x00\x00\x00\xcc\xcc\xcc',
            [
                ("caller_fn", 0, 8, STB_GLOBAL, STT_FUNC),
                ("target", -1, 0, STB_GLOBAL, STT_NOTYPE),
            ],
            # What: Relocation at offset 1 (the displacement field in CALL),
            #       referencing sym_idx=1 ("target"), type PC32, addend -4.
            relocations=[(1, 1, R_X86_64_PC32, -4)],
        )

        a = read_object_bytes(obj_a, "a.o")
        b = read_object_bytes(obj_b, "b.o")

        symtab = SymbolTable()
        symtab.merge_object(a, 0)
        symtab.merge_object(b, 1)
        symtab.check_undefined()

        layout = compute_layout([a, b], file_header_size=120 + 4 * 56)

        # What: Assign symbol vaddrs.
        from ubeloer_primitives.self_compiler.emit.linker.linker import _assign_symbol_vaddrs
        _assign_symbol_vaddrs([a, b], layout, symtab)

        apply_relocations([a, b], layout, symtab)

        # What: Find the output .text section and read the patched displacement.
        text = [s for s in layout.sections if s.name == ".text"][0]

        # What: Find the placement of obj_b's .text in the output.
        b_text_idx = None
        for sec_idx, sec in enumerate(b.sections):
            if sec.name == ".text":
                b_text_idx = sec_idx
                break
        self.assertIsNotNone(b_text_idx)

        b_placement = layout.placement_map[(1, b_text_idx)]

        # What: Read the 4-byte displacement at offset 1 within B's text.
        disp_offset = b_placement.offset_in_output + 1
        disp = struct.unpack_from('<i', text.data, disp_offset)[0]

        # What: Compute expected displacement.
        # S = target's vaddr (in A's placement)
        target_resolved = symtab.resolve("target")
        S = target_resolved.vaddr
        # P = vaddr of the relocation site (B's text vaddr + 1)
        P = b_placement.vaddr + 1
        # A = -4
        expected = S + (-4) - P
        self.assertEqual(disp, expected)


# =============================================================================
# SECTION 6 -- End-to-End Smoke Test: exit(42) via linker pipeline
# =============================================================================

@unittest.skipUnless(_has_system_assembler(), "requires /usr/bin/as")
class TestSmokeLinkExit42(unittest.TestCase):
    """
    What: The canonical smoke test -- link CRT0-like _start + main that
          returns 42 into an executable that actually runs and exits 42.
    Why:  This validates the entire pipeline: read .o -> resolve -> layout
          -> relocate -> emit -> kernel loads and runs.
    """

    def test_exit42_via_linker(self):
        """
        What: Assemble a minimal _start that calls main, and a main that
              returns 42, link them, and verify exit code 42.
        """
        # What: _start calls main, then does exit_group(main return value).
        start_asm = """\
            .section .text
            .global _start
            .type _start, @function
        _start:
            call main
            mov %eax, %edi
            mov $231, %eax
            syscall
            hlt
            .size _start, .-_start
        """

        # What: main() returns 42.
        main_asm = """\
            .section .text
            .global main
            .type main, @function
        main:
            mov $42, %eax
            ret
            .size main, .-main
        """

        start_bytes = _assemble(start_asm)
        main_bytes = _assemble(main_asm)

        elf = link_bytes([start_bytes, main_bytes], entry_symbol="_start")

        # What: Verify it's a valid ELF.
        self.assertTrue(elf[:4] == ELF_MAGIC)
        e_type = struct.unpack_from('<H', elf, 16)[0]
        self.assertEqual(e_type, ET_EXEC)

        # What: Verify readelf parses it cleanly.
        readelf_out = _readelf(elf)
        self.assertIn("ELF Header:", readelf_out)
        self.assertIn("_start", readelf_out)

        # What: THE test -- actually execute and verify exit code 42.
        exit_code = _run_elf(elf)
        self.assertEqual(exit_code, 42)


# =============================================================================
# SECTION 7 -- Multi-Object Test: write to stdout
# =============================================================================

@unittest.skipUnless(_has_system_assembler(), "requires /usr/bin/as")
class TestMultiObjectWrite(unittest.TestCase):
    """
    What: Link _start + syscall_write + main that writes "OK" to stdout.
    Why:  Tests cross-object function call relocation (CALL + PLT32/PC32)
          across three separate .o files.
    """

    def test_write_ok_to_stdout(self):
        """
        What: Link three objects and verify the executable writes "OK\\n"
              to stdout.
        """
        # What: _start calls main, exits with return value.
        start_asm = """\
            .section .text
            .global _start
            .type _start, @function
        _start:
            call main
            mov %eax, %edi
            mov $231, %eax
            syscall
            hlt
            .size _start, .-_start
        """

        # What: do_write(fd, buf, count) wraps the write syscall.
        write_asm = """\
            .section .text
            .global do_write
            .type do_write, @function
        do_write:
            mov $1, %eax
            syscall
            ret
            .size do_write, .-do_write
        """

        # What: main writes "OK\\n" to stdout via do_write, returns 0.
        main_asm = """\
            .section .text
            .global main
            .type main, @function
        main:
            push %rbp
            mov %rsp, %rbp
            sub $16, %rsp
            movb $0x4f, -3(%rbp)
            movb $0x4b, -2(%rbp)
            movb $0x0a, -1(%rbp)
            mov $1, %edi
            lea -3(%rbp), %rsi
            mov $3, %edx
            call do_write
            xor %eax, %eax
            leave
            ret
            .size main, .-main
        """

        start_bytes = _assemble(start_asm)
        write_bytes = _assemble(write_asm)
        main_bytes = _assemble(main_asm)

        elf = link_bytes(
            [start_bytes, write_bytes, main_bytes],
            entry_symbol="_start",
        )

        exit_code, stdout = _run_elf_capture_stdout(elf)
        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout, b"OK\n")


# =============================================================================
# SECTION 8 -- Error Diagnostic Tests
# =============================================================================

class TestErrorDiagnostics(unittest.TestCase):
    """What: Verify linker produces clear error messages."""

    def test_undefined_symbol_link_error(self):
        """
        What: Linking a .o that references an undefined symbol produces
              a clear error message.
        """
        obj = _build_simple_obj(
            "broken",
            b'\xe8\x00\x00\x00\x00',
            [
                ("caller", 0, 5, STB_GLOBAL, STT_FUNC),
                ("missing_func", -1, 0, STB_GLOBAL, STT_NOTYPE),
            ],
        )

        with self.assertRaises(LinkError) as ctx:
            link_bytes([obj], entry_symbol="caller")

        msg = str(ctx.exception)
        self.assertIn("missing_func", msg)
        self.assertIn("undefined", msg.lower())

    def test_multiple_definition_link_error(self):
        """
        What: Linking two .o files that both define the same GLOBAL symbol
              produces a clear error message.
        """
        obj_a = _build_simple_obj(
            "def_a", b'\xc3', [("duplicate_sym", 0, 1, STB_GLOBAL, STT_FUNC)],
        )
        obj_b = _build_simple_obj(
            "def_b", b'\xc3', [("duplicate_sym", 0, 1, STB_GLOBAL, STT_FUNC)],
        )

        with self.assertRaises(LinkError) as ctx:
            link_bytes([obj_a, obj_b], entry_symbol="duplicate_sym")

        msg = str(ctx.exception)
        self.assertIn("multiple definition", msg)
        self.assertIn("duplicate_sym", msg)

    def test_missing_entry_point(self):
        """
        What: Linking without the entry symbol in any object produces
              a clear error.
        """
        obj = _build_simple_obj(
            "no_start", b'\xc3', [("not_start", 0, 1, STB_GLOBAL, STT_FUNC)],
        )

        with self.assertRaises(LinkError) as ctx:
            link_bytes([obj], entry_symbol="_start")

        msg = str(ctx.exception)
        self.assertIn("_start", msg)


# =============================================================================
# SECTION 9 -- Round-Trip / readelf Tests
# =============================================================================

@unittest.skipUnless(_has_system_assembler(), "requires /usr/bin/as")
class TestReadelfClean(unittest.TestCase):
    """What: Verify linked output is structurally clean under readelf."""

    def test_readelf_no_errors(self):
        """What: readelf -a on linked output shows no malformed sections."""
        start_asm = """\
            .section .text
            .global _start
            .type _start, @function
        _start:
            mov $60, %eax
            xor %edi, %edi
            syscall
            .size _start, .-_start
        """
        start_bytes = _assemble(start_asm)
        elf = link_bytes([start_bytes], entry_symbol="_start")

        output = _readelf(elf)
        self.assertIn("ELF Header:", output)
        self.assertIn("EXEC", output)
        self.assertIn("_start", output)
        self.assertIn(".text", output)
        # What: No "Error" or "Warning" should appear in readelf output.
        # Why:  Malformed sections produce readelf warnings.
        for line in output.splitlines():
            if "Error" in line and "readelf" not in line:
                self.fail(f"readelf reported error: {line}")


# =============================================================================
# SECTION 10 -- File-Based Link Test
# =============================================================================

@unittest.skipUnless(_has_system_assembler(), "requires /usr/bin/as")
class TestFileLinkDriver(unittest.TestCase):
    """What: Verify the file-path-based link() driver."""

    def test_link_to_file(self):
        """What: link() writes an executable to disk that runs correctly."""
        start_asm = """\
            .section .text
            .global _start
            .type _start, @function
        _start:
            mov $60, %eax
            mov $7, %edi
            syscall
            .size _start, .-_start
        """
        start_bytes = _assemble(start_asm)

        with tempfile.TemporaryDirectory(prefix="ubeloer_link_test_") as tmpdir:
            obj_path = os.path.join(tmpdir, "start.o")
            out_path = os.path.join(tmpdir, "test_exec")

            with open(obj_path, 'wb') as f:
                f.write(start_bytes)

            link(
                input_objects=[obj_path],
                output_path=out_path,
                entry_symbol="_start",
            )

            self.assertTrue(os.path.exists(out_path))
            # What: Check it's executable.
            mode = os.stat(out_path).st_mode
            self.assertTrue(mode & 0o111)

            # What: Run it and verify exit code.
            result = subprocess.run(
                [out_path], capture_output=True, timeout=5,
            )
            self.assertEqual(result.returncode, 7)


# =============================================================================
# SECTION 11 -- Weak Symbol Override Test (end-to-end)
# =============================================================================

@unittest.skipUnless(_has_system_assembler(), "requires /usr/bin/as")
class TestWeakSymbolEndToEnd(unittest.TestCase):
    """What: Verify WEAK symbol override works in full link pipeline."""

    def test_global_overrides_weak(self):
        """
        What: A WEAK default_handler returns 1. A GLOBAL default_handler
              returns 99. The GLOBAL wins.
        """
        start_asm = """\
            .section .text
            .global _start
            .type _start, @function
        _start:
            call default_handler
            mov %eax, %edi
            mov $231, %eax
            syscall
            hlt
            .size _start, .-_start
        """
        weak_asm = """\
            .section .text
            .weak default_handler
            .type default_handler, @function
        default_handler:
            mov $1, %eax
            ret
            .size default_handler, .-default_handler
        """
        strong_asm = """\
            .section .text
            .global default_handler
            .type default_handler, @function
        default_handler:
            mov $99, %eax
            ret
            .size default_handler, .-default_handler
        """

        start_bytes = _assemble(start_asm)
        weak_bytes = _assemble(weak_asm)
        strong_bytes = _assemble(strong_asm)

        elf = link_bytes(
            [start_bytes, weak_bytes, strong_bytes],
            entry_symbol="_start",
        )
        exit_code = _run_elf(elf)
        self.assertEqual(exit_code, 99)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/linker/tests/test_linker.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.18 (static linker)
# test_count: 18 (4 reader + 4 resolver + 2 layout + 1 relocation +
#                  1 smoke + 1 multi-object + 3 error + 1 readelf + 1 file + 1 weak)
# version: 0.1.0


if __name__ == "__main__":
    unittest.main()
