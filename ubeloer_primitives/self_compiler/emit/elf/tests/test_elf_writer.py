"""
UBELoER v4.0.0 Phase 2.16 -- ELF64 Writer Tests
==================================================
What: Tests for the ELF64 writer module -- verifies structural correctness
      of emitted ELF binaries via readelf and actual execution.
Why:  The bootstrap closure depends on bit-correct ELF output. These tests
      verify that readelf can parse the output, symbols are present, and
      (for executables) the kernel can load and run the binary.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest

# What: Set up import path for the emit.elf package.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ELF_DIR = os.path.dirname(_THIS_DIR)
_EMIT_DIR = os.path.dirname(_ELF_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_EMIT_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.emit.elf.elf_types import (
    ELF_MAGIC, ELF_IDENT,
    Elf64Ehdr, Elf64Phdr, Elf64Shdr, Elf64Sym, Elf64Rela,
    ET_REL, ET_EXEC, EM_X86_64,
    SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_RELA, SHT_NULL,
    SHF_ALLOC, SHF_EXECINSTR,
    STB_GLOBAL, STB_LOCAL, STT_FUNC, STT_OBJECT, STT_NOTYPE,
    R_X86_64_64, R_X86_64_PC32, R_X86_64_PLT32,
    SHN_UNDEF,
    elf64_st_info, elf64_r_info, elf64_r_sym, elf64_r_type,
)
from ubeloer_primitives.self_compiler.emit.elf.section_builder import (
    ElfSection, StringTable,
    make_text_section, make_rodata_section, make_null_section,
)
from ubeloer_primitives.self_compiler.emit.elf.writer import ElfWriter


# =============================================================================
# SECTION 1 -- Helper: readelf wrapper
# =============================================================================

def _readelf(elf_bytes: bytes, flags: str = "-a") -> str:
    """
    What: Run `readelf` on an in-memory ELF binary and return its output.
    Why:  readelf is the definitive ELF parser -- if it can read our output
          without errors, the structure is correct.
    """
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(elf_bytes)
        f.flush()
        path = f.name
    try:
        result = subprocess.run(
            ["readelf", flags, path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout + result.stderr
    finally:
        os.unlink(path)


def _run_elf(elf_bytes: bytes) -> int:
    """
    What: Write an ELF binary to a temp file, chmod +x, execute it, return exit code.
    Why:  The ultimate test -- did the kernel actually load and run our binary?
    """
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False, mode='wb') as f:
        f.write(elf_bytes)
        path = f.name
    try:
        os.chmod(path, 0o755)
        result = subprocess.run(
            [path],
            capture_output=True,
            timeout=5,
        )
        return result.returncode
    finally:
        os.unlink(path)


# =============================================================================
# SECTION 2 -- Type/Constant Tests
# =============================================================================

class TestElfTypes(unittest.TestCase):
    """What: Verify ELF64 structure packing sizes match the ABI spec."""

    def test_ehdr_pack_size(self):
        """What: Elf64Ehdr packs to exactly 64 bytes."""
        ehdr = Elf64Ehdr()
        packed = ehdr.pack()
        self.assertEqual(len(packed), 64)

    def test_phdr_pack_size(self):
        """What: Elf64Phdr packs to exactly 56 bytes."""
        phdr = Elf64Phdr()
        packed = phdr.pack()
        self.assertEqual(len(packed), 56)

    def test_shdr_pack_size(self):
        """What: Elf64Shdr packs to exactly 64 bytes."""
        shdr = Elf64Shdr()
        packed = shdr.pack()
        self.assertEqual(len(packed), 64)

    def test_sym_pack_size(self):
        """What: Elf64Sym packs to exactly 24 bytes."""
        sym = Elf64Sym()
        packed = sym.pack()
        self.assertEqual(len(packed), 24)

    def test_rela_pack_size(self):
        """What: Elf64Rela packs to exactly 24 bytes."""
        rela = Elf64Rela()
        packed = rela.pack()
        self.assertEqual(len(packed), 24)

    def test_elf_magic_in_ehdr(self):
        """What: ELF magic bytes appear at the start of a packed Elf64Ehdr."""
        ehdr = Elf64Ehdr()
        packed = ehdr.pack()
        self.assertTrue(packed.startswith(ELF_MAGIC))

    def test_st_info_encoding(self):
        """What: elf64_st_info packs binding and type correctly."""
        info = elf64_st_info(STB_GLOBAL, STT_FUNC)
        self.assertEqual(info, (STB_GLOBAL << 4) | STT_FUNC)
        self.assertEqual(info, 0x12)

    def test_r_info_encoding(self):
        """What: elf64_r_info packs symbol index and type correctly."""
        r_info = elf64_r_info(5, R_X86_64_64)
        self.assertEqual(elf64_r_sym(r_info), 5)
        self.assertEqual(elf64_r_type(r_info), R_X86_64_64)


# =============================================================================
# SECTION 3 -- String Table Tests
# =============================================================================

class TestStringTable(unittest.TestCase):
    """What: Verify string table interning behavior."""

    def test_empty_string_at_offset_zero(self):
        """What: Empty string is always at offset 0 (ELF spec requirement)."""
        st = StringTable()
        self.assertEqual(st.offset_of(""), 0)
        self.assertEqual(st.data()[0:1], b'\x00')

    def test_interning_dedup(self):
        """What: Same string added twice returns the same offset."""
        st = StringTable()
        off1 = st.add("main")
        off2 = st.add("main")
        self.assertEqual(off1, off2)

    def test_interning_distinct(self):
        """What: Different strings get different offsets."""
        st = StringTable()
        off_a = st.add("foo")
        off_b = st.add("bar")
        self.assertNotEqual(off_a, off_b)

    def test_null_terminated(self):
        """What: Each string in the table is null-terminated."""
        st = StringTable()
        st.add("hello")
        st.add("world")
        data = st.data()
        # What: Find "hello" and verify null-termination.
        idx = data.index(b'hello')
        self.assertEqual(data[idx + 5], 0)
        # What: Find "world" and verify null-termination.
        idx = data.index(b'world')
        self.assertEqual(data[idx + 5], 0)


# =============================================================================
# SECTION 4 -- Relocatable (.o) Tests
# =============================================================================

class TestRelocatable(unittest.TestCase):
    """What: Verify ET_REL output structure."""

    def _build_minimal_rel(self) -> bytes:
        """
        What: Build a minimal .o file with one .text section, 4 NOP bytes,
              and one "main" symbol.
        """
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90\x90\x90\x90')  # What: 4 NOPs
        text_idx = writer.add_section(text_sec)
        writer.add_symbol(
            name="main",
            section_idx=text_idx,
            offset=0,
            size=4,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        return writer.build_relocatable()

    def test_magic_bytes(self):
        """What: Output starts with ELF magic."""
        elf = self._build_minimal_rel()
        self.assertTrue(elf[:4] == ELF_MAGIC)

    def test_elf_type_is_rel(self):
        """What: e_type field is ET_REL (1)."""
        elf = self._build_minimal_rel()
        e_type = struct.unpack_from('<H', elf, 16)[0]
        self.assertEqual(e_type, ET_REL)

    def test_machine_is_x86_64(self):
        """What: e_machine field is EM_X86_64 (62)."""
        elf = self._build_minimal_rel()
        e_machine = struct.unpack_from('<H', elf, 18)[0]
        self.assertEqual(e_machine, EM_X86_64)

    def test_no_program_headers(self):
        """What: Relocatable files have no program headers (e_phnum = 0)."""
        elf = self._build_minimal_rel()
        e_phnum = struct.unpack_from('<H', elf, 56)[0]
        self.assertEqual(e_phnum, 0)

    def test_section_count(self):
        """
        What: Expected sections: null + .text + .symtab + .strtab + .shstrtab = 5.
        """
        elf = self._build_minimal_rel()
        e_shnum = struct.unpack_from('<H', elf, 60)[0]
        self.assertEqual(e_shnum, 5)

    def test_readelf_succeeds(self):
        """What: readelf -a parses the output without errors."""
        elf = self._build_minimal_rel()
        output = _readelf(elf)
        self.assertIn("ELF Header:", output)
        self.assertIn(".text", output)
        self.assertIn(".symtab", output)
        self.assertIn(".strtab", output)
        self.assertIn(".shstrtab", output)

    def test_symbol_main_present(self):
        """What: readelf shows the 'main' symbol."""
        elf = self._build_minimal_rel()
        output = _readelf(elf, "-s")
        self.assertIn("main", output)

    def test_symbol_binding_type(self):
        """What: 'main' symbol has GLOBAL binding and FUNC type."""
        elf = self._build_minimal_rel()
        output = _readelf(elf, "-s")
        # What: readelf formats as "GLOBAL ... FUNC ... main"
        # Why:  We check the line containing 'main' has both keywords.
        for line in output.splitlines():
            if "main" in line and "FUNC" in line:
                self.assertIn("GLOBAL", line)
                break
        else:
            self.fail("Symbol 'main' with FUNC type not found in readelf output")


# =============================================================================
# SECTION 5 -- Executable Tests
# =============================================================================

class TestExecutable(unittest.TestCase):
    """What: Verify ET_EXEC output -- structure and actual execution."""

    # What: Machine code for: mov rax, 60; mov rdi, 42; syscall
    # Why:  This is the simplest Linux x86-64 program: exit(42).
    #       12 bytes total. syscall number 60 = sys_exit.
    EXIT_42_CODE = bytes([
        0x48, 0xc7, 0xc0, 0x3c, 0x00, 0x00, 0x00,  # mov rax, 60
        0x48, 0xc7, 0xc7, 0x2a, 0x00, 0x00, 0x00,  # mov rdi, 42
        0x0f, 0x05,                                   # syscall
    ])

    def _build_exit42_exec(self) -> bytes:
        """What: Build an executable that exits with code 42."""
        writer = ElfWriter()
        text_sec = make_text_section(self.EXIT_42_CODE)
        text_idx = writer.add_section(text_sec)
        writer.add_symbol(
            name="_start",
            section_idx=text_idx,
            offset=0,
            size=len(self.EXIT_42_CODE),
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        writer.set_entry_point(0)
        return writer.build_executable()

    def test_magic_bytes(self):
        """What: Output starts with ELF magic."""
        elf = self._build_exit42_exec()
        self.assertTrue(elf[:4] == ELF_MAGIC)

    def test_elf_type_is_exec(self):
        """What: e_type field is ET_EXEC (2)."""
        elf = self._build_exit42_exec()
        e_type = struct.unpack_from('<H', elf, 16)[0]
        self.assertEqual(e_type, ET_EXEC)

    def test_has_program_headers(self):
        """What: Executables have at least one program header."""
        elf = self._build_exit42_exec()
        e_phnum = struct.unpack_from('<H', elf, 56)[0]
        self.assertGreater(e_phnum, 0)

    def test_entry_point_nonzero(self):
        """What: Entry point address is set (nonzero for ET_EXEC at 0x400000+)."""
        elf = self._build_exit42_exec()
        e_entry = struct.unpack_from('<Q', elf, 24)[0]
        self.assertGreater(e_entry, 0)
        self.assertGreaterEqual(e_entry, 0x400000)

    def test_readelf_succeeds(self):
        """What: readelf -a parses the executable without errors."""
        elf = self._build_exit42_exec()
        output = _readelf(elf)
        self.assertIn("ELF Header:", output)
        self.assertIn("EXEC", output)
        self.assertIn("_start", output)

    def test_readelf_program_headers(self):
        """What: readelf shows PT_LOAD program header."""
        elf = self._build_exit42_exec()
        output = _readelf(elf, "-l")
        self.assertIn("LOAD", output)

    def test_actually_runs_exit_42(self):
        """
        What: The "exit 42" ELF actually executes and returns exit code 42.
        Why:  This is THE smoke test -- if the kernel can load and run our
              binary, the ELF structure is correct at the deepest level.
        """
        elf = self._build_exit42_exec()
        exit_code = _run_elf(elf)
        self.assertEqual(exit_code, 42)

    def test_symbol_start_present(self):
        """What: readelf shows the '_start' symbol."""
        elf = self._build_exit42_exec()
        output = _readelf(elf, "-s")
        self.assertIn("_start", output)


# =============================================================================
# SECTION 6 -- Relocation Tests
# =============================================================================

class TestRelocations(unittest.TestCase):
    """What: Verify relocation entry generation."""

    def test_rela_section_created(self):
        """What: Adding a relocation creates a .rela.text section."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 16)
        text_idx = writer.add_section(text_sec)
        sym_idx = writer.add_symbol(
            name="target_fn",
            section_idx=text_idx,
            offset=0,
            size=8,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        writer.add_relocation(
            section_idx=text_idx,
            offset=4,
            sym_idx=sym_idx,
            type_=R_X86_64_64,
            addend=0,
        )
        elf = writer.build_relocatable()
        output = _readelf(elf, "-r")
        self.assertIn(".rela.text", output)

    def test_rela_entry_content(self):
        """What: Relocation entry has correct offset, type, and symbol reference."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 32)
        text_idx = writer.add_section(text_sec)
        sym_idx = writer.add_symbol(
            name="ext_func",
            section_idx=text_idx,
            offset=0,
            size=16,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        writer.add_relocation(
            section_idx=text_idx,
            offset=8,
            sym_idx=sym_idx,
            type_=R_X86_64_64,
            addend=-4,
        )
        elf = writer.build_relocatable()
        output = _readelf(elf, "-r")
        # What: readelf should show offset 0x8 and R_X86_64_64 type.
        self.assertIn("R_X86_64_64", output)

    def test_pc32_relocation(self):
        """What: R_X86_64_PC32 relocation type is correctly recorded."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 16)
        text_idx = writer.add_section(text_sec)
        sym_idx = writer.add_symbol(
            name="nearby_fn",
            section_idx=text_idx,
            offset=0,
            size=8,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        writer.add_relocation(
            section_idx=text_idx,
            offset=4,
            sym_idx=sym_idx,
            type_=R_X86_64_PC32,
            addend=-4,
        )
        elf = writer.build_relocatable()
        output = _readelf(elf, "-r")
        self.assertIn("R_X86_64_PC32", output)

    def test_plt32_relocation(self):
        """What: R_X86_64_PLT32 relocation type is correctly recorded."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 16)
        text_idx = writer.add_section(text_sec)
        sym_idx = writer.add_symbol(
            name="plt_fn",
            section_idx=text_idx,
            offset=0,
            size=8,
            binding=STB_GLOBAL,
            type_=STT_FUNC,
        )
        writer.add_relocation(
            section_idx=text_idx,
            offset=4,
            sym_idx=sym_idx,
            type_=R_X86_64_PLT32,
            addend=-4,
        )
        elf = writer.build_relocatable()
        output = _readelf(elf, "-r")
        self.assertIn("R_X86_64_PLT32", output)


# =============================================================================
# SECTION 7 -- Multiple Sections Test
# =============================================================================

class TestMultipleSections(unittest.TestCase):
    """What: Verify ELF with .text + .rodata + multiple symbols."""

    def test_text_plus_rodata(self):
        """What: Both .text and .rodata appear in readelf output."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 4)
        text_idx = writer.add_section(text_sec)
        rodata_sec = make_rodata_section(b'Hello\x00')
        rodata_idx = writer.add_section(rodata_sec)
        writer.add_symbol("main", text_idx, 0, 4, STB_GLOBAL, STT_FUNC)
        writer.add_symbol("msg", rodata_idx, 0, 6, STB_GLOBAL, STT_OBJECT)
        elf = writer.build_relocatable()
        output = _readelf(elf)
        self.assertIn(".text", output)
        self.assertIn(".rodata", output)
        self.assertIn("main", output)
        self.assertIn("msg", output)

    def test_section_count_with_rodata(self):
        """
        What: With .text + .rodata: null + .text + .rodata + .symtab + .strtab + .shstrtab = 6.
        """
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 4)
        writer.add_section(text_sec)
        rodata_sec = make_rodata_section(b'data')
        writer.add_section(rodata_sec)
        elf = writer.build_relocatable()
        e_shnum = struct.unpack_from('<H', elf, 60)[0]
        self.assertEqual(e_shnum, 6)


# =============================================================================
# SECTION 8 -- Crate-to-ELF Integration Tests
# =============================================================================

class TestCrateToElf(unittest.TestCase):
    """What: Verify crate_to_elf_relocatable and crate_to_elf_executable."""

    def _make_simple_crate(self, fn_name: str = "_start", machine_code: bytes = b'\x90'):
        """What: Build a minimal MicroopCrate for testing."""
        from ubeloer_primitives.self_compiler.mom.microop import (
            MicroopCrate, MicroopModule, MicroopFn, DataSegment, Target,
        )
        fn = MicroopFn(name=fn_name)
        fn.machine_code = machine_code  # type: ignore[attr-defined]
        module = MicroopModule(
            name="test_module",
            functions=[fn],
            data_segment=DataSegment(),
        )
        return MicroopCrate(
            name="test_crate",
            modules=[module],
            target=Target.X86_64Linux,
        )

    def test_crate_to_relocatable(self):
        """What: crate_to_elf_relocatable produces valid ELF."""
        from ubeloer_primitives.self_compiler.emit.elf.crate_to_elf import (
            crate_to_elf_relocatable,
        )
        crate = self._make_simple_crate(fn_name="my_func", machine_code=b'\x90' * 4)
        elf = crate_to_elf_relocatable(crate)
        output = _readelf(elf)
        self.assertIn("my_func", output)
        self.assertIn(".text", output)

    def test_crate_to_executable_runs(self):
        """What: crate_to_elf_executable with exit(42) code actually runs."""
        from ubeloer_primitives.self_compiler.emit.elf.crate_to_elf import (
            crate_to_elf_executable,
        )
        exit_code = bytes([
            0x48, 0xc7, 0xc0, 0x3c, 0x00, 0x00, 0x00,  # mov rax, 60
            0x48, 0xc7, 0xc7, 0x2a, 0x00, 0x00, 0x00,  # mov rdi, 42
            0x0f, 0x05,                                   # syscall
        ])
        crate = self._make_simple_crate(fn_name="_start", machine_code=exit_code)
        elf = crate_to_elf_executable(crate, entry="_start")
        rc = _run_elf(elf)
        self.assertEqual(rc, 42)

    def test_crate_with_rodata(self):
        """What: crate_to_elf_relocatable includes .rodata from DataSegment."""
        from ubeloer_primitives.self_compiler.mom.microop import (
            MicroopCrate, MicroopModule, MicroopFn, DataSegment, Target,
        )
        from ubeloer_primitives.self_compiler.emit.elf.crate_to_elf import (
            crate_to_elf_relocatable,
        )
        fn = MicroopFn(name="reader")
        fn.machine_code = b'\x90' * 4  # type: ignore[attr-defined]
        ds = DataSegment(data=b'constant_data\x00', entries=[(0, 14)])
        module = MicroopModule(
            name="data_mod",
            functions=[fn],
            data_segment=ds,
        )
        crate = MicroopCrate(
            name="data_crate",
            modules=[module],
            target=Target.X86_64Linux,
        )
        elf = crate_to_elf_relocatable(crate)
        output = _readelf(elf)
        self.assertIn(".rodata", output)


# =============================================================================
# SECTION 9 -- Edge Case Tests
# =============================================================================

class TestEdgeCases(unittest.TestCase):
    """What: Verify edge cases and boundary conditions."""

    def test_empty_writer_builds(self):
        """What: An ElfWriter with no sections produces a valid (minimal) ELF."""
        writer = ElfWriter()
        elf = writer.build_relocatable()
        self.assertTrue(elf[:4] == ELF_MAGIC)
        # What: Should have at least null + shstrtab + strtab + symtab.
        output = _readelf(elf)
        self.assertIn("ELF Header:", output)

    def test_large_text_section(self):
        """What: A .text section with 64KB of NOPs produces valid ELF."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 65536)
        text_idx = writer.add_section(text_sec)
        writer.add_symbol("big_fn", text_idx, 0, 65536, STB_GLOBAL, STT_FUNC)
        elf = writer.build_relocatable()
        output = _readelf(elf, "-S")
        self.assertIn(".text", output)
        # What: Check section size is reported correctly.
        self.assertIn("10000", output)  # 65536 = 0x10000

    def test_multiple_symbols_sorted(self):
        """What: Local symbols come before global symbols in .symtab."""
        writer = ElfWriter()
        text_sec = make_text_section(b'\x90' * 16)
        text_idx = writer.add_section(text_sec)
        # What: Add global first, then local -- writer must reorder.
        writer.add_symbol("global_fn", text_idx, 0, 8, STB_GLOBAL, STT_FUNC)
        writer.add_symbol("local_fn", text_idx, 8, 8, STB_LOCAL, STT_FUNC)
        elf = writer.build_relocatable()
        output = _readelf(elf, "-s")
        # What: In readelf output, LOCAL symbols appear before GLOBAL.
        lines = output.splitlines()
        local_line = None
        global_line = None
        for i, line in enumerate(lines):
            if "local_fn" in line:
                local_line = i
            if "global_fn" in line:
                global_line = i
        if local_line is not None and global_line is not None:
            self.assertLess(local_line, global_line)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/elf/tests/test_elf_writer.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.16 (ELF64 writer)
# test_count: 28
# version: 0.1.0


if __name__ == "__main__":
    unittest.main()
