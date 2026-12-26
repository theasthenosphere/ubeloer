#!/usr/bin/env python3
"""Regression tests for the production compile wrapper."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ubeloer_compile as compiler


class CompileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "input.ub"
        self.source.write_text("fn main() -> i32 { 42 }\n")
        self.output = self.root / "program"

    def tearDown(self):
        self.temp.cleanup()

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(Path(compiler.__file__)), str(self.source),
             "-o", str(self.output), *map(str, args)],
            capture_output=True, text=True, timeout=30,
        )

    def test_default_seed_compiles_and_runs(self):
        self.assertTrue(compiler.default_compiler().is_file())
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        compiler.validate_linux_elf(self.output)
        self.assertEqual(subprocess.run([str(self.output)]).returncode, 42)

    def test_existing_output_preserved_on_failure(self):
        self.output.write_bytes(b"previous")
        self.assertNotEqual(self.cli().returncode, 0)
        self.assertEqual(self.output.read_bytes(), b"previous")
        fake = self.root / "fake"
        fake.write_text("#!/usr/bin/env python3\nimport pathlib,sys\npathlib.Path(sys.argv[2]).write_bytes(b'not ELF')\n")
        fake.chmod(0o755)
        result = self.cli("--compiler", fake, "--force")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ELF64", result.stderr)
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_source_limit_and_same_path(self):
        with self.source.open("wb") as f:
            f.truncate(compiler.MAX_SOURCE_BYTES + 1)
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("native limit", result.stderr)
        self.assertFalse(self.output.exists())
        self.output = self.source
        result = self.cli("--force")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("differ from the source", result.stderr)

    def test_invalid_program_headers_rejected(self):
        header = struct.pack("<16sHHIQQQIHHHHHH",
            b"\x7fELF\x02\x01\x01" + bytes(9), 2, 62, 1, 0x400000,
            64, 0, 0, 64, 56, 1, 0, 0, 0)
        self.output.write_bytes(header)
        with self.assertRaisesRegex(ValueError, "program header"):
            compiler.validate_linux_elf(self.output)

    def test_seed_checksum_mismatch_and_escape_rejected(self):
        root = self.root / "compiler"
        (root / "tools").mkdir(parents=True)
        (root / "seeds").mkdir()
        (root / "tools/CURRENT_SEED").write_text("seeds/test.seed\n")
        (root / "seeds/test.seed").write_bytes(b"changed")
        (root / "seeds/SHA256SUMS").write_text("0" * 64 + "  test.seed\n")
        with patch.object(compiler, "COMPILER_ROOT", root):
            with self.assertRaisesRegex(ValueError, "checksum"):
                compiler.default_compiler()
            (root / "tools/CURRENT_SEED").write_text("../input.ub\n")
            with self.assertRaisesRegex(ValueError, "Invalid compiler path"):
                compiler.default_compiler()

    def test_wrong_machine_and_nonexecutable_entry_rejected(self):
        ident = b"\x7fELF\x02\x01\x01" + bytes(9)
        def image(machine, flags):
            header = struct.pack("<16sHHIQQQIHHHHHH", ident, 2, machine, 1,
                                 0x400000, 64, 0, 0, 64, 56, 1, 0, 0, 0)
            segment = struct.pack("<IIQQQQQQ", 1, flags, 0, 0x400000, 0, 120, 120, 4096)
            return header + segment
        self.output.write_bytes(image(183, 5))
        with self.assertRaisesRegex(ValueError, "x86-64"):
            compiler.validate_linux_elf(self.output)
        self.output.write_bytes(image(62, 4))
        with self.assertRaisesRegex(ValueError, "executable entry"):
            compiler.validate_linux_elf(self.output)


if __name__ == "__main__":
    unittest.main()
