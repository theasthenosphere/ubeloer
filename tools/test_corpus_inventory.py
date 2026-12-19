#!/usr/bin/env python3
"""Exercise corpus inventory failures with a minimal isolated fixture."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "ubeloer_primitives/self_compiler/bootstrap/tests/selfhost_corpus/check_inventory.py"
spec = importlib.util.spec_from_file_location("inventory", CHECKER)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/"progs").mkdir()
        (self.root/"reject").mkdir()
        (self.root/"progs/a.ub").write_text("fn main() -> i32 { 0 }")
        (self.root/"progs/a.out").write_bytes(b"")
        (self.root/"reject/b.ub").write_text("invalid")
        (self.root/"manifest.tsv").write_text("a\t0\n")
        (self.root/"manifest_tagged.tsv").write_text(
            "name\toracle\tfamily\tkind\tstdout\tsubject\n"
            "a\t0\tintegers\tsemantic\tEMPTY\tzero\n")
        (self.root/"reject_manifest.tsv").write_text("b\treject\tparse\tinvalid\n")

    def test_valid(self):
        self.assertEqual(inventory.check(self.root), 1)

    def test_stdout_label(self):
        (self.root/"progs/a.out").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "stdout label"):
            inventory.check(self.root)

    def test_orphan_sidecar(self):
        (self.root/"progs/orphan.out").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "orphan stdout"):
            inventory.check(self.root)

    def test_reject_inventory(self):
        (self.root/"reject_manifest.tsv").write_text("")
        with self.assertRaisesRegex(ValueError, "reject programs"):
            inventory.check(self.root)

    def test_unknown_classification(self):
        p = self.root/"manifest_tagged.tsv"
        p.write_text(p.read_text().replace("integers", "integerz"))
        with self.assertRaisesRegex(ValueError, "unknown family"):
            inventory.check(self.root)

    def test_duplicate(self):
        (self.root/"manifest.tsv").write_text("a\t0\na\t0\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inventory.check(self.root)


if __name__ == "__main__":
    unittest.main()
