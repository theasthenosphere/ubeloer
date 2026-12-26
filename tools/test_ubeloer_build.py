#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

from ubeloer_build import build


class BuildContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "main.ub").write_text("fn main() -> i64 { 42 }\n")
        self.manifest = self.root / "build.toml"
        self.manifest.write_text('schema_version = 1\nentry = "main.ub"\ninputs = ["main.ub"]\n')

    def test_repeatable_provenance(self):
        a = build(self.manifest, self.root / "a")
        b = build(self.manifest, self.root / "b")
        self.assertEqual((a / "build.json").read_bytes(), (b / "build.json").read_bytes())
        self.assertEqual((a / "program").read_bytes(), (b / "program").read_bytes())
        self.assertEqual(json.loads((a / "build.json").read_text())["target"], "linux-x86_64")

    def test_declared_input_changes_provenance(self):
        dependency = self.root / "data.txt"
        dependency.write_text("first")
        self.manifest.write_text('schema_version = 1\nentry = "main.ub"\ninputs = ["main.ub", "data.txt"]\n')
        a = build(self.manifest, self.root / "a")
        dependency.write_text("second")
        b = build(self.manifest, self.root / "b")
        first = json.loads((a / "build.json").read_text())
        second = json.loads((b / "build.json").read_text())
        self.assertNotEqual(first["inputs"]["data.txt"], second["inputs"]["data.txt"])
        self.assertEqual(first["artifact_sha256"], second["artifact_sha256"])

    def test_failed_compile_does_not_publish(self):
        (self.root / "main.ub").write_text("this is invalid source")
        with self.assertRaises(ValueError):
            build(self.manifest, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_existing_output_preserved(self):
        out = self.root / "out"
        out.mkdir()
        (out / "marker").write_text("keep")
        with self.assertRaises(ValueError):
            build(self.manifest, out)
        self.assertEqual((out / "marker").read_text(), "keep")

    def test_invalid_inputs_do_not_publish(self):
        self.manifest.write_text('schema_version = 1\nentry = "../main.ub"\ninputs = ["../main.ub"]\n')
        with self.assertRaises(ValueError):
            build(self.manifest, self.root / "out")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
