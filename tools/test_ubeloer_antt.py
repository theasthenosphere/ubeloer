#!/usr/bin/env python3
"""Regression tests for the restricted AnTT translator."""
from pathlib import Path
import unittest

from prove_ubeloer_antt import ROOT, Unsupported, translate

SOURCE = ROOT / "language_release/annotated/advance.ub"
GENERATED = ROOT / "language_release/antt/generated/advance.antt"


class TranslationTests(unittest.TestCase):
    def test_reproducible(self):
        generated, count, name = translate(SOURCE.read_text())
        self.assertEqual((count, name), (4, "advance"))
        self.assertEqual(generated, GENERATED.read_text())

    def test_second_example_reproducible(self):
        source = ROOT / "language_release/annotated/advance_two.ub"
        expected = ROOT / "language_release/antt/generated/advance_two.antt"
        generated, count, name = translate(source.read_text())
        self.assertEqual((count, name), (4, "advance_two"))
        self.assertEqual(generated, expected.read_text())

    def test_changed_source_changes_proof(self):
        original = SOURCE.read_text()
        changed, _, _ = translate(original.replace("return i + 1", "return i + 2"))
        self.assertNotEqual(changed, GENERATED.read_text())
        self.assertIn("(p0 + 2)", changed)

    def test_rejects_unsupported_or_vacuous(self):
        original = SOURCE.read_text()
        for source in (
            original.replace("i >= 0 && ", ""),
            original.replace("i < n", "i < 0"),
            original.replace("return i + 1;", "return i - 1;"),
            original.replace("return i + 1;", "return 1 + 2;"),
            original.replace("return i + 1;", "if i < n { return i; } return n;"),
        ):
            with self.subTest(source=source), self.assertRaises(Unsupported):
                translate(source)


if __name__ == "__main__":
    unittest.main()
