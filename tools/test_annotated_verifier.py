#!/usr/bin/env python3
"""Regression tests for the experimental annotated UBELoER verifier."""
import unittest
from pathlib import Path

from verify_annotated import Parser, Unsupported, Verifier, lex

ROOT = Path(__file__).resolve().parents[1]


def verify(source):
    v = Verifier(3000)
    return v.verify(Parser(lex(source)).program()), v.failures


class AnnotationTests(unittest.TestCase):
    def test_examples(self):
        for source in sorted((ROOT / "language_release/annotated").glob("*.ub")):
            with self.subTest(source=source.name):
                ok, errors = verify(source.read_text())
                self.assertTrue(ok, errors)

    def test_wrong_postcondition(self):
        ok, errors = verify("// @ensures result == x + 1\nfn f(x: i64) -> i64 { return x; }")
        self.assertFalse(ok)
        self.assertTrue(errors)

    def test_overflow(self):
        ok, errors = verify("// @ensures result == x + 1\nfn f(x: i64) -> i64 { return x + 1; }")
        self.assertFalse(ok)
        self.assertTrue(any("overflow" in e for e in errors))

    def test_invariant_and_termination(self):
        source = (ROOT / "language_release/annotated/triple.ub").read_text()
        for broken in (source.replace("total + 3", "total + 2"),
                       source.replace("@decreases n - i", "@decreases i"),
                       source.replace("i <= n", "i < n")):
            with self.subTest(broken=broken):
                self.assertFalse(verify(broken)[0])

    def test_unsupported_and_vacuous(self):
        sources = [
            "// @requires x < 0 && x > 0\n// @ensures result == 0\nfn f(x: i64) -> i64 { return 0; }",
            "// @ensure result == 0\nfn f() -> i64 { return 0; }",
            "// @ensures result == 0\nfn f(x: i64) -> i64 { return other(x); }",
            "// @ensures result == 0\nfn f(x: i64) -> i64 { if x > 0 { let y: i64 = 0; } return 0; }",
            "// @ensures result == 0\nfn f(x: i64) -> i64 { let y: i64 = 0; y = 1; return y; }",
        ]
        for source in sources:
            with self.subTest(source=source), self.assertRaises(Unsupported):
                verify(source)

    def test_missing_return(self):
        ok, _ = verify("// @ensures result == x\nfn f(x: i64) -> i64 { if x > 0 { return x; } }")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
