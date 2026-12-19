"""
UBELoER v4.0.0 Phase 2.5 -- Test: Constant Emission
======================================================
What: Verifies each ConstEntry kind serializes correctly into a data segment
      with proper encoding, alignment, and offset tracking.
Why:  Incorrect constant materialization causes wrong values at runtime.
"""

import struct
import pytest
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MOM_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_MOM_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    ConstEntry, ConstKind,
)
from ubeloer_primitives.self_compiler.mom.const_emit import (
    ConstEmitter, DataEntry,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def emitter():
    return ConstEmitter()


# =============================================================================
# SECTION 1 -- Individual Kind Tests
# =============================================================================

class TestIntEmission:
    """What: Test integer constant serialization."""

    def test_zero(self, emitter):
        """What: Integer 0 encodes as 8 zero bytes."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.INT, 0)])
        assert offsets[0] == 0
        val = struct.unpack("<q", seg.data[0:8])[0]
        assert val == 0

    def test_positive(self, emitter):
        """What: Positive integer encodes correctly in little-endian i64."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.INT, 42)])
        val = struct.unpack("<q", seg.data[0:8])[0]
        assert val == 42

    def test_negative(self, emitter):
        """What: Negative integer encodes as two's complement i64."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.INT, -1)])
        val = struct.unpack("<q", seg.data[0:8])[0]
        assert val == -1

    def test_large(self, emitter):
        """What: Large integer (near i64 max) encodes correctly."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.INT, 2**62)])
        val = struct.unpack("<q", seg.data[0:8])[0]
        assert val == 2**62


class TestFloatEmission:
    """What: Test float constant serialization."""

    def test_zero(self, emitter):
        """What: Float 0.0 encodes as IEEE 754 zero."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.FLOAT, 0.0)])
        val = struct.unpack("<d", seg.data[0:8])[0]
        assert val == 0.0

    def test_pi(self, emitter):
        """What: Float pi encodes correctly."""
        import math
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.FLOAT, math.pi)])
        val = struct.unpack("<d", seg.data[0:8])[0]
        assert abs(val - math.pi) < 1e-15

    def test_negative(self, emitter):
        """What: Negative float encodes correctly."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.FLOAT, -3.14)])
        val = struct.unpack("<d", seg.data[0:8])[0]
        assert abs(val - (-3.14)) < 1e-10


class TestBoolEmission:
    """What: Test boolean constant serialization."""

    def test_true(self, emitter):
        """What: True encodes as byte 1."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.BOOL, True)])
        assert seg.data[0] == 1

    def test_false(self, emitter):
        """What: False encodes as byte 0."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.BOOL, False)])
        assert seg.data[0] == 0

    def test_padded_to_8_bytes(self, emitter):
        """What: Boolean entry is padded to 8-byte alignment."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.BOOL, True)])
        assert entries[0].size == 8


class TestStringEmission:
    """What: Test string constant serialization."""

    def test_empty_string(self, emitter):
        """What: Empty string has length 0 + NUL terminator."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.STRING, "")])
        length = struct.unpack("<I", seg.data[0:4])[0]
        assert length == 0
        assert seg.data[4] == 0  # What: NUL terminator.

    def test_hello(self, emitter):
        """What: 'hello' encodes with length prefix + UTF-8 + NUL."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.STRING, "hello")])
        length = struct.unpack("<I", seg.data[0:4])[0]
        assert length == 5
        content = seg.data[4:9]
        assert content == b"hello"
        assert seg.data[9] == 0  # What: NUL terminator.

    def test_unicode(self, emitter):
        """What: Unicode string encodes as UTF-8."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.STRING, "café")])
        length = struct.unpack("<I", seg.data[0:4])[0]
        expected = "café".encode("utf-8")
        assert length == len(expected)


class TestUnitEmission:
    """What: Test unit type serialization."""

    def test_unit(self, emitter):
        """What: Unit is 8 zero bytes."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.UNIT, None)])
        assert seg.data[0:8] == b"\x00" * 8


class TestCharEmission:
    """What: Test char constant serialization."""

    def test_ascii(self, emitter):
        """What: ASCII char 'A' encodes as code point 65."""
        seg, entries, offsets = emitter.emit([ConstEntry(ConstKind.CHAR, "A")])
        cp = struct.unpack("<I", seg.data[0:4])[0]
        assert cp == 65

    def test_unicode_char(self, emitter):
        """What: Unicode char encodes as UTF-32LE."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.CHAR, "η")])  # eta
        cp = struct.unpack("<I", seg.data[0:4])[0]
        assert cp == 0x03B7


# =============================================================================
# SECTION 2 -- Multi-Constant Tests
# =============================================================================

class TestMultiConst:
    """What: Test multiple constants in a single emission."""

    def test_two_ints(self, emitter):
        """What: Two ints get distinct offsets."""
        seg, entries, offsets = emitter.emit([
            ConstEntry(ConstKind.INT, 10),
            ConstEntry(ConstKind.INT, 20),
        ])
        assert offsets[0] == 0
        assert offsets[1] == 8  # What: 8 bytes per int, aligned.
        v0 = struct.unpack("<q", seg.data[0:8])[0]
        v1 = struct.unpack("<q", seg.data[8:16])[0]
        assert v0 == 10
        assert v1 == 20

    def test_mixed_types(self, emitter):
        """What: Mixed types are all correctly offset and aligned."""
        consts = [
            ConstEntry(ConstKind.INT, 42),
            ConstEntry(ConstKind.FLOAT, 3.14),
            ConstEntry(ConstKind.BOOL, True),
            ConstEntry(ConstKind.STRING, "hi"),
        ]
        seg, entries, offsets = emitter.emit(consts)
        assert len(entries) == 4
        # What: All offsets are 8-byte aligned.
        for e in entries:
            assert e.offset % 8 == 0

    def test_data_segment_entries_match(self, emitter):
        """What: DataSegment.entries matches DataEntry list."""
        consts = [
            ConstEntry(ConstKind.INT, 1),
            ConstEntry(ConstKind.FLOAT, 2.0),
        ]
        seg, entries, offsets = emitter.emit(consts)
        assert len(seg.entries) == len(entries)
        for se, de in zip(seg.entries, entries):
            assert se[0] == de.offset
            assert se[1] == de.size


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_const_emit.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
