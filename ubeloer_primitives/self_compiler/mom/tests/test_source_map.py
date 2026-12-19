"""
UBELoER v4.0.0 Phase 2.5 -- Test: Source Map Preservation
============================================================
What: Verifies that microop-idx round-trips back to MIR-span back to
      file:line:col through the source map chain.
Why:  Debugger support requires this chain to be intact.
"""

import json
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

from ubeloer_primitives.self_compiler.mom.source_map import (
    MicroopSourceMap, SourceLocation,
)
from ubeloer_primitives.self_compiler.lexer.token import Span


# =============================================================================
# SECTION 1 -- Recording and Resolution Tests
# =============================================================================

class TestMicroopSourceMap:
    """What: Test source map recording, resolution, and query."""

    def test_record_and_resolve(self):
        """What: Recording + resolving produces correct SourceLocations."""
        smap = MicroopSourceMap()
        smap.record(0, 5)
        smap.record(1, 5)
        smap.record(2, 10)

        bc_source_map = {
            5: Span(100, 110, 10, 5),
            10: Span(200, 215, 20, 1),
        }
        smap.resolve(bc_source_map, file="test.ub")

        loc0 = smap.lookup(0)
        assert loc0 is not None
        assert loc0.instruction_idx == 5
        assert loc0.line == 10
        assert loc0.col == 5
        assert loc0.file == "test.ub"

        loc2 = smap.lookup(2)
        assert loc2 is not None
        assert loc2.line == 20

    def test_lookup_unrecorded(self):
        """What: Lookup of unrecorded microop returns None."""
        smap = MicroopSourceMap()
        smap.resolve({})
        assert smap.lookup(999) is None

    def test_all_locations_ordered(self):
        """What: all_locations returns locations in microop-idx order."""
        smap = MicroopSourceMap()
        smap.record(2, 10)
        smap.record(0, 5)
        smap.record(1, 7)
        smap.resolve({
            5: Span(0, 5, 1, 1),
            7: Span(10, 15, 2, 1),
            10: Span(20, 25, 3, 1),
        })
        locs = smap.all_locations()
        assert [l.microop_idx for l in locs] == [0, 1, 2]

    def test_entry_count(self):
        """What: entry_count matches number of recordings."""
        smap = MicroopSourceMap()
        smap.record(0, 0)
        smap.record(1, 1)
        smap.record(2, 2)
        assert smap.entry_count() == 3

    def test_resolve_with_missing_span(self):
        """What: Missing span produces location with line=0, col=0."""
        smap = MicroopSourceMap()
        smap.record(0, 99)  # What: Instruction 99 has no span.
        smap.resolve({})
        loc = smap.lookup(0)
        assert loc is not None
        assert loc.line == 0
        assert loc.col == 0
        assert loc.span is None


# =============================================================================
# SECTION 2 -- Serialization Round-Trip Tests
# =============================================================================

class TestSourceMapSerialization:
    """What: Test JSON serialization/deserialization round-trip."""

    def test_json_round_trip(self):
        """What: to_json -> from_json preserves all data."""
        smap = MicroopSourceMap()
        smap.record(0, 5)
        smap.record(1, 10)
        smap.resolve({
            5: Span(100, 110, 10, 5),
            10: Span(200, 215, 20, 1),
        }, file="test.ub")

        json_str = smap.to_json()
        restored = MicroopSourceMap.from_json(json_str)

        loc0 = restored.lookup(0)
        assert loc0 is not None
        assert loc0.line == 10
        assert loc0.col == 5
        assert loc0.file == "test.ub"
        assert loc0.span.start_offset == 100

        loc1 = restored.lookup(1)
        assert loc1 is not None
        assert loc1.line == 20

    def test_json_valid(self):
        """What: to_json produces valid JSON."""
        smap = MicroopSourceMap()
        smap.record(0, 0)
        smap.resolve({0: Span(0, 5, 1, 1)}, file="a.ub")
        data = json.loads(smap.to_json())
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["microop_idx"] == 0

    def test_source_location_to_dict(self):
        """What: SourceLocation.to_dict includes all fields."""
        loc = SourceLocation(
            microop_idx=3,
            instruction_idx=7,
            span=Span(50, 60, 5, 10),
            file="module.ub",
            line=5,
            col=10,
        )
        d = loc.to_dict()
        assert d["microop_idx"] == 3
        assert d["instruction_idx"] == 7
        assert d["span"]["line"] == 5
        assert d["file"] == "module.ub"

    def test_source_location_from_dict(self):
        """What: SourceLocation.from_dict reconstructs correctly."""
        d = {
            "microop_idx": 3,
            "instruction_idx": 7,
            "span": {"start_offset": 50, "end_offset": 60, "line": 5, "col": 10},
            "file": "mod.ub",
            "line": 5,
            "col": 10,
        }
        loc = SourceLocation.from_dict(d)
        assert loc.microop_idx == 3
        assert loc.span.start_offset == 50
        assert loc.file == "mod.ub"


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/tests/test_source_map.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# version: 0.1.0
