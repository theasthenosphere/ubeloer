"""
UBELoER v4.0.0 Phase 2.5 -- Source Map Preservation
======================================================
What: Extends the bytecode source map (instruction-idx -> MIR span) through
      the microop layer: microop-idx -> instruction-idx -> MIR span ->
      file:line:col. Output is structured JSON for debugger consumption.
Why:  Debuggers (gdb-equivalent for self-compiled UBELoER binaries) need to
      map hardware instruction addresses back to source locations. This module
      preserves the chain through the microop lowering.

Chain:
    1. Pass 2.4 source_map: instruction_idx -> Span(start_offset, end_offset, line, col)
    2. Pass 2.5 extends:    microop_idx -> instruction_idx (from lowering)
    3. Combined:            microop_idx -> file:line:col

Output format:
    JSON array of SourceLocation objects, one per microop.

Owns: SourceLocation, MicroopSourceMap
Depends on: __future__, json, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span


# =============================================================================
# SECTION 1 -- Source Location
# =============================================================================

@dataclass
class SourceLocation:
    """
    What: A resolved source location for a single microop.
    Why:  Links a microop index back to its originating source position.
    """
    microop_idx: int
    instruction_idx: Optional[int] = None
    span: Optional[Span] = None
    file: str = ""
    line: int = 0
    col: int = 0

    def to_dict(self) -> dict:
        """What: Serialize to JSON-compatible dict."""
        d: dict = {"microop_idx": self.microop_idx}
        if self.instruction_idx is not None:
            d["instruction_idx"] = self.instruction_idx
        if self.span is not None:
            d["span"] = {
                "start_offset": self.span.start_offset,
                "end_offset": self.span.end_offset,
                "line": self.span.line,
                "col": self.span.col,
            }
        if self.file:
            d["file"] = self.file
        d["line"] = self.line
        d["col"] = self.col
        return d

    @staticmethod
    def from_dict(d: dict) -> SourceLocation:
        """What: Deserialize from JSON-compatible dict."""
        span = None
        if "span" in d:
            s = d["span"]
            span = Span(s["start_offset"], s["end_offset"], s["line"], s["col"])
        return SourceLocation(
            microop_idx=d["microop_idx"],
            instruction_idx=d.get("instruction_idx"),
            span=span,
            file=d.get("file", ""),
            line=d.get("line", 0),
            col=d.get("col", 0),
        )


# =============================================================================
# SECTION 2 -- Microop Source Map
# =============================================================================

class MicroopSourceMap:
    """
    What: Builds and queries the microop-level source map.
    Why:  During lowering, each emitted microop is associated with the bytecode
          instruction that produced it. This class records that association and
          resolves the full chain to source locations.

    Usage:
        smap = MicroopSourceMap()
        smap.record(microop_idx=0, instruction_idx=5)
        smap.record(microop_idx=1, instruction_idx=5)
        smap.resolve(bytecode_source_map={5: Span(...)}, file="foo.ub")
        loc = smap.lookup(0)
    """

    def __init__(self) -> None:
        # What: microop_idx -> instruction_idx mapping.
        self._mop_to_instr: Dict[int, int] = {}
        # What: Resolved locations.
        self._locations: Dict[int, SourceLocation] = {}
        # What: Whether resolve() has been called.
        self._resolved: bool = False

    def record(self, microop_idx: int, instruction_idx: int) -> None:
        """
        What: Record that a microop was emitted from a bytecode instruction.
        Why:  Called during the lowering pass for each emitted microop.
        """
        self._mop_to_instr[microop_idx] = instruction_idx

    def resolve(
        self,
        bytecode_source_map: Dict[int, Optional[Span]],
        file: str = "",
    ) -> None:
        """
        What: Resolve the full chain: microop -> instruction -> span -> file:line:col.
        Why:  Called after all microops are emitted. Populates the _locations dict.
        """
        self._locations.clear()

        for mop_idx, instr_idx in self._mop_to_instr.items():
            span = bytecode_source_map.get(instr_idx)
            loc = SourceLocation(
                microop_idx=mop_idx,
                instruction_idx=instr_idx,
                span=span,
                file=file,
                line=span.line if span else 0,
                col=span.col if span else 0,
            )
            self._locations[mop_idx] = loc

        self._resolved = True

    def lookup(self, microop_idx: int) -> Optional[SourceLocation]:
        """What: Look up the source location for a microop index."""
        return self._locations.get(microop_idx)

    def all_locations(self) -> List[SourceLocation]:
        """What: Return all resolved locations in order."""
        return [self._locations[k] for k in sorted(self._locations.keys())]

    def to_json(self, indent: int = 2) -> str:
        """
        What: Serialize the entire source map to JSON.
        Why:  Written alongside the MicroopModule for debugger consumption.
        """
        locs = self.all_locations()
        return json.dumps([loc.to_dict() for loc in locs], indent=indent)

    @staticmethod
    def from_json(data: str) -> MicroopSourceMap:
        """What: Deserialize a source map from JSON."""
        smap = MicroopSourceMap()
        entries = json.loads(data)
        for d in entries:
            loc = SourceLocation.from_dict(d)
            smap._mop_to_instr[loc.microop_idx] = loc.instruction_idx or 0
            smap._locations[loc.microop_idx] = loc
        smap._resolved = True
        return smap

    def entry_count(self) -> int:
        """What: Number of microop entries in the source map."""
        return len(self._mop_to_instr)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/source_map.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: MicroopSourceMap, SourceLocation
# format: JSON array of {microop_idx, instruction_idx, span, file, line, col}
# version: 0.1.0

# [UBELoER] — File Metadata
# Author:     eta235
# Project:    UBELoER — self-hosting native x86-64/ELF compiler for Sigil
# Version:    1.0.0
# Updated:    2026-07-25
# Status:     active
# Role:       Python stage-0 / tooling
# Stability:  stable
# ErrorModel: TODO — refuse-loudly vs propagate; state it explicitly
# Depends:    see 'Depends on' in the top docstring
# Exposes:    see 'Owns' in the top docstring
# Lines:      191
