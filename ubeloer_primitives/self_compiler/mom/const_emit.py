"""
UBELoER v4.0.0 Phase 2.5 -- Constant Table Materialization
=============================================================
What: Serializes bytecode ConstEntry values into binary data segment entries
      suitable for direct memory reference by microops.
Why:  Bytecode constants are abstract (Python int, float, str). Microops
      need them as flat bytes at known offsets in a read-only data segment.

Encoding:
    Integers:  little-endian 8 bytes (i64)
    Floats:    IEEE 754 binary64 little-endian (8 bytes)
    Booleans:  1 byte (0 or 1), padded to 8 bytes for alignment
    Strings:   4-byte little-endian length prefix + UTF-8 bytes + NUL terminator,
               padded to 8-byte alignment
    Unit:      8 zero bytes
    Chars:     4-byte UTF-32LE code point, padded to 8 bytes

Owns: DataEntry, ConstEmitter
Depends on: __future__, struct, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    ConstEntry, ConstKind,
)
from ubeloer_primitives.self_compiler.mom.microop import DataSegment


# =============================================================================
# SECTION 1 -- Data Entry
# =============================================================================

@dataclass
class DataEntry:
    """
    What: A single entry in the materialized data segment.
    Why:  Records the offset and size of each constant, so microops can
          reference them by offset.
    """
    const_index: int   # What: Index in the bytecode const table
    offset: int        # What: Byte offset in the data segment
    size: int          # What: Size in bytes
    kind: ConstKind    # What: Kind of constant

    def __repr__(self) -> str:
        return f"DataEntry(const#{self.const_index}, @{self.offset}, {self.size}B, {self.kind.name})"


# =============================================================================
# SECTION 2 -- Constant Emitter
# =============================================================================

class ConstEmitter:
    """
    What: Emits bytecode constants into a binary data segment.
    Why:  The main entry point for constant materialization. Processes a
          list of ConstEntry objects and produces a DataSegment with
          a mapping from const_index to data segment offset.

    Usage:
        emitter = ConstEmitter()
        segment, entries, offset_map = emitter.emit(consts)
    """

    ALIGNMENT = 8  # What: 8-byte alignment for all entries.

    def emit(
        self, consts: List[ConstEntry],
    ) -> Tuple[DataSegment, List[DataEntry], dict]:
        """
        What: Serialize all constants into a contiguous data segment.
        Why:  Produces the binary data segment, a list of DataEntry metadata,
              and a dict mapping const_index -> data segment offset.

        Returns:
            (DataSegment, List[DataEntry], Dict[int, int])
        """
        buf = bytearray()
        entries: List[DataEntry] = []
        offset_map: dict = {}

        for idx, const in enumerate(consts):
            # What: Record the current offset.
            offset = len(buf)
            offset_map[idx] = offset

            # What: Serialize the constant value.
            data = self._serialize_const(const)
            size = len(data)

            entries.append(DataEntry(
                const_index=idx,
                offset=offset,
                size=size,
                kind=const.kind,
            ))

            buf.extend(data)

            # What: Pad to alignment boundary.
            pad = (self.ALIGNMENT - (len(buf) % self.ALIGNMENT)) % self.ALIGNMENT
            buf.extend(b"\x00" * pad)

        segment = DataSegment(
            data=bytes(buf),
            entries=[(e.offset, e.size) for e in entries],
            string_offsets={e.offset for e in entries if e.kind == ConstKind.STRING},
        )
        return segment, entries, offset_map

    def _serialize_const(self, const: ConstEntry) -> bytes:
        """
        What: Serialize a single ConstEntry to bytes.
        Why:  Dispatches by kind to the appropriate encoding.
        """
        if const.kind == ConstKind.INT:
            return self._emit_int(const.value)
        elif const.kind == ConstKind.FLOAT:
            return self._emit_float(const.value)
        elif const.kind == ConstKind.BOOL:
            return self._emit_bool(const.value)
        elif const.kind == ConstKind.STRING:
            return self._emit_string(const.value)
        elif const.kind == ConstKind.UNIT:
            return self._emit_unit()
        elif const.kind == ConstKind.CHAR:
            return self._emit_char(const.value)
        # What: Unknown kind -> 8 zero bytes.
        return b"\x00" * 8

    def _emit_int(self, value: int) -> bytes:
        """What: Encode integer as i64 little-endian."""
        # What: Clamp to 64-bit signed range.
        val = value & 0xFFFFFFFFFFFFFFFF
        if val >= 0x8000000000000000:
            val -= 0x10000000000000000
        return struct.pack("<q", val)

    def _emit_float(self, value: float) -> bytes:
        """What: Encode float as IEEE 754 binary64 little-endian."""
        return struct.pack("<d", float(value))

    def _emit_bool(self, value: bool) -> bytes:
        """What: Encode boolean as 1 byte + 7 padding bytes."""
        return struct.pack("<B", 1 if value else 0) + b"\x00" * 7

    def _emit_string(self, value: str) -> bytes:
        """
        What: Encode string as length-prefixed UTF-8 with NUL terminator.
        Why:  Length prefix allows O(1) length lookup; NUL terminator
              allows C-style string interop.
        """
        encoded = value.encode("utf-8") if isinstance(value, str) else b""
        # What: 4-byte length prefix (u32 LE) + content + NUL.
        return struct.pack("<I", len(encoded)) + encoded + b"\x00"

    def _emit_unit(self) -> bytes:
        """What: Unit type is 8 zero bytes."""
        return b"\x00" * 8

    def _emit_char(self, value: str) -> bytes:
        """What: Encode char as UTF-32LE code point + 4 bytes padding."""
        cp = ord(value[0]) if isinstance(value, str) and len(value) > 0 else 0
        return struct.pack("<I", cp) + b"\x00" * 4


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mom/const_emit.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.5 (MOM integration)
# exports: ConstEmitter, DataEntry, DataSegment
# encoding: i64 LE (int), f64 LE (float), u8+pad (bool), u32+utf8+NUL (str)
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
# Lines:      187
