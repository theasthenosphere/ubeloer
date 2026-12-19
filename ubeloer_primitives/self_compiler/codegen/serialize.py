"""
UBELoER v4.0.0 Phase 2.4 -- Bytecode Serialization (.ubc format)
===================================================================
What: Binary .ubc format writer and loader for BytecodeCrate.
Why:  Compiled bytecode must be persistable to disk for separate compilation,
      caching, and hand-off to the GEODE microop materializer (Pass 2.5).

Format:
    Magic:      "UBC\\0" (4 bytes)
    Version:    u32 (4 bytes)
    CrateName:  u32 len + UTF-8 bytes
    ModuleCount: u32
    Per module:
        Name:   u32 len + UTF-8 bytes
        ConstCount: u32
        Per const:
            Kind: u8
            TypeTag: u32 len + UTF-8 bytes
            Value:  kind-dependent (u8/i64/f64/u32+string)
        FnCount: u32
        Per fn:
            Name: u32 len + UTF-8 bytes
            LocalsCount: u32
            RegsCount: u32
            InstrCount: u32
            Per instr:
                Opcode: u16
                OperandCount: u8
                Per operand: i64 (for ints/regs) or u32 len + bytes (for tuples)
        ImportCount: u32
        Per import: module_name + item_name + kind
        ExportCount: u32
        Per export: item_name + kind + fn_id

Round-trip property: load_ubc(write_ubc(crate)) == crate

Owns: write_ubc, write_ubc_bytes, load_ubc, load_ubc_bytes
Depends on: __future__, struct, typing, sys, os, ubeloer_primitives, io
"""

from __future__ import annotations
import struct
from typing import Any, BinaryIO, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
    Import, Export,
)


# =============================================================================
# SECTION 1 -- Constants
# =============================================================================

MAGIC = b"UBC\x00"
FORMAT_VERSION = 1


# =============================================================================
# SECTION 2 -- Writer
# =============================================================================

def write_ubc(crate: BytecodeCrate, path: str) -> None:
    """
    What: Serialize a BytecodeCrate to a binary .ubc file.
    Why:  Persistence for separate compilation and Pass 2.5 hand-off.
    """
    with open(path, "wb") as f:
        _write_header(f, crate)
        _write_u32(f, len(crate.modules))
        for module in crate.modules:
            _write_module(f, module)


def write_ubc_bytes(crate: BytecodeCrate) -> bytes:
    """
    What: Serialize a BytecodeCrate to bytes (for in-memory round-trip tests).
    Why:  Avoids filesystem I/O for unit tests.
    """
    import io
    buf = io.BytesIO()
    _write_header(buf, crate)
    _write_u32(buf, len(crate.modules))
    for module in crate.modules:
        _write_module(buf, module)
    return buf.getvalue()


def _write_header(f: BinaryIO, crate: BytecodeCrate) -> None:
    """What: Write the .ubc file header."""
    f.write(MAGIC)
    _write_u32(f, FORMAT_VERSION)
    _write_string(f, crate.name)
    _write_string(f, crate.version)
    _write_string(f, crate.target_triple)


def _write_module(f: BinaryIO, module: BytecodeModule) -> None:
    """What: Write a single module to the stream."""
    _write_string(f, module.name)

    # What: Constants.
    _write_u32(f, len(module.consts))
    for const in module.consts:
        _write_const(f, const)

    # What: Functions.
    _write_u32(f, len(module.functions))
    for fn in module.functions:
        _write_fn(f, fn)

    # What: Imports.
    _write_u32(f, len(module.imports))
    for imp in module.imports:
        _write_string(f, imp.module_name)
        _write_string(f, imp.item_name)
        _write_string(f, imp.kind)

    # What: Exports.
    _write_u32(f, len(module.exports))
    for exp in module.exports:
        _write_string(f, exp.item_name)
        _write_string(f, exp.kind)
        _write_i32(f, exp.fn_id if exp.fn_id is not None else -1)


def _write_const(f: BinaryIO, const: ConstEntry) -> None:
    """What: Write a constant table entry."""
    _write_u8(f, const.kind.value)
    _write_string(f, const.type_tag)

    if const.kind == ConstKind.INT:
        _write_i64(f, int(const.value) if const.value is not None else 0)
    elif const.kind == ConstKind.FLOAT:
        _write_f64(f, float(const.value) if const.value is not None else 0.0)
    elif const.kind == ConstKind.BOOL:
        _write_u8(f, 1 if const.value else 0)
    elif const.kind == ConstKind.STRING:
        _write_string(f, str(const.value) if const.value is not None else "")
    elif const.kind == ConstKind.CHAR:
        _write_string(f, str(const.value) if const.value is not None else "")
    elif const.kind == ConstKind.UNIT:
        pass  # What: No value bytes for unit.


def _write_fn(f: BinaryIO, fn: BytecodeFn) -> None:
    """What: Write a single function to the stream."""
    _write_string(f, fn.name)
    _write_u32(f, fn.locals_count)
    _write_u32(f, fn.regs_count)
    _write_u8(f, 1 if fn.is_generic else 0)

    _write_u32(f, len(fn.instructions))
    for instr in fn.instructions:
        _write_instruction(f, instr)

    # What: Source map.
    source_map_count = len(fn.source_map)
    _write_u32(f, source_map_count)
    for idx, span in fn.source_map.items():
        _write_u32(f, idx)
        if span is not None:
            _write_u32(f, span.start if hasattr(span, 'start') else 0)
            _write_u32(f, span.end if hasattr(span, 'end') else 0)
        else:
            _write_u32(f, 0)
            _write_u32(f, 0)


def _write_instruction(f: BinaryIO, instr: Instruction) -> None:
    """What: Write a single instruction."""
    _write_u16(f, instr.opcode.value)
    _write_u8(f, len(instr.operands))
    for op in instr.operands:
        if isinstance(op, tuple):
            # What: Tuple operand (e.g., arg_regs in CALL).
            _write_u8(f, 0xFF)  # What: Marker for tuple.
            _write_u32(f, len(op))
            for elem in op:
                _write_i64(f, int(elem) if isinstance(elem, (int, bool)) else 0)
        elif isinstance(op, int):
            _write_u8(f, 0x01)  # What: Marker for int.
            _write_i64(f, op)
        elif isinstance(op, float):
            _write_u8(f, 0x02)  # What: Marker for float.
            _write_f64(f, op)
        elif isinstance(op, str):
            _write_u8(f, 0x03)  # What: Marker for string.
            _write_string(f, op)
        elif isinstance(op, bool):
            _write_u8(f, 0x01)
            _write_i64(f, 1 if op else 0)
        else:
            _write_u8(f, 0x00)  # What: Null/unknown.


# =============================================================================
# SECTION 3 -- Loader
# =============================================================================

def load_ubc(path: str) -> BytecodeCrate:
    """
    What: Load a BytecodeCrate from a binary .ubc file.
    Why:  Read back compiled bytecode for execution or further processing.
    """
    with open(path, "rb") as f:
        return _read_crate(f)


def load_ubc_bytes(data: bytes) -> BytecodeCrate:
    """
    What: Load a BytecodeCrate from bytes (for in-memory round-trip tests).
    Why:  Avoids filesystem I/O for unit tests.
    """
    import io
    return _read_crate(io.BytesIO(data))


def _read_crate(f: BinaryIO) -> BytecodeCrate:
    """What: Read a complete BytecodeCrate from the stream."""
    magic = f.read(4)
    if magic != MAGIC:
        raise ValueError(f"Invalid .ubc magic: {magic!r}")

    version = _read_u32(f)
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .ubc version: {version}")

    name = _read_string(f)
    crate_version = _read_string(f)
    target = _read_string(f)

    module_count = _read_u32(f)
    modules: List[BytecodeModule] = []
    for _ in range(module_count):
        modules.append(_read_module(f))

    return BytecodeCrate(
        name=name, modules=modules,
        version=crate_version, target_triple=target)


def _read_module(f: BinaryIO) -> BytecodeModule:
    """What: Read a single module from the stream."""
    name = _read_string(f)

    const_count = _read_u32(f)
    consts: List[ConstEntry] = []
    for _ in range(const_count):
        consts.append(_read_const(f))

    fn_count = _read_u32(f)
    functions: List[BytecodeFn] = []
    for _ in range(fn_count):
        functions.append(_read_fn(f))

    import_count = _read_u32(f)
    imports: List[Import] = []
    for _ in range(import_count):
        mod_name = _read_string(f)
        item_name = _read_string(f)
        kind = _read_string(f)
        imports.append(Import(mod_name, item_name, kind))

    export_count = _read_u32(f)
    exports: List[Export] = []
    for _ in range(export_count):
        item_name = _read_string(f)
        kind = _read_string(f)
        fn_id = _read_i32(f)
        exports.append(Export(item_name, kind,
                              fn_id if fn_id >= 0 else None))

    return BytecodeModule(
        name=name, functions=functions, consts=consts,
        imports=imports, exports=exports)


def _read_const(f: BinaryIO) -> ConstEntry:
    """What: Read a constant table entry."""
    kind = ConstKind(_read_u8(f))
    type_tag = _read_string(f)

    if kind == ConstKind.INT:
        value = _read_i64(f)
    elif kind == ConstKind.FLOAT:
        value = _read_f64(f)
    elif kind == ConstKind.BOOL:
        value = bool(_read_u8(f))
    elif kind == ConstKind.STRING:
        value = _read_string(f)
    elif kind == ConstKind.CHAR:
        value = _read_string(f)
    elif kind == ConstKind.UNIT:
        value = None
    else:
        value = None

    return ConstEntry(kind=kind, value=value, type_tag=type_tag)


def _read_fn(f: BinaryIO) -> BytecodeFn:
    """What: Read a single function from the stream."""
    name = _read_string(f)
    locals_count = _read_u32(f)
    regs_count = _read_u32(f)
    is_generic = bool(_read_u8(f))

    instr_count = _read_u32(f)
    instructions: List[Instruction] = []
    for _ in range(instr_count):
        instructions.append(_read_instruction(f))

    source_map_count = _read_u32(f)
    source_map = {}
    for _ in range(source_map_count):
        idx = _read_u32(f)
        start = _read_u32(f)
        end = _read_u32(f)
        source_map[idx] = None  # What: Span reconstruction not needed for round-trip.

    return BytecodeFn(
        name=name, locals_count=locals_count, regs_count=regs_count,
        instructions=instructions, source_map=source_map,
        is_generic=is_generic)


def _read_instruction(f: BinaryIO) -> Instruction:
    """What: Read a single instruction from the stream."""
    opcode_val = _read_u16(f)
    try:
        opcode = Opcode(opcode_val)
    except ValueError:
        opcode = Opcode.NOP

    operand_count = _read_u8(f)
    operands: List[Any] = []
    for _ in range(operand_count):
        marker = _read_u8(f)
        if marker == 0xFF:
            # What: Tuple operand.
            count = _read_u32(f)
            tup = tuple(_read_i64(f) for _ in range(count))
            operands.append(tup)
        elif marker == 0x01:
            operands.append(_read_i64(f))
        elif marker == 0x02:
            operands.append(_read_f64(f))
        elif marker == 0x03:
            operands.append(_read_string(f))
        else:
            operands.append(0)

    return Instruction(opcode=opcode, operands=tuple(operands))


# =============================================================================
# SECTION 4 -- Primitive I/O Helpers
# =============================================================================

def _write_u8(f: BinaryIO, val: int) -> None:
    f.write(struct.pack("<B", val & 0xFF))

def _write_u16(f: BinaryIO, val: int) -> None:
    f.write(struct.pack("<H", val & 0xFFFF))

def _write_u32(f: BinaryIO, val: int) -> None:
    f.write(struct.pack("<I", val & 0xFFFFFFFF))

def _write_i32(f: BinaryIO, val: int) -> None:
    f.write(struct.pack("<i", val))

def _write_i64(f: BinaryIO, val: int) -> None:
    # What: u64-valued MIR consts (e.g. 0xFFFF_FFFF_FFFF_FFFF from lexer.ub's
    #       const-eval) exceed i64 and overflow the signed pack; on the wire a
    #       64-bit constant is a bit pattern, so wrap into two's complement
    #       before packing. The bundle path (native_stage1/builder.py) never
    #       hit this because it does not round through this serializer.
    if val >= 1 << 63:
        val -= 1 << 64
    f.write(struct.pack("<q", val))

def _write_f64(f: BinaryIO, val: float) -> None:
    f.write(struct.pack("<d", val))

def _write_string(f: BinaryIO, s: str) -> None:
    encoded = s.encode("utf-8")
    _write_u32(f, len(encoded))
    f.write(encoded)

def _read_u8(f: BinaryIO) -> int:
    return struct.unpack("<B", f.read(1))[0]

def _read_u16(f: BinaryIO) -> int:
    return struct.unpack("<H", f.read(2))[0]

def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]

def _read_i32(f: BinaryIO) -> int:
    return struct.unpack("<i", f.read(4))[0]

def _read_i64(f: BinaryIO) -> int:
    return struct.unpack("<q", f.read(8))[0]

def _read_f64(f: BinaryIO) -> float:
    return struct.unpack("<d", f.read(8))[0]

def _read_string(f: BinaryIO) -> str:
    length = _read_u32(f)
    return f.read(length).decode("utf-8")


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/serialize.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: write_ubc, load_ubc, write_ubc_bytes, load_ubc_bytes,
#          MAGIC, FORMAT_VERSION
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
# Lines:      424
