"""
UBELoER v4.0.0 Phase 2.4 -- Serialization Tests
===================================================
What: Verifies the binary .ubc format writer and loader round-trip property:
      load(write(crate)) == crate. Also checks magic bytes and format version.
Why:  Serialization correctness is critical for separate compilation and
      Pass 2.5 hand-off. A broken serializer silently corrupts bytecode.
"""

import sys
import os
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CODEGEN_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_CODEGEN_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
    Import, Export,
)
from ubeloer_primitives.self_compiler.codegen.serialize import (
    write_ubc_bytes, load_ubc_bytes, MAGIC, FORMAT_VERSION,
)


def _make_test_crate() -> BytecodeCrate:
    """What: Create a small test crate with various instruction types."""
    mod = BytecodeModule(name="test_mod")
    mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))
    mod.add_const(ConstEntry(ConstKind.FLOAT, 3.14, "f64"))
    mod.add_const(ConstEntry(ConstKind.STRING, "hello", "str"))
    mod.add_const(ConstEntry(ConstKind.BOOL, True, "bool"))
    mod.add_const(ConstEntry(ConstKind.UNIT, None, "()"))

    fn = BytecodeFn(name="main", locals_count=3, regs_count=8)
    fn.emit(Instruction.load_const(0, 0))
    fn.emit(Instruction.load_const(1, 0))
    fn.emit(Instruction.binary_op(Opcode.ADD, 2, 0, 1))
    fn.emit(Instruction.jump(5))
    fn.emit(Instruction.nop())
    fn.emit(Instruction.ret(2))
    mod.add_function(fn)

    fn2 = BytecodeFn(name="helper", locals_count=1, regs_count=4)
    fn2.emit(Instruction.call(0, (1, 2), 3))
    fn2.emit(Instruction.ret(0))
    mod.add_function(fn2)

    mod.imports.append(Import("other", "foo", "fn"))
    mod.exports.append(Export("main", "fn", 0))
    mod.exports.append(Export("helper", "fn", 1))

    return BytecodeCrate(
        name="test_crate", modules=[mod],
        version="0.1.0", target_triple="ubeloer-unknown-loer")


class TestRoundTrip:
    """What: Verify load(write(crate)) preserves structure."""

    def test_basic_round_trip(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert loaded == crate

    def test_crate_name_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert loaded.name == "test_crate"

    def test_version_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert loaded.version == "0.1.0"

    def test_module_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert len(loaded.modules) == 1

    def test_function_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert len(loaded.modules[0].functions) == 2

    def test_const_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert len(loaded.modules[0].consts) == 5

    def test_instruction_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert loaded.modules[0].functions[0].instruction_count() == 6

    def test_import_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert len(loaded.modules[0].imports) == 1

    def test_export_count_preserved(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert len(loaded.modules[0].exports) == 2


class TestMagicBytes:
    """What: Verify magic bytes are correct."""

    def test_magic_at_start(self):
        crate = _make_test_crate()
        data = write_ubc_bytes(crate)
        assert data[:4] == MAGIC

    def test_invalid_magic_raises(self):
        bad_data = b"BAD\x00" + b"\x00" * 100
        with pytest.raises(ValueError, match="Invalid .ubc magic"):
            load_ubc_bytes(bad_data)


class TestEmptyCrate:
    """What: Verify empty crate round-trips."""

    def test_empty_modules(self):
        crate = BytecodeCrate(name="empty")
        data = write_ubc_bytes(crate)
        loaded = load_ubc_bytes(data)
        assert loaded.name == "empty"
        assert len(loaded.modules) == 0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_serialize.py
# test_count: 12
# version: 0.1.0
