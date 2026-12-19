"""
UBELoER v4.0.0 Phase 2.13b -- Runtime Stubs Tests
====================================================
What: Comprehensive tests for the runtime subsystem (heap, string_heap,
      vec_heap, aggregate) and their integration with the bytecode
      interpreter via extension opcodes.
Why:  Verifies that non-primitive types (String, Vec, structs, enums) work
      correctly through the bytecode interpreter, which is prerequisite
      for self-compilation in Pass 2.14.

Test categories:
    1. HeapManager: alloc/free round-trip, alignment, growth, leak detection
    2. StringHeap: intern, read, intern dedup, free, concat
    3. VecHeap: new, push, get, len, growth, free
    4. AggregateHeap: struct construct/field_get/field_set, enum construct/tag_get
    5. Interpreter integration: extension opcodes for string, vec, aggregate
    6. End-to-end: UBELoER program using Vec + String through native bytecode
"""

import struct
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

from ubeloer_primitives.self_compiler.codegen.runtime.heap import (
    HeapManager, WORD_SIZE, NULL_PTR,
)
from ubeloer_primitives.self_compiler.codegen.runtime.string_heap import (
    StringHeap, STRING_HEADER_SIZE,
)
from ubeloer_primitives.self_compiler.codegen.runtime.vec_heap import (
    VecHeap, VEC_HEADER_SIZE,
)
from ubeloer_primitives.self_compiler.codegen.runtime.aggregate import (
    AggregateHeap, ENUM_TAG_OFFSET, ENUM_PAYLOAD_OFFSET,
)
from ubeloer_primitives.self_compiler.codegen.bytecode import (
    Opcode, Instruction, ConstEntry, ConstKind,
    BytecodeFn, BytecodeModule, BytecodeCrate,
)
from ubeloer_primitives.self_compiler.codegen.interpreter import (
    Interpreter, RuntimeError as InterpRuntimeError,
)


# =============================================================================
# SECTION 1 -- HeapManager Tests
# =============================================================================

class TestHeapManagerAllocFree:
    """What: Basic allocation and freeing on the heap."""

    def test_alloc_returns_nonzero(self):
        """What: alloc always returns a non-null address."""
        heap = HeapManager()
        addr = heap.alloc(64, 8)
        assert addr > 0

    def test_alloc_free_roundtrip(self):
        """What: alloc then free does not raise, and leak_check is clean."""
        heap = HeapManager()
        addr = heap.alloc(32, 8)
        heap.free(addr)
        assert heap.allocation_count() == 0
        assert heap.leak_check() == []

    def test_double_free_raises(self):
        """What: Freeing an already-freed address raises ValueError."""
        heap = HeapManager()
        addr = heap.alloc(16, 8)
        heap.free(addr)
        with pytest.raises(ValueError, match="already freed"):
            heap.free(addr)

    def test_free_unallocated_raises(self):
        """What: Freeing an address that was never allocated raises."""
        heap = HeapManager()
        with pytest.raises(ValueError, match="never allocated"):
            heap.free(999999)

    def test_alignment(self):
        """What: Allocations are aligned to the requested boundary."""
        heap = HeapManager()
        addr_8 = heap.alloc(1, 8)
        assert addr_8 % 8 == 0
        addr_16 = heap.alloc(1, 16)
        assert addr_16 % 16 == 0

    def test_multiple_allocs_no_overlap(self):
        """What: Sequential allocations do not overlap."""
        heap = HeapManager()
        a1 = heap.alloc(32, 8)
        a2 = heap.alloc(32, 8)
        assert a1 != a2
        # What: Verify no overlap: [a1, a1+32) and [a2, a2+32) are disjoint.
        assert a1 + 32 <= a2 or a2 + 32 <= a1


class TestHeapManagerReadWrite:
    """What: Byte-level and word-level read/write."""

    def test_write_read_word(self):
        """What: Write a u64 word and read it back."""
        heap = HeapManager()
        addr = heap.alloc(8, 8)
        heap.write_word(addr, 0xDEADBEEFCAFE)
        assert heap.read_word(addr) == 0xDEADBEEFCAFE

    def test_write_read_bytes(self):
        """What: Write arbitrary bytes and read them back."""
        heap = HeapManager()
        addr = heap.alloc(5, 8)
        heap.write_bytes(addr, b"hello")
        assert heap.read_bytes(addr, 5) == b"hello"

    def test_write_read_i64_negative(self):
        """What: Signed i64 round-trips correctly for negative values."""
        heap = HeapManager()
        addr = heap.alloc(8, 8)
        heap.write_i64(addr, -42)
        assert heap.read_i64(addr) == -42

    def test_free_list_reuse(self):
        """What: Freed memory can be reused by subsequent allocations."""
        heap = HeapManager()
        a1 = heap.alloc(64, 8)
        heap.free(a1)
        # What: Next alloc of same size should reuse the freed block.
        a2 = heap.alloc(64, 8)
        # What: The address should be the same (best-fit reuse).
        assert a2 == a1


class TestHeapManagerGrowth:
    """What: Heap grows when allocations exceed initial size."""

    def test_grow_on_large_alloc(self):
        """What: Allocating more than initial size triggers growth."""
        heap = HeapManager(initial_size=256)
        addr = heap.alloc(512, 8)
        assert addr > 0
        assert heap.total_capacity() >= 512 + WORD_SIZE


class TestHeapManagerLeakDetection:
    """What: Leak detection identifies unfreed allocations."""

    def test_leak_check_detects_leak(self):
        heap = HeapManager()
        heap.alloc(32, 8)
        heap.alloc(64, 8)
        leaks = heap.leak_check()
        assert len(leaks) == 2

    def test_leak_check_clean_after_free(self):
        heap = HeapManager()
        a1 = heap.alloc(32, 8)
        a2 = heap.alloc(64, 8)
        heap.free(a1)
        heap.free(a2)
        assert heap.leak_check() == []

    def test_reset_clears_all(self):
        heap = HeapManager()
        heap.alloc(32, 8)
        heap.reset()
        assert heap.allocation_count() == 0
        assert heap.bytes_allocated() == 0


# =============================================================================
# SECTION 2 -- StringHeap Tests
# =============================================================================

class TestStringHeapIntern:
    """What: String interning and deduplication."""

    def test_intern_returns_nonzero(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.intern("hello")
        assert ptr > 0

    def test_intern_read_roundtrip(self):
        """What: Intern a string, read it back, content matches."""
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.intern("world")
        assert sh.read(ptr) == "world"

    def test_intern_same_string_returns_same_addr(self):
        """What: Interning the same string twice returns the same address."""
        heap = HeapManager()
        sh = StringHeap(heap)
        p1 = sh.intern("duplicate")
        p2 = sh.intern("duplicate")
        assert p1 == p2

    def test_intern_different_strings_different_addrs(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        p1 = sh.intern("alpha")
        p2 = sh.intern("beta")
        assert p1 != p2

    def test_intern_empty_string(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.intern("")
        assert sh.read(ptr) == ""
        assert sh.string_len(ptr) == 0

    def test_intern_utf8_multibyte(self):
        """What: UTF-8 multi-byte characters are handled correctly."""
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.intern("café")  # "cafe" + combining accent
        text = sh.read(ptr)
        assert text == "café"
        # What: Byte length should be > char count for multi-byte.
        assert sh.string_len(ptr) == len("café".encode("utf-8"))


class TestStringHeapAlloc:
    """What: Non-interned string allocation."""

    def test_alloc_string_fresh(self):
        """What: alloc_string always creates a new allocation."""
        heap = HeapManager()
        sh = StringHeap(heap)
        p1 = sh.alloc_string("same")
        p2 = sh.alloc_string("same")
        assert p1 != p2  # What: Different addresses unlike intern.
        assert sh.read(p1) == "same"
        assert sh.read(p2) == "same"


class TestStringHeapFree:
    """What: String freeing and cleanup."""

    def test_free_string(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.intern("temporary")
        sh.free_string(ptr)
        assert sh.interned_count() == 0

    def test_read_null_raises(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        with pytest.raises(ValueError, match="null pointer"):
            sh.read(NULL_PTR)


class TestStringHeapConcat:
    """What: String concatenation."""

    def test_concat_two_strings(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        p1 = sh.intern("Hello, ")
        p2 = sh.intern("world!")
        p3 = sh.concat(p1, p2)
        assert sh.read(p3) == "Hello, world!"


class TestStringHeapPushStr:
    """What: Appending to a string."""

    def test_push_str(self):
        heap = HeapManager()
        sh = StringHeap(heap)
        ptr = sh.alloc_string("Hello")
        new_ptr = sh.push_str(ptr, ", world!")
        assert sh.read(new_ptr) == "Hello, world!"


# =============================================================================
# SECTION 3 -- VecHeap Tests
# =============================================================================

class TestVecHeapBasic:
    """What: Vec creation and basic operations."""

    def test_new_vec(self):
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 4)
        assert ptr > 0
        assert vh.vec_len(ptr) == 0
        assert vh.vec_capacity(ptr) == 4

    def test_push_and_get(self):
        """What: Push elements and get them back by index."""
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 4)
        vh.vec_push_word(ptr, 10)
        vh.vec_push_word(ptr, 20)
        vh.vec_push_word(ptr, 30)
        assert vh.vec_len(ptr) == 3
        assert vh.vec_get_word(ptr, 0) == 10
        assert vh.vec_get_word(ptr, 1) == 20
        assert vh.vec_get_word(ptr, 2) == 30

    def test_get_out_of_bounds_raises(self):
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 4)
        vh.vec_push_word(ptr, 1)
        with pytest.raises(IndexError):
            vh.vec_get_word(ptr, 5)


class TestVecHeapGrowth:
    """What: Vec grows when capacity is exceeded."""

    def test_grow_on_push(self):
        """What: Pushing beyond initial capacity triggers growth."""
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 2)
        assert vh.vec_capacity(ptr) == 2
        # What: Push 3 elements -- should trigger growth.
        vh.vec_push_word(ptr, 100)
        vh.vec_push_word(ptr, 200)
        vh.vec_push_word(ptr, 300)
        assert vh.vec_len(ptr) == 3
        assert vh.vec_capacity(ptr) >= 3
        # What: All elements are still readable after growth.
        assert vh.vec_get_word(ptr, 0) == 100
        assert vh.vec_get_word(ptr, 1) == 200
        assert vh.vec_get_word(ptr, 2) == 300

    def test_grow_many_elements(self):
        """What: Pushing many elements triggers multiple growths."""
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 1)
        for i in range(100):
            vh.vec_push_word(ptr, i * 7)
        assert vh.vec_len(ptr) == 100
        for i in range(100):
            assert vh.vec_get_word(ptr, i) == i * 7


class TestVecHeapSet:
    """What: Setting elements by index."""

    def test_set_element(self):
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 4)
        vh.vec_push_word(ptr, 10)
        vh.vec_push_word(ptr, 20)
        # What: Replace element at index 0.
        element_bytes = struct.pack("<Q", 99)
        vh.vec_set(ptr, 0, element_bytes)
        assert vh.vec_get_word(ptr, 0) == 99
        assert vh.vec_get_word(ptr, 1) == 20  # What: Unchanged.


class TestVecHeapFree:
    """What: Freeing a Vec."""

    def test_free_vec(self):
        heap = HeapManager()
        vh = VecHeap(heap)
        ptr = vh.new_vec("i64", 4)
        vh.vec_push_word(ptr, 1)
        vh.vec_free(ptr)
        assert vh.vec_count() == 0


# =============================================================================
# SECTION 4 -- AggregateHeap Tests
# =============================================================================

class TestAggregateStruct:
    """What: Struct construction and field access on the heap."""

    def test_construct_struct(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_struct([10, 20, 30])
        assert ptr > 0
        assert agg.get_kind(ptr) == "struct"

    def test_field_get_struct(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_struct([100, 200, 300])
        assert agg.field_get(ptr, 0) == 100
        assert agg.field_get(ptr, 1) == 200
        assert agg.field_get(ptr, 2) == 300

    def test_field_set_struct(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_struct([10, 20])
        agg.field_set(ptr, 0, 99)
        assert agg.field_get(ptr, 0) == 99
        assert agg.field_get(ptr, 1) == 20  # What: Unchanged.


class TestAggregateEnum:
    """What: Enum construction and discriminant/payload access."""

    def test_construct_enum_unit_variant(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_enum(tag=0, field_values=[])
        assert agg.tag_get(ptr) == 0
        assert agg.get_kind(ptr) == "enum"

    def test_construct_enum_with_payload(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_enum(tag=2, field_values=[42, 99])
        assert agg.tag_get(ptr) == 2
        assert agg.enum_field_get(ptr, 0) == 42
        assert agg.enum_field_get(ptr, 1) == 99

    def test_tag_get_discriminant(self):
        """What: Different tags are stored and retrieved correctly."""
        heap = HeapManager()
        agg = AggregateHeap(heap)
        p0 = agg.construct_enum(tag=0, field_values=[])
        p1 = agg.construct_enum(tag=1, field_values=[10])
        p2 = agg.construct_enum(tag=5, field_values=[])
        assert agg.tag_get(p0) == 0
        assert agg.tag_get(p1) == 1
        assert agg.tag_get(p2) == 5

    def test_enum_field_set(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        ptr = agg.construct_enum(tag=1, field_values=[10, 20])
        agg.enum_field_set(ptr, 0, 77)
        assert agg.enum_field_get(ptr, 0) == 77
        assert agg.enum_field_get(ptr, 1) == 20

    def test_null_pointer_raises(self):
        heap = HeapManager()
        agg = AggregateHeap(heap)
        with pytest.raises(ValueError, match="null pointer"):
            agg.field_get(NULL_PTR, 0)
        with pytest.raises(ValueError, match="null pointer"):
            agg.tag_get(NULL_PTR)


# =============================================================================
# SECTION 5 -- Interpreter Extension Opcode Tests
# =============================================================================

class TestInterpreterStringOpcodes:
    """What: String extension opcodes through the interpreter."""

    def test_alloc_string_and_string_len(self):
        """What: ALLOC_STRING + STRING_LEN round-trip."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.STRING, "hello", "str"))

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        # What: r1 = alloc_string("hello")
        fn.emit(Instruction.alloc_string(1, 0))
        # What: r0 = string_len(r1)
        fn.emit(Instruction.string_len(0, 1))
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 5  # What: "hello" is 5 bytes.

    def test_string_concat(self):
        """What: STRING_CONCAT creates a new concatenated string."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.STRING, "Hello, ", "str"))
        mod.add_const(ConstEntry(ConstKind.STRING, "world!", "str"))

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        fn.emit(Instruction.alloc_string(1, 0))  # r1 = "Hello, "
        fn.emit(Instruction.alloc_string(2, 1))  # r2 = "world!"
        fn.emit(Instruction.string_concat(3, 1, 2))  # r3 = concat(r1, r2)
        fn.emit(Instruction.string_len(0, 3))    # r0 = len(r3)
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 13  # What: "Hello, world!" is 13 bytes.


class TestInterpreterVecOpcodes:
    """What: Vec extension opcodes through the interpreter."""

    def test_vec_new_push_len(self):
        """What: VEC_NEW + VEC_PUSH + VEC_LEN."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 4, "i32"))    # capacity
        mod.add_const(ConstEntry(ConstKind.INT, 10, "i32"))   # element 1
        mod.add_const(ConstEntry(ConstKind.INT, 20, "i32"))   # element 2
        mod.add_const(ConstEntry(ConstKind.INT, 30, "i32"))   # element 3

        fn = BytecodeFn(name="main", locals_count=6, regs_count=10)
        fn.emit(Instruction.load_const(1, 0))             # r1 = 4 (capacity)
        fn.emit(Instruction.vec_new(2, 1))                 # r2 = Vec::new(cap=4)
        fn.emit(Instruction.load_const(3, 1))              # r3 = 10
        fn.emit(Instruction.vec_push(2, 3))                # vec.push(10)
        fn.emit(Instruction.load_const(3, 2))              # r3 = 20
        fn.emit(Instruction.vec_push(2, 3))                # vec.push(20)
        fn.emit(Instruction.load_const(3, 3))              # r3 = 30
        fn.emit(Instruction.vec_push(2, 3))                # vec.push(30)
        fn.emit(Instruction.vec_len(0, 2))                 # r0 = vec.len()
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 3

    def test_vec_push_get(self):
        """What: VEC_PUSH + VEC_GET retrieves correct element."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 4, "i32"))    # capacity
        mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))   # element
        mod.add_const(ConstEntry(ConstKind.INT, 0, "i32"))    # index

        fn = BytecodeFn(name="main", locals_count=6, regs_count=10)
        fn.emit(Instruction.load_const(1, 0))              # r1 = 4
        fn.emit(Instruction.vec_new(2, 1))                  # r2 = Vec
        fn.emit(Instruction.load_const(3, 1))               # r3 = 42
        fn.emit(Instruction.vec_push(2, 3))                 # vec.push(42)
        fn.emit(Instruction.load_const(4, 2))               # r4 = 0 (index)
        fn.emit(Instruction.vec_get(0, 2, 4))               # r0 = vec[0]
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 42


class TestInterpreterAggregateOpcodes:
    """What: Aggregate (struct/enum) extension opcodes."""

    def test_aggregate_new_field_get(self):
        """What: AGGREGATE_NEW + FIELD_GET."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 10, "i32"))
        mod.add_const(ConstEntry(ConstKind.INT, 20, "i32"))
        mod.add_const(ConstEntry(ConstKind.INT, 30, "i32"))

        fn = BytecodeFn(name="main", locals_count=6, regs_count=10)
        fn.emit(Instruction.load_const(1, 0))               # r1 = 10
        fn.emit(Instruction.load_const(2, 1))               # r2 = 20
        fn.emit(Instruction.load_const(3, 2))               # r3 = 30
        # What: r4 = aggregate_new(3 fields, from r1, r2, r3)
        fn.emit(Instruction.aggregate_new(4, 3, (1, 2, 3)))
        # What: r0 = field_get(r4, field_idx=1) -> 20
        fn.emit(Instruction.field_get_ext(0, 4, 1))
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 20

    def test_aggregate_field_set(self):
        """What: FIELD_SET modifies a struct field."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 10, "i32"))
        mod.add_const(ConstEntry(ConstKind.INT, 20, "i32"))
        mod.add_const(ConstEntry(ConstKind.INT, 99, "i32"))

        fn = BytecodeFn(name="main", locals_count=6, regs_count=10)
        fn.emit(Instruction.load_const(1, 0))               # r1 = 10
        fn.emit(Instruction.load_const(2, 1))               # r2 = 20
        fn.emit(Instruction.aggregate_new(3, 2, (1, 2)))    # r3 = struct{10, 20}
        fn.emit(Instruction.load_const(4, 2))               # r4 = 99
        fn.emit(Instruction.field_set_ext(3, 0, 4))         # r3.field[0] = 99
        fn.emit(Instruction.field_get_ext(0, 3, 0))         # r0 = r3.field[0]
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 99

    def test_enum_new_tag_get(self):
        """What: ENUM_NEW + TAG_GET for pattern matching."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 42, "i32"))

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        fn.emit(Instruction.load_const(1, 0))               # r1 = 42
        # What: r2 = enum_new(tag=2, 1 field, field_reg=r1)
        fn.emit(Instruction.enum_new(2, 2, 1, (1,)))
        # What: r0 = tag_get(r2)
        fn.emit(Instruction.tag_get(0, 2))
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 2


class TestInterpreterRefDeref:
    """What: REF and DEREF opcodes."""

    def test_ref_deref_identity(self):
        """What: REF + DEREF on an integer is identity (pass-through)."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 77, "i32"))

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        fn.emit(Instruction.load_const(1, 0))     # r1 = 77
        fn.emit(Instruction.ref_op(2, 1))          # r2 = &r1
        fn.emit(Instruction.deref_op(0, 2))        # r0 = *r2
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        assert result == 77


# =============================================================================
# SECTION 6 -- End-to-End: UBELoER Program with Vec + String
# =============================================================================

class TestEndToEndVecString:
    """
    What: End-to-end test of a UBELoER program that uses Vec and String
          through native bytecode execution.

    The program equivalent:
        fn build_message() -> String {
            let mut parts = Vec::new();
            parts.push("Hello, ");
            parts.push("world!");
            let mut out = String::new();
            // Concatenate parts[0] + parts[1] into out.
            out = parts[0] + parts[1];
            out.len() as i32
        }
        fn main() -> i32 {
            build_message()
        }
    """

    def test_build_message_returns_correct_len(self):
        mod = BytecodeModule(name="test")
        # What: Constants.
        mod.add_const(ConstEntry(ConstKind.INT, 4, "i32"))       # 0: capacity
        mod.add_const(ConstEntry(ConstKind.STRING, "Hello, ", "str"))  # 1
        mod.add_const(ConstEntry(ConstKind.STRING, "world!", "str"))   # 2
        mod.add_const(ConstEntry(ConstKind.INT, 0, "i32"))       # 3: index 0
        mod.add_const(ConstEntry(ConstKind.INT, 1, "i32"))       # 4: index 1
        mod.add_const(ConstEntry(ConstKind.STRING, "", "str"))   # 5: empty string

        # What: build_message function.
        build = BytecodeFn(name="build_message", locals_count=10, regs_count=16)

        # What: let mut parts = Vec::new()
        build.emit(Instruction.load_const(1, 0))          # 0: r1 = 4 (capacity)
        build.emit(Instruction.vec_new(2, 1))              # 1: r2 = Vec::new()

        # What: parts.push(intern("Hello, "))
        build.emit(Instruction.alloc_string(3, 1))         # 2: r3 = "Hello, " heap ptr
        build.emit(Instruction.vec_push(2, 3))             # 3: parts.push(r3)

        # What: parts.push(intern("world!"))
        build.emit(Instruction.alloc_string(4, 2))         # 4: r4 = "world!" heap ptr
        build.emit(Instruction.vec_push(2, 4))             # 5: parts.push(r4)

        # What: let p0 = parts[0]
        build.emit(Instruction.load_const(5, 3))           # 6: r5 = 0 (index)
        build.emit(Instruction.vec_get(6, 2, 5))           # 7: r6 = parts[0] (string ptr)

        # What: let p1 = parts[1]
        build.emit(Instruction.load_const(5, 4))           # 8: r5 = 1 (index)
        build.emit(Instruction.vec_get(7, 2, 5))           # 9: r7 = parts[1] (string ptr)

        # What: let out = concat(p0, p1)
        build.emit(Instruction.string_concat(8, 6, 7))    # 10: r8 = concat(r6, r7)

        # What: return out.len()
        build.emit(Instruction.string_len(0, 8))           # 11: r0 = len(r8)
        build.emit(Instruction.ret(0))                     # 12: return r0
        mod.add_function(build)

        # What: main function calls build_message.
        main = BytecodeFn(name="main", locals_count=2, regs_count=4)
        main.emit(Instruction.call(0, (), 0))              # 0: r0 = build_message()
        main.emit(Instruction.ret(0))                      # 1: return r0
        mod.add_function(main)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        # What: "Hello, world!" is 13 bytes.
        assert result == 13

    def test_vec_string_with_loop(self):
        """
        What: Build a list of strings in a loop and sum their lengths.

        Equivalent:
            fn main() -> i32 {
                let parts = vec!["ab", "cde", "f"];  // lens: 2, 3, 1
                let mut total = 0;
                for i in 0..parts.len() {
                    total += parts[i].len();
                }
                total  // -> 6
            }
        """
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.INT, 4, "i32"))        # 0: capacity
        mod.add_const(ConstEntry(ConstKind.STRING, "ab", "str"))   # 1
        mod.add_const(ConstEntry(ConstKind.STRING, "cde", "str"))  # 2
        mod.add_const(ConstEntry(ConstKind.STRING, "f", "str"))    # 3
        mod.add_const(ConstEntry(ConstKind.INT, 0, "i32"))        # 4: zero
        mod.add_const(ConstEntry(ConstKind.INT, 1, "i32"))        # 5: one

        fn = BytecodeFn(name="main", locals_count=10, regs_count=16)
        # What: Create Vec and push 3 strings.
        fn.emit(Instruction.load_const(1, 0))            # 0: r1 = 4 (cap)
        fn.emit(Instruction.vec_new(2, 1))                # 1: r2 = Vec
        fn.emit(Instruction.alloc_string(3, 1))           # 2: r3 = "ab"
        fn.emit(Instruction.vec_push(2, 3))               # 3: push "ab"
        fn.emit(Instruction.alloc_string(3, 2))           # 4: r3 = "cde"
        fn.emit(Instruction.vec_push(2, 3))               # 5: push "cde"
        fn.emit(Instruction.alloc_string(3, 3))           # 6: r3 = "f"
        fn.emit(Instruction.vec_push(2, 3))               # 7: push "f"

        # What: r0 = total = 0, r4 = i = 0, r5 = limit = vec.len()
        fn.emit(Instruction.load_const(0, 4))             # 8: total = 0
        fn.emit(Instruction.load_const(4, 4))             # 9: i = 0
        fn.emit(Instruction.vec_len(5, 2))                # 10: r5 = vec.len()
        fn.emit(Instruction.load_const(7, 5))             # 11: r7 = 1 (increment)

        # What: Loop top (instruction 12).
        fn.emit(Instruction.binary_op(Opcode.LT, 6, 4, 5))  # 12: r6 = i < len
        fn.emit(Instruction.jump_if_zero(6, 19))             # 13: if !r6 goto 19

        # What: Loop body.
        fn.emit(Instruction.vec_get(8, 2, 4))             # 14: r8 = vec[i] (str ptr)
        fn.emit(Instruction.string_len(9, 8))             # 15: r9 = len(r8)
        fn.emit(Instruction.binary_op(Opcode.ADD, 0, 0, 9))  # 16: total += r9
        fn.emit(Instruction.binary_op(Opcode.ADD, 4, 4, 7))  # 17: i += 1
        fn.emit(Instruction.jump(12))                      # 18: goto loop top

        # What: Return total.
        fn.emit(Instruction.ret(0))                        # 19: return r0
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        result = interp.run(crate, "main")
        # What: "ab"(2) + "cde"(3) + "f"(1) = 6
        assert result == 6


class TestInterpreterHeapIntegrity:
    """What: Verify heap state is accessible after interpretation."""

    def test_heap_has_allocations(self):
        """What: After running a program with strings, heap has allocations."""
        mod = BytecodeModule(name="test")
        mod.add_const(ConstEntry(ConstKind.STRING, "test", "str"))

        fn = BytecodeFn(name="main", locals_count=4, regs_count=8)
        fn.emit(Instruction.alloc_string(1, 0))
        fn.emit(Instruction.string_len(0, 1))
        fn.emit(Instruction.ret(0))
        mod.add_function(fn)

        crate = BytecodeCrate(name="test", modules=[mod])
        interp = Interpreter()
        interp.run(crate, "main")
        # What: Heap should have at least one allocation (the string).
        assert interp.heap.allocation_count() > 0
        assert interp.heap.bytes_allocated() > 0


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_runtime_stubs.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13b (runtime stubs tests)
# test_count: 40
# version: 0.1.0
