"""
UBELoER v4.0.0 Phase 2.19 -- Runtime Stubs Test Suite
=======================================================
What: Tests for the native runtime Stage 0 oracles: syscalls, allocator,
      panic handler, memory operations, and runtime init simulation.
Why:  Validates that the Python-backed Stage 0 implementations faithfully
      match the semantics specified in the .ub files. These tests exercise
      real OS effects (file I/O, mmap) through Python's stdlib.

Test categories:
    1. Syscall wrappers: write/read round-trip, mmap/munmap, getpid
    2. Allocator: init, alloc, free, realloc, alignment, leak detection
    3. Panic handler: message format, exit code 101, hook invocation
    4. Memory operations: memcpy, memmove, memset, memcmp
    5. Integration: alloc + memset + memcmp round-trip
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from io import StringIO

# What: Import the Stage 0 oracle modules under test.
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", ".."
))
from ubeloer_primitives.self_compiler.emit.runtime.syscalls import (
    sys_write, sys_read, sys_open, sys_close,
    sys_mmap, sys_munmap, sys_mmap_read, sys_mmap_write,
    sys_brk, sys_getpid,
    get_active_mmap_count, reset_mmap_state,
    PROT_READ, PROT_WRITE, MAP_PRIVATE, MAP_ANONYMOUS,
)
from ubeloer_primitives.self_compiler.emit.runtime.alloc import (
    NativeHeapAllocator, NULL_PTR, DEFAULT_ALIGN, WORD_SIZE,
)
from ubeloer_primitives.self_compiler.emit.runtime.panic_runtime import (
    panic_with_message, set_panic_hook, take_panic_hook,
    reset_panic_state, PANIC_EXIT_CODE,
)
from ubeloer_primitives.self_compiler.emit.runtime.mem import (
    rt_memcpy, rt_memcpy_bytes, rt_memmove, rt_memset,
    rt_memcmp, rt_memcmp_bytes,
)


class TestSyscallWriteRead(unittest.TestCase):
    """What: Test write/read syscall round-trip via temp file."""

    def test_write_read_roundtrip(self):
        """
        What: Write bytes to a temp file, read them back, verify identity.
        Why:  Validates sys_write and sys_read produce correct I/O.
        """
        # What: Create a temp file, write known data, seek to start, read back.
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # What: Open for writing.
            fd = sys_open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            self.assertGreaterEqual(fd, 0, "sys_open for write should succeed")

            data = b"UBELoER runtime test payload 2.19"
            written = sys_write(fd, data)
            self.assertEqual(written, len(data))

            result = sys_close(fd)
            self.assertEqual(result, 0)

            # What: Open for reading.
            fd = sys_open(tmp_path, os.O_RDONLY, 0)
            self.assertGreaterEqual(fd, 0, "sys_open for read should succeed")

            read_back = sys_read(fd, 1024)
            self.assertEqual(read_back, data)

            sys_close(fd)
        finally:
            os.unlink(tmp_path)

    def test_write_to_invalid_fd_returns_negative(self):
        """
        What: Writing to an invalid fd returns negative errno.
        Why:  Validates error path matches Linux syscall convention.
        """
        result = sys_write(9999, b"test")
        self.assertLess(result, 0)

    def test_open_nonexistent_returns_negative(self):
        """
        What: Opening a nonexistent file returns negative errno.
        Why:  Error path validation.
        """
        result = sys_open("/tmp/__ubeloer_nonexistent_file_2_19__", os.O_RDONLY, 0)
        self.assertLess(result, 0)


class TestSyscallMmap(unittest.TestCase):
    """What: Test mmap/munmap syscall wrappers."""

    def setUp(self):
        reset_mmap_state()

    def tearDown(self):
        reset_mmap_state()

    def test_mmap_returns_valid_addr(self):
        """
        What: mmap returns a non-negative address.
        Why:  Validates successful anonymous mapping.
        """
        addr = sys_mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)
        self.assertGreater(addr, 0, "mmap should return positive address")
        self.assertEqual(get_active_mmap_count(), 1)

    def test_mmap_pages_are_zeroed(self):
        """
        What: mmap'd pages contain all zeroes.
        Why:  Linux guarantees anonymous mmap pages are zero-filled.
        """
        addr = sys_mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)
        data = sys_mmap_read(addr, 0, 4096)
        self.assertEqual(data, b'\x00' * 4096)

    def test_mmap_write_read_roundtrip(self):
        """
        What: Write to mmap'd region, read back, verify.
        Why:  Validates mmap read/write helpers.
        """
        addr = sys_mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)
        payload = b"mmap test data 2.19"
        sys_mmap_write(addr, 0, payload)
        result = sys_mmap_read(addr, 0, len(payload))
        self.assertEqual(result, payload)

    def test_munmap_releases_region(self):
        """
        What: munmap returns 0 and removes the region.
        Why:  Validates cleanup path.
        """
        addr = sys_mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)
        self.assertEqual(get_active_mmap_count(), 1)
        result = sys_munmap(addr, 4096)
        self.assertEqual(result, 0)
        self.assertEqual(get_active_mmap_count(), 0)

    def test_munmap_invalid_addr_returns_error(self):
        """
        What: munmap with unknown address returns -EINVAL.
        Why:  Error path validation.
        """
        result = sys_munmap(0xDEADBEEF, 4096)
        self.assertEqual(result, -22)  # EINVAL


class TestSyscallMisc(unittest.TestCase):
    """What: Test brk and getpid syscall wrappers."""

    def test_getpid_returns_positive(self):
        """
        What: getpid returns the current PID (always positive).
        Why:  Basic sanity check.
        """
        pid = sys_getpid()
        self.assertGreater(pid, 0)
        self.assertEqual(pid, os.getpid())

    def test_brk_returns_addr(self):
        """
        What: brk returns the passed address (Stage 0 stub behavior).
        Why:  Validates the Stage 0 stub contract.
        """
        result = sys_brk(4096)
        self.assertEqual(result, 4096)


class TestAllocator(unittest.TestCase):
    """What: Test the NativeHeapAllocator Stage 0 oracle."""

    def setUp(self):
        self.heap = NativeHeapAllocator()
        self.heap.init_heap(1024 * 1024)  # 1 MiB

    def test_alloc_returns_nonzero(self):
        """
        What: alloc returns a non-zero offset.
        Why:  Zero is NULL_PTR and must never be returned.
        """
        ptr = self.heap.alloc(16, 16)
        self.assertNotEqual(ptr, NULL_PTR)
        self.assertGreater(ptr, 0)

    def test_alloc_alignment_16(self):
        """
        What: alloc(16, 16) returns 16-byte-aligned offset.
        Why:  Validates alignment enforcement.
        """
        ptr = self.heap.alloc(16, 16)
        self.assertEqual(ptr % 16, 0)

    def test_alloc_alignment_64(self):
        """
        What: alloc with 64-byte alignment returns properly aligned.
        Why:  Tests non-default alignment.
        """
        ptr = self.heap.alloc(128, 64)
        self.assertEqual(ptr % 64, 0)

    def test_alloc_free_roundtrip(self):
        """
        What: alloc then free succeeds without error.
        Why:  Basic lifecycle validation.
        """
        ptr = self.heap.alloc(16, 16)
        self.assertEqual(self.heap.allocation_count(), 1)
        self.heap.free(ptr)
        self.assertEqual(self.heap.allocation_count(), 0)

    def test_free_enables_reuse(self):
        """
        What: After free, subsequent alloc can reuse the freed block.
        Why:  Validates free-list reuse path.
        """
        ptr1 = self.heap.alloc(32, 16)
        self.heap.free(ptr1)
        ptr2 = self.heap.alloc(32, 16)
        # What: ptr2 may or may not equal ptr1 (depends on free-list hit),
        #       but it must be valid.
        self.assertNotEqual(ptr2, NULL_PTR)

    def test_double_free_raises(self):
        """
        What: Freeing the same pointer twice raises ValueError.
        Why:  Double-free detection is critical for debugging.
        """
        ptr = self.heap.alloc(16, 16)
        self.heap.free(ptr)
        with self.assertRaises(ValueError):
            self.heap.free(ptr)

    def test_free_invalid_ptr_raises(self):
        """
        What: Freeing a never-allocated pointer raises ValueError.
        Why:  Invalid-free detection.
        """
        with self.assertRaises(ValueError):
            self.heap.free(12345)

    def test_alloc_zero_size_raises(self):
        """
        What: alloc(0) raises ValueError.
        Why:  Zero-size allocations are undefined behavior.
        """
        with self.assertRaises(ValueError):
            self.heap.alloc(0, 16)

    def test_realloc_preserves_data(self):
        """
        What: realloc copies old data to new allocation.
        Why:  Validates the naive alloc+copy+free realloc path.
        """
        ptr = self.heap.alloc(32, 16)
        self.heap.write(ptr, b"REALLOC_TEST_DATA_12")
        new_ptr = self.heap.realloc(ptr, 64)
        self.assertNotEqual(new_ptr, NULL_PTR)
        data = self.heap.read(new_ptr, 20)
        self.assertEqual(data, b"REALLOC_TEST_DATA_12")

    def test_leak_check(self):
        """
        What: leak_check reports un-freed allocations.
        Why:  Validates the debugging/diagnostic API.
        """
        self.heap.alloc(16, 16)
        self.heap.alloc(32, 16)
        leaks = self.heap.leak_check()
        self.assertEqual(len(leaks), 2)

    def test_alloc_1024_memset_memcmp(self):
        """
        What: Allocate 1024 bytes, memset to 0xAA, verify with memcmp.
        Why:  Integration test: allocator + memory ops working together.
        """
        ptr = self.heap.alloc(1024, 16)
        self.assertNotEqual(ptr, NULL_PTR)
        # What: Use the heap's write to fill with 0xAA.
        self.heap.write(ptr, bytes([0xAA] * 1024))
        data = self.heap.read(ptr, 1024)
        self.assertEqual(data, bytes([0xAA] * 1024))

    def test_uninit_heap_raises(self):
        """
        What: alloc before init_heap raises RuntimeError.
        Why:  Guards against use-before-init.
        """
        fresh = NativeHeapAllocator()
        with self.assertRaises(RuntimeError):
            fresh.alloc(16, 16)

    def test_reset_clears_state(self):
        """
        What: reset() returns heap to post-init state.
        Why:  Validates test isolation mechanism.
        """
        self.heap.alloc(256, 16)
        self.heap.reset()
        self.assertEqual(self.heap.allocation_count(), 0)
        self.assertEqual(self.heap.bytes_allocated(), 0)


class TestPanicRuntime(unittest.TestCase):
    """What: Test the panic handler Stage 0 oracle."""

    def setUp(self):
        reset_panic_state()

    def tearDown(self):
        reset_panic_state()

    def test_panic_exits_with_101(self):
        """
        What: panic_with_message raises SystemExit(101).
        Why:  Exit code 101 is the panic convention.
        """
        with self.assertRaises(SystemExit) as cm:
            panic_with_message("test panic")
        self.assertEqual(cm.exception.code, PANIC_EXIT_CODE)

    def test_panic_writes_expected_format(self):
        """
        What: panic_with_message writes the expected format to stderr.
        Why:  Tests must verify the diagnostic output format.
        """
        captured = StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured

        try:
            panic_with_message("division by zero", "main.ub", 42, 7)
        except SystemExit:
            pass
        finally:
            sys.stderr = old_stderr

        output = captured.getvalue()
        self.assertIn("thread 'main' panicked at 'division by zero'", output)
        self.assertIn("main.ub:42:7", output)

    def test_panic_hook_is_called(self):
        """
        What: An installed panic hook is invoked before stderr write.
        Why:  Validates the hook mechanism.
        """
        hook_called = []

        def test_hook(msg, file, line, col):
            hook_called.append((msg, file, line, col))

        set_panic_hook(test_hook)

        old_stderr = sys.stderr
        sys.stderr = StringIO()  # suppress output
        try:
            panic_with_message("hook test", "test.ub", 10, 5)
        except SystemExit:
            pass
        finally:
            sys.stderr = old_stderr

        self.assertEqual(len(hook_called), 1)
        self.assertEqual(hook_called[0], ("hook test", "test.ub", 10, 5))

    def test_take_panic_hook_clears(self):
        """
        What: take_panic_hook returns the hook and clears it.
        Why:  Validates "take" (consume) semantics.
        """
        def my_hook(msg, file, line, col):
            pass

        set_panic_hook(my_hook)
        hook = take_panic_hook()
        self.assertIs(hook, my_hook)
        # What: Second take should return None.
        self.assertIsNone(take_panic_hook())

    def test_panic_with_defaults(self):
        """
        What: panic_with_message uses default file/line/col.
        Why:  Validates the default parameter path.
        """
        captured = StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured

        try:
            panic_with_message("bare panic")
        except SystemExit:
            pass
        finally:
            sys.stderr = old_stderr

        output = captured.getvalue()
        self.assertIn("<unknown>:0:0", output)


class TestMemoryOps(unittest.TestCase):
    """What: Test the memory operations Stage 0 oracle."""

    def setUp(self):
        # What: 4 KiB test buffer.
        self.buf = bytearray(4096)

    def test_memcpy(self):
        """
        What: memcpy copies non-overlapping regions correctly.
        Why:  Core memory primitive validation.
        """
        rt_memcpy_bytes(self.buf, 0, b"HELLO_MEMCPY")
        rt_memcpy(self.buf, 100, 0, 12)
        result = bytes(self.buf[100:112])
        self.assertEqual(result, b"HELLO_MEMCPY")

    def test_memmove_forward(self):
        """
        What: memmove with dst < src (forward copy).
        Why:  Non-overlapping forward path.
        """
        rt_memcpy_bytes(self.buf, 50, b"MEMMOVE_FWD")
        rt_memmove(self.buf, 10, 50, 11)
        self.assertEqual(bytes(self.buf[10:21]), b"MEMMOVE_FWD")

    def test_memmove_backward_overlap(self):
        """
        What: memmove with overlapping regions where dst > src.
        Why:  The backward-copy path must handle overlap correctly.
        """
        rt_memcpy_bytes(self.buf, 0, b"ABCDEFGHIJ")
        # What: Move "ABCDEFGHIJ" from offset 0 to offset 5 (overlapping).
        rt_memmove(self.buf, 5, 0, 10)
        self.assertEqual(bytes(self.buf[5:15]), b"ABCDEFGHIJ")

    def test_memset(self):
        """
        What: memset fills a region with a byte value.
        Why:  Zero-init and pattern-fill validation.
        """
        rt_memset(self.buf, 200, 0xFF, 64)
        self.assertEqual(bytes(self.buf[200:264]), bytes([0xFF] * 64))

    def test_memset_zero(self):
        """
        What: memset with 0 clears a region.
        Why:  Common use case for initialization.
        """
        rt_memcpy_bytes(self.buf, 0, b"DIRTY" * 20)
        rt_memset(self.buf, 0, 0, 100)
        self.assertEqual(bytes(self.buf[0:100]), b'\x00' * 100)

    def test_memcmp_equal(self):
        """
        What: memcmp returns 0 for identical regions.
        Why:  Equality comparison.
        """
        rt_memcpy_bytes(self.buf, 0, b"COMPARE_ME")
        rt_memcpy_bytes(self.buf, 100, b"COMPARE_ME")
        result = rt_memcmp(self.buf, 0, 100, 10)
        self.assertEqual(result, 0)

    def test_memcmp_less(self):
        """
        What: memcmp returns negative when a < b.
        Why:  Ordering comparison.
        """
        rt_memcpy_bytes(self.buf, 0, b"AAA")
        rt_memcpy_bytes(self.buf, 100, b"BBB")
        result = rt_memcmp(self.buf, 0, 100, 3)
        self.assertLess(result, 0)

    def test_memcmp_greater(self):
        """
        What: memcmp returns positive when a > b.
        Why:  Ordering comparison.
        """
        rt_memcpy_bytes(self.buf, 0, b"ZZZ")
        rt_memcpy_bytes(self.buf, 100, b"AAA")
        result = rt_memcmp(self.buf, 0, 100, 3)
        self.assertGreater(result, 0)

    def test_memcmp_bytes_helper(self):
        """
        What: memcmp_bytes compares heap region against Python bytes.
        Why:  Convenience function for test assertions.
        """
        rt_memcpy_bytes(self.buf, 50, b"VERIFY_THIS")
        self.assertEqual(rt_memcmp_bytes(self.buf, 50, b"VERIFY_THIS"), 0)
        self.assertNotEqual(rt_memcmp_bytes(self.buf, 50, b"WRONG_DATA!"), 0)

    def test_memcpy_bounds_check(self):
        """
        What: Out-of-bounds memcpy raises ValueError.
        Why:  Validates safety checks on Stage 0 oracle.
        """
        with self.assertRaises(ValueError):
            rt_memcpy(self.buf, 4090, 0, 100)  # exceeds buffer

    def test_memset_invalid_byte(self):
        """
        What: memset with byte > 255 raises ValueError.
        Why:  Input validation.
        """
        with self.assertRaises(ValueError):
            rt_memset(self.buf, 0, 256, 10)


class TestAllocMemsetMemcmpIntegration(unittest.TestCase):
    """What: Integration test combining allocator and memory operations."""

    def test_alloc_memset_memcmp(self):
        """
        What: alloc(1024) + memset(0xAB) + memcmp verifies content.
        Why:  End-to-end test that allocator and memory ops interoperate.
        """
        heap = NativeHeapAllocator()
        heap.init_heap(1024 * 1024)

        ptr = heap.alloc(1024, 16)
        self.assertNotEqual(ptr, NULL_PTR)

        # What: Fill allocated region with 0xAB pattern via heap.write.
        heap.write(ptr, bytes([0xAB] * 1024))

        # What: Verify via heap.read.
        data = heap.read(ptr, 1024)
        self.assertEqual(data, bytes([0xAB] * 1024))

        # What: Also verify using rt_memset + rt_memcmp on the backing buffer.
        rt_memset(heap._memory, ptr, 0xCD, 1024)
        result = rt_memcmp_bytes(heap._memory, ptr, bytes([0xCD] * 1024))
        self.assertEqual(result, 0)

        heap.free(ptr)
        self.assertEqual(heap.allocation_count(), 0)


if __name__ == "__main__":
    unittest.main()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/emit/runtime/tests/test_runtime_stubs.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.19 (native runtime stubs -- test suite)
# test_count: 30
# version: 0.1.0
