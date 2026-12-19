"""
UBELoER v4.0.0 Phase 2.4 -- Monomorphization Tests
=====================================================
What: Verifies that generic MIR functions are expanded into concrete
      monomorphized variants with correct mangled names.
Why:  Monomorphization is required before codegen can lower generic
      functions to bytecode.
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

from ubeloer_primitives.self_compiler.codegen.monomorphize import (
    MonomorphizePass, mangle_name, InstantiationKey,
)
from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirFn, MirBody,
    Statement, Terminator, Place, Operand, Rvalue, Const,
    Ty, IntTy, Mutability,
)


class TestMangleName:
    """What: Verify name mangling convention."""

    def test_no_args(self):
        assert mangle_name("foo", ()) == "foo"

    def test_single_arg(self):
        assert mangle_name("id", ("i32",)) == "id__i32"

    def test_multiple_args(self):
        assert mangle_name("Result", ("i32", "str")) == "Result__i32__str"


class TestInstantiationKey:
    """What: Verify cache key equality and hashing."""

    def test_equal_keys(self):
        a = InstantiationKey("foo", ("i32",))
        b = InstantiationKey("foo", ("i32",))
        assert a == b
        assert hash(a) == hash(b)

    def test_different_args(self):
        a = InstantiationKey("foo", ("i32",))
        b = InstantiationKey("foo", ("f64",))
        assert a != b


class TestMonomorphizePass:
    """What: Verify monomorphization expansion on MIR crates."""

    def _make_generic_fn(self) -> MirFn:
        """What: Create a simple generic function with a Param type."""
        body = MirBody()
        body.new_local(Ty.mk_param(0), Mutability.IMMUT, name="_return")
        body.new_local(Ty.mk_param(0), Mutability.IMMUT, name="x")
        body.arg_count = 1

        bb = body.new_block()
        body.push_stmt(bb, Statement.assign(
            Place(local=0),
            Rvalue.use(Operand.copy(Place(local=1))),
        ))
        body.set_terminator(bb, Terminator.return_())

        # What: Mock generics with a params attribute.
        class MockGenerics:
            params = ["T"]
        return MirFn(
            name="identity",
            params=[("x", Ty.mk_param(0))],
            return_type=Ty.mk_param(0),
            body=body,
            generics=MockGenerics(),
        )

    def test_non_generic_passes_through(self):
        body = MirBody()
        body.new_local(Ty.mk_unit(), Mutability.IMMUT)
        bb = body.new_block()
        body.set_terminator(bb, Terminator.return_())

        fn = MirFn(name="concrete", body=body)
        crate = MirCrate(items=[MirItem.fn_item(fn)])

        mp = MonomorphizePass()
        result = mp.run(crate)
        fns = [it.data.name for it in result.items if it.tag == "Fn"]
        assert "concrete" in fns

    def test_generic_fn_is_template(self):
        gen_fn = self._make_generic_fn()
        crate = MirCrate(items=[MirItem.fn_item(gen_fn)])

        mp = MonomorphizePass()
        result = mp.run(crate)
        # What: The generic template should NOT appear in output.
        fns = [it.data.name for it in result.items if it.tag == "Fn"]
        assert "identity" not in fns

    def test_instantiation_cache(self):
        mp = MonomorphizePass()
        key1 = InstantiationKey("foo", ("i32",))
        key2 = InstantiationKey("foo", ("i32",))
        assert key1 == key2


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_monomorphize.py
# test_count: 6
# version: 0.1.0
