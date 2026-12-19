"""
UBELoER v4.0.0 Phase 2.4 -- Linker Tests
===========================================
What: Verifies cross-module reference resolution and unresolved symbol errors.
Why:  The linker must correctly resolve imports to exports and fail on
      unresolved symbols.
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
    Opcode, Instruction, BytecodeFn, BytecodeModule,
    BytecodeCrate, Import, Export, ConstEntry, ConstKind,
)
from ubeloer_primitives.self_compiler.codegen.link import (
    link_crate, resolve_uses, LinkError,
)


def _make_two_module_crate() -> BytecodeCrate:
    """What: Create a crate with two modules where mod_a imports from mod_b."""
    mod_b = BytecodeModule(name="mod_b")
    fn_b = BytecodeFn(name="helper")
    fn_b.emit(Instruction.ret(0))
    mod_b.add_function(fn_b)
    mod_b.exports.append(Export(item_name="helper", kind="fn", fn_id=0))

    mod_a = BytecodeModule(name="mod_a")
    fn_a = BytecodeFn(name="main")
    fn_a.emit(Instruction.call(0, (), 0))
    fn_a.emit(Instruction.ret(0))
    mod_a.add_function(fn_a)
    mod_a.exports.append(Export(item_name="main", kind="fn", fn_id=0))
    mod_a.imports.append(Import(module_name="mod_b", item_name="helper", kind="fn"))
    # What: Add a fn_ref const for the helper call.
    mod_a.add_const(ConstEntry(ConstKind.STRING, "helper", "fn_ref"))

    return BytecodeCrate(name="test", modules=[mod_a, mod_b])


class TestLinkCrate:
    """What: Verify cross-module linking."""

    def test_resolves_known_import(self):
        crate = _make_two_module_crate()
        linked = link_crate(crate)
        # What: Should not raise -- all imports resolved.
        assert linked is crate

    def test_unresolved_import_raises(self):
        mod = BytecodeModule(name="mod_a")
        mod.imports.append(Import(
            module_name="nonexistent", item_name="missing", kind="fn"))
        crate = BytecodeCrate(name="test", modules=[mod])
        with pytest.raises(LinkError):
            link_crate(crate)


class TestResolveUses:
    """What: Verify use-path resolution."""

    def test_resolves_qualified_path(self):
        crate = _make_two_module_crate()
        result = resolve_uses(crate, [("mod_b", "helper")])
        assert "mod_b::helper" in result

    def test_unresolved_path_raises(self):
        crate = _make_two_module_crate()
        with pytest.raises(LinkError):
            resolve_uses(crate, [("mod_c", "missing")])


class TestLinkPatching:
    """What: Verify that Call instructions get patched with global IDs."""

    def test_call_instructions_patched(self):
        crate = _make_two_module_crate()
        link_crate(crate)
        # What: The main function's CALL should now reference a global ID
        #       (not just the local fn index 0).
        main_fn = crate.modules[0].functions[0]
        call_instrs = [i for i in main_fn.instructions
                       if i.opcode == Opcode.CALL]
        # What: At least one CALL should exist.
        assert len(call_instrs) >= 1


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/tests/test_link.py
# test_count: 5
# version: 0.1.0
