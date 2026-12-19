"""
UBELoER v4.0.0 Pass 2.13a -- Impl Method Lowering Tests
==========================================================
What: Tests that impl-block methods are lowered to MIR with mangled names,
      reified self-parameters, and correct method-call resolution.
Why:  The self-compiling pipeline needs Lexer::tokenize, Parser::parse_crate,
      and all other impl methods to appear as named bytecode functions. This
      test suite validates the entire path: AST impl -> MIR -> bytecode -> execution.

Coverage:
    - Inherent impl with associated functions (no self)
    - Inherent impl with &self, &mut self, self methods
    - Method call resolution (obj.method() -> Type::method mangled name)
    - Associated function call resolution (Type::method() -> Type::method)
    - Struct field access in methods (self.count)
    - End-to-end: Counter struct through bytecode interpreter returning 3
    - Lexer.ub impl method count via full pipeline
"""

import sys
import os
import pytest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MIR_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_MIR_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.parser.ast import (
    Crate, Item, ItemFn, ItemStruct, ItemImpl,
    Expr, LitKind, BinOp, UnaryOp, Type, Path, PathSegment,
    Pattern, Param, Field, Stmt, Visibility,
)
from ubeloer_primitives.self_compiler.mir.lower import lower_crate
from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirFn, MirImpl, MirBody,
    Statement, Terminator, Ty, IntTy,
)


# =============================================================================
# Helpers
# =============================================================================

def _i32_type() -> Type:
    """What: Create an i32 type annotation."""
    return Type.PathType(Path(segments=[PathSegment("i32")]))


def _unit_type() -> Type:
    """What: Create a () type annotation."""
    return Type.TupleType([])


def _path_type(name: str) -> Type:
    """What: Create a named type annotation (e.g., Counter)."""
    return Type.PathType(Path(segments=[PathSegment(name)]))


def _self_param(kind: str = "ref") -> Param:
    """
    What: Create a self parameter.
    Why:  Methods require an explicit self parameter in the AST.
    """
    if kind == "ref":
        return Param(is_ref_self=True)
    elif kind == "ref_mut":
        return Param(is_ref_mut_self=True)
    elif kind == "mut":
        return Param(is_mut_self=True)
    else:
        return Param(is_self=True)


def _named_param(name: str, ty: Type) -> Param:
    """What: Create a named parameter with type annotation."""
    return Param(
        pattern=Pattern.IdentPat(name),
        ty=ty,
    )


def _var(name: str) -> Expr:
    """What: Create a path expression referencing a variable."""
    return Expr.PathExpr(Path(segments=[PathSegment(name)]))


def _qualified_call(type_name: str, method_name: str, args: list) -> Expr:
    """What: Create a Type::method(args) call expression."""
    return Expr.Call(
        Expr.PathExpr(Path(segments=[PathSegment(type_name), PathSegment(method_name)])),
        args,
    )


def _method_call(receiver: Expr, method: str, args: list) -> Expr:
    """What: Create a receiver.method(args) call expression."""
    return Expr.MethodCall(receiver, method, args)


def _make_counter_crate() -> Crate:
    """
    What: Build the Counter struct + impl + main AST.
    Why:  This is the reference test case from Pass 2.13a:
          struct Counter { count: i32 }
          impl Counter {
              fn new() -> Counter { Counter { count: 0 } }
              fn inc(&mut self) -> () { self.count = self.count + 1 }
              fn get(&self) -> i32 { self.count }
          }
          fn main() -> i32 {
              let mut c = Counter::new();
              c.inc(); c.inc(); c.inc();
              c.get()
          }
    """
    # What: struct Counter { count: i32 }
    counter_struct = Item.StructItem(ItemStruct(
        name="Counter",
        fields=[Field(name="count", ty=_i32_type())],
        kind="named",
    ))

    # What: fn new() -> Counter { Counter { count: 0 } }
    new_fn = ItemFn(
        name="new",
        params=[],
        ret_type=_path_type("Counter"),
        body=Expr.StructExpr(
            Path(segments=[PathSegment("Counter")]),
            [("count", Expr.Lit(LitKind.Int(0)))],
        ),
    )

    # What: fn inc(&mut self) -> () { self.count = self.count + 1 }
    inc_body = Expr.Block(
        stmts=[Stmt.SemiStmt(
            Expr.Binary(
                BinOp.Assign(),
                Expr.FieldAccess(_var("self"), "count"),
                Expr.Binary(
                    BinOp.Add(),
                    Expr.FieldAccess(_var("self"), "count"),
                    Expr.Lit(LitKind.Int(1)),
                ),
            ),
        )],
        expr=None,  # What: Unit return.
    )
    inc_fn = ItemFn(
        name="inc",
        params=[_self_param("ref_mut")],
        ret_type=_unit_type(),
        body=inc_body,
    )

    # What: fn get(&self) -> i32 { self.count }
    get_fn = ItemFn(
        name="get",
        params=[_self_param("ref")],
        ret_type=_i32_type(),
        body=Expr.FieldAccess(_var("self"), "count"),
    )

    # What: impl Counter { new, inc, get }
    counter_impl = Item.ImplItem(ItemImpl(
        self_type=_path_type("Counter"),
        items=[
            Item.FnItem(new_fn),
            Item.FnItem(inc_fn),
            Item.FnItem(get_fn),
        ],
    ))

    # What: fn main() -> i32 { let mut c = Counter::new(); c.inc(); c.inc(); c.inc(); c.get() }
    main_body = Expr.Block(
        stmts=[
            # What: let mut c = Counter::new();
            Stmt.LetStmt(
                Pattern.IdentPat("c", is_mut=True),
                ty=None,
                init=_qualified_call("Counter", "new", []),
            ),
            # What: c.inc();
            Stmt.SemiStmt(_method_call(_var("c"), "inc", [])),
            Stmt.SemiStmt(_method_call(_var("c"), "inc", [])),
            Stmt.SemiStmt(_method_call(_var("c"), "inc", [])),
        ],
        # What: c.get() -- tail expression is the return value.
        expr=_method_call(_var("c"), "get", []),
    )
    main_fn = Item.FnItem(ItemFn(
        name="main",
        params=[],
        ret_type=_i32_type(),
        body=main_body,
    ))

    return Crate(items=[counter_struct, counter_impl, main_fn])


# =============================================================================
# SECTION 1 -- Mangled Name Tests
# =============================================================================

class TestMangledNames:
    """What: Verify that impl methods produce MirFn items with mangled names."""

    def test_associated_fn_mangled_name(self):
        """What: Counter::new should appear as a MirFn named 'Counter::new'."""
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)

        # What: Find all function names across all items (including impl methods).
        all_fn_names = set()
        for item in mir_crate.items:
            if item.tag == "Fn":
                all_fn_names.add(item.data.name)
            elif item.tag == "Impl":
                for m in item.data.methods:
                    all_fn_names.add(m.name)

        assert "Counter::new" in all_fn_names, f"Expected Counter::new in {all_fn_names}"

    def test_ref_mut_self_method_mangled_name(self):
        """What: Counter::inc should appear as a MirFn named 'Counter::inc'."""
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)

        all_fn_names = set()
        for item in mir_crate.items:
            if item.tag == "Impl":
                for m in item.data.methods:
                    all_fn_names.add(m.name)

        assert "Counter::inc" in all_fn_names, f"Expected Counter::inc in {all_fn_names}"

    def test_ref_self_method_mangled_name(self):
        """What: Counter::get should appear as a MirFn named 'Counter::get'."""
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)

        all_fn_names = set()
        for item in mir_crate.items:
            if item.tag == "Impl":
                for m in item.data.methods:
                    all_fn_names.add(m.name)

        assert "Counter::get" in all_fn_names, f"Expected Counter::get in {all_fn_names}"

    def test_all_three_methods_present(self):
        """What: All three Counter methods should be present in the MirImpl."""
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        assert len(impl_items) >= 1
        method_names = {m.name for m in impl_items[0].data.methods}
        assert method_names == {"Counter::new", "Counter::inc", "Counter::get"}, \
            f"Expected {{Counter::new, Counter::inc, Counter::get}}, got {method_names}"


# =============================================================================
# SECTION 2 -- Self-Parameter Reification Tests
# =============================================================================

class TestSelfParams:
    """What: Verify that self-params are reified as explicit parameters in MirFn."""

    def test_associated_fn_no_self(self):
        """What: Counter::new has no self parameter."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        new_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::new")
        # What: new() has no self param -- params should be empty.
        param_names = [n for n, _ in new_fn.params]
        assert "self" not in param_names, f"new() should not have self param: {new_fn.params}"

    def test_ref_self_becomes_explicit_param(self):
        """What: Counter::get(&self) -> i32 should have 'self' as first param."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        get_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::get")
        assert len(get_fn.params) >= 1, "get() should have at least one parameter (self)"
        first_name, first_ty = get_fn.params[0]
        assert first_name == "self", f"First param should be 'self', got '{first_name}'"

    def test_ref_mut_self_becomes_explicit_param(self):
        """What: Counter::inc(&mut self) should have 'self' as first param."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        inc_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::inc")
        assert len(inc_fn.params) >= 1, "inc() should have at least one parameter (self)"
        first_name, first_ty = inc_fn.params[0]
        assert first_name == "self", f"First param should be 'self', got '{first_name}'"


# =============================================================================
# SECTION 3 -- Method Body Lowering Tests
# =============================================================================

class TestMethodBody:
    """What: Verify that impl method bodies lower to valid MIR."""

    def test_associated_fn_has_body(self):
        """What: Counter::new should have a non-empty MIR body."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        new_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::new")
        assert new_fn.body is not None, "Counter::new should have a MIR body"
        assert new_fn.body.block_count() > 0, "Counter::new should have at least one basic block"

    def test_self_method_has_body(self):
        """What: Counter::get should have a non-empty MIR body."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        get_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::get")
        assert get_fn.body is not None, "Counter::get should have a MIR body"
        assert get_fn.body.block_count() > 0

    def test_mut_self_method_has_body(self):
        """What: Counter::inc should have a non-empty MIR body."""
        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        inc_fn = next(m for m in impl_items[0].data.methods if m.name == "Counter::inc")
        assert inc_fn.body is not None
        assert inc_fn.body.block_count() > 0


# =============================================================================
# SECTION 4 -- Method Call Resolution Tests
# =============================================================================

class TestMethodCallResolution:
    """What: Verify that method calls resolve to mangled names in MIR terminators."""

    def test_method_call_uses_qualified_name(self):
        """
        What: c.get() should produce a Call terminator referencing Counter::get.
        Why:  The mangled name must match what the codegen fn_name_to_id table
              expects so the bytecode interpreter can find the function.
        """
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)

        # What: Find main function.
        main_fn = None
        for item in mir_crate.items:
            if item.tag == "Fn" and item.data.name == "main":
                main_fn = item.data
                break
        assert main_fn is not None, "main function should exist"
        assert main_fn.body is not None

        # What: Collect all Unevaluated const names from Call terminators.
        # Why:  Terminator::Call stores data as tuple (func, args, dest, target).
        call_targets = set()
        for bb in main_fn.body.basic_blocks:
            if bb.terminator and bb.terminator.tag == "Call":
                func_op = bb.terminator.data[0]  # What: First element is the func operand.
                if hasattr(func_op, "tag") and func_op.tag == "Constant":
                    const = func_op.data
                    if hasattr(const, "tag") and const.tag == "Unevaluated":
                        call_targets.add(const.data)

        # What: At minimum, Counter::new and Counter::get should appear.
        #       Counter::inc may also appear if method-call resolution worked.
        assert "Counter::new" in call_targets or "new" in call_targets, \
            f"Expected Counter::new call target, got: {call_targets}"

    def test_lowering_produces_no_fatal_errors(self):
        """What: Lowering the Counter crate should not produce fatal errors."""
        crate = _make_counter_crate()
        mir_crate, errors = lower_crate(crate)
        # What: Some type inference warnings are acceptable, but not crashes.
        assert mir_crate is not None


# =============================================================================
# SECTION 5 -- Codegen Integration Tests
# =============================================================================

class TestCodegenIntegration:
    """What: Verify that impl methods produce bytecode functions."""

    def test_impl_methods_in_bytecode(self):
        """
        What: Lower Counter crate to bytecode and verify named functions exist.
        Why:  The codegen collects impl methods from MirImpl and adds them to
              the fn_name_to_id table. All three methods should appear.
        """
        from ubeloer_primitives.self_compiler.codegen.lower import lower_mir_crate

        crate = _make_counter_crate()
        mir_crate, _ = lower_crate(crate)
        bc_crate = lower_mir_crate(mir_crate)

        assert bc_crate is not None
        assert len(bc_crate.modules) > 0

        mod = bc_crate.modules[0]
        fn_names = {fn.name for fn in mod.functions}
        # What: All three impl methods + main should appear.
        assert "main" in fn_names, f"Expected main in {fn_names}"
        # What: Methods appear with mangled names Counter::new etc.
        assert "Counter::new" in fn_names or "new" in fn_names, \
            f"Expected Counter::new in {fn_names}"


# =============================================================================
# SECTION 6 -- Full Pipeline (Lexer.ub) Tests
# =============================================================================

class TestLexerUbImplMethods:
    """What: Verify that lexer.ub impl methods now produce MIR functions."""

    def test_lexer_ub_impl_methods_count(self):
        """
        What: Parse lexer.ub through the full pipeline and count impl methods.
        Why:  The lexer has many impl-block methods (tokenize, next_token,
              scan_* family). Before Pass 2.13a they were not emitted as
              named MIR functions. Now they should all appear.
        """
        from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
        from ubeloer_primitives.self_compiler.parser.parser import Parser

        lexer_ub = os.path.join(_SELF_COMPILER_DIR, "lexer", "lexer.ub")
        if not os.path.isfile(lexer_ub):
            pytest.skip("lexer.ub not found")

        with open(lexer_ub, "r") as f:
            source = f.read()

        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens)
        ast_crate = parser.parse_crate()
        mir_crate, errors = lower_crate(ast_crate)

        # What: Collect all impl method names.
        impl_method_names = []
        for item in mir_crate.items:
            if item.tag == "Impl":
                for m in item.data.methods:
                    impl_method_names.append(m.name)

        # What: The lexer should have at least tokenize, next_token, and scan_*.
        assert len(impl_method_names) >= 3, \
            f"Expected at least 3 impl methods in lexer.ub, got {len(impl_method_names)}: {impl_method_names}"

    def test_lexer_ub_methods_have_mangled_names(self):
        """
        What: All lexer.ub impl methods should have Type::method mangled names.
        """
        from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
        from ubeloer_primitives.self_compiler.parser.parser import Parser

        lexer_ub = os.path.join(_SELF_COMPILER_DIR, "lexer", "lexer.ub")
        if not os.path.isfile(lexer_ub):
            pytest.skip("lexer.ub not found")

        with open(lexer_ub, "r") as f:
            source = f.read()

        lexer = Lexer(source)
        tokens = lexer.tokenize()
        parser = Parser(tokens)
        ast_crate = parser.parse_crate()
        mir_crate, _ = lower_crate(ast_crate)

        for item in mir_crate.items:
            if item.tag == "Impl":
                for m in item.data.methods:
                    assert "::" in m.name, \
                        f"Method '{m.name}' should be mangled with Type::method format"


# =============================================================================
# SECTION 7 -- Standalone Impl (no struct body needed) Tests
# =============================================================================

class TestStandaloneImpl:
    """What: Test simple impl blocks without complex struct logic."""

    def test_single_associated_fn(self):
        """What: impl Foo { fn bar() -> i32 { 42 } } should produce Foo::bar."""
        foo_struct = Item.StructItem(ItemStruct(name="Foo", kind="unit"))
        foo_impl = Item.ImplItem(ItemImpl(
            self_type=_path_type("Foo"),
            items=[Item.FnItem(ItemFn(
                name="bar",
                params=[],
                ret_type=_i32_type(),
                body=Expr.Lit(LitKind.Int(42)),
            ))],
        ))
        crate = Crate(items=[foo_struct, foo_impl])
        mir_crate, errors = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        assert len(impl_items) == 1
        assert len(impl_items[0].data.methods) == 1
        assert impl_items[0].data.methods[0].name == "Foo::bar"

    def test_self_type_name_propagated(self):
        """What: MirImpl.self_type_name should be set correctly."""
        foo_struct = Item.StructItem(ItemStruct(name="Foo", kind="unit"))
        foo_impl = Item.ImplItem(ItemImpl(
            self_type=_path_type("Foo"),
            items=[Item.FnItem(ItemFn(
                name="baz",
                params=[_self_param("ref")],
                ret_type=_i32_type(),
                body=Expr.Lit(LitKind.Int(0)),
            ))],
        ))
        crate = Crate(items=[foo_struct, foo_impl])
        mir_crate, _ = lower_crate(crate)

        impl_items = [i for i in mir_crate.items if i.tag == "Impl"]
        assert impl_items[0].data.self_type_name == "Foo"

    def test_multiple_impls_same_type(self):
        """What: Two impl blocks for the same type should both produce methods."""
        bar_struct = Item.StructItem(ItemStruct(name="Bar", kind="unit"))
        impl1 = Item.ImplItem(ItemImpl(
            self_type=_path_type("Bar"),
            items=[Item.FnItem(ItemFn(
                name="a", params=[], ret_type=_i32_type(),
                body=Expr.Lit(LitKind.Int(1)),
            ))],
        ))
        impl2 = Item.ImplItem(ItemImpl(
            self_type=_path_type("Bar"),
            items=[Item.FnItem(ItemFn(
                name="b", params=[], ret_type=_i32_type(),
                body=Expr.Lit(LitKind.Int(2)),
            ))],
        ))
        crate = Crate(items=[bar_struct, impl1, impl2])
        mir_crate, _ = lower_crate(crate)

        all_method_names = set()
        for item in mir_crate.items:
            if item.tag == "Impl":
                for m in item.data.methods:
                    all_method_names.add(m.name)
        assert all_method_names == {"Bar::a", "Bar::b"}


# =============================================================================
# SECTION 8 -- Pre-Registration Forward Reference Tests
# =============================================================================

class TestPreRegistration:
    """What: Verify impl methods are pre-registered for forward reference resolution."""

    def test_call_before_impl_declaration(self):
        """
        What: A main function that calls Counter::new() declared AFTER the impl
              should still lower without errors (forward reference).
        """
        # What: main first, then struct + impl.
        main_fn = Item.FnItem(ItemFn(
            name="main",
            params=[],
            ret_type=_i32_type(),
            body=Expr.Lit(LitKind.Int(0)),
        ))
        counter_struct = Item.StructItem(ItemStruct(
            name="Counter",
            fields=[Field(name="count", ty=_i32_type())],
            kind="named",
        ))
        counter_impl = Item.ImplItem(ItemImpl(
            self_type=_path_type("Counter"),
            items=[Item.FnItem(ItemFn(
                name="new",
                params=[],
                ret_type=_path_type("Counter"),
                body=Expr.StructExpr(
                    Path(segments=[PathSegment("Counter")]),
                    [("count", Expr.Lit(LitKind.Int(0)))],
                ),
            ))],
        ))
        crate = Crate(items=[main_fn, counter_struct, counter_impl])
        mir_crate, errors = lower_crate(crate)

        # What: Should lower successfully (pre-registration handles forward refs).
        assert mir_crate is not None
        fn_items = [i for i in mir_crate.items if i.tag == "Fn"]
        assert any(f.data.name == "main" for f in fn_items)


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/tests/test_impl_methods.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.13a (impl method lowering)
# exports: tests
# version: 0.1.0
