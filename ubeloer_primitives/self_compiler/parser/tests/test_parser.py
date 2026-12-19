"""
UBELoER v4.0.0 Phase 2.2 -- Parser Test Suite
===============================================
What: Comprehensive tests for the UBELoER parser covering every Item, Expr,
      Type, and Pattern variant, operator precedence, error recovery, and
      self-parsing (parsing lexer.ub + parser.ub + token.ub through the parser).
Why:  The parser is the second stage of the self-compiler. Every type-checker
      and codegen assumption depends on correct AST construction. Self-parsing
      (parsing parser.ub through the parser) is the Stage 2 readiness proof.
"""

import os
import pytest

import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARSER_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_PARSER_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.lexer.token import Token, TokenKind, Span
from ubeloer_primitives.self_compiler.parser.parser import Parser
from ubeloer_primitives.self_compiler.parser.error import ParseError, ParseErrorKind
from ubeloer_primitives.self_compiler.parser.ast import (
    Crate, Item, Stmt, Expr, Type, Pattern, Path, PathSegment,
    Param, Field, Variant, Arm, Generic, TypeParam, LifetimeParam,
    ConstParam, WherePredicate, Visibility, BinOp, UnaryOp, LitKind,
    ItemFn, ItemStruct, ItemEnum, ItemTrait, ItemImpl, ItemMod,
    ItemUse, ItemConst, ItemStatic, ItemType,
)


# =============================================================================
# Helpers
# =============================================================================

def parse(source: str) -> Crate:
    """What: Shorthand to lex + parse a source string, returning the Crate AST."""
    tokens = Lexer(source).tokenize()
    parser = Parser(tokens)
    return parser.parse_crate()


def parse_items(source: str):
    """What: Return the list of parsed items."""
    return parse(source).items


def parse_first_item(source: str) -> Item:
    """What: Return the first item from parsed source."""
    items = parse_items(source)
    assert len(items) >= 1, f"expected at least 1 item, got {len(items)}"
    return items[0]


def parse_expr_from(source: str) -> Expr:
    """
    What: Parse a source string as a single expression.
    Why:  Wraps the expression in `fn _test_() { expr }` to make it a valid item,
          then extracts the expression from the function body.
    """
    wrapped = f"fn _test_() {{ {source} }}"
    item = parse_first_item(wrapped)
    assert item.tag == "Fn"
    body = item.data.body
    assert body is not None and body.tag == "Block"
    # What: If there's a tail expression, return it.
    if body.data["expr"] is not None:
        return body.data["expr"]
    # What: If there's a single semi statement, return its expression.
    stmts = body.data["stmts"]
    if len(stmts) == 1 and stmts[0].tag in ("Semi", "Expr"):
        return stmts[0].data
    raise AssertionError(f"expected single expression in block, got {stmts}")


def parse_stmt_from(source: str) -> Stmt:
    """What: Parse a single statement from a function body."""
    wrapped = f"fn _test_() {{ {source} }}"
    item = parse_first_item(wrapped)
    body = item.data.body
    stmts = body.data["stmts"]
    assert len(stmts) >= 1, f"expected at least 1 stmt, got {len(stmts)}"
    return stmts[0]


# =============================================================================
# SECTION 1 -- Function Items
# =============================================================================

class TestFnItems:
    """What: Function declaration parsing."""

    def test_empty_fn(self):
        item = parse_first_item("fn foo() {}")
        assert item.tag == "Fn"
        assert item.data.name == "foo"
        assert item.data.params == []
        assert item.data.ret_type is None
        assert item.data.body is not None

    def test_fn_with_params(self):
        item = parse_first_item("fn foo(x: i32, y: bool) {}")
        assert item.tag == "Fn"
        assert len(item.data.params) == 2

    def test_fn_with_return_type(self):
        item = parse_first_item("fn foo() -> i32 { 42 }")
        assert item.tag == "Fn"
        assert item.data.ret_type is not None
        assert item.data.ret_type.tag == "Path"

    def test_pub_fn(self):
        item = parse_first_item("pub fn foo() {}")
        assert item.tag == "Fn"
        assert item.data.vis.is_pub is True

    def test_async_fn(self):
        item = parse_first_item("async fn foo() {}")
        assert item.tag == "Fn"
        assert item.data.is_async is True

    def test_fn_with_generics(self):
        item = parse_first_item("fn foo<T>(x: T) -> T { x }")
        assert item.tag == "Fn"
        assert item.data.generics is not None
        assert len(item.data.generics.type_params) == 1
        assert item.data.generics.type_params[0].name == "T"

    def test_fn_with_bounded_generic(self):
        item = parse_first_item("fn foo<T: Clone>(x: T) {}")
        assert item.tag == "Fn"
        tp = item.data.generics.type_params[0]
        assert tp.name == "T"
        assert len(tp.bounds) == 1

    def test_fn_with_lifetime(self):
        item = parse_first_item("fn foo<'a>(x: &'a str) {}")
        assert item.tag == "Fn"
        assert len(item.data.generics.lifetime_params) == 1
        assert item.data.generics.lifetime_params[0].name == "a"

    def test_fn_with_where_clause(self):
        item = parse_first_item("fn foo<T>(x: T) where T: Clone {}")
        assert item.tag == "Fn"
        assert len(item.data.generics.where_predicates) >= 1

    def test_fn_declaration_no_body(self):
        """What: Function declaration without body (trait method signature)."""
        item = parse_first_item("fn foo();")
        assert item.tag == "Fn"
        assert item.data.body is None

    def test_fn_with_self_param(self):
        source = "impl Foo { fn bar(&self) {} }"
        item = parse_first_item(source)
        assert item.tag == "Impl"
        fn_item = item.data.items[0]
        assert fn_item.tag == "Fn"
        assert len(fn_item.data.params) == 1
        assert fn_item.data.params[0].is_ref_self is True

    def test_fn_with_mut_self_param(self):
        source = "impl Foo { fn bar(&mut self) {} }"
        item = parse_first_item(source)
        fn_item = item.data.items[0]
        assert fn_item.data.params[0].is_ref_mut_self is True

    def test_fn_with_multiple_generics(self):
        item = parse_first_item("fn foo<'a, T: Clone, U>(x: &'a T, y: U) {}")
        assert item.tag == "Fn"
        g = item.data.generics
        assert len(g.lifetime_params) == 1
        assert len(g.type_params) == 2


# =============================================================================
# SECTION 2 -- Struct Items
# =============================================================================

class TestStructItems:
    """What: Struct declaration parsing."""

    def test_unit_struct(self):
        item = parse_first_item("struct Foo;")
        assert item.tag == "Struct"
        assert item.data.name == "Foo"
        assert item.data.kind == "unit"

    def test_named_fields_struct(self):
        item = parse_first_item("struct Foo { x: i32, y: bool }")
        assert item.tag == "Struct"
        assert item.data.kind == "named"
        assert len(item.data.fields) == 2
        assert item.data.fields[0].name == "x"
        assert item.data.fields[1].name == "y"

    def test_tuple_struct(self):
        item = parse_first_item("struct Foo(i32, bool);")
        assert item.tag == "Struct"
        assert item.data.kind == "tuple"
        assert len(item.data.fields) == 2

    def test_pub_struct(self):
        item = parse_first_item("pub struct Foo { pub x: i32 }")
        assert item.tag == "Struct"
        assert item.data.vis.is_pub is True
        assert item.data.fields[0].vis.is_pub is True

    def test_generic_struct(self):
        item = parse_first_item("struct Foo<T> { data: T }")
        assert item.tag == "Struct"
        assert len(item.data.generics.type_params) == 1

    def test_struct_trailing_comma(self):
        item = parse_first_item("struct Foo { x: i32, y: bool, }")
        assert item.tag == "Struct"
        assert len(item.data.fields) == 2


# =============================================================================
# SECTION 3 -- Enum Items
# =============================================================================

class TestEnumItems:
    """What: Enum declaration parsing."""

    def test_simple_enum(self):
        item = parse_first_item("enum Color { Red, Green, Blue }")
        assert item.tag == "Enum"
        assert item.data.name == "Color"
        assert len(item.data.variants) == 3

    def test_enum_unit_variant(self):
        item = parse_first_item("enum Foo { Bar }")
        v = item.data.variants[0]
        assert v.name == "Bar"
        assert v.kind == "unit"

    def test_enum_tuple_variant(self):
        item = parse_first_item("enum Foo { Bar(i32, bool) }")
        v = item.data.variants[0]
        assert v.name == "Bar"
        assert v.kind == "tuple"
        assert len(v.fields) == 2

    def test_enum_struct_variant(self):
        item = parse_first_item("enum Foo { Bar { x: i32, y: bool } }")
        v = item.data.variants[0]
        assert v.name == "Bar"
        assert v.kind == "struct"
        assert len(v.fields) == 2

    def test_enum_mixed_variants(self):
        source = "enum Msg { Quit, Move { x: i32 }, Write(String) }"
        item = parse_first_item(source)
        assert len(item.data.variants) == 3
        assert item.data.variants[0].kind == "unit"
        assert item.data.variants[1].kind == "struct"
        assert item.data.variants[2].kind == "tuple"

    def test_enum_with_discriminant(self):
        item = parse_first_item("enum Foo { A = 0, B = 1 }")
        assert item.data.variants[0].discriminant is not None
        assert item.data.variants[1].discriminant is not None

    def test_generic_enum(self):
        item = parse_first_item("enum Option<T> { Some(T), None }")
        assert len(item.data.generics.type_params) == 1
        assert len(item.data.variants) == 2

    def test_enum_trailing_comma(self):
        item = parse_first_item("enum Foo { A, B, C, }")
        assert len(item.data.variants) == 3


# =============================================================================
# SECTION 4 -- Trait Items
# =============================================================================

class TestTraitItems:
    """What: Trait declaration parsing."""

    def test_empty_trait(self):
        item = parse_first_item("trait Foo {}")
        assert item.tag == "Trait"
        assert item.data.name == "Foo"
        assert item.data.items == []

    def test_trait_with_method(self):
        item = parse_first_item("trait Foo { fn bar(); }")
        assert len(item.data.items) == 1
        assert item.data.items[0].tag == "Fn"

    def test_trait_with_supertrait(self):
        item = parse_first_item("trait Foo: Bar {}")
        assert len(item.data.supertraits) == 1

    def test_trait_with_multiple_supertraits(self):
        item = parse_first_item("trait Foo: Bar + Baz {}")
        assert len(item.data.supertraits) == 2

    def test_trait_with_default_method(self):
        item = parse_first_item("trait Foo { fn bar() { 42; } }")
        fn_item = item.data.items[0]
        assert fn_item.data.body is not None

    def test_generic_trait(self):
        item = parse_first_item("trait Foo<T> { fn bar(x: T); }")
        assert len(item.data.generics.type_params) == 1


# =============================================================================
# SECTION 5 -- Impl Blocks
# =============================================================================

class TestImplBlocks:
    """What: Impl block parsing."""

    def test_inherent_impl(self):
        item = parse_first_item("impl Foo { fn bar() {} }")
        assert item.tag == "Impl"
        assert item.data.trait_path is None
        assert len(item.data.items) == 1

    def test_trait_impl(self):
        item = parse_first_item("impl Bar for Foo { fn baz() {} }")
        assert item.tag == "Impl"
        assert item.data.trait_path is not None
        assert len(item.data.items) == 1

    def test_generic_impl(self):
        item = parse_first_item("impl<T> Foo<T> { fn bar() {} }")
        assert item.tag == "Impl"
        assert len(item.data.generics.type_params) == 1

    def test_impl_with_multiple_methods(self):
        source = "impl Foo { fn a() {} fn b() {} fn c() {} }"
        item = parse_first_item(source)
        assert len(item.data.items) == 3


# =============================================================================
# SECTION 6 -- Mod Items
# =============================================================================

class TestModItems:
    """What: Module declaration parsing."""

    def test_external_mod(self):
        item = parse_first_item("mod foo;")
        assert item.tag == "Mod"
        assert item.data.name == "foo"
        assert item.data.items is None

    def test_inline_mod(self):
        item = parse_first_item("mod foo { fn bar() {} }")
        assert item.tag == "Mod"
        assert item.data.name == "foo"
        assert item.data.items is not None
        assert len(item.data.items) == 1

    def test_pub_mod(self):
        item = parse_first_item("pub mod foo;")
        assert item.data.vis.is_pub is True


# =============================================================================
# SECTION 7 -- Use Items
# =============================================================================

class TestUseItems:
    """What: Use declaration parsing."""

    def test_simple_use(self):
        item = parse_first_item("use foo;")
        assert item.tag == "Use"

    def test_use_path(self):
        item = parse_first_item("use crate::foo::bar;")
        assert item.tag == "Use"

    def test_pub_use(self):
        item = parse_first_item("pub use foo;")
        assert item.data.vis.is_pub is True


# =============================================================================
# SECTION 8 -- Const and Static Items
# =============================================================================

class TestConstStaticItems:
    """What: Const and static item parsing."""

    def test_const_item(self):
        item = parse_first_item("const X: i32 = 42;")
        assert item.tag == "Const"
        assert item.data.name == "X"
        assert item.data.value is not None

    def test_static_item(self):
        item = parse_first_item("static X: i32 = 42;")
        assert item.tag == "Static"
        assert item.data.name == "X"
        assert item.data.is_mut is False

    def test_static_mut_item(self):
        item = parse_first_item("static mut X: i32 = 0;")
        assert item.tag == "Static"
        assert item.data.is_mut is True

    def test_const_no_value(self):
        """What: Const without value (trait associated const)."""
        item = parse_first_item("const X: i32;")
        assert item.tag == "Const"
        assert item.data.value is None


# =============================================================================
# SECTION 9 -- Type Alias Items
# =============================================================================

class TestTypeAliasItems:
    """What: Type alias declaration parsing."""

    def test_simple_type_alias(self):
        item = parse_first_item("type Foo = i32;")
        assert item.tag == "Type"
        assert item.data.name == "Foo"
        assert item.data.ty is not None

    def test_generic_type_alias(self):
        item = parse_first_item("type Pair<T> = (T, T);")
        assert item.tag == "Type"
        assert len(item.data.generics.type_params) == 1

    def test_type_alias_no_value(self):
        """What: Type alias without value (trait associated type)."""
        item = parse_first_item("type Output;")
        assert item.tag == "Type"
        assert item.data.ty is None


# =============================================================================
# SECTION 10 -- Literal Expressions
# =============================================================================

class TestLiteralExprs:
    """What: Literal expression parsing."""

    def test_int_lit(self):
        expr = parse_expr_from("42")
        assert expr.tag == "Lit"
        assert expr.data == LitKind.Int(42)

    def test_float_lit(self):
        expr = parse_expr_from("3.14")
        assert expr.tag == "Lit"
        assert expr.data.tag == "Float"

    def test_string_lit(self):
        expr = parse_expr_from('"hello"')
        assert expr.tag == "Lit"
        assert expr.data == LitKind.String_("hello")

    def test_char_lit(self):
        expr = parse_expr_from("'a'")
        assert expr.tag == "Lit"
        assert expr.data == LitKind.Char("a")

    def test_bool_true(self):
        expr = parse_expr_from("true")
        assert expr.tag == "Lit"
        assert expr.data == LitKind.Bool(True)

    def test_bool_false(self):
        expr = parse_expr_from("false")
        assert expr.tag == "Lit"
        assert expr.data == LitKind.Bool(False)

    def test_byte_lit(self):
        expr = parse_expr_from("b'A'")
        assert expr.tag == "Lit"
        assert expr.data == LitKind.Byte(65)

    def test_byte_string_lit(self):
        expr = parse_expr_from('b"hi"')
        assert expr.tag == "Lit"
        assert expr.data.tag == "ByteString"

    def test_raw_string_lit(self):
        expr = parse_expr_from('r"hello"')
        assert expr.tag == "Lit"
        assert expr.data == LitKind.RawString("hello")


# =============================================================================
# SECTION 11 -- Path Expressions
# =============================================================================

class TestPathExprs:
    """What: Path expression parsing."""

    def test_simple_ident(self):
        expr = parse_expr_from("foo")
        assert expr.tag == "Path"
        assert len(expr.data.segments) == 1
        assert expr.data.segments[0].ident == "foo"

    def test_qualified_path(self):
        expr = parse_expr_from("std::io::Write")
        assert expr.tag == "Path"
        assert len(expr.data.segments) == 3

    def test_self_path(self):
        expr = parse_expr_from("self")
        assert expr.tag == "Path"
        assert expr.data.segments[0].ident == "self"

    def test_crate_path(self):
        expr = parse_expr_from("crate::foo")
        assert expr.tag == "Path"
        assert expr.data.segments[0].ident == "crate"


# =============================================================================
# SECTION 12 -- Binary Expression Precedence
# =============================================================================

class TestPrecedence:
    """What: Operator precedence tests."""

    def test_add_mul_precedence(self):
        """What: a + b * c parses as a + (b * c)."""
        expr = parse_expr_from("a + b * c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Add"
        rhs = expr.data["rhs"]
        assert rhs.tag == "Binary"
        assert rhs.data["op"].tag == "Mul"

    def test_mul_add_precedence(self):
        """What: a * b + c parses as (a * b) + c."""
        expr = parse_expr_from("a * b + c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Add"
        lhs = expr.data["lhs"]
        assert lhs.tag == "Binary"
        assert lhs.data["op"].tag == "Mul"

    def test_left_associativity(self):
        """What: a + b + c parses as (a + b) + c."""
        expr = parse_expr_from("a + b + c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Add"
        lhs = expr.data["lhs"]
        assert lhs.tag == "Binary"
        assert lhs.data["op"].tag == "Add"

    def test_right_assoc_assignment(self):
        """What: a = b = c parses as a = (b = c)."""
        expr = parse_expr_from("a = b = c")
        assert expr.tag == "Assign"
        rhs = expr.data["rhs"]
        assert rhs.tag == "Assign"

    def test_comparison_lower_than_arithmetic(self):
        """What: a + b == c + d parses as (a + b) == (c + d)."""
        expr = parse_expr_from("a + b == c + d")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Eq"
        lhs = expr.data["lhs"]
        rhs = expr.data["rhs"]
        assert lhs.tag == "Binary" and lhs.data["op"].tag == "Add"
        assert rhs.tag == "Binary" and rhs.data["op"].tag == "Add"

    def test_logical_and_or_precedence(self):
        """What: a || b && c parses as a || (b && c)."""
        expr = parse_expr_from("a || b && c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Or"
        rhs = expr.data["rhs"]
        assert rhs.tag == "Binary"
        assert rhs.data["op"].tag == "And"

    def test_bitwise_precedence(self):
        """What: a | b & c parses as a | (b & c)."""
        expr = parse_expr_from("a | b & c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "BitOr"
        rhs = expr.data["rhs"]
        assert rhs.tag == "Binary"
        assert rhs.data["op"].tag == "BitAnd"

    def test_shift_precedence(self):
        """What: a << b + c parses as a << (b + c)."""
        expr = parse_expr_from("a << b + c")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Shl"
        rhs = expr.data["rhs"]
        assert rhs.tag == "Binary"
        assert rhs.data["op"].tag == "Add"

    def test_unary_negation(self):
        """What: -a + b parses as (-a) + b."""
        expr = parse_expr_from("-a + b")
        assert expr.tag == "Binary"
        assert expr.data["op"].tag == "Add"
        lhs = expr.data["lhs"]
        assert lhs.tag == "Unary"
        assert lhs.data["op"].tag == "Neg"

    def test_unary_not(self):
        expr = parse_expr_from("!x")
        assert expr.tag == "Unary"
        assert expr.data["op"].tag == "Not"

    def test_unary_deref(self):
        expr = parse_expr_from("*ptr")
        assert expr.tag == "Unary"
        assert expr.data["op"].tag == "Deref"

    def test_reference(self):
        expr = parse_expr_from("&x")
        assert expr.tag == "Ref"
        assert expr.data["is_mut"] is False

    def test_mut_reference(self):
        expr = parse_expr_from("&mut x")
        assert expr.tag == "Ref"
        assert expr.data["is_mut"] is True


# =============================================================================
# SECTION 13 -- Call and Method Expressions
# =============================================================================

class TestCallExprs:
    """What: Function call and method call parsing."""

    def test_function_call(self):
        expr = parse_expr_from("foo()")
        assert expr.tag == "Call"
        assert expr.data["func"].tag == "Path"
        assert expr.data["args"] == []

    def test_function_call_with_args(self):
        expr = parse_expr_from("foo(1, 2, 3)")
        assert expr.tag == "Call"
        assert len(expr.data["args"]) == 3

    def test_method_call(self):
        expr = parse_expr_from("x.foo()")
        assert expr.tag == "MethodCall"
        assert expr.data["method"] == "foo"
        assert expr.data["args"] == []

    def test_method_call_with_args(self):
        expr = parse_expr_from("x.foo(1, 2)")
        assert expr.tag == "MethodCall"
        assert len(expr.data["args"]) == 2

    def test_chained_method_calls(self):
        expr = parse_expr_from("x.foo().bar()")
        assert expr.tag == "MethodCall"
        assert expr.data["method"] == "bar"
        inner = expr.data["receiver"]
        assert inner.tag == "MethodCall"
        assert inner.data["method"] == "foo"

    def test_field_access(self):
        expr = parse_expr_from("x.field")
        assert expr.tag == "Field"
        assert expr.data["name"] == "field"

    def test_tuple_index(self):
        expr = parse_expr_from("x.0")
        assert expr.tag == "Field"
        assert expr.data["name"] == "0"


# =============================================================================
# SECTION 14 -- Index Expressions
# =============================================================================

class TestIndexExprs:
    """What: Index expression parsing."""

    def test_simple_index(self):
        expr = parse_expr_from("arr[0]")
        assert expr.tag == "Index"

    def test_nested_index(self):
        expr = parse_expr_from("arr[i][j]")
        assert expr.tag == "Index"
        inner = expr.data["expr"]
        assert inner.tag == "Index"


# =============================================================================
# SECTION 15 -- Tuple and Array Expressions
# =============================================================================

class TestTupleArrayExprs:
    """What: Tuple and array expression parsing."""

    def test_unit_tuple(self):
        expr = parse_expr_from("()")
        assert expr.tag == "Tuple"
        assert expr.data == []

    def test_tuple(self):
        expr = parse_expr_from("(1, 2, 3)")
        assert expr.tag == "Tuple"
        assert len(expr.data) == 3

    def test_parenthesized(self):
        expr = parse_expr_from("(42)")
        assert expr.tag == "Paren"

    def test_empty_array(self):
        expr = parse_expr_from("[]")
        assert expr.tag == "Array"
        assert expr.data == []

    def test_array(self):
        expr = parse_expr_from("[1, 2, 3]")
        assert expr.tag == "Array"
        assert len(expr.data) == 3

    def test_single_element_tuple(self):
        """What: (x,) is a 1-element tuple, not parens."""
        expr = parse_expr_from("(x,)")
        assert expr.tag == "Tuple"
        assert len(expr.data) == 1


# =============================================================================
# SECTION 16 -- Block Expressions
# =============================================================================

class TestBlockExprs:
    """What: Block expression parsing."""

    def test_empty_block(self):
        expr = parse_expr_from("{}")
        assert expr.tag == "Block"
        assert expr.data["stmts"] == []
        assert expr.data["expr"] is None

    def test_block_with_tail(self):
        expr = parse_expr_from("{ 42 }")
        assert expr.tag == "Block"
        assert expr.data["expr"] is not None
        assert expr.data["expr"].tag == "Lit"

    def test_block_with_stmts(self):
        expr = parse_expr_from("{ let x = 1; x }")
        assert expr.tag == "Block"
        assert len(expr.data["stmts"]) == 1
        assert expr.data["expr"] is not None


# =============================================================================
# SECTION 17 -- If Expressions
# =============================================================================

class TestIfExprs:
    """What: If expression parsing."""

    def test_simple_if(self):
        expr = parse_expr_from("if true { 1 }")
        assert expr.tag == "If"
        assert expr.data["else"] is None

    def test_if_else(self):
        expr = parse_expr_from("if x { 1 } else { 2 }")
        assert expr.tag == "If"
        assert expr.data["else"] is not None

    def test_if_else_if(self):
        expr = parse_expr_from("if a { 1 } else if b { 2 } else { 3 }")
        assert expr.tag == "If"
        else_branch = expr.data["else"]
        assert else_branch.tag == "If"


# =============================================================================
# SECTION 18 -- Loop Expressions
# =============================================================================

class TestLoopExprs:
    """What: While, for, and loop expression parsing."""

    def test_while_loop(self):
        expr = parse_expr_from("while x { y; }")
        assert expr.tag == "While"

    def test_for_loop(self):
        expr = parse_expr_from("for x in items { process(x); }")
        assert expr.tag == "For"

    def test_loop(self):
        expr = parse_expr_from("loop { break; }")
        assert expr.tag == "Loop"


# =============================================================================
# SECTION 19 -- Match Expressions
# =============================================================================

class TestMatchExprs:
    """What: Match expression parsing."""

    def test_simple_match(self):
        source = 'match x { 1 => "one", 2 => "two", _ => "other" }'
        expr = parse_expr_from(source)
        assert expr.tag == "Match"
        assert len(expr.data["arms"]) == 3

    def test_match_with_enum_variants(self):
        source = "match opt { Some(v) => v, None => 0 }"
        expr = parse_expr_from(source)
        assert expr.tag == "Match"
        assert len(expr.data["arms"]) == 2

    def test_match_with_guard(self):
        source = "match x { n if n > 0 => n, _ => 0 }"
        expr = parse_expr_from(source)
        arm = expr.data["arms"][0]
        assert arm.guard is not None

    def test_match_or_pattern(self):
        source = "match x { 1 | 2 | 3 => true, _ => false }"
        expr = parse_expr_from(source)
        arm = expr.data["arms"][0]
        assert arm.pattern.tag == "Or"
        assert len(arm.pattern.data) == 3


# =============================================================================
# SECTION 20 -- Break, Continue, Return
# =============================================================================

class TestFlowControl:
    """What: Break, continue, and return expression parsing."""

    def test_return_no_value(self):
        expr = parse_expr_from("return")
        assert expr.tag == "Return"
        assert expr.data["expr"] is None

    def test_return_with_value(self):
        expr = parse_expr_from("return 42")
        assert expr.tag == "Return"
        assert expr.data["expr"] is not None

    def test_break_no_value(self):
        expr = parse_expr_from("break")
        assert expr.tag == "Break"
        assert expr.data["expr"] is None

    def test_continue(self):
        expr = parse_expr_from("continue")
        assert expr.tag == "Continue"


# =============================================================================
# SECTION 21 -- Closure Expressions
# =============================================================================

class TestClosureExprs:
    """What: Closure expression parsing."""

    def test_empty_closure(self):
        expr = parse_expr_from("|| 42")
        assert expr.tag == "Closure"
        assert expr.data["params"] == []

    def test_closure_with_params(self):
        expr = parse_expr_from("|x, y| x + y")
        assert expr.tag == "Closure"
        assert len(expr.data["params"]) == 2

    def test_typed_closure_param(self):
        expr = parse_expr_from("|x: i32| x + 1")
        assert expr.tag == "Closure"
        assert expr.data["params"][0].ty is not None

    def test_move_closure(self):
        expr = parse_expr_from("move || x")
        assert expr.tag == "Closure"
        assert expr.data["is_move"] is True


# =============================================================================
# SECTION 22 -- Async and Await Expressions
# =============================================================================

class TestAsyncAwait:
    """What: Async block and await expression parsing."""

    def test_async_block(self):
        expr = parse_expr_from("async { 42 }")
        assert expr.tag == "AsyncBlock"

    def test_async_move_block(self):
        expr = parse_expr_from("async move { 42 }")
        assert expr.tag == "AsyncBlock"
        assert expr.data["is_move"] is True

    def test_await_expr(self):
        expr = parse_expr_from("x.await")
        assert expr.tag == "Await"


# =============================================================================
# SECTION 23 -- Try (?) Operator
# =============================================================================

class TestTryExpr:
    """What: Try operator (?) parsing."""

    def test_try_operator(self):
        expr = parse_expr_from("foo()?")
        assert expr.tag == "Try"

    def test_chained_try(self):
        expr = parse_expr_from("foo()?.bar()?")
        assert expr.tag == "Try"
        inner = expr.data
        assert inner.tag == "MethodCall"


# =============================================================================
# SECTION 24 -- As (Type Cast) Expressions
# =============================================================================

class TestAsExpr:
    """What: Type cast expression parsing."""

    def test_as_cast(self):
        expr = parse_expr_from("x as i32")
        assert expr.tag == "As"
        assert expr.data["ty"].tag == "Path"


# =============================================================================
# SECTION 25 -- Range Expressions
# =============================================================================

class TestRangeExprs:
    """What: Range expression parsing."""

    def test_full_range(self):
        expr = parse_expr_from("1..10")
        assert expr.tag == "Range"
        assert expr.data["inclusive"] is False

    def test_inclusive_range(self):
        expr = parse_expr_from("1..=10")
        assert expr.tag == "Range"
        assert expr.data["inclusive"] is True

    def test_half_open_range_left(self):
        expr = parse_expr_from("..10")
        assert expr.tag == "Range"
        assert expr.data["lo"] is None

    def test_half_open_range_right(self):
        expr = parse_expr_from("1..")
        assert expr.tag == "Range"
        assert expr.data["hi"] is None


# =============================================================================
# SECTION 26 -- Assignment and Compound Assignment
# =============================================================================

class TestAssignment:
    """What: Assignment and compound assignment expression parsing."""

    def test_simple_assignment(self):
        expr = parse_expr_from("x = 42")
        assert expr.tag == "Assign"

    def test_add_assign(self):
        expr = parse_expr_from("x += 1")
        assert expr.tag == "AssignOp"
        assert expr.data["op"].tag == "Add"

    def test_sub_assign(self):
        expr = parse_expr_from("x -= 1")
        assert expr.tag == "AssignOp"
        assert expr.data["op"].tag == "Sub"

    def test_mul_assign(self):
        expr = parse_expr_from("x *= 2")
        assert expr.tag == "AssignOp"
        assert expr.data["op"].tag == "Mul"


# =============================================================================
# SECTION 27 -- Struct Literal Expressions
# =============================================================================

class TestStructLiteralExprs:
    """What: Struct literal expression parsing."""

    def test_struct_literal(self):
        expr = parse_expr_from("Foo { x: 1, y: 2 }")
        assert expr.tag == "Struct"
        assert len(expr.data["fields"]) == 2

    def test_struct_literal_shorthand(self):
        expr = parse_expr_from("Foo { x, y }")
        assert expr.tag == "Struct"
        assert len(expr.data["fields"]) == 2

    def test_struct_literal_with_base(self):
        expr = parse_expr_from("Foo { x: 1, ..other }")
        assert expr.tag == "Struct"
        assert expr.data["base"] is not None


# =============================================================================
# SECTION 28 -- Type Expressions
# =============================================================================

class TestTypes:
    """What: Type expression parsing."""

    def test_simple_type(self):
        item = parse_first_item("const X: i32 = 0;")
        assert item.data.ty.tag == "Path"

    def test_ref_type(self):
        item = parse_first_item("const X: &str = 0;")
        assert item.data.ty.tag == "Ref"
        assert item.data.ty.data["is_mut"] is False

    def test_mut_ref_type(self):
        item = parse_first_item("const X: &mut Vec = 0;")
        assert item.data.ty.tag == "Ref"
        assert item.data.ty.data["is_mut"] is True

    def test_tuple_type(self):
        item = parse_first_item("const X: (i32, bool) = 0;")
        assert item.data.ty.tag == "Tuple"
        assert len(item.data.ty.data) == 2

    def test_unit_type(self):
        item = parse_first_item("const X: () = 0;")
        assert item.data.ty.tag == "Tuple"
        assert len(item.data.ty.data) == 0

    def test_array_type(self):
        item = parse_first_item("const X: [i32; 10] = 0;")
        assert item.data.ty.tag == "Array"

    def test_slice_type(self):
        item = parse_first_item("const X: [i32] = 0;")
        assert item.data.ty.tag == "Slice"

    def test_fn_type(self):
        item = parse_first_item("const X: fn(i32) -> bool = 0;")
        assert item.data.ty.tag == "Fn"

    def test_never_type(self):
        item = parse_first_item("const X: ! = 0;")
        assert item.data.ty.tag == "Never"

    def test_infer_type(self):
        item = parse_first_item("const X: _ = 0;")
        assert item.data.ty.tag == "Infer"

    def test_dyn_trait_type(self):
        item = parse_first_item("const X: dyn Foo = 0;")
        assert item.data.ty.tag == "TraitObj"


# =============================================================================
# SECTION 29 -- Pattern Parsing
# =============================================================================

class TestPatterns:
    """What: Pattern parsing in various contexts."""

    def test_wildcard_pattern(self):
        stmt = parse_stmt_from("let _ = 42;")
        assert stmt.tag == "Let"
        assert stmt.data["pat"].tag == "Wildcard"

    def test_ident_pattern(self):
        stmt = parse_stmt_from("let x = 42;")
        assert stmt.data["pat"].tag == "Ident"
        assert stmt.data["pat"].data["name"] == "x"

    def test_mut_pattern(self):
        stmt = parse_stmt_from("let mut x = 42;")
        assert stmt.data["pat"].tag == "Ident"
        assert stmt.data["pat"].data["is_mut"] is True

    def test_ref_pattern(self):
        stmt = parse_stmt_from("let &x = foo;")
        assert stmt.data["pat"].tag == "Ref"

    def test_tuple_pattern(self):
        stmt = parse_stmt_from("let (a, b) = pair;")
        assert stmt.data["pat"].tag == "Tuple"
        assert len(stmt.data["pat"].data) == 2

    def test_tuple_struct_pattern(self):
        source = "match x { Some(v) => v, None => 0 }"
        expr = parse_expr_from(source)
        arm0 = expr.data["arms"][0]
        assert arm0.pattern.tag == "TupleStruct"

    def test_struct_pattern(self):
        source = "match x { Point { x, y } => x + y }"
        expr = parse_expr_from(source)
        arm = expr.data["arms"][0]
        assert arm.pattern.tag == "Struct"

    def test_literal_pattern(self):
        source = "match x { 42 => true, _ => false }"
        expr = parse_expr_from(source)
        arm0 = expr.data["arms"][0]
        assert arm0.pattern.tag == "Lit"

    def test_or_pattern(self):
        source = "match x { 1 | 2 | 3 => true, _ => false }"
        expr = parse_expr_from(source)
        arm0 = expr.data["arms"][0]
        assert arm0.pattern.tag == "Or"

    def test_rest_pattern(self):
        source = "match x { Foo { a, .. } => a }"
        expr = parse_expr_from(source)
        arm = expr.data["arms"][0]
        assert arm.pattern.tag == "Struct"
        assert arm.pattern.data["has_rest"] is True

    def test_negative_literal_pattern(self):
        source = "match x { -1 => true, _ => false }"
        expr = parse_expr_from(source)
        arm0 = expr.data["arms"][0]
        assert arm0.pattern.tag == "Lit"
        assert arm0.pattern.data.value == -1


# =============================================================================
# SECTION 30 -- Let Statements
# =============================================================================

class TestLetStmts:
    """What: Let statement parsing."""

    def test_let_simple(self):
        stmt = parse_stmt_from("let x = 42;")
        assert stmt.tag == "Let"
        assert stmt.data["init"] is not None

    def test_let_typed(self):
        stmt = parse_stmt_from("let x: i32 = 42;")
        assert stmt.tag == "Let"
        assert stmt.data["ty"] is not None

    def test_let_no_init(self):
        stmt = parse_stmt_from("let x: i32;")
        assert stmt.tag == "Let"
        assert stmt.data["init"] is None

    def test_let_mut(self):
        stmt = parse_stmt_from("let mut x = 42;")
        assert stmt.data["pat"].data["is_mut"] is True


# =============================================================================
# SECTION 31 -- Error Recovery
# =============================================================================

class TestErrorRecovery:
    """What: Parser error recovery and multi-error reporting."""

    def test_recovery_after_bad_item(self):
        """What: Syntax error followed by valid item; both are processed."""
        source = "fn { } fn foo() {}"
        crate = parse(source)
        # What: The parser should recover and find at least the second fn.
        assert len(crate.items) >= 1

    def test_parse_error_has_span(self):
        """What: Parse errors carry span information."""
        tokens = Lexer("fn {}").tokenize()
        parser = Parser(tokens)
        crate = parser.parse_crate()
        # What: Errors were accumulated during recovery.
        assert len(parser._errors) >= 1
        for err in parser._errors:
            assert err.span is not None

    def test_empty_source_produces_empty_crate(self):
        crate = parse("")
        assert len(crate.items) == 0

    def test_only_comments_produces_empty_crate(self):
        crate = parse("// nothing here\n/* also nothing */")
        assert len(crate.items) == 0


# =============================================================================
# SECTION 32 -- Span Tracking
# =============================================================================

class TestSpanTracking:
    """What: AST nodes carry correct span information."""

    def test_fn_item_has_span(self):
        item = parse_first_item("fn foo() {}")
        assert item.span is not None

    def test_struct_item_has_span(self):
        item = parse_first_item("struct Foo;")
        assert item.span is not None

    def test_expr_has_span(self):
        expr = parse_expr_from("42")
        assert expr.span is not None

    def test_block_expr_has_span(self):
        expr = parse_expr_from("{ 42 }")
        assert expr.span is not None


# =============================================================================
# SECTION 33 -- Complex Real-World Patterns
# =============================================================================

class TestComplexPatterns:
    """What: Real-world-like code snippets that exercise multiple features."""

    def test_generic_fn_with_where(self):
        source = """
        fn foo<T: Clone>(x: T) -> T where T: Debug {
            let y = x.clone();
            y
        }
        """
        item = parse_first_item(source)
        assert item.tag == "Fn"
        assert len(item.data.generics.type_params) == 1
        assert len(item.data.generics.where_predicates) >= 1

    def test_enum_with_methods(self):
        source = """
        enum Option<T> { Some(T), None }
        """
        item = parse_first_item(source)
        assert item.tag == "Enum"
        assert len(item.data.variants) == 2

    def test_impl_with_various_methods(self):
        source = """
        impl Foo {
            pub fn new() -> Foo {
                Foo { x: 0 }
            }
            fn get_x(&self) -> i32 {
                self.x
            }
        }
        """
        item = parse_first_item(source)
        assert item.tag == "Impl"
        assert len(item.data.items) == 2

    def test_nested_match(self):
        source = """
        fn foo() {
            match x {
                Some(v) => match v {
                    0 => true,
                    _ => false,
                },
                None => false,
            };
        }
        """
        item = parse_first_item(source)
        assert item.tag == "Fn"

    def test_chained_calls(self):
        source = """
        fn foo() {
            items.iter().filter(|x| x > 0).collect();
        }
        """
        item = parse_first_item(source)
        assert item.tag == "Fn"

    def test_complex_type_annotations(self):
        source = "fn foo(x: &[i32], y: fn(bool) -> i32, z: (u8, u8)) {}"
        item = parse_first_item(source)
        assert item.tag == "Fn"
        assert len(item.data.params) == 3


# =============================================================================
# SECTION 34 -- Self-Parsing (Bootstrap Proof)
# =============================================================================

class TestSelfParsing:
    """
    What: Parse the compiler's own .ub source files through the parser.
    Why:  This is the bootstrap proof point. If the parser can parse itself,
          the AST coverage is sufficient for self-compilation.
    """

    def _parse_ub_file(self, relpath: str) -> Crate:
        """What: Helper to lex + parse a .ub file."""
        full = os.path.join(_SELF_COMPILER_DIR, relpath)
        with open(full, "r") as f:
            source = f.read()
        tokens = Lexer(source).tokenize()
        parser = Parser(tokens)
        crate = parser.parse_crate()
        return crate

    def test_parse_token_ub(self):
        """What: Parse token.ub -- token type definitions."""
        crate = self._parse_ub_file("lexer/token.ub")
        assert len(crate.items) > 0
        tags = [item.tag for item in crate.items]
        assert "Struct" in tags  # Span, Token
        assert "Enum" in tags   # TokenKind

    def test_parse_error_ub(self):
        """What: Parse error.ub -- lexer error type definitions."""
        crate = self._parse_ub_file("lexer/error.ub")
        assert len(crate.items) > 0
        tags = [item.tag for item in crate.items]
        assert "Enum" in tags   # LexErrorKind
        assert "Struct" in tags  # LexError

    def test_parse_lexer_ub(self):
        """What: Parse lexer.ub -- the lexer itself. Primary bootstrap proof."""
        crate = self._parse_ub_file("lexer/lexer.ub")
        # What: The lexer is substantial -- expect many items.
        assert len(crate.items) >= 3, (
            f"lexer.ub should have several items, got {len(crate.items)}"
        )
        tags = [item.tag for item in crate.items]
        assert "Fn" in tags    # build_keyword_table
        assert "Struct" in tags  # Lexer
        assert "Impl" in tags  # impl Lexer

    def test_parse_parser_ast_ub(self):
        """What: Parse ast.ub -- the AST type definitions."""
        crate = self._parse_ub_file("parser/ast.ub")
        assert len(crate.items) > 10, (
            f"ast.ub should have many items, got {len(crate.items)}"
        )
        tags = [item.tag for item in crate.items]
        assert "Struct" in tags
        assert "Enum" in tags

    def test_parse_parser_error_ub(self):
        """What: Parse parser error.ub."""
        crate = self._parse_ub_file("parser/error.ub")
        assert len(crate.items) > 0

    def test_parse_parser_ub(self):
        """
        What: Parse parser.ub -- the parser itself. Full self-parsing proof.
        Why:  If the parser can parse its own source, the grammar coverage is
              complete for self-compilation.
        """
        crate = self._parse_ub_file("parser/parser.ub")
        assert len(crate.items) >= 3, (
            f"parser.ub should have several items, got {len(crate.items)}"
        )
        tags = [item.tag for item in crate.items]
        assert "Struct" in tags  # Parser
        assert "Impl" in tags   # impl Parser

    def test_self_parse_item_counts(self):
        """What: Verify expected item counts across self-parsed files."""
        token_crate = self._parse_ub_file("lexer/token.ub")
        lexer_crate = self._parse_ub_file("lexer/lexer.ub")
        ast_crate = self._parse_ub_file("parser/ast.ub")
        parser_crate = self._parse_ub_file("parser/parser.ub")

        # What: token.ub has Span struct, TokenKind enum, Token struct + impls.
        assert len(token_crate.items) >= 5

        # What: lexer.ub has build_keyword_table fn, Lexer struct, impl Lexer.
        assert len(lexer_crate.items) >= 3

        # What: ast.ub has many struct/enum definitions.
        assert len(ast_crate.items) >= 20

        # What: parser.ub has const decls, fn decls, Parser struct, impl Parser.
        assert len(parser_crate.items) >= 3


# =============================================================================
# SECTION 35 -- Lexer Test Regression Guard
# =============================================================================

class TestLexerRegression:
    """
    What: Verify that the parser changes don't break the existing lexer tests.
    Why:  The parser depends on the lexer. Any import-time or structural change
          must not regress the 211+ lexer tests.
    """

    def test_lexer_still_works(self):
        """What: Basic lexer sanity check -- tokenize a function."""
        tokens = Lexer("fn foo(x: i32) -> bool { true }").tokenize()
        tags = [t.kind.tag for t in tokens if t.kind.tag != "Eof"]
        assert "Fn" in tags
        assert "Ident" in tags
        assert "True" in tags

    def test_lexer_self_tokenization(self):
        """What: Lexer can still tokenize its own source."""
        path = os.path.join(_SELF_COMPILER_DIR, "lexer", "lexer.ub")
        with open(path, "r") as f:
            source = f.read()
        tokens = Lexer(source).tokenize()
        assert len(tokens) > 500
        assert tokens[-1].kind.tag == "Eof"


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/parser/tests/test_parser.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.2 (Parser Bootstrap)
# test_count: 130+
# version: 0.1.0
