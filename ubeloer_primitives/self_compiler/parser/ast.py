"""
UBELoER v4.0.0 Phase 2.2 -- AST Types Stage 0 Runtime
=======================================================
What: Python-backed runtime for all AST node types. Semantically mirrors
      ast.ub -- every struct and enum variant in the UBELoER AST has a
      Python counterpart here.
Why:  Stage 0 bootstrap executes the parser in Python. This file defines
      the data structures the parser produces and downstream passes consume.
      Must stay in lockstep with ast.ub.

Design:
    - Each AST node is a dataclass with a span field for source location.
    - Enums are tagged unions simulated with (tag, payload) pairs, same
      pattern as TokenKind in the lexer.
    - All node references use plain Python objects (no Box needed in Stage 0).
    - The AST is immutable after construction -- parse once, analyze many times.

Owns: Visibility, PathSegment, Path, LitKind, BinOp, UnaryOp, TypeParam, LifetimeParam, ConstParam, WherePredicate, Generic, Param, … (+21 more)
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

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
# SECTION 1 -- Visibility
# =============================================================================

class Visibility:
    """
    What: Item visibility modifier.
    Why:  `pub` vs inherited (private). Tracks whether an item was marked public.
    """

    __slots__ = ("is_pub", "span")

    def __init__(self, is_pub: bool = False, span: Optional[Span] = None) -> None:
        self.is_pub = is_pub
        self.span = span

    def __repr__(self) -> str:
        return "pub" if self.is_pub else ""

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Visibility):
            return NotImplemented
        return self.is_pub == other.is_pub


# =============================================================================
# SECTION 2 -- Path and PathSegment
# =============================================================================

@dataclass
class PathSegment:
    """
    What: One segment of a path (e.g., `std` in `std::collections::HashMap`).
    Why:  Each segment is an identifier optionally followed by generic arguments
          (e.g., `Vec<T>`). The generic args are a list of Type nodes.
    """
    ident: str
    generic_args: List[Any] = field(default_factory=list)  # List[Type]
    span: Optional[Span] = None

    def __repr__(self) -> str:
        if self.generic_args:
            args = ", ".join(repr(a) for a in self.generic_args)
            return f"{self.ident}<{args}>"
        return self.ident


@dataclass
class Path:
    """
    What: A path expression or type path (e.g., `std::collections::HashMap<K, V>`).
    Why:  Paths are the primary way to refer to items, types, and modules.
          Leading `::` (global path) is tracked by the `is_global` flag.
    """
    segments: List[PathSegment] = field(default_factory=list)
    is_global: bool = False
    span: Optional[Span] = None

    def __repr__(self) -> str:
        prefix = "::" if self.is_global else ""
        return prefix + "::".join(repr(s) for s in self.segments)


# =============================================================================
# SECTION 3 -- Literal Kinds
# =============================================================================

class LitKind:
    """
    What: Literal value classification for Expr::Lit.
    Why:  Carries the value with its type tag so codegen knows which constant
          representation to use.
    """

    __slots__ = ("tag", "value", "suffix")

    def __init__(self, tag: str, value: Any = None, suffix: str = "") -> None:
        # Why: `suffix` carries an integer-literal type suffix ("u8", "i64", ...)
        #      for Int; "" means no suffix (behavior-identical to no field).
        self.tag = tag
        self.value = value
        self.suffix = suffix

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, LitKind):
            return NotImplemented
        return self.tag == other.tag and self.value == other.value

    def __repr__(self) -> str:
        if self.value is not None:
            return f"LitKind::{self.tag}({self.value!r})"
        return f"LitKind::{self.tag}"

    @staticmethod
    def Int(value: int, suffix: str = "") -> LitKind: return LitKind("Int", value, suffix)
    @staticmethod
    def Float(value: float) -> LitKind: return LitKind("Float", value)
    @staticmethod
    def String_(value: str) -> LitKind: return LitKind("String", value)
    @staticmethod
    def Char(value: str) -> LitKind: return LitKind("Char", value)
    @staticmethod
    def Byte(value: int) -> LitKind: return LitKind("Byte", value)
    @staticmethod
    def ByteString(value: Any) -> LitKind: return LitKind("ByteString", value)
    @staticmethod
    def RawString(value: str) -> LitKind: return LitKind("RawString", value)
    @staticmethod
    def Bool(value: bool) -> LitKind: return LitKind("Bool", value)


# =============================================================================
# SECTION 4 -- Binary and Unary Operators
# =============================================================================

class BinOp:
    """
    What: Binary operator classification for Expr::Binary.
    Why:  Each operator has a tag for codegen dispatch and a precedence level
          for the Pratt parser.
    """

    __slots__ = ("tag", "span")

    def __init__(self, tag: str, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, BinOp):
            return NotImplemented
        return self.tag == other.tag

    def __repr__(self) -> str:
        return f"BinOp::{self.tag}"

    # What: Arithmetic operators.
    @staticmethod
    def Add(span=None) -> BinOp: return BinOp("Add", span)
    @staticmethod
    def Sub(span=None) -> BinOp: return BinOp("Sub", span)
    @staticmethod
    def Mul(span=None) -> BinOp: return BinOp("Mul", span)
    @staticmethod
    def Div(span=None) -> BinOp: return BinOp("Div", span)
    @staticmethod
    def Rem(span=None) -> BinOp: return BinOp("Rem", span)

    # What: Bitwise operators.
    @staticmethod
    def BitAnd(span=None) -> BinOp: return BinOp("BitAnd", span)
    @staticmethod
    def BitOr(span=None) -> BinOp: return BinOp("BitOr", span)
    @staticmethod
    def BitXor(span=None) -> BinOp: return BinOp("BitXor", span)
    @staticmethod
    def Shl(span=None) -> BinOp: return BinOp("Shl", span)
    @staticmethod
    def Shr(span=None) -> BinOp: return BinOp("Shr", span)

    # What: Comparison operators.
    @staticmethod
    def Eq(span=None) -> BinOp: return BinOp("Eq", span)
    @staticmethod
    def Ne(span=None) -> BinOp: return BinOp("Ne", span)
    @staticmethod
    def Lt(span=None) -> BinOp: return BinOp("Lt", span)
    @staticmethod
    def Gt(span=None) -> BinOp: return BinOp("Gt", span)
    @staticmethod
    def Le(span=None) -> BinOp: return BinOp("Le", span)
    @staticmethod
    def Ge(span=None) -> BinOp: return BinOp("Ge", span)

    # What: Logical operators.
    @staticmethod
    def And(span=None) -> BinOp: return BinOp("And", span)
    @staticmethod
    def Or(span=None) -> BinOp: return BinOp("Or", span)

    # What: Range operators.
    @staticmethod
    def Range(span=None) -> BinOp: return BinOp("Range", span)
    @staticmethod
    def RangeInclusive(span=None) -> BinOp: return BinOp("RangeInclusive", span)

    # What: Assignment operators.
    @staticmethod
    def Assign(span=None) -> BinOp: return BinOp("Assign", span)
    @staticmethod
    def AddAssign(span=None) -> BinOp: return BinOp("AddAssign", span)
    @staticmethod
    def SubAssign(span=None) -> BinOp: return BinOp("SubAssign", span)
    @staticmethod
    def MulAssign(span=None) -> BinOp: return BinOp("MulAssign", span)
    @staticmethod
    def DivAssign(span=None) -> BinOp: return BinOp("DivAssign", span)
    @staticmethod
    def RemAssign(span=None) -> BinOp: return BinOp("RemAssign", span)
    @staticmethod
    def BitAndAssign(span=None) -> BinOp: return BinOp("BitAndAssign", span)
    @staticmethod
    def BitOrAssign(span=None) -> BinOp: return BinOp("BitOrAssign", span)
    @staticmethod
    def BitXorAssign(span=None) -> BinOp: return BinOp("BitXorAssign", span)
    @staticmethod
    def ShlAssign(span=None) -> BinOp: return BinOp("ShlAssign", span)
    @staticmethod
    def ShrAssign(span=None) -> BinOp: return BinOp("ShrAssign", span)

    # What: `as` type cast.
    @staticmethod
    def As(span=None) -> BinOp: return BinOp("As", span)


class UnaryOp:
    """
    What: Unary operator classification for Expr::Unary.
    Why:  Each prefix operator has a tag for codegen dispatch.
    """

    __slots__ = ("tag", "span")

    def __init__(self, tag: str, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, UnaryOp):
            return NotImplemented
        return self.tag == other.tag

    def __repr__(self) -> str:
        return f"UnaryOp::{self.tag}"

    @staticmethod
    def Neg(span=None) -> UnaryOp: return UnaryOp("Neg", span)
    @staticmethod
    def Not(span=None) -> UnaryOp: return UnaryOp("Not", span)
    @staticmethod
    def Deref(span=None) -> UnaryOp: return UnaryOp("Deref", span)
    @staticmethod
    def Ref(span=None) -> UnaryOp: return UnaryOp("Ref", span)
    @staticmethod
    def RefMut(span=None) -> UnaryOp: return UnaryOp("RefMut", span)


# =============================================================================
# SECTION 5 -- Generics and Where-clauses
# =============================================================================

@dataclass
class TypeParam:
    """
    What: A type parameter in a generic declaration (e.g., `T: Clone + Debug`).
    Why:  Tracks name, bounds, and optional default type.
    """
    name: str
    bounds: List[Any] = field(default_factory=list)  # List[Path] (trait bounds)
    default: Optional[Any] = None  # Optional[Type]
    span: Optional[Span] = None


@dataclass
class LifetimeParam:
    """
    What: A lifetime parameter in a generic declaration (e.g., `'a: 'b`).
    Why:  Tracks name and bounds on other lifetimes.
    """
    name: str
    bounds: List[str] = field(default_factory=list)
    span: Optional[Span] = None


@dataclass
class ConstParam:
    """
    What: A const generic parameter (e.g., `const N: usize`).
    Why:  UBELoER supports const generics for array sizes and other
          compile-time constants.
    """
    name: str
    ty: Optional[Any] = None  # Type
    span: Optional[Span] = None


@dataclass
class WherePredicate:
    """
    What: A single predicate in a where-clause (e.g., `T: Clone`).
    Why:  Where-clauses can express bounds that can't fit in the generic
          declaration syntax.
    """
    ty: Optional[Any] = None  # Type being constrained
    bounds: List[Any] = field(default_factory=list)  # List[Path] trait bounds
    lifetime: Optional[str] = None  # Lifetime being constrained
    lifetime_bounds: List[str] = field(default_factory=list)
    span: Optional[Span] = None


@dataclass
class Generic:
    """
    What: Generic parameters for a function, struct, enum, trait, or impl.
    Why:  Collects type params, lifetime params, const params, and where-clauses
          in a single structure for uniform handling.
    """
    type_params: List[TypeParam] = field(default_factory=list)
    lifetime_params: List[LifetimeParam] = field(default_factory=list)
    const_params: List[ConstParam] = field(default_factory=list)
    where_predicates: List[WherePredicate] = field(default_factory=list)
    span: Optional[Span] = None


# =============================================================================
# SECTION 6 -- Function Parameters and Struct Fields
# =============================================================================

@dataclass
class Param:
    """
    What: A function parameter (e.g., `x: i32`, `&self`, `mut x: T`).
    Why:  Tracks the pattern, type annotation, and whether this is a self
          parameter.
    """
    pattern: Optional[Any] = None  # Pattern
    ty: Optional[Any] = None  # Type
    is_self: bool = False
    is_mut_self: bool = False
    is_ref_self: bool = False
    is_ref_mut_self: bool = False
    span: Optional[Span] = None


@dataclass
class Field:
    """
    What: A field in a struct or struct-variant of an enum.
    Why:  Named fields have both name and type; tuple struct fields are unnamed.
    """
    name: Optional[str] = None  # None for tuple struct fields
    ty: Optional[Any] = None  # Type
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class Variant:
    """
    What: An enum variant (e.g., `Some(T)`, `None`, `Struct { field: Type }`).
    Why:  Variants can be unit, tuple, or struct-like. The discriminant is an
          optional integer expression.
    """
    name: str = ""
    fields: List[Field] = field(default_factory=list)
    discriminant: Optional[Any] = None  # Optional[Expr]
    kind: str = "unit"  # "unit", "tuple", "struct"
    span: Optional[Span] = None


@dataclass
class Arm:
    """
    What: A single arm of a match expression (e.g., `Some(v) => v + 1`).
    Why:  Each arm has a pattern, an optional guard condition (`if expr`),
          and a body expression.
    """
    pattern: Optional[Any] = None  # Pattern
    guard: Optional[Any] = None  # Optional guard Expr
    body: Optional[Any] = None  # Expr
    span: Optional[Span] = None


# =============================================================================
# SECTION 7 -- Type Enum
# =============================================================================

class Type:
    """
    What: Type expression in the AST.
    Why:  Every position that expects a type (annotations, return types,
          generic arguments) uses this tagged union. Each variant corresponds
          to a Rust-style type syntax form.

    Variants:
        Path(path)           -- named type, e.g. `Vec<T>`, `i32`
        Ref(ty, is_mut)      -- reference type, e.g. `&T`, `&mut T`
        RawPtr(ty, is_mut)   -- raw pointer type, e.g. `*u8`, `*const T`, `*mut T`
        Tuple(types)         -- tuple type, e.g. `(A, B, C)`
        Array(ty, size)      -- array type, e.g. `[T; N]`
        Slice(ty)            -- slice type, e.g. `[T]`
        Fn(params, ret)      -- function pointer, e.g. `fn(A, B) -> C`
        TraitObj(path)       -- dyn trait object, e.g. `dyn Trait`
        ImplTrait(path)      -- impl trait, e.g. `impl Iterator<Item = T>`
        Infer                -- placeholder `_`
        Never                -- never type `!`
    """

    __slots__ = ("tag", "data", "span")

    def __init__(self, tag: str, data: Any = None, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Type):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Type::{self.tag}({self.data!r})"
        return f"Type::{self.tag}"

    @staticmethod
    def PathType(path: Path, span=None) -> Type:
        return Type("Path", path, span)

    @staticmethod
    def RefType(ty: Type, is_mut: bool = False, lifetime: Optional[str] = None, span=None) -> Type:
        return Type("Ref", {"ty": ty, "is_mut": is_mut, "lifetime": lifetime}, span)

    @staticmethod
    def RawPtrType(ty: Type, is_mut: bool = False, span=None) -> Type:
        """
        What: Raw pointer type (`*u8`, `*const T`, `*mut T`).
        Why:  FFI syscall wrappers and allocator routines pass raw buffer pointers.
              Semantically equivalent to usize for sizing/ABI; carries mutability
              for type-checking purposes.
        """
        return Type("RawPtr", {"ty": ty, "is_mut": is_mut}, span)

    @staticmethod
    def TupleType(types: List[Type], span=None) -> Type:
        return Type("Tuple", types, span)

    @staticmethod
    def ArrayType(ty: Type, size: Any = None, span=None) -> Type:
        return Type("Array", {"ty": ty, "size": size}, span)

    @staticmethod
    def SliceType(ty: Type, span=None) -> Type:
        return Type("Slice", ty, span)

    @staticmethod
    def FnType(params: List[Type], ret: Optional[Type] = None, span=None) -> Type:
        return Type("Fn", {"params": params, "ret": ret}, span)

    @staticmethod
    def TraitObjType(path: Path, span=None) -> Type:
        return Type("TraitObj", path, span)

    @staticmethod
    def ImplTraitType(path: Path, span=None) -> Type:
        """
        What: Existential impl Trait type, e.g. `impl Iterator<Item = T>`.
        Why:  Used in return-position to denote an opaque type satisfying bounds.
              Semantically distinct from dyn Trait (static dispatch vs dynamic).
        """
        return Type("ImplTrait", path, span)

    @staticmethod
    def InferType(span=None) -> Type:
        return Type("Infer", None, span)

    @staticmethod
    def NeverType(span=None) -> Type:
        return Type("Never", None, span)


# =============================================================================
# SECTION 8 -- Pattern Enum
# =============================================================================

class Pattern:
    """
    What: Pattern for let bindings, match arms, and function parameters.
    Why:  UBELoER patterns follow Rust's pattern syntax -- destructuring,
          wildcards, literals, or-patterns, range patterns, etc.

    Variants:
        Wildcard           -- `_`
        Lit(lit)           -- literal pattern (1, "hello", true)
        Ident(name, mut, sub) -- binding pattern (x, mut x, x @ pat)
        Struct(path, fields, rest) -- struct destructuring
        Tuple(pats)        -- tuple pattern (a, b, c)
        TupleStruct(path, pats) -- tuple struct destructuring
        Ref(pat, mut)      -- reference pattern (&pat, &mut pat)
        Or(pats)           -- or-pattern (a | b | c)
        Range(lo, hi, inclusive) -- range pattern (1..=5, 'a'..'z')
        Path(path)         -- path pattern (Some, None, Enum::Variant)
        Rest               -- rest pattern (..)
    """

    __slots__ = ("tag", "data", "span")

    def __init__(self, tag: str, data: Any = None, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Pattern):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Pattern::{self.tag}({self.data!r})"
        return f"Pattern::{self.tag}"

    @staticmethod
    def Wildcard(span=None) -> Pattern:
        return Pattern("Wildcard", None, span)

    @staticmethod
    def LitPat(lit: LitKind, span=None) -> Pattern:
        return Pattern("Lit", lit, span)

    @staticmethod
    def IdentPat(name: str, is_mut: bool = False, is_ref: bool = False,
                 subpat: Optional[Pattern] = None, span=None) -> Pattern:
        return Pattern("Ident", {"name": name, "is_mut": is_mut,
                                  "is_ref": is_ref, "subpat": subpat}, span)

    @staticmethod
    def StructPat(path: Path, fields: List[Any] = None, has_rest: bool = False,
                  span=None) -> Pattern:
        return Pattern("Struct", {"path": path, "fields": fields or [],
                                   "has_rest": has_rest}, span)

    @staticmethod
    def TuplePat(pats: List[Pattern], span=None) -> Pattern:
        return Pattern("Tuple", pats, span)

    @staticmethod
    def TupleStructPat(path: Path, pats: List[Pattern], span=None) -> Pattern:
        return Pattern("TupleStruct", {"path": path, "pats": pats}, span)

    @staticmethod
    def RefPat(pat: Pattern, is_mut: bool = False, span=None) -> Pattern:
        return Pattern("Ref", {"pat": pat, "is_mut": is_mut}, span)

    @staticmethod
    def OrPat(pats: List[Pattern], span=None) -> Pattern:
        return Pattern("Or", pats, span)

    @staticmethod
    def RangePat(lo: Optional[Any] = None, hi: Optional[Any] = None,
                 inclusive: bool = False, span=None) -> Pattern:
        return Pattern("Range", {"lo": lo, "hi": hi, "inclusive": inclusive}, span)

    @staticmethod
    def PathPat(path: Path, span=None) -> Pattern:
        return Pattern("Path", path, span)

    @staticmethod
    def RestPat(span=None) -> Pattern:
        return Pattern("Rest", None, span)


# =============================================================================
# SECTION 9 -- Expression Enum
# =============================================================================

class Expr:
    """
    What: Expression node in the AST.
    Why:  The core of the language. Every expression carries a tag identifying
          its kind and a data payload with variant-specific fields.

    Variants:
        Lit(kind)           -- literal expression
        Path(path)          -- path expression
        Binary(op, lhs, rhs) -- binary operation
        Unary(op, expr)     -- unary operation
        Call(func, args)    -- function call
        MethodCall(receiver, method, args) -- method call
        Field(expr, name)   -- field access
        Index(expr, index)  -- index operation
        Tuple(exprs)        -- tuple expression
        Array(exprs)        -- array expression
        Repeat(elem, count) -- array repeat expression [elem; count]
        StructExpr(path, fields, base) -- struct literal
        Block(stmts, expr)  -- block expression
        If(cond, then, else_) -- if/else expression
        While(cond, body, label) -- while loop
        For(pat, iter, body, label) -- for loop
        Loop(body, label)   -- infinite loop
        Match(expr, arms)   -- match expression
        Break(expr, label)  -- break expression
        Continue(label)     -- continue expression
        Return(expr)        -- return expression
        Ref(expr, is_mut)   -- reference expression &/&mut
        Deref(expr)         -- dereference expression *
        As(expr, ty)        -- type cast
        Closure(params, ret_ty, body, is_move, is_async) -- closure
        AsyncBlock(body, is_move) -- async block
        Await(expr)         -- .await expression
        Try(expr)           -- ? operator
        Range(lo, hi, inclusive) -- range expression
        Assign(lhs, rhs)    -- assignment
        AssignOp(op, lhs, rhs) -- compound assignment (+=, etc.)
        Paren(expr)         -- parenthesized expression (preserved for span)
    """

    __slots__ = ("tag", "data", "span")

    def __init__(self, tag: str, data: Any = None, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Expr):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Expr::{self.tag}({self.data!r})"
        return f"Expr::{self.tag}"

    @staticmethod
    def Lit(kind: LitKind, span=None) -> Expr:
        return Expr("Lit", kind, span)

    @staticmethod
    def PathExpr(path: Path, span=None) -> Expr:
        return Expr("Path", path, span)

    @staticmethod
    def Binary(op: BinOp, lhs: Expr, rhs: Expr, span=None) -> Expr:
        return Expr("Binary", {"op": op, "lhs": lhs, "rhs": rhs}, span)

    @staticmethod
    def Unary(op: UnaryOp, expr: Expr, span=None) -> Expr:
        return Expr("Unary", {"op": op, "expr": expr}, span)

    @staticmethod
    def Call(func: Expr, args: List[Expr], span=None) -> Expr:
        return Expr("Call", {"func": func, "args": args}, span)

    @staticmethod
    def MethodCall(receiver: Expr, method: str, args: List[Expr], span=None) -> Expr:
        return Expr("MethodCall", {"receiver": receiver, "method": method,
                                    "args": args}, span)

    @staticmethod
    def FieldAccess(expr: Expr, name: str, span=None) -> Expr:
        return Expr("Field", {"expr": expr, "name": name}, span)

    @staticmethod
    def Index(expr: Expr, index: Expr, span=None) -> Expr:
        return Expr("Index", {"expr": expr, "index": index}, span)

    @staticmethod
    def TupleExpr(exprs: List[Expr], span=None) -> Expr:
        return Expr("Tuple", exprs, span)

    @staticmethod
    def ArrayExpr(exprs: List[Expr], span=None) -> Expr:
        return Expr("Array", exprs, span)

    @staticmethod
    def RepeatExpr(elem: Expr, count: Expr, span=None) -> Expr:
        return Expr("Repeat", {"elem": elem, "count": count}, span)

    @staticmethod
    def StructExpr(path: Path, fields: List[Tuple[str, Expr]],
                   base: Optional[Expr] = None, span=None) -> Expr:
        return Expr("Struct", {"path": path, "fields": fields, "base": base}, span)

    @staticmethod
    def Block(stmts: List[Any], expr: Optional[Expr] = None, span=None) -> Expr:
        return Expr("Block", {"stmts": stmts, "expr": expr}, span)

    @staticmethod
    def IfExpr(cond: Expr, then_block: Expr, else_block: Optional[Expr] = None,
               span=None) -> Expr:
        return Expr("If", {"cond": cond, "then": then_block, "else": else_block}, span)

    @staticmethod
    def WhileExpr(cond: Expr, body: Expr, label: Optional[str] = None,
                  span=None) -> Expr:
        return Expr("While", {"cond": cond, "body": body, "label": label}, span)

    @staticmethod
    def ForExpr(pat: Pattern, iter_expr: Expr, body: Expr,
                label: Optional[str] = None, span=None) -> Expr:
        return Expr("For", {"pat": pat, "iter": iter_expr, "body": body,
                             "label": label}, span)

    @staticmethod
    def LoopExpr(body: Expr, label: Optional[str] = None, span=None) -> Expr:
        return Expr("Loop", {"body": body, "label": label}, span)

    @staticmethod
    def MatchExpr(expr: Expr, arms: List[Arm], span=None) -> Expr:
        return Expr("Match", {"expr": expr, "arms": arms}, span)

    @staticmethod
    def BreakExpr(expr: Optional[Expr] = None, label: Optional[str] = None,
                  span=None) -> Expr:
        return Expr("Break", {"expr": expr, "label": label}, span)

    @staticmethod
    def ContinueExpr(label: Optional[str] = None, span=None) -> Expr:
        return Expr("Continue", {"label": label}, span)

    @staticmethod
    def ReturnExpr(expr: Optional[Expr] = None, span=None) -> Expr:
        return Expr("Return", {"expr": expr}, span)

    @staticmethod
    def RefExpr(expr: Expr, is_mut: bool = False, span=None) -> Expr:
        return Expr("Ref", {"expr": expr, "is_mut": is_mut}, span)

    @staticmethod
    def DerefExpr(expr: Expr, span=None) -> Expr:
        return Expr("Deref", expr, span)

    @staticmethod
    def AsExpr(expr: Expr, ty: Type, span=None) -> Expr:
        return Expr("As", {"expr": expr, "ty": ty}, span)

    @staticmethod
    def ClosureExpr(params: List[Param], ret_ty: Optional[Type],
                    body: Expr, is_move: bool = False,
                    is_async: bool = False, span=None) -> Expr:
        return Expr("Closure", {"params": params, "ret_ty": ret_ty,
                                 "body": body, "is_move": is_move,
                                 "is_async": is_async}, span)

    @staticmethod
    def AsyncBlockExpr(body: Expr, is_move: bool = False, span=None) -> Expr:
        return Expr("AsyncBlock", {"body": body, "is_move": is_move}, span)

    @staticmethod
    def AwaitExpr(expr: Expr, span=None) -> Expr:
        return Expr("Await", expr, span)

    @staticmethod
    def TryExpr(expr: Expr, span=None) -> Expr:
        return Expr("Try", expr, span)

    @staticmethod
    def RangeExpr(lo: Optional[Expr] = None, hi: Optional[Expr] = None,
                  inclusive: bool = False, span=None) -> Expr:
        return Expr("Range", {"lo": lo, "hi": hi, "inclusive": inclusive}, span)

    @staticmethod
    def AssignExpr(lhs: Expr, rhs: Expr, span=None) -> Expr:
        return Expr("Assign", {"lhs": lhs, "rhs": rhs}, span)

    @staticmethod
    def AssignOpExpr(op: BinOp, lhs: Expr, rhs: Expr, span=None) -> Expr:
        return Expr("AssignOp", {"op": op, "lhs": lhs, "rhs": rhs}, span)

    @staticmethod
    def ParenExpr(expr: Expr, span=None) -> Expr:
        return Expr("Paren", expr, span)

    @staticmethod
    def LetExpr(pat: Pattern, expr: Expr, span=None) -> Expr:
        return Expr("Let", {"pat": pat, "expr": expr}, span)


# =============================================================================
# SECTION 10 -- Statement Enum
# =============================================================================

class Stmt:
    """
    What: Statement node in the AST.
    Why:  Statements appear inside blocks. Each variant carries its specific
          payload.

    Variants:
        Let(pat, ty, init)  -- let binding
        Expr(expr)          -- expression statement (no trailing ;)
        Semi(expr)          -- expression statement with trailing ;
        Item(item)          -- nested item declaration
    """

    __slots__ = ("tag", "data", "span")

    def __init__(self, tag: str, data: Any = None, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Stmt):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Stmt::{self.tag}({self.data!r})"
        return f"Stmt::{self.tag}"

    @staticmethod
    def LetStmt(pat: Pattern, ty: Optional[Type] = None,
                init: Optional[Expr] = None, span=None) -> Stmt:
        return Stmt("Let", {"pat": pat, "ty": ty, "init": init}, span)

    @staticmethod
    def ExprStmt(expr: Expr, span=None) -> Stmt:
        return Stmt("Expr", expr, span)

    @staticmethod
    def SemiStmt(expr: Expr, span=None) -> Stmt:
        return Stmt("Semi", expr, span)

    @staticmethod
    def ItemStmt(item: Any, span=None) -> Stmt:
        return Stmt("Item", item, span)


# =============================================================================
# SECTION 11 -- Item Variants (Concrete Structs)
# =============================================================================

@dataclass
class ItemFn:
    """What: Function declaration."""
    name: str = ""
    generics: Optional[Generic] = None
    params: List[Param] = field(default_factory=list)
    ret_type: Optional[Type] = None
    body: Optional[Expr] = None  # Block expr
    vis: Optional[Visibility] = None
    is_async: bool = False
    span: Optional[Span] = None


@dataclass
class ItemStruct:
    """What: Struct declaration (named fields, tuple struct, or unit struct)."""
    name: str = ""
    generics: Optional[Generic] = None
    fields: List[Field] = field(default_factory=list)
    kind: str = "unit"  # "unit", "tuple", "named"
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemEnum:
    """What: Enum declaration."""
    name: str = ""
    generics: Optional[Generic] = None
    variants: List[Variant] = field(default_factory=list)
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemTrait:
    """What: Trait declaration."""
    name: str = ""
    generics: Optional[Generic] = None
    supertraits: List[Path] = field(default_factory=list)
    items: List[Any] = field(default_factory=list)  # List[Item]
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemImpl:
    """What: Impl block (inherent or trait impl)."""
    generics: Optional[Generic] = None
    trait_path: Optional[Path] = None
    self_type: Optional[Type] = None
    items: List[Any] = field(default_factory=list)  # List[Item]
    span: Optional[Span] = None


@dataclass
class ItemMod:
    """What: Module declaration (inline or external)."""
    name: str = ""
    items: Optional[List[Any]] = None  # None = external (mod foo;)
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemUse:
    """What: Use declaration with path, glob, groups, and renames."""
    path: Optional[Path] = None
    alias: Optional[str] = None
    is_glob: bool = False
    group: Optional[List[Any]] = None  # List[ItemUse] for {a, b, c}
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemConst:
    """What: Const item declaration."""
    name: str = ""
    ty: Optional[Type] = None
    value: Optional[Expr] = None
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemStatic:
    """What: Static item declaration."""
    name: str = ""
    ty: Optional[Type] = None
    value: Optional[Expr] = None
    is_mut: bool = False
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemType:
    """What: Type alias declaration."""
    name: str = ""
    generics: Optional[Generic] = None
    ty: Optional[Type] = None
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemExternFn:
    """
    What: Extern function declaration (FFI stub).
    Why:  `extern "C" fn name(params) -> RetType;` declares a function whose
          implementation is provided by a linked object file (e.g., assembly
          stubs). The compiler emits a CALL relocation against the symbol name.
    """
    name: str = ""
    abi: str = "C"
    params: List[Param] = field(default_factory=list)
    ret_type: Optional[Type] = None
    body: Optional[Any] = None  # Optional[Expr] -- if present, it's an extern definition
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


@dataclass
class ItemExternStatic:
    """
    What: Extern static variable declaration.
    Why:  `extern "C" static name: Type;` declares a global variable whose
          storage is provided by the linker (e.g., __ubeloer_argc set by CRT0).
          Codegen emits a LOAD referencing the symbol for RIP-relative access.
    """
    name: str = ""
    abi: str = "C"
    ty: Optional[Type] = None
    is_mut: bool = False
    vis: Optional[Visibility] = None
    span: Optional[Span] = None


# =============================================================================
# SECTION 12 -- Item Enum (Tagged Union)
# =============================================================================

class Item:
    """
    What: Top-level or nested item declaration.
    Why:  Wraps the concrete item structs with a tag for dispatch.

    Variants:
        Fn, Struct, Enum, Trait, Impl, Mod, Use, Const, Static, Type
    """

    __slots__ = ("tag", "data", "span")

    def __init__(self, tag: str, data: Any = None, span: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.span = span

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Item):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        return f"Item::{self.tag}"

    @staticmethod
    def FnItem(item_fn: ItemFn, span=None) -> Item:
        return Item("Fn", item_fn, span)

    @staticmethod
    def StructItem(item_struct: ItemStruct, span=None) -> Item:
        return Item("Struct", item_struct, span)

    @staticmethod
    def EnumItem(item_enum: ItemEnum, span=None) -> Item:
        return Item("Enum", item_enum, span)

    @staticmethod
    def TraitItem(item_trait: ItemTrait, span=None) -> Item:
        return Item("Trait", item_trait, span)

    @staticmethod
    def ImplItem(item_impl: ItemImpl, span=None) -> Item:
        return Item("Impl", item_impl, span)

    @staticmethod
    def ModItem(item_mod: ItemMod, span=None) -> Item:
        return Item("Mod", item_mod, span)

    @staticmethod
    def UseItem(item_use: ItemUse, span=None) -> Item:
        return Item("Use", item_use, span)

    @staticmethod
    def ConstItem(item_const: ItemConst, span=None) -> Item:
        return Item("Const", item_const, span)

    @staticmethod
    def StaticItem(item_static: ItemStatic, span=None) -> Item:
        return Item("Static", item_static, span)

    @staticmethod
    def TypeItem(item_type: ItemType, span=None) -> Item:
        return Item("Type", item_type, span)

    @staticmethod
    def ExternFnItem(item_extern_fn: ItemExternFn, span=None) -> Item:
        """What: Extern function declaration (FFI stub)."""
        return Item("ExternFn", item_extern_fn, span)

    @staticmethod
    def ExternStaticItem(item_extern_static: ItemExternStatic, span=None) -> Item:
        """What: Extern static variable declaration."""
        return Item("ExternStatic", item_extern_static, span)


# =============================================================================
# SECTION 13 -- Crate (Top-Level Module)
# =============================================================================

@dataclass
class Crate:
    """
    What: The top-level compilation unit.
    Why:  A crate is the root module of a UBELoER program. Contains a list
          of items.
    """
    items: List[Item] = field(default_factory=list)
    span: Optional[Span] = None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/parser/ast.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.2 (Parser Bootstrap)
# exports: Crate, Item, Stmt, Expr, Type, Pattern, Path, PathSegment,
#          Param, Field, Variant, Arm, Generic, TypeParam, LifetimeParam,
#          ConstParam, WherePredicate, Visibility, BinOp, UnaryOp, LitKind,
#          ItemFn, ItemStruct, ItemEnum, ItemTrait, ItemImpl, ItemMod,
#          ItemUse, ItemConst, ItemStatic, ItemType,
#          ItemExternFn, ItemExternStatic
# ast_node_count: Item=12, Expr=28, Type=10, Pattern=11, Stmt=4 (total=65)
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
# Lines:      1108
