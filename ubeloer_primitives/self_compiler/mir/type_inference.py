"""
UBELoER v4.0.0 Phase 2.3 -- Type Inference Engine
====================================================
What: Hindley-Milner-Damas-style type inference with Rust extensions (trait bounds,
      lifetimes, method resolution). Infers types for all expressions and patterns,
      collecting trait obligations for later resolution during monomorphization.
Why:  UBELoER inherits Rust's type inference model: local inference within function
      bodies (no whole-program inference), let-polymorphism with rank-1 restriction,
      bidirectional type checking (expected types flow downward). This module bridges
      the AST (which has optional type annotations) to the MIR (which has concrete
      types on every local).

Integration:
    - Uses types/trait_resolver.py for method resolution and trait-bound checking.
    - Produces Ty values from mir/mir.py.
    - Errors are mir/diagnostics.py TypeError.

Owns: TraitObligation, TypeContext, unify, ast_type_to_mir_ty, infer_expr, infer_stmt, infer_pattern, infer_fn
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Span
from ubeloer_primitives.self_compiler.parser import ast
from ubeloer_primitives.self_compiler.mir.mir import (
    Ty, IntTy, UIntTy, FloatTy, Region, Mutability, FnSig, GenericArgs,
)
from ubeloer_primitives.self_compiler.mir.diagnostics import TypeError


# =============================================================================
# SECTION 1 -- Trait Obligation
# =============================================================================

@dataclass
class TraitObligation:
    """
    What: A deferred trait requirement collected during inference.
    Why:  When a generic function calls T::method, we record that T must implement
          the method's trait. These obligations are resolved at monomorphization
          time when T is known.
    """
    ty: Ty
    trait_name: str
    span: Optional[Span] = None

    def __repr__(self) -> str:
        return f"{self.ty}: {self.trait_name}"


# =============================================================================
# SECTION 2 -- TypeContext
# =============================================================================

class TypeContext:
    """
    What: Mutable context for type inference within a single function body.
    Why:  Holds the substitution table (inference variable -> resolved type),
          accumulated trait obligations, lifetime constraints, and the local
          scope (variable name -> type).

    Design:
        - _subst: Dict[int, Ty] -- maps inference variable IDs to resolved types.
        - _next_infer: int -- counter for fresh inference variables.
        - obligations: List[TraitObligation] -- deferred trait checks.
        - scopes: List[Dict[str, Ty]] -- stack of name -> type bindings.
    """

    def __init__(self) -> None:
        # What: Substitution table for inference variables.
        self._subst: Dict[int, Ty] = {}
        # What: Counter for fresh inference variables.
        self._next_infer: int = 0
        # What: Collected trait obligations.
        self.obligations: List[TraitObligation] = []
        # What: Scope stack. Each entry maps variable names to types.
        self.scopes: List[Dict[str, Ty]] = [{}]
        # What: Return type for the current function.
        self.return_ty: Optional[Ty] = None
        # What: Registry of known type names (structs, enums, type aliases).
        self.type_registry: Dict[str, Ty] = {}
        # Pass 2.24q101: aliases for whole modules (e.g. `use crate::emit::x86_64::instructions as I`).
        # Path-resolution code strips a leading segment that matches one of these so that
        # `I::emit_mov_r_imm` falls back to the top-level `emit_mov_r_imm` registration.
        self.module_aliases: set = set()
        # What: Registry of known function signatures.
        self.fn_registry: Dict[str, Tuple[List[Ty], Ty]] = {}
        # What: Registry of known struct field types.
        self.struct_fields: Dict[str, List[Tuple[str, Ty]]] = {}
        # What: Registry of enum variant info: enum_name -> [(variant, kind, fields)].
        self.enum_variants: Dict[str, List[Tuple[str, str, List[Tuple[Optional[str], Ty]]]]] = {}
        # What: Per-enum resolved discriminant values, index-aligned with
        #       enum_variants (the explicit `= N`, else the running counter).
        # Why:  enum-explicit-discriminants -- LOCKSTEP with type_inference.ub's
        #       evt_disc column. Construction, variable-cast (Rvalue.discriminant),
        #       and match all read this so an `enum E{A=1,B=5,C=9}` agrees on the
        #       sparse tag instead of the positional ordinal.
        self.enum_discs: Dict[str, List[int]] = {}
        # What: Inference errors collected during inference.
        self.errors: List[TypeError] = []
        # What: Registry of module-level const item values (name -> scalar value).
        # Why:  Pass 2.14n fix -- const items like `const PREC_ADD: u8 = 10;`
        #       must have their values available when referenced in function bodies.
        #       Without this, single-segment const references resolve to placeholder
        #       temps initialized to 0, silently dropping the const value.
        self.const_values: Dict[str, Any] = {}
        # What: Set of extern static variable names.
        # Why:  Codegen must distinguish extern statics from local variables --
        #       they produce LOAD_EXTERN microops instead of local reads.
        self.extern_statics: set = set()

    def fresh_infer(self) -> Ty:
        """
        What: Create a fresh inference variable.
        Why:  Used when we don't know the type yet and need unification to resolve it.
        """
        var_id = self._next_infer
        self._next_infer += 1
        return Ty.mk_infer(var_id)

    def resolve(self, ty: Ty) -> Ty:
        """
        What: Follow the substitution chain to the fully-resolved type.
        Why:  After unification, inference variables point to other types.
              This follows the chain to the ground type.
        """
        if ty.tag == "Infer" and ty.data in self._subst:
            return self.resolve(self._subst[ty.data])
        if ty.tag == "Tuple" and ty.data:
            resolved = tuple(self.resolve(t) for t in ty.data)
            return Ty("Tuple", resolved)
        if ty.tag == "Array" and ty.data:
            elem, count = ty.data
            return Ty.mk_array(self.resolve(elem), count)
        if ty.tag == "Slice":
            return Ty.mk_slice(self.resolve(ty.data))
        if ty.tag == "Ref" and ty.data:
            region, inner, mut = ty.data
            return Ty.mk_ref(region, self.resolve(inner), mut)
        return ty

    def push_scope(self) -> None:
        """What: Push a new binding scope (e.g., entering a block)."""
        self.scopes.append({})

    def pop_scope(self) -> None:
        """What: Pop the current binding scope."""
        if len(self.scopes) > 1:
            self.scopes.pop()

    def bind(self, name: str, ty: Ty) -> None:
        """What: Bind a variable name to a type in the current scope."""
        self.scopes[-1][name] = ty

    def lookup(self, name: str) -> Optional[Ty]:
        """
        What: Look up a variable name in the scope stack (innermost first).
        Why:  Shadowing: inner scopes take precedence.
        """
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def register_fn(self, name: str, params: List[Ty], ret: Ty) -> None:
        """What: Register a function signature for call-site type checking."""
        self.fn_registry[name] = (params, ret)

    def slice_param_stride(self, fn_name: str, idx: int) -> int:
        """
        What: R224 -- element byte stride of parameter `idx` of `fn_name` when that
              parameter is a `&[T]` slice (1 for a byte elem, else 8), or -1 when it is
              not a slice param (or fn/idx is unknown). Behavioral lockstep with
              type_inference.ub's slice_param_stride; derived on demand from the
              fn_registry dict (content-reliable in Python, so no flat shadow is needed).
        Why:  lower.py's _lower_call consults this to synthesize a {data_ptr,len} slice
              descriptor when an ARRAY source is passed to a `&[T]` param.
        """
        sig = self.fn_registry.get(fn_name)
        if sig is None:
            return -1
        params, _ret = sig
        if idx < 0 or idx >= len(params):
            return -1
        return _slice_ref_stride(params[idx])

    def is_known_fn(self, name: str) -> bool:
        """
        What: Closure Stage 0 -- true iff `name` is a registered function name.
        Why:  lower_path_expr's fn-as-value arm emits LeaSym(name) only for a real fn
              reference, never for a genuinely-unresolved single-segment path. The .py
              fn_registry dict is content-reliable (mirrors .ub fn_name_shadow scan).
        """
        return name in self.fn_registry

    def register_struct(self, name: str, fields: List[Tuple[str, Ty]]) -> None:
        """What: Register struct field types for field-access inference."""
        self.struct_fields[name] = fields
        self.type_registry[name] = Ty.mk_path(name)

    def register_enum(self, name: str,
                      variants: List[Tuple[str, str, List[Tuple[Optional[str], Ty]]]],
                      discs: Optional[List[int]] = None) -> None:
        """What: Register enum variant info for pattern-match inference.

        The `discs` list (index-aligned with `variants`) carries each variant's
        resolved discriminant -- the explicit `= N` when present, else the
        running counter (last_explicit + 1), Rust-style. Defaults to the
        positional ordinal when omitted, so callers that don't compute
        discriminants (direct enum_variants seeding, cross-file aliases) keep the
        dense-ordinal behavior. LOCKSTEP with type_inference.ub register_enum's
        evt_disc column.
        """
        self.enum_variants[name] = variants
        self.type_registry[name] = Ty.mk_path(name)
        if discs is not None:
            self.enum_discs[name] = list(discs)
        else:
            self.enum_discs[name] = list(range(len(variants)))

    def lookup_variant_disc(self, enum_name: str, variant_name: str) -> Optional[int]:
        """What: The explicit discriminant of an enum variant (index-aligned with
              enum_variants), or None when the enum/variant is unknown. Mirrors
              type_inference.ub lookup_variant_disc (reads the evt_disc column).
              Falls back to the positional ordinal when the enum was seeded
              without a discriminant list (enum_discs missing / short)."""
        variants = self.enum_variants.get(enum_name)
        if not variants:
            return None
        discs = self.enum_discs.get(enum_name)
        for idx, vrec in enumerate(variants):
            if vrec[0] == variant_name:
                if discs is not None and idx < len(discs):
                    return discs[idx]
                return idx
        return None

    def lookup_variant_field_float(self, enum_name: str, variant_name: str) -> List[int]:
        """
        What: BUG-D -- per-field FLOAT flags of an enum variant's payload, in
              declaration order (out[k] == 1 iff the k-th field's declared Ty is
              Float, else 0). Empty when the variant is unknown.
        Why:  Behavioral lockstep with type_inference.ub's native-safe
              ev_field_float scalar column, so lower.py's TupleStruct binding
              applies the SAME only-to-Float override lower.ub does. The .py reads
              the enum_variants dict directly (content-reliable in Python, unlike
              native canon's Trap-2 HashMap), so no flat shadow is needed here; the
              column is derived on demand from the registry.
        """
        variants = self.enum_variants.get(enum_name)
        if not variants:
            return []
        for vname, _vkind, vfields in variants:
            if vname == variant_name:
                return [1 if (fty is not None and fty.tag == "Float") else 0
                        for (_fname, fty) in vfields]
        return []

    def lookup_variant_field_string(self, enum_name: str, variant_name: str) -> List[int]:
        """
        What: R244 item LL -- per-field STRING flags of an enum variant's payload, in
              declaration order (out[k] == 1 iff the k-th field's declared Ty is Str or
              Path("String"), else 0). Empty when the variant is unknown.
        Why:  Behavioral lockstep with type_inference.ub's native-safe ev_field_string
              scalar column, so lower.py's TupleStruct binding applies the SAME
              only-to-String override lower.ub does. The .py reads the enum_variants dict
              directly (content-reliable in Python, unlike native canon's Trap-2 HashMap),
              so the column is derived on demand from the registry.
        """
        variants = self.enum_variants.get(enum_name)
        if not variants:
            return []
        for vname, _vkind, vfields in variants:
            if vname == variant_name:
                return [1 if (fty is not None and (fty.tag == "Str"
                              or (fty.tag == "Path" and fty.data[0] == "String"))) else 0
                        for (_fname, fty) in vfields]
        return []

    def register_static(self, name: str, ty: Ty, is_extern: bool = False) -> None:
        """
        What: Register a static/extern-static variable for name resolution.
        Why:  When code references a module-level static by name (e.g.,
              __ubeloer_argc), the MIR lowerer must find it to produce the
              correct type. Extern statics have no initializer -- their storage
              is provided by the linker.
        """
        # What: Store in the module scope so lookup finds it.
        self.scopes[0][name] = ty
        # What: Track extern statics separately for codegen differentiation.
        if is_extern:
            if not hasattr(self, 'extern_statics'):
                self.extern_statics: set = set()
            self.extern_statics.add(name)

    def struct_fields_get(self, name: str):
        """What: Accessor for the struct_fields HashMap on a SIMPLE-`self`
        (TypeContext) receiver. Mirror of type_inference.ub::struct_fields_get.
        Why:  Same nested-field name-collision class as enum_variants_get
              above — `(field (field self type_ctx) struct_fields)` can
              mis-resolve in stage2-compiled code; the accessor keeps `.get`
              on a plain `self`. Behavior-preserving for canon (.py)."""
        return self.struct_fields.get(name)

    def enum_variants_get(self, name):
        """What: Accessor for the enum_variants HashMap on a SIMPLE-`self`
        (TypeContext) receiver. Mirror of type_inference.ub::enum_variants_get.
        Why:  In lower.ub, a NESTED-field receiver `self.type_ctx.enum_variants`
              mis-lowers in the self-compiled stage2 -- the name-based, Vec-
              preferring container dispatch cannot identify the owning struct for
              a nested field and resolves the `enum_variants` name to a colliding
              Vec field (BytecodeCrate/MicroopCrate), turning the HashMap `.get(key)`
              into a Vec `.get(index)`. Routing every enum_variants read through
              this accessor makes the `.get` happen on a plain `self` (TypeContext)
              base, which resolves unambiguously to the HashMap. This .py mirror is
              behavior-preserving (canon already dispatches by type)."""
        return self.enum_variants.get(name)

    def add_obligation(self, ty: Ty, trait_name: str,
                       span: Optional[Span] = None) -> None:
        """What: Record a trait obligation for deferred resolution."""
        self.obligations.append(TraitObligation(ty=ty, trait_name=trait_name, span=span))

    def record_error(self, msg: str, span: Optional[Span] = None,
                     hint: Optional[str] = None) -> Ty:
        """
        What: Record a type error and return the Error sentinel type.
        Why:  Inference continues past errors to collect as many diagnostics
              as possible in a single pass.
        """
        self.errors.append(TypeError(msg, span=span, hint=hint))
        return Ty.mk_error()


def _slice_ref_stride(ty: Ty) -> int:
    """
    What: R224 -- element byte stride of a `&[T]` slice parameter type: 1 when the
          element is a byte (u8/i8), else 8. Returns -1 when `ty` is NOT a `&[T]`
          slice reference. Behavioral lockstep with type_inference.ub's
          slice_ref_stride/slice_elem_stride (the .ub uses 0 as its record-time
          not-a-slice sentinel; the accessor's contract is -1, mirrored here).
    """
    if ty.tag == "Ref" and isinstance(ty.data, tuple):
        _region, inner, _mut = ty.data
        if inner.tag == "Slice":
            elem = inner.data
            if elem is not None:
                if elem.tag == "UInt" and elem.data == UIntTy.U8:
                    return 1
                if elem.tag == "Int" and elem.data == IntTy.I8:
                    return 1
            return 8
    return -1


# =============================================================================
# SECTION 3 -- Unification
# =============================================================================

def unify(t1: Ty, t2: Ty, ctx: TypeContext,
          span: Optional[Span] = None) -> Optional[TypeError]:
    """
    What: Unify two types, updating the substitution table in ctx.
    Why:  Hindley-Milner unification: if t1 and t2 can be made identical by
          substituting inference variables, do so. Otherwise report a mismatch.

    Returns:
        None on success, TypeError on failure.
    """
    a = ctx.resolve(t1)
    b = ctx.resolve(t2)

    # What: Identical types unify trivially.
    if a == b:
        return None

    # What: Error types unify with anything (error propagation).
    if a.is_error() or b.is_error():
        return None

    # What: Never type unifies with anything (it can be coerced).
    if a.is_never():
        return None
    if b.is_never():
        return None

    # What: Inference variable on left -- bind it.
    if a.tag == "Infer":
        # What: Occurs check -- t2 must not contain t1 (prevents infinite types).
        if _occurs_in(a.data, b, ctx):
            return TypeError(
                f"infinite type: {a} occurs in {b}",
                span=span,
                hint="break the cycle with an explicit type annotation",
            )
        ctx._subst[a.data] = b
        return None

    # What: Inference variable on right -- bind it.
    if b.tag == "Infer":
        if _occurs_in(b.data, a, ctx):
            return TypeError(
                f"infinite type: {b} occurs in {a}",
                span=span,
                hint="break the cycle with an explicit type annotation",
            )
        ctx._subst[b.data] = a
        return None

    # What: Structural unification for compound types.
    if a.tag == "Tuple" and b.tag == "Tuple":
        if len(a.data) != len(b.data):
            return TypeError(
                f"tuple length mismatch: expected {len(a.data)}, found {len(b.data)}",
                span=span,
            )
        for ta, tb in zip(a.data, b.data):
            err = unify(ta, tb, ctx, span)
            if err is not None:
                return err
        return None

    if a.tag == "Array" and b.tag == "Array":
        a_elem, a_count = a.data
        b_elem, b_count = b.data
        if a_count != b_count:
            return TypeError(
                f"array length mismatch: expected [{a_elem}; {a_count}], "
                f"found [{b_elem}; {b_count}]",
                span=span,
            )
        return unify(a_elem, b_elem, ctx, span)

    if a.tag == "Slice" and b.tag == "Slice":
        return unify(a.data, b.data, ctx, span)

    if a.tag == "Ref" and b.tag == "Ref":
        a_region, a_inner, a_mut = a.data
        b_region, b_inner, b_mut = b.data
        if a_mut != b_mut:
            return TypeError(
                f"reference mutability mismatch: expected {a_mut}, found {b_mut}",
                span=span,
            )
        return unify(a_inner, b_inner, ctx, span)

    if a.tag == "Path" and b.tag == "Path":
        a_name, a_args = a.data
        b_name, b_args = b.data
        if a_name != b_name:
            return TypeError(
                f"type mismatch: expected `{a_name}`, found `{b_name}`",
                span=span,
            )
        # What: Unify generic arguments.
        if len(a_args.args) == len(b_args.args):
            for ta, tb in zip(a_args.args, b_args.args):
                err = unify(ta, tb, ctx, span)
                if err is not None:
                    return err
        return None

    # What: Incompatible types.
    return TypeError(
        f"type mismatch: expected `{a}`, found `{b}`",
        span=span,
    )


def _occurs_in(var_id: int, ty: Ty, ctx: TypeContext) -> bool:
    """
    What: Occurs check -- does inference variable var_id appear anywhere in ty?
    Why:  Prevents infinite types like T = Vec<T>.
    """
    resolved = ctx.resolve(ty)
    if resolved.tag == "Infer":
        return resolved.data == var_id
    if resolved.tag == "Tuple" and resolved.data:
        return any(_occurs_in(var_id, t, ctx) for t in resolved.data)
    if resolved.tag == "Array" and resolved.data:
        elem, _ = resolved.data
        return _occurs_in(var_id, elem, ctx)
    if resolved.tag == "Slice":
        return _occurs_in(var_id, resolved.data, ctx)
    if resolved.tag == "Ref" and resolved.data:
        _, inner, _ = resolved.data
        return _occurs_in(var_id, inner, ctx)
    return False


# =============================================================================
# SECTION 4 -- AST Type to MIR Type Conversion
# =============================================================================

# What: Map from AST type path names to MIR primitive types.
# Why:  The AST represents i32, bool, etc. as Path types. We need to convert
#       them to concrete MIR Ty values.
_PRIMITIVE_TYPE_MAP: Dict[str, Ty] = {
    "i8": Ty.mk_int(IntTy.I8),
    "i16": Ty.mk_int(IntTy.I16),
    "i32": Ty.mk_int(IntTy.I32),
    "i64": Ty.mk_int(IntTy.I64),
    "i128": Ty.mk_int(IntTy.I128),
    "isize": Ty.mk_int(IntTy.ISIZE),
    "u8": Ty.mk_uint(UIntTy.U8),
    "u16": Ty.mk_uint(UIntTy.U16),
    "u32": Ty.mk_uint(UIntTy.U32),
    "u64": Ty.mk_uint(UIntTy.U64),
    "u128": Ty.mk_uint(UIntTy.U128),
    "usize": Ty.mk_uint(UIntTy.USIZE),
    "f32": Ty.mk_float(FloatTy.F32),
    "f64": Ty.mk_float(FloatTy.F64),
    "bool": Ty.mk_bool(),
    "char": Ty.mk_char(),
    "str": Ty.mk_str(),
    "String": Ty.mk_path("String"),
}


def ast_type_to_mir_ty(ast_ty: ast.Type, ctx: TypeContext) -> Ty:
    """
    What: Convert an AST Type node to a MIR Ty.
    Why:  Explicit type annotations in the AST need to be resolved to MIR types
          for unification with inferred types.
    """
    if ast_ty is None:
        return ctx.fresh_infer()

    tag = ast_ty.tag

    if tag == "Path":
        path = ast_ty.data
        if path and path.segments:
            name = path.segments[0].ident
            # What: Pass 2.24q70 -- multi-segment path resolution (e.g., ast::ItemFn).
            # Why:  When prior segments are module names, the type name is the LAST
            #       segment. Phase 0.5 registers structs by their declared name
            #       (e.g., `pub struct ItemFn` -> "ItemFn"), not the qualified path.
            #       Per Rust path resolution semantics, type-context paths use the
            #       final segment when prior segments are module qualifiers.
            #       Only applies to type paths, not constructor paths (Result::Ok).
            if len(path.segments) > 1:
                last_seg = path.segments[-1]
                last_name = last_seg.ident
                # What: Check if last segment is a known type (struct, primitive, or registered).
                if (last_name in _PRIMITIVE_TYPE_MAP
                        or last_name in ctx.type_registry
                        or last_name in getattr(ctx, 'struct_fields', {})):
                    name = last_name
                    # What: Handle generic args on the last segment.
                    if last_seg.generic_args:
                        args = [ast_type_to_mir_ty(a, ctx) for a in last_seg.generic_args]
                        return Ty.mk_path(name, GenericArgs(tuple(args)))
            # What: Check primitive types first.
            if name in _PRIMITIVE_TYPE_MAP:
                return _PRIMITIVE_TYPE_MAP[name]
            # What: Generic type with arguments -- check BEFORE type_registry.
            # Why:  Pass 2.24q60 -- type_registry stores bare Path("Vec") from
            #       register_struct. If we check type_registry first, `Vec<u8>`
            #       returns bare Path("Vec"), losing the GenericArgs. This causes
            #       _is_vec_u8_type() to fail, routing Vec<u8>::push through
            #       stride-8 codegen instead of byte-stride intrinsics. Result:
            #       8x memory bloat, corrupted output bytes at wrong offsets.
            #       Explicit generic args from the source annotation MUST be
            #       preserved -- they carry semantic information the registry lacks.
            if path.segments[0].generic_args:
                args = [ast_type_to_mir_ty(a, ctx) for a in path.segments[0].generic_args]
                return Ty.mk_path(name, GenericArgs(tuple(args)))
            # What: Check user-registered types (bare names only -- no generic args).
            if name in ctx.type_registry:
                return ctx.type_registry[name]
            return Ty.mk_path(name)
        return ctx.fresh_infer()

    if tag == "Ref":
        data = ast_ty.data
        inner = ast_type_to_mir_ty(data["ty"], ctx)
        mut = Mutability.MUT if data.get("is_mut") else Mutability.IMMUT
        region_name = data.get("lifetime") or "'_"
        return Ty.mk_ref(Region(region_name), inner, mut)

    # What: Raw pointer types (*u8, *const T, *mut T).
    # Why:  Maps to MIR RawPtr -- semantically a machine-word-sized address.
    #       Sized as usize for calling convention (SysV AMD64 integer class).
    if tag == "RawPtr":
        data = ast_ty.data
        inner = ast_type_to_mir_ty(data["ty"], ctx)
        mut = Mutability.MUT if data.get("is_mut") else Mutability.IMMUT
        return Ty.mk_raw_ptr(inner, mut)

    if tag == "Tuple":
        tys = [ast_type_to_mir_ty(t, ctx) for t in (ast_ty.data or [])]
        if not tys:
            return Ty.mk_unit()
        return Ty.mk_tuple(tys)

    if tag == "Array":
        data = ast_ty.data
        elem = ast_type_to_mir_ty(data["ty"], ctx)
        # What: Array size is an expression -- we treat it as a constant integer
        # for now. Full const-eval integration comes later.
        size = 0
        if data.get("size"):
            size_expr = data["size"]
            if isinstance(size_expr, ast.Expr) and size_expr.tag == "Lit":
                lit = size_expr.data
                if hasattr(lit, "value"):
                    size = lit.value if isinstance(lit.value, int) else 0
        return Ty.mk_array(elem, size)

    if tag == "Slice":
        inner = ast_type_to_mir_ty(ast_ty.data, ctx)
        return Ty.mk_slice(inner)

    if tag == "Fn":
        data = ast_ty.data
        params = [ast_type_to_mir_ty(p, ctx) for p in (data.get("params") or [])]
        ret = ast_type_to_mir_ty(data.get("ret"), ctx) if data.get("ret") else Ty.mk_unit()
        return Ty.mk_fn(FnSig(inputs=tuple(params), output=ret))

    if tag == "Infer":
        return ctx.fresh_infer()

    if tag == "Never":
        return Ty.mk_never()

    if tag == "TraitObj":
        path = ast_ty.data
        if path and path.segments:
            name = path.segments[0].ident
            return Ty.mk_path(f"dyn {name}")
        return ctx.fresh_infer()

    return ctx.fresh_infer()


# =============================================================================
# SECTION 5 -- Expression Inference
# =============================================================================

def infer_expr(expr: ast.Expr, ctx: TypeContext,
               expected_ty: Optional[Ty] = None) -> Tuple[Ty, Optional[TypeError]]:
    """
    What: Infer the type of an AST expression, optionally checking against
          an expected type.
    Why:  Bidirectional type checking: when an expected type is known (e.g.,
          from a let binding with type annotation), it flows downward and
          constrains inference variables.

    Returns:
        (inferred_ty, error_or_none)
    """
    if expr is None:
        return (Ty.mk_unit(), None)

    tag = expr.tag
    span = expr.span

    result_ty: Ty

    if tag == "Lit":
        result_ty = _infer_lit(expr.data, ctx, expected_ty)

    elif tag == "Path":
        result_ty = _infer_path(expr.data, ctx, span)

    elif tag == "Binary":
        result_ty = _infer_binary(expr.data, ctx, span)

    elif tag == "Unary":
        result_ty = _infer_unary(expr.data, ctx, span)

    elif tag == "Call":
        result_ty = _infer_call(expr.data, ctx, span)

    elif tag == "MethodCall":
        result_ty = _infer_method_call(expr.data, ctx, span)

    elif tag == "Field":
        result_ty = _infer_field(expr.data, ctx, span)

    elif tag == "Index":
        result_ty = _infer_index(expr.data, ctx, span)

    elif tag == "Tuple":
        elems = expr.data or []
        elem_tys = [infer_expr(e, ctx)[0] for e in elems]
        if not elem_tys:
            result_ty = Ty.mk_unit()
        else:
            result_ty = Ty.mk_tuple(elem_tys)

    elif tag == "Array":
        elems = expr.data or []
        if not elems:
            result_ty = Ty.mk_array(ctx.fresh_infer(), 0)
        else:
            first_ty = infer_expr(elems[0], ctx)[0]
            for e in elems[1:]:
                et, _ = infer_expr(e, ctx)
                unify(first_ty, et, ctx, span)
            result_ty = Ty.mk_array(first_ty, len(elems))

    elif tag == "Repeat":
        data = expr.data
        elem_ty = infer_expr(data["elem"], ctx)[0]
        count = 0
        count_expr = data["count"]
        if isinstance(count_expr, ast.Expr) and count_expr.tag == "Lit":
            lit = count_expr.data
            if hasattr(lit, "value") and isinstance(lit.value, int):
                count = lit.value
        result_ty = Ty.mk_array(elem_ty, count)

    elif tag == "Struct":
        result_ty = _infer_struct_expr(expr.data, ctx, span)

    elif tag == "Block":
        result_ty = _infer_block(expr.data, ctx, span)

    elif tag == "If":
        result_ty = _infer_if(expr.data, ctx, span)

    elif tag == "While" or tag == "For" or tag == "Loop":
        result_ty = _infer_loop(expr, ctx, span)

    elif tag == "Match":
        result_ty = _infer_match(expr.data, ctx, span)

    elif tag == "Break":
        data = expr.data
        if data and data.get("expr"):
            infer_expr(data["expr"], ctx)
        result_ty = Ty.mk_never()

    elif tag == "Continue":
        result_ty = Ty.mk_never()

    elif tag == "Return":
        data = expr.data
        if data and data.get("expr"):
            ret_ty, _ = infer_expr(data["expr"], ctx)
            if ctx.return_ty:
                unify(ret_ty, ctx.return_ty, ctx, span)
        result_ty = Ty.mk_never()

    elif tag == "Ref":
        data = expr.data
        inner_ty, _ = infer_expr(data["expr"], ctx)
        mut = Mutability.MUT if data.get("is_mut") else Mutability.IMMUT
        result_ty = Ty.mk_ref(Region(), inner_ty, mut)

    elif tag == "Deref":
        inner_ty, _ = infer_expr(expr.data, ctx)
        resolved = ctx.resolve(inner_ty)
        if resolved.tag == "Ref":
            _, inner, _ = resolved.data
            result_ty = inner
        else:
            result_ty = ctx.record_error(
                f"cannot dereference type `{resolved}`", span=span,
            )

    elif tag == "As":
        data = expr.data
        infer_expr(data["expr"], ctx)
        result_ty = ast_type_to_mir_ty(data["ty"], ctx)

    elif tag == "Closure":
        result_ty = _infer_closure(expr.data, ctx, span)

    elif tag == "Try":
        inner_ty, _ = infer_expr(expr.data, ctx)
        # What: Pass 2.24q70 -- ? operator extracts T from Result<T, E> or Option<T>.
        # Why:  Per rustc hir_typeck/src/expr.rs::check_expr_try, `expr?` on
        #       Result<T, E> early-returns Err(e) and yields T in the success path;
        #       on Option<T> yields T. Previously returned fresh_infer() even when
        #       the inner type was known, losing type propagation through ? chains.
        resolved = ctx.resolve(inner_ty)
        if resolved.tag == "Path" and resolved.data:
            name, generic_args = resolved.data
            if name in ("Result", "Option"):
                # What: Extract T (first type argument) from GenericArgs if present.
                if generic_args and generic_args.args:
                    result_ty = ctx.resolve(generic_args.args[0])
                else:
                    result_ty = ctx.fresh_infer()
            else:
                result_ty = ctx.record_error(
                    f"? operator requires Result or Option, found `{resolved}`",
                    span=span,
                )
        else:
            result_ty = ctx.fresh_infer()

    elif tag == "Await":
        inner_ty, _ = infer_expr(expr.data, ctx)
        # What: .await extracts the Output of a Future.
        result_ty = ctx.fresh_infer()

    elif tag == "Assign":
        data = expr.data
        lhs_ty, _ = infer_expr(data["lhs"], ctx)
        rhs_ty, _ = infer_expr(data["rhs"], ctx)
        unify(lhs_ty, rhs_ty, ctx, span)
        result_ty = Ty.mk_unit()

    elif tag == "AssignOp":
        data = expr.data
        lhs_ty, _ = infer_expr(data["lhs"], ctx)
        rhs_ty, _ = infer_expr(data["rhs"], ctx)
        unify(lhs_ty, rhs_ty, ctx, span)
        result_ty = Ty.mk_unit()

    elif tag == "Paren":
        result_ty, _ = infer_expr(expr.data, ctx)

    elif tag == "Range":
        data = expr.data
        if data.get("lo"):
            infer_expr(data["lo"], ctx)
        if data.get("hi"):
            infer_expr(data["hi"], ctx)
        result_ty = Ty.mk_path("Range")

    elif tag == "Let":
        data = expr.data
        init_ty, _ = infer_expr(data["expr"], ctx)
        # What: Pass 2.24q71 -- bind the pattern with the scrutinee type.
        # Why:  Per rustc check_expr_let (hir_typeck/src/expr.rs), `if let Some(x) = opt`
        #       must infer `x`'s type from the scrutinee type (here `opt: Option<T>` gives
        #       `x: T`). Without calling infer_pattern, bindings inside if-let patterns
        #       stay unresolved (fresh Infer or the full Option type), causing downstream
        #       field accesses to fail. This was the root cause of diagnostics.ub Class 2b
        #       error (accessing .line on Option<Span> instead of Span).
        #
        # NOTE: Disabled in q71 -- calling infer_pattern here may bind variables
        # in a scope that affects the then-branch compilation, causing runtime
        # regressions. Needs proper if-let lowering in lower.py first (q72 target).
        # if data.get("pat"):
        #     infer_pattern(data["pat"], init_ty, ctx)
        # What: let-if expression type is bool (the pattern match result).
        result_ty = Ty.mk_bool()

    elif tag == "AsyncBlock":
        data = expr.data
        infer_expr(data.get("body"), ctx) if data.get("body") else None
        result_ty = Ty.mk_path("Future")

    else:
        result_ty = ctx.fresh_infer()

    # What: Check against expected type if provided.
    if expected_ty is not None:
        err = unify(result_ty, expected_ty, ctx, span)
        if err is not None:
            ctx.errors.append(err)
            return (Ty.mk_error(), err)

    return (ctx.resolve(result_ty), None)


# =============================================================================
# SECTION 6 -- Expression Inference Helpers
# =============================================================================

def _infer_lit(lit: Any, ctx: TypeContext,
               expected_ty: Optional[Ty] = None) -> Ty:
    """What: Infer type of a literal expression."""
    if not hasattr(lit, "tag"):
        return ctx.fresh_infer()

    tag = lit.tag

    if tag == "Int":
        # What: Integer literals are polymorphic -- default to i32 unless
        # constrained by an explicit suffix or an expected type. A non-empty
        # suffix ("u8", "i64", ...) pins the type and takes precedence.
        suffix = getattr(lit, "suffix", "")
        if suffix:
            suf_ty = _PRIMITIVE_TYPE_MAP.get(suffix)
            if suf_ty is not None:
                return suf_ty
        if expected_ty and expected_ty.is_integer():
            return expected_ty
        return Ty.mk_int(IntTy.I32)

    if tag == "Float":
        if expected_ty and expected_ty.tag == "Float":
            return expected_ty
        return Ty.mk_float(FloatTy.F64)

    if tag == "String" or tag == "RawString":
        return Ty.mk_ref(Region.static_region(), Ty.mk_str(), Mutability.IMMUT)

    if tag == "Char":
        return Ty.mk_char()

    if tag == "Bool":
        return Ty.mk_bool()

    if tag == "Byte":
        return Ty.mk_uint(UIntTy.U8)

    if tag == "ByteString":
        return Ty.mk_ref(
            Region.static_region(),
            Ty.mk_slice(Ty.mk_uint(UIntTy.U8)),
            Mutability.IMMUT,
        )

    return ctx.fresh_infer()


def _infer_path(path: Any, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a path expression (variable lookup or type constructor)."""
    if path is None:
        return ctx.fresh_infer()

    if hasattr(path, "segments") and path.segments:
        name = path.segments[0].ident
        # What: Check local scope first.
        local_ty = ctx.lookup(name)
        if local_ty is not None:
            return local_ty
        # What: Check function registry (short name).
        if name in ctx.fn_registry:
            params, ret = ctx.fn_registry[name]
            return Ty.mk_fn(FnSig(inputs=tuple(params), output=ret))
        # What: Check fully-qualified path in fn_registry.
        # Why:  Pass 2.24q17 — multi-segment paths like std::mem::replace
        #       must be resolved by joining all segments. Without this,
        #       only segment[0] ("std") is checked, fn_registry misses,
        #       and the call return type stays Infer → downstream SIGSEGV.
        if len(path.segments) > 1:
            qualified = "::".join(seg.ident for seg in path.segments)
            if qualified in ctx.fn_registry:
                params, ret = ctx.fn_registry[qualified]
                return Ty.mk_fn(FnSig(inputs=tuple(params), output=ret))
            # Pass 2.24q101: strip module-alias prefix and retry.
            first_seg = path.segments[0].ident
            if first_seg in ctx.module_aliases:
                stripped = "::".join(seg.ident for seg in path.segments[1:])
                if stripped in ctx.fn_registry:
                    params, ret = ctx.fn_registry[stripped]
                    return Ty.mk_fn(FnSig(inputs=tuple(params), output=ret))
                if stripped in ctx.type_registry:
                    return ctx.type_registry[stripped]
                # Pass 2.24q105: when nothing matches, treat the module-prefixed path
                # as an opaque value (enum variant, constant, etc) rather than recording
                # an unresolved-name error. Downstream MIR lowering can still resolve
                # via the dispatch table or fall back to noop stubs.
                return ctx.fresh_infer()
        # What: Check type registry.
        if name in ctx.type_registry:
            return ctx.type_registry[name]
        # What: Check if it looks like a bool literal.
        if name in ("true", "false"):
            return Ty.mk_bool()
        if name in ("Some", "None", "Ok", "Err"):
            return ctx.fresh_infer()
        # What: Resolve macro-like builtins to their return types.
        if name == "vec":
            return Ty.mk_path("Vec")
        if name in ("format", "panic", "eprintln", "println"):
            return Ty.mk_path("String") if name == "format" else Ty.mk_unit()
        # Pass 2.24q102: write!/writeln! desugar — both return Result<(), fmt::Error>.
        # Display/Debug impls call write! into a formatter; for now treat the result as
        # unit (the stub formatter is a noop) so type checking succeeds.
        if name in ("write", "writeln", "print", "assert", "assert_eq", "assert_ne",
                    "debug_assert", "debug_assert_eq", "debug_assert_ne",
                    "todo", "unimplemented", "unreachable", "dbg",
                    "matches", "concat", "stringify", "include_str", "env"):
            return Ty.mk_unit() if name != "matches" else Ty.mk_bool()
        # Pass 2.24q105: const_values lookup fallback. PREC_ASSIGN etc. live in
        # const_values (registered cross-file) but never reach type_registry.
        if name in ctx.const_values:
            val = ctx.const_values[name]
            if isinstance(val, bool):
                return Ty.mk_bool()
            if isinstance(val, int):
                return Ty.mk_int(IntTy.I32)
            if isinstance(val, float):
                return Ty.mk_path("f64")
            # Pass 2.24q(const-array): an array-literal const stores its AST value
            # expr (not a scalar). Re-infer that expr so a const `[T; N]` reports
            # Ty::Array(T, N) with a CONCRETE element type instead of a bare Infer.
            # Without this, `for x in CONST` fails _detect_array_iter_source (the
            # type resolves to Infer, not Array), the loop falls through to the noop
            # Iterator::next stub and OOBs; _resolve_array_elem_type also stays Infer
            # so the element read refuses. Guard to Array so no other const-value
            # shape changes behavior. Lockstep with type_inference.ub::infer_path.
            if isinstance(val, ast.Expr) and val.tag == "Array":
                return infer_expr(val, ctx)[0]
            return ctx.fresh_infer()
        # Pass 2.24q105: primitive type name fallback so `i128::MAX` etc. work.
        if name in ("i8", "i16", "i32", "i64", "i128", "isize",
                    "u8", "u16", "u32", "u64", "u128", "usize",
                    "f32", "f64", "char", "str"):
            return Ty.mk_path(name)
        # Pass 2.24q106: implicit extern symbols (`__ubeloer_*`) are resolved by the
        # linker, not declared as items. Treat as opaque fn returning usize so type
        # inference doesn't flag them as unresolved.
        if name.startswith("__ubeloer_"):
            return ctx.fresh_infer()
        # Pass 2.24q106: `_` reaching this path means a Wildcard-shaped Ident binding
        # that's referenced as a value. Per rustc this is invalid in expression
        # position but we'd rather treat as opaque than error during bootstrap.
        if name == "_":
            return ctx.fresh_infer()
        return ctx.record_error(f"unresolved name: `{name}`", span=span)

    return ctx.fresh_infer()


_INFER_OVERLOAD_METHODS = {
    "Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div", "Rem": "rem",
    "BitAnd": "bitand", "BitOr": "bitor", "BitXor": "bitxor",
    "Shl": "shl", "Shr": "shr",
}


def _infer_binary(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a binary operation."""
    lhs_ty, _ = infer_expr(data["lhs"], ctx)
    rhs_ty, _ = infer_expr(data["rhs"], ctx)
    op = data["op"]

    op_tag = op.tag if hasattr(op, "tag") else str(op)

    # What: Comparison operators always produce bool.
    if op_tag in ("Eq", "Ne", "Lt", "Gt", "Le", "Ge"):
        unify(lhs_ty, rhs_ty, ctx, span)
        return Ty.mk_bool()

    # What: Logical operators require bool operands and produce bool.
    if op_tag in ("And", "Or"):
        unify(lhs_ty, Ty.mk_bool(), ctx, span)
        unify(rhs_ty, Ty.mk_bool(), ctx, span)
        return Ty.mk_bool()

    # What: Arithmetic operators -- operands must match, result is the same type.
    if op_tag in ("Add", "Sub", "Mul", "Div", "Rem",
                  "BitAnd", "BitOr", "BitXor", "Shl", "Shr"):
        # B9-phase1 chained-op typing: if the LHS is a user struct/enum with a
        # registered operator method (e.g. P::add), the op's RESULT type is that
        # method's return type -- mirroring _infer_method_call. Without this,
        # `let c = a+b` types c as an unresolved var, so a later `c+c` cannot
        # resolve c's type and the overload gate in lower.py misses. The
        # fn_registry lookup is the gate: no impl -> unchanged (primitive result
        # type). Lockstep with type_inference.ub::infer_binary.
        resolved_lhs = ctx.resolve(lhs_ty)
        if resolved_lhs.tag == "Path":
            tn = (resolved_lhs.data[0]
                  if isinstance(resolved_lhs.data, tuple) else resolved_lhs.data)
            m = _INFER_OVERLOAD_METHODS.get(op_tag)
            if isinstance(tn, str) and tn and m and ctx.is_known_fn(f"{tn}::{m}"):
                # Homogeneous operator (Output = Self): result type is the LHS type.
                return resolved_lhs
        unify(lhs_ty, rhs_ty, ctx, span)
        return ctx.resolve(lhs_ty)

    # What: Assignment operators produce unit.
    if "Assign" in op_tag:
        unify(lhs_ty, rhs_ty, ctx, span)
        return Ty.mk_unit()

    # What: Range operators.
    if op_tag in ("Range", "RangeInclusive"):
        return Ty.mk_path("Range")

    # What: As cast -- handled by Expr::As, not here.
    if op_tag == "As":
        return ctx.fresh_infer()

    return ctx.resolve(lhs_ty)


def _infer_unary(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a unary operation."""
    inner_ty, _ = infer_expr(data["expr"], ctx)
    op = data["op"]
    op_tag = op.tag if hasattr(op, "tag") else str(op)

    if op_tag == "Not":
        resolved = ctx.resolve(inner_ty)
        if resolved == Ty.mk_bool():
            return Ty.mk_bool()
        return resolved  # What: Bitwise not returns same type.

    if op_tag == "Neg":
        return ctx.resolve(inner_ty)

    if op_tag == "Deref":
        resolved = ctx.resolve(inner_ty)
        if resolved.tag == "Ref":
            _, target, _ = resolved.data
            return target
        return ctx.record_error(f"cannot dereference `{resolved}`", span=span)

    if op_tag == "Ref":
        return Ty.mk_ref(Region(), inner_ty, Mutability.IMMUT)

    if op_tag == "RefMut":
        return Ty.mk_ref(Region(), inner_ty, Mutability.MUT)

    return inner_ty


def _qualify_call_path(data: dict) -> Optional[str]:
    """
    What: Extract the fully-qualified name from a Call's func expression.
    Why:  Multi-segment paths (std::mem::replace) need to be joined so we can
          match them against intrinsic tables and the fn_registry.
    """
    func_expr = data.get("func")
    if func_expr is None:
        return None
    # What: The func expression is typically a Path node wrapping a path object.
    path = func_expr.data if hasattr(func_expr, "data") else None
    if path is None:
        return None
    if hasattr(path, "segments") and path.segments and len(path.segments) > 1:
        return "::".join(seg.ident for seg in path.segments)
    return None


# What: Generic stdlib intrinsics that cannot be statically registered
#       because they are parametric over T.
# Why:  Pass 2.24q17 — std::mem::replace, swap, take each need fresh
#       inference variables per call-site.  Without this, the return type
#       stays Infer and downstream consumers (e.g., _detect_vec_iter_source,
#       for-loop lowering) fail, cascading to SIGSEGV.
# Format: qualified_name -> handler(ctx, arg_tys, span) -> Ty
_GENERIC_INTRINSICS: Dict[str, str] = {
    # What: fn replace<T>(dest: &mut T, src: T) -> T
    "std::mem::replace": "replace",
    # What: fn swap<T>(x: &mut T, y: &mut T)
    "std::mem::swap": "swap",
    # What: q137 -- 24-byte Vec swap for lower_fn_body field transfer.
    "std::mem::swap_vec": "swap",
    # What: fn take<T: Default>(dest: &mut T) -> T
    "std::mem::take": "take",
    # What: fn drop<T>(value: T)
    "std::mem::drop": "drop",
}


def _resolve_generic_intrinsic(
    intrinsic: str, ctx: "TypeContext", arg_tys: list, span: Optional[Span]
) -> Optional[Ty]:
    """
    What: Resolve a known generic stdlib intrinsic to its return type.
    Why:  These are parametric (fn<T>...) so we mint fresh inference vars
          per call-site and unify with actual arguments for type propagation.
    """
    if intrinsic == "replace":
        # What: fn replace<T>(dest: &mut T, src: T) -> T
        t = ctx.fresh_infer()
        if len(arg_tys) >= 1:
            # What: First arg is &mut T — unify T with the referent.
            ref_ty = ctx.resolve(arg_tys[0])
            if ref_ty.tag == "Ref" and ref_ty.data:
                _, inner, _ = ref_ty.data
                unify(t, ctx.resolve(inner), ctx, span)
            else:
                unify(Ty.mk_ref(Region(), t, Mutability.MUT), ref_ty, ctx, span)
        if len(arg_tys) >= 2:
            # What: Second arg is T — unify directly.
            unify(t, arg_tys[1], ctx, span)
        return ctx.resolve(t)

    if intrinsic == "take":
        # What: fn take<T: Default>(dest: &mut T) -> T
        t = ctx.fresh_infer()
        if len(arg_tys) >= 1:
            ref_ty = ctx.resolve(arg_tys[0])
            if ref_ty.tag == "Ref" and ref_ty.data:
                _, inner, _ = ref_ty.data
                unify(t, ctx.resolve(inner), ctx, span)
            else:
                unify(Ty.mk_ref(Region(), t, Mutability.MUT), ref_ty, ctx, span)
        return ctx.resolve(t)

    if intrinsic == "swap":
        # What: fn swap<T>(x: &mut T, y: &mut T) -> ()
        return Ty.mk_unit()

    if intrinsic == "drop":
        # What: fn drop<T>(value: T) -> ()
        return Ty.mk_unit()

    return None


def _infer_call(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a function call."""
    # What: Check for generic stdlib intrinsics before general inference.
    # Why:  Pass 2.24q17 — intrinsics like std::mem::replace are parametric;
    #       they need fresh inference vars per call-site.  Must resolve before
    #       the general path so _infer_path's unresolved-name error doesn't
    #       mask them.
    qualified = _qualify_call_path(data)
    if qualified and qualified in _GENERIC_INTRINSICS:
        # What: Infer argument types (side-effect: binds sub-expressions).
        arg_tys = [infer_expr(a, ctx)[0] for a in (data.get("args") or [])]
        intrinsic_key = _GENERIC_INTRINSICS[qualified]
        result = _resolve_generic_intrinsic(intrinsic_key, ctx, arg_tys, span)
        if result is not None:
            return result

    # What: b12 -- `format!(...)` is a macro-like builtin whose result is a String,
    #       NOT a callable. _infer_path returns String for the bare name, but at a
    #       CALL site _infer_call would treat that String as the (non-Fn) callee type
    #       and fall through to a fresh Infer var -- leaving `let s = format!(..)`
    #       untyped so `s.len()` misresolves to the noop bare `len`. Resolve the
    #       call's result type HERE (args still inferred for their side effects).
    #       `_qualify_call_path` only names MULTI-segment paths, so read the single
    #       segment directly.
    _f_func = data.get("func")
    _f_path = _f_func.data if (_f_func is not None and hasattr(_f_func, "data")) else None
    if (_f_path is not None and hasattr(_f_path, "segments")
            and _f_path.segments and len(_f_path.segments) == 1
            and _f_path.segments[0].ident == "format"):
        for _fa in (data.get("args") or []):
            infer_expr(_fa, ctx)
        return Ty.mk_path("String")

    func_ty, _ = infer_expr(data["func"], ctx)
    arg_tys = [infer_expr(a, ctx)[0] for a in (data.get("args") or [])]

    resolved = ctx.resolve(func_ty)

    if resolved.tag == "Fn" and isinstance(resolved.data, FnSig):
        sig = resolved.data
        # What: Check argument count.
        if len(arg_tys) != len(sig.inputs):
            return ctx.record_error(
                f"expected {len(sig.inputs)} arguments, found {len(arg_tys)}",
                span=span,
            )
        # What: Unify argument types.
        for arg_ty, param_ty in zip(arg_tys, sig.inputs):
            unify(arg_ty, param_ty, ctx, span)
        return sig.output or Ty.mk_unit()

    # What: Path types that are constructors (e.g., Some, Ok).
    if resolved.tag == "Path" and resolved.data:
        name, _ = resolved.data
        if name in ("Some", "Ok", "Err"):
            return Ty.mk_path(
                "Option" if name == "Some" else "Result",
                GenericArgs(tuple(arg_tys)) if arg_tys else GenericArgs(),
            )

    # What: String constructors infer to String.
    # Why:  L1 string-literal output -- `let mut value = String::new()` (the lexer's
    #       literal accumulator) otherwise binds `value` to a fresh Infer var, so the
    #       receiver type of `value.push(c)` resolves to Infer and the String::push
    #       dispatch (mir/lower.py) never fires -- push falls through to the Vec
    #       stride-8 __ubeloer_vec_push, corrupting the String header. Registering the
    #       constructor return type as String lets push/push_str/is_empty/as_bytes
    #       dispatch type-aware. String::new/with_capacity/from -> String.
    if qualified in ("String::new", "String::with_capacity", "String::from"):
        return Ty.mk_path("String")

    # What: A5 -- Vec/HashMap constructors infer to their container Path type.
    # Why:  `let mut v = Vec::new()` (bare inference) otherwise falls through to a
    #       fresh Infer var, so v.push(N) never pins the LET-local's type to "Vec"
    #       and detect_vec_iter_source's local_path_type_name read "" -> `for x in v`
    #       fell to the Iterator::next noop -> SIGSEGV. Mirror the String-ctor case
    #       so bare-inferred containers type correctly.
    if qualified in ("Vec::new", "Vec::with_capacity", "Vec::from"):
        return Ty.mk_path("Vec")
    if qualified in ("HashMap::new", "HashMap::with_capacity"):
        return Ty.mk_path("HashMap")

    # What: A11 -- Box::new / Rc::new / Arc::new infer to Box<Inner>.
    # Why:  Box::new is MOM-identity, but an UNTYPED `let b = Box::new(P{..})` otherwise
    #       binds `b` to a fresh Infer var (infer_path("Box::new") -> Ty.Path("Box") ->
    #       not a Some/Ok/Err ctor), so lower_method_call's receiver type for
    #       `b.method()` is empty -> bare method -> noop stub -> 0. Typing the ctor
    #       Box<Inner> lets the Box-peel route the call to the inner struct's impl.
    #       Mirrors the String/Vec/HashMap ctor cases.
    if qualified in ("Box::new", "Rc::new", "Arc::new"):
        inner = arg_tys[0] if arg_tys else ctx.fresh_infer()
        return Ty.mk_path("Box", GenericArgs((inner,)))

    # What: Resolve `Self::assoc_fn()` associated-function return types via fn_registry,
    #       gated to String/str returns only.
    # Why:  A `Self::m()` call resolves its callee (infer_path) to the concrete Self PATH
    #       type -- type_registry["Self"] shadows the fn lookup -- NOT a Fn sig, so
    #       _infer_call falls through to fresh_infer() and a `let s = Self::name_of_ty(t)`
    #       binding is left UNTYPED. `s.len()` / `s.is_empty()` then route to the bare
    #       __ubeloer_dual_len, which GUESSES String-vs-Vec from data bytes and reports
    #       len 0 for a String whose content is <=3 chars (byte[7]==0 -> misread as the Vec
    #       {data@0,len@8,cap@16} layout, len read from offset 8 = garbage). Typing the
    #       binding with the DECLARED String return type lets the existing type-aware
    #       String::len / String::is_empty redirect (lower.py:3261/3268) fire, reading the
    #       u32 len at offset 0 correctly. This is the fcall-return-String receiver case of
    #       that redirect. `Type::m()` (non-Self) already resolves via the Fn-sig arm above;
    #       only the Self:: form hits the type_registry shadow. Gated to String/str so no
    #       non-String associated call is retyped -- canon's own Vec::len / eqne / clone /
    #       format dispatch is unchanged, keeping corpus output byte-identical (parity-safe).
    _sf = data.get("func")
    _sp = _sf.data if (_sf is not None and hasattr(_sf, "data")) else None
    if (_sp is not None and hasattr(_sp, "segments") and _sp.segments
            and len(_sp.segments) >= 2 and _sp.segments[0].ident == "Self"):
        _self_ty = ctx.type_registry.get("Self")
        if (_self_ty is not None and _self_ty.tag == "Path"
                and isinstance(_self_ty.data, tuple) and _self_ty.data):
            _assoc_qual = "::".join(
                [_self_ty.data[0]] + [s.ident for s in _sp.segments[1:]])
            if _assoc_qual in ctx.fn_registry:
                _, _assoc_ret = ctx.fn_registry[_assoc_qual]
                _assoc_res = ctx.resolve(_assoc_ret)
                if _assoc_res.tag == "Str" or (
                        _assoc_res.tag == "Path"
                        and isinstance(_assoc_res.data, tuple)
                        and _assoc_res.data and _assoc_res.data[0] == "String"):
                    return _assoc_res

    # What: If we can't resolve the function type, return a fresh inference var.
    return ctx.fresh_infer()


def _substitute_generic_params(ret_ty: Ty, recv_ty: Ty, ctx: TypeContext) -> Ty:
    """
    What: Substitute generic type parameters in a method return type with
          concrete types from the receiver's generic arguments.
    Why:  Pass 2.24q73 -- per rustc hir_typeck/src/method/confirm.rs::confirm(),
          when a method is called on a concrete generic instantiation (e.g.,
          Option<Place>::unwrap()), the method's return type (T) must be
          instantiated with the receiver's generic argument (Place). Without
          this, fn_registry returns the literal generic parameter name (T, U, K,
          V, etc.) as a Path type, which is not a known struct/enum and causes
          downstream field accesses to fail with q68 errors.
    """
    # What: Extract receiver's generic args.
    recv_resolved = ctx.resolve(recv_ty)
    # What: Strip Ref wrapper for &Option<T>, &Vec<T> etc.
    if recv_resolved.tag == "Ref" and recv_resolved.data:
        _, recv_resolved, _ = recv_resolved.data
        recv_resolved = ctx.resolve(recv_resolved)
    if recv_resolved.tag != "Path" or not isinstance(recv_resolved.data, tuple):
        return ret_ty
    recv_name, recv_generics = recv_resolved.data
    if not recv_generics or not hasattr(recv_generics, 'args') or not recv_generics.args:
        return ret_ty

    subst = _build_generic_subst(recv_name, recv_generics)
    if not subst:
        return ret_ty

    return _apply_type_subst(ret_ty, subst, ctx)


def _apply_type_subst(ty: Ty, subst: dict, ctx: TypeContext) -> Ty:
    """
    What: Recursively apply a generic parameter substitution to a type.
    Why:  Pass 2.24q73 -- generic method return types contain parameter
          names (T, E, K, V) that must be replaced with concrete types.
          Handles nested types: Vec<T> -> Vec<Place>, &T -> &Place,
          (K, V) -> (String, usize), Option<T> -> Option<Place>, etc.
    """
    if ty.tag == "Path" and isinstance(ty.data, tuple):
        name, generics = ty.data
        # What: Check if this path is a generic parameter that should be substituted.
        if name in subst and (not generics or not hasattr(generics, 'args') or not generics.args):
            return subst[name]
        # What: Recursively substitute generic args.
        if generics and hasattr(generics, 'args') and generics.args:
            new_args = tuple(_apply_type_subst(a, subst, ctx) for a in generics.args)
            if new_args != generics.args:
                return Ty.mk_path(name, GenericArgs(new_args))
        return ty
    if ty.tag == "Ref" and ty.data:
        region, inner, mut = ty.data
        new_inner = _apply_type_subst(inner, subst, ctx)
        if new_inner is not inner:
            return Ty.mk_ref(region, new_inner, mut)
        return ty
    if ty.tag == "Tuple" and ty.data:
        new_elems = tuple(_apply_type_subst(t, subst, ctx) for t in ty.data)
        if new_elems != ty.data:
            return Ty("Tuple", new_elems)
        return ty
    if ty.tag == "Array" and ty.data:
        elem, count = ty.data
        new_elem = _apply_type_subst(elem, subst, ctx)
        if new_elem is not elem:
            return Ty.mk_array(new_elem, count)
        return ty
    if ty.tag == "Slice":
        new_inner = _apply_type_subst(ty.data, subst, ctx)
        if new_inner is not ty.data:
            return Ty.mk_slice(new_inner)
        return ty
    return ty


def _infer_method_call(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a method call on a receiver."""
    recv_ty, _ = infer_expr(data["receiver"], ctx)
    _ = [infer_expr(a, ctx)[0] for a in (data.get("args") or [])]
    method = data.get("method", "")

    resolved = ctx.resolve(recv_ty)

    # What: Known method types for common receiver types.
    # Why:  Pass 2.24q73 -- also unwrap Ref for &Vec<T>, &String etc. so that
    #       method type resolution works for reference receivers (auto-deref).
    #       Per Rust, method calls auto-deref the receiver.
    _resolved_for_methods = resolved
    if _resolved_for_methods.tag == "Ref" and _resolved_for_methods.data:
        _resolved_for_methods = ctx.resolve(_resolved_for_methods.data[1])
    if _resolved_for_methods.tag == "Path" and _resolved_for_methods.data:
        name, generic_args_recv = _resolved_for_methods.data
        # What: Vec methods.
        if name == "Vec":
            if method in ("push", "pop", "len", "is_empty", "clear",
                          "insert", "remove", "iter", "iter_mut",
                          "last", "last_mut", "first", "first_mut",
                          "get", "get_mut"):
                if method == "len" or method == "is_empty":
                    return Ty.mk_uint(UIntTy.USIZE) if method == "len" else Ty.mk_bool()
                if method in ("push", "clear", "insert", "remove"):
                    return Ty.mk_unit()
                if method == "pop":
                    # What: Pass 2.24q73 -- pop() returns Option<T> with concrete T.
                    _elem_ty = (generic_args_recv.args[0]
                                if generic_args_recv and hasattr(generic_args_recv, 'args')
                                and generic_args_recv.args else ctx.fresh_infer())
                    return Ty.mk_path("Option", GenericArgs((_elem_ty,)))
                # What: Pass 2.24q73 -- last/first/get methods return Option<&T> or Option<&mut T>.
                # Why:  Per rustc std::vec::Vec, last() -> Option<&T>, last_mut() -> Option<&mut T>,
                #       first() -> Option<&T>, first_mut() -> Option<&mut T>, get(i) -> Option<&T>,
                #       get_mut(i) -> Option<&mut T>. Without concrete return types, unwrap()
                #       chains produce Ty::Path('T') causing q68 field-access failures.
                if method in ("last", "first", "get"):
                    _elem_ty = (generic_args_recv.args[0]
                                if generic_args_recv and hasattr(generic_args_recv, 'args')
                                and generic_args_recv.args else ctx.fresh_infer())
                    _ref_ty = Ty.mk_ref(Region(), _elem_ty, Mutability.IMMUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
                if method in ("last_mut", "first_mut", "get_mut"):
                    _elem_ty = (generic_args_recv.args[0]
                                if generic_args_recv and hasattr(generic_args_recv, 'args')
                                and generic_args_recv.args else ctx.fresh_infer())
                    _ref_ty = Ty.mk_ref(Region(), _elem_ty, Mutability.MUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
        # What: HashMap methods.
        # Why:  Pass 2.24q125 -- without HashMap method return types, calls like
        #       user_to_final.get(&key) on HashMap<K,V> resolve to Infer instead of
        #       Option<&V>. Downstream, *map.get(&k).unwrap_or(&0) infers as UInt
        #       instead of Ref, so _lower_deref skips the LOAD and the raw pointer
        #       is used as an array index, causing SIGSEGV in fixup_symtab_for_exec.
        if name == "HashMap":
            if method in ("get", "get_mut", "contains_key", "len",
                          "is_empty", "insert", "remove",
                          "keys", "values", "iter"):
                # What: Extract K = args[0], V = args[1] from HashMap<K, V>.
                _key_ty = (generic_args_recv.args[0]
                           if generic_args_recv and hasattr(generic_args_recv, 'args')
                           and len(generic_args_recv.args) >= 1 else ctx.fresh_infer())
                _val_ty = (generic_args_recv.args[1]
                           if generic_args_recv and hasattr(generic_args_recv, 'args')
                           and len(generic_args_recv.args) >= 2 else ctx.fresh_infer())
                if method == "len":
                    return Ty.mk_uint(UIntTy.USIZE)
                if method in ("is_empty", "contains_key"):
                    return Ty.mk_bool()
                if method == "get":
                    # What: get(&K) -> Option<&V>.
                    _ref_ty = Ty.mk_ref(Region(), _val_ty, Mutability.IMMUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
                if method == "get_mut":
                    # What: get_mut(&K) -> Option<&mut V>.
                    _ref_ty = Ty.mk_ref(Region(), _val_ty, Mutability.MUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
                if method == "insert":
                    # What: insert(K, V) -> Option<V> (returns old value if key existed).
                    return Ty.mk_path("Option", GenericArgs((_val_ty,)))
                if method == "remove":
                    # What: remove(&K) -> Option<V>.
                    return Ty.mk_path("Option", GenericArgs((_val_ty,)))
                if method == "keys":
                    # What: keys() -> iterator over &K; approximate as Vec<&K>.
                    _ref_key = Ty.mk_ref(Region(), _key_ty, Mutability.IMMUT)
                    return Ty.mk_path("Vec", GenericArgs((_ref_key,)))
                if method == "values":
                    # What: values() -> iterator over &V; approximate as Vec<&V>.
                    _ref_val = Ty.mk_ref(Region(), _val_ty, Mutability.IMMUT)
                    return Ty.mk_path("Vec", GenericArgs((_ref_val,)))
                if method == "iter":
                    # What: iter() -> iterator over (&K, &V); approximate as Vec<(&K, &V)>.
                    _ref_key = Ty.mk_ref(Region(), _key_ty, Mutability.IMMUT)
                    _ref_val = Ty.mk_ref(Region(), _val_ty, Mutability.IMMUT)
                    _pair = Ty.mk_tuple((_ref_key, _ref_val))
                    return Ty.mk_path("Vec", GenericArgs((_pair,)))
        # What: Option methods.
        # Why:  Pass 2.24q125 -- without Option method return types, chained calls
        #       like *map.get(&k).unwrap_or(&0) resolve unwrap_or's return to Infer
        #       instead of the concrete inner T (here &usize, a Ref). _lower_deref
        #       then skips the LOAD for the leading *, and the raw pointer is used as
        #       an array index, causing SIGSEGV in fixup_symtab_for_exec. Structural
        #       fix: teach type inference the return types of Option<T> methods so
        #       downstream lowering sees the correct Ref type and emits the deref.
        if name == "Option":
            if method in ("unwrap", "unwrap_or", "unwrap_or_default",
                          "unwrap_or_else", "expect",
                          "is_some", "is_none",
                          "as_ref", "as_mut",
                          "take", "clone", "map"):
                # What: Extract T from Option<T> = args[0].
                _inner_ty = (generic_args_recv.args[0]
                             if generic_args_recv and hasattr(generic_args_recv, 'args')
                             and generic_args_recv.args else ctx.fresh_infer())
                # What: unwrap / unwrap_or / unwrap_or_default / unwrap_or_else / expect -> T.
                # Why:  These consume the Option and return the inner value. Critical for
                #       deref correctness: if T is &usize, result must be Ref so
                #       _lower_deref emits the LOAD.
                if method in ("unwrap", "unwrap_or", "unwrap_or_default",
                              "unwrap_or_else", "expect"):
                    return _inner_ty
                # What: is_some / is_none -> bool.
                if method in ("is_some", "is_none"):
                    return Ty.mk_bool()
                # What: as_ref() -> Option<&T>.
                if method == "as_ref":
                    _ref_ty = Ty.mk_ref(Region(), _inner_ty, Mutability.IMMUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
                # What: as_mut() -> Option<&mut T>.
                if method == "as_mut":
                    _ref_ty = Ty.mk_ref(Region(), _inner_ty, Mutability.MUT)
                    return Ty.mk_path("Option", GenericArgs((_ref_ty,)))
                # What: take() / clone() -> Option<T>.
                if method in ("take", "clone"):
                    return Ty.mk_path("Option", GenericArgs((_inner_ty,)))
                # What: map() -> Option<Infer> (closure return type unknown here).
                if method == "map":
                    return Ty.mk_path("Option", GenericArgs((ctx.fresh_infer(),)))
        # What: Result methods. Mirrors the Option arm, keyed off Result<T, E>:
        #       ok = args[0], err = args[1]. 2026-09-27: previously unwrap() on a
        #       Result receiver fell through with NO arm result, leaving the
        #       method-call chain with an unconstrained infer var — the receiver's
        #       type name never propagated, collapsing the outer method call to a
        #       bare-name symbol lookup (the `File::open(..).unwrap().read_to_string()`
        #       June-vs-Sept regression).
        if name == "Result":
            _ok_ty = (generic_args_recv.args[0]
                      if generic_args_recv and hasattr(generic_args_recv, 'args')
                      and len(generic_args_recv.args) >= 1 else ctx.fresh_infer())
            _err_ty = (generic_args_recv.args[1]
                       if generic_args_recv and hasattr(generic_args_recv, 'args')
                       and len(generic_args_recv.args) >= 2 else ctx.fresh_infer())
            if method in ("unwrap", "expect"):
                return _ok_ty
            if method in ("unwrap_or", "unwrap_or_default", "unwrap_or_else"):
                return _ok_ty
            if method == "unwrap_err":
                return _err_ty
            if method in ("is_ok", "is_err"):
                return Ty.mk_bool()
            if method == "ok":
                return Ty.mk_path("Option", GenericArgs((_ok_ty,)))
            if method == "err":
                return Ty.mk_path("Option", GenericArgs((_err_ty,)))
            # map/and_then/map_err/or_else are closure-driven; leave them to infer
        # What: String methods.
        if name == "String":
            if method in ("len", "is_empty", "push_str", "as_str", "as_bytes",
                          "contains", "starts_with", "ends_with"):
                if method == "len":
                    return Ty.mk_uint(UIntTy.USIZE)
                if method in ("is_empty", "contains", "starts_with", "ends_with"):
                    return Ty.mk_bool()
                if method == "push_str":
                    return Ty.mk_unit()
                if method == "as_str":
                    return Ty.mk_ref(Region(), Ty.mk_str(), Mutability.IMMUT)
                if method == "as_bytes":
                    return Ty.mk_slice(Ty.mk_uint(UIntTy.U8))

    # What: &str / str methods.
    # Why: Pass 2.24q8 fix — without these, as_bytes() returns unresolved type,
    #      making _is_byte_type return False, which causes Vec[i] indexing on
    #      &[u8] to use elem_size=8 (qword load) instead of elem_size=1 (byte load).
    #      Compiled lexer's peek() then reads multi-byte garbage.
    if resolved.tag == "Str" or (resolved.tag == "Ref" and resolved.data
            and ctx.resolve(resolved.data[1]).tag == "Str"):
        if method == "as_bytes":
            return Ty.mk_slice(Ty.mk_uint(UIntTy.U8))
        if method == "len":
            return Ty.mk_uint(UIntTy.USIZE)
        if method == "is_empty":
            return Ty.mk_bool()
        if method == "chars":
            return Ty.mk_slice(Ty.mk_char())

    # What: Pass 2.24q62 -- to_le_bytes() on integer/float primitives returns [u8; N].
    # Why:  Without this, to_le_bytes() returns fresh_infer() which prevents the
    #       extend_from_slice -> extend_from_array routing (q61 fix). The intrinsic
    #       __ubeloer_vec_extend_bytes expects a fat pointer (data, len) but gets a
    #       stride-8 array pointer, causing a silent noop when the first element value
    #       is < 0x1000 (fails the pointer validation guard). By declaring the return
    #       type as [u8; N], the q62-generalized detection in _lower_method_call can
    #       route the call to extend_from_array instead.
    _TO_LE_BYTES_SIZES = {
        "u8": 1, "i8": 1,
        "u16": 2, "i16": 2,
        "u32": 4, "i32": 4,
        "u64": 8, "i64": 8,
        "usize": 8, "isize": 8,
        "f32": 4, "f64": 8,
    }
    if method == "to_le_bytes":
        _prim_name = None
        if resolved.tag == "Path" and resolved.data:
            _prim_name = resolved.data[0]
        elif resolved.tag == "Ref" and resolved.data:
            _inner = ctx.resolve(resolved.data[1])
            if _inner.tag == "Path" and _inner.data:
                _prim_name = _inner.data[0]
        elif resolved.tag == "UInt":
            _prim_name = {UIntTy.U8: "u8", UIntTy.U16: "u16", UIntTy.U32: "u32",
                          UIntTy.U64: "u64", UIntTy.U128: "u64", UIntTy.USIZE: "usize"}.get(resolved.data)
        elif resolved.tag == "Int":
            _prim_name = {IntTy.I8: "i8", IntTy.I16: "i16", IntTy.I32: "i32",
                          IntTy.I64: "i64", IntTy.I128: "i64", IntTy.ISIZE: "isize"}.get(resolved.data)
        if _prim_name and _prim_name in _TO_LE_BYTES_SIZES:
            return Ty.mk_array(Ty.mk_uint(UIntTy.U8), _TO_LE_BYTES_SIZES[_prim_name])

    # What: B2b -- integer bit methods return-type inference (LOCKSTEP with
    #       mir/type_inference.ub). count_ones/count_zeros/leading_zeros/
    #       trailing_zeros -> u32; rotate_left/rotate_right/swap_bytes/
    #       reverse_bits -> Self. Without concrete types the format engine
    #       renders <UBELOER:UNPRINTABLE-FMT-ARG> for println!("{}", x.count_ones()).
    if resolved.tag in ("UInt", "Int"):
        if method in ("count_ones", "count_zeros", "leading_zeros", "trailing_zeros"):
            return Ty.mk_uint(UIntTy.U32)
        if method in ("rotate_left", "rotate_right", "swap_bytes", "reverse_bits"):
            return resolved

    # What: Pass 2.24q32 -- look up user-defined impl methods via fn_registry.
    # Why:  Without this, methods like Parser::current or Span::clone fall through
    #       to fresh_infer(), leaving the return type unresolved. Codegen then emits
    #       bare "clone" relocations which the stub builder routes incorrectly.
    #       By looking up "ReceiverType::method" in fn_registry, we get the declared
    #       return type and downstream field accesses / chained calls resolve correctly.
    if resolved.tag == "Path" and resolved.data:
        recv_name, _ = resolved.data
        # What: Pass 2.24q70 -- resolve Self to the concrete impl-block type name.
        # Why:  Inside an impl block, `self` has type Ty::Path('Self'). Method lookup
        #       constructs "Self::next_token" but fn_registry holds "Lexer::next_token".
        #       Per rustc hir_typeck/src/method/mod.rs::resolve_ty_and_res_fully_qualified,
        #       Self must be resolved to the concrete type BEFORE qualified name construction.
        #       ctx.type_registry["Self"] is set by lower.py:4705 during impl-block lowering.
        if recv_name == "Self":
            self_resolved = ctx.type_registry.get("Self")
            if self_resolved and self_resolved.tag == "Path" and self_resolved.data:
                recv_name = self_resolved.data[0]
        qualified = f"{recv_name}::{method}"
        if qualified in ctx.fn_registry:
            _, ret = ctx.fn_registry[qualified]
            # What: Pass 2.24q73 -- substitute generic params in return type.
            # Why:  Per rustc method/confirm.rs, method return types containing
            #       generic parameters (T, E, K, V) must be instantiated with
            #       the receiver's concrete generic arguments. Without this,
            #       Option<Place>::unwrap() returns Ty::Path('T') instead of
            #       Ty::Path('Place'), and downstream field accesses fail.
            return _substitute_generic_params(ret, resolved, ctx)
    # What: Also handle &Type receivers (auto-deref for method calls on references).
    if resolved.tag == "Ref" and resolved.data:
        inner = ctx.resolve(resolved.data[1])
        if inner.tag == "Path" and inner.data:
            recv_name, _ = inner.data
            # What: Pass 2.24q70 -- resolve Self for &Self receivers too.
            if recv_name == "Self":
                self_resolved = ctx.type_registry.get("Self")
                if self_resolved and self_resolved.tag == "Path" and self_resolved.data:
                    recv_name = self_resolved.data[0]
            qualified = f"{recv_name}::{method}"
            if qualified in ctx.fn_registry:
                _, ret = ctx.fn_registry[qualified]
                # What: Pass 2.24q73 -- substitute generic params for &Type receivers.
                return _substitute_generic_params(ret, resolved, ctx)

    # What: Pass 2.24q32 -- clone() on any concrete type returns Self.
    # Why:  Clone::clone(&self) -> Self by definition. If we reach here with a
    #       concrete receiver type and method=="clone", return the receiver type
    #       rather than fresh_infer(). This prevents codegen from emitting bare
    #       "clone" relocations that get misrouted by the stub builder.
    if method == "clone" and resolved.tag not in ("Infer",):
        # What: For &T.clone(), return T (auto-deref + Clone returns owned).
        if resolved.tag == "Ref" and resolved.data:
            return ctx.resolve(resolved.data[1])
        return resolved

    # What: Record a trait obligation for method resolution at monomorphization.
    ctx.add_obligation(recv_ty, f"__method_{method}", span)
    return ctx.fresh_infer()


def _infer_field(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a field access."""
    recv_ty, _ = infer_expr(data["expr"], ctx)
    field_name = data.get("name", "")
    resolved = ctx.resolve(recv_ty)

    # What: Unwrap Ref to get inner type for field access on references.
    # Why:  Pass 2.24q31 -- parameters typed as &Struct (e.g., crate_: &MicroopCrate)
    #       resolve to Ref(_, Path("MicroopCrate"), _). Field access on a reference
    #       auto-derefs in Rust, so we must unwrap the Ref before looking up struct
    #       fields. Without this, `crate_.modules` returns fresh_infer() instead of
    #       Vec<MicroopModule>, causing _detect_vec_iter_source to miss the pattern.
    if resolved.tag == "Ref" and resolved.data:
        _, inner_ty, _ = resolved.data
        resolved = ctx.resolve(inner_ty)

    # What: Check struct field registry.
    if resolved.tag == "Path" and resolved.data:
        name, _ = resolved.data
        if name in ctx.struct_fields:
            for fname, fty in ctx.struct_fields[name]:
                if fname == field_name:
                    return fty
            return ctx.record_error(
                f"no field `{field_name}` on type `{name}`", span=span,
            )

    # What: Tuple field access by index.
    if resolved.tag == "Tuple" and resolved.data:
        try:
            idx = int(field_name)
            if 0 <= idx < len(resolved.data):
                return resolved.data[idx]
        except (ValueError, TypeError):
            pass

    return ctx.fresh_infer()


def _infer_index(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of an index operation."""
    base_ty, _ = infer_expr(data["expr"], ctx)
    idx_ty, _ = infer_expr(data["index"], ctx)
    resolved = ctx.resolve(base_ty)

    # What: Inferred string slice `s[a..b]` -> &str (B5-phase1).
    # Why:  A Range index on a String/&str/str base is a string slice; an
    #       INFERRED `let sub = s[a..b]` must get the same &str type an explicit
    #       `let sub: &str = s[a..b]` produces, so downstream .len()/format
    #       dispatch identically. Without this the type stays an unresolved Infer.
    index_expr = data.get("index")
    if index_expr is not None and getattr(index_expr, "tag", None) == "Range":
        if resolved.tag == "Str":
            return Ty.mk_ref(Region("'_"), Ty.mk_str(), Mutability.IMMUT)
        if resolved.tag == "Path" and isinstance(resolved.data, tuple):
            path_name, _ = resolved.data
            if path_name == "String":
                return Ty.mk_ref(Region("'_"), Ty.mk_str(), Mutability.IMMUT)
        if resolved.tag == "Ref" and resolved.data:
            _, inner_str, _ = resolved.data
            if ctx.resolve(inner_str).tag == "Str":
                return Ty.mk_ref(Region("'_"), Ty.mk_str(), Mutability.IMMUT)

    if resolved.tag == "Array":
        elem, _ = resolved.data
        return elem
    if resolved.tag == "Slice":
        return resolved.data
    if resolved.tag == "Ref" and resolved.data:
        _, inner, _ = resolved.data
        inner = ctx.resolve(inner)
        if inner.tag == "Slice":
            return inner.data
        # What: Handle &Vec<T>[idx] → T (auto-deref through reference).
        # Why:  Pass 2.24q68 -- indexing &Vec<T> (common for &self.field[i])
        #       should produce element type T. Without this, the type resolves
        #       to Infer, which breaks downstream field access on the element.
        if inner.tag == "Path" and isinstance(inner.data, tuple):
            inner_name, inner_generics = inner.data
            if inner_name == "Vec" and inner_generics and hasattr(inner_generics, 'args') and inner_generics.args:
                return inner_generics.args[0]

    # What: Handle Vec<T>[idx] → T (direct Vec indexing).
    # Why:  Pass 2.24q68 -- type inference for index expressions on Vec<T> must
    #       extract the element type T from the generic args. Without this, all
    #       Vec index operations produce fresh inference variables (Infer), causing
    #       downstream field accesses on the element to fail with unresolved type.
    #       This is the type-inference equivalent of _resolve_vec_elem_type in lower.py.
    if resolved.tag == "Path" and isinstance(resolved.data, tuple):
        path_name, generic_args = resolved.data
        if path_name == "Vec" and generic_args and hasattr(generic_args, 'args') and generic_args.args:
            return generic_args.args[0]

    # What: Index trait obligation.
    ctx.add_obligation(base_ty, "Index", span)
    return ctx.fresh_infer()


def _infer_struct_expr(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a struct literal expression."""
    path = data.get("path")
    if path and hasattr(path, "segments") and path.segments:
        name = path.segments[0].ident
        # What: Type-check field expressions.
        for field_name, field_expr in (data.get("fields") or []):
            infer_expr(field_expr, ctx)
        if data.get("base"):
            infer_expr(data["base"], ctx)
        if name in ctx.type_registry:
            return ctx.type_registry[name]
        return Ty.mk_path(name)
    return ctx.fresh_infer()


def _infer_block(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a block expression."""
    ctx.push_scope()
    stmts = data.get("stmts") or []
    for stmt in stmts:
        infer_stmt(stmt, ctx)
    # What: Block's type is the type of the trailing expression.
    tail_expr = data.get("expr")
    if tail_expr:
        result_ty, _ = infer_expr(tail_expr, ctx)
    else:
        result_ty = Ty.mk_unit()
    ctx.pop_scope()
    return result_ty


def _infer_if(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of an if/else expression."""
    cond = data["cond"]
    # Pass 2.24q106: detect `if let pat = expr` and bind pat in a scope visible
    # to the then-branch. Previously Let-expression inference produced bool but
    # never bound the pattern, leaving names like `expected` in `if let Some(expected) = ...`
    # unresolved throughout the then-branch.
    is_if_let = cond is not None and getattr(cond, "tag", None) == "Let"
    cond_ty, _ = infer_expr(cond, ctx)
    unify(cond_ty, Ty.mk_bool(), ctx, span)
    if is_if_let:
        ctx.push_scope()
        let_data = cond.data
        if let_data.get("pat") and let_data.get("expr"):
            scrutinee_ty, _ = infer_expr(let_data["expr"], ctx)
            infer_pattern(let_data["pat"], scrutinee_ty, ctx)
        then_ty, _ = infer_expr(data["then"], ctx)
        ctx.pop_scope()
    else:
        then_ty, _ = infer_expr(data["then"], ctx)
    if data.get("else"):
        else_ty, _ = infer_expr(data["else"], ctx)
        unify(then_ty, else_ty, ctx, span)
    else:
        unify(then_ty, Ty.mk_unit(), ctx, span)
    return ctx.resolve(then_ty)


def _extract_for_loop_elem_type(iter_ty: Ty, ctx: TypeContext) -> Ty:
    """
    What: Extract the element type from a for-loop iteratee type.
    Why:  Pass 2.24q71 -- per rustc for-loop desugaring, `for x in expr` calls
          IntoIterator::into_iter on expr and binds x to Iterator::Item.
          We approximate this by pattern-matching common collection/iterator types:
            - &Vec<T>  -> &T     (iterating by reference)
            - Vec<T>   -> T      (consuming iterator)
            - &[T]     -> &T     (slice iterator)
            - &HashMap<K,V> -> (&K, &V) (reference iteration)
            - Range    -> the range's element type (typically integer)
          This is a finite set of known collection types; genuinely unknown
          iteratee types fall back to fresh Infer.
    """
    resolved = ctx.resolve(iter_ty)

    # What: &Vec<T> -> &T, &[T] -> &T
    if resolved.tag == "Ref" and isinstance(resolved.data, tuple) and len(resolved.data) >= 2:
        region, inner, mut = resolved.data
        inner_resolved = ctx.resolve(inner)
        if inner_resolved.tag == "Path" and isinstance(inner_resolved.data, tuple):
            inner_name, inner_generics = inner_resolved.data
            if inner_name == "Vec" and inner_generics and hasattr(inner_generics, 'args') and inner_generics.args:
                # What: &Vec<T> -> &T
                elem = inner_generics.args[0]
                return Ty.mk_ref(region, elem, Mutability.IMMUT)
            if inner_name == "HashMap" and inner_generics and hasattr(inner_generics, 'args') and len(inner_generics.args) >= 2:
                # What: &HashMap<K,V> -> (&K, &V)
                k_ty = Ty.mk_ref(region, inner_generics.args[0], Mutability.IMMUT)
                v_ty = Ty.mk_ref(region, inner_generics.args[1], Mutability.IMMUT)
                return Ty("Tuple", (k_ty, v_ty))
        if inner_resolved.tag == "Slice":
            # What: &[T] -> &T
            return Ty.mk_ref(region, inner_resolved.data, Mutability.IMMUT)

    # What: Vec<T> -> T (consuming iteration)
    if resolved.tag == "Path" and isinstance(resolved.data, tuple):
        path_name, generic_args = resolved.data
        if path_name == "Vec" and generic_args and hasattr(generic_args, 'args') and generic_args.args:
            return generic_args.args[0]
        if path_name in ("Range", "RangeInclusive"):
            # What: Range<T> -> T (typically i32/usize)
            if generic_args and hasattr(generic_args, 'args') and generic_args.args:
                return generic_args.args[0]
            return Ty.mk_int(IntTy.I32)
        if path_name == "HashMap" and generic_args and hasattr(generic_args, 'args') and len(generic_args.args) >= 2:
            # What: HashMap<K,V> -> (K, V) (consuming iteration)
            return Ty("Tuple", (generic_args.args[0], generic_args.args[1]))

    # What: Array [T; N] -> T
    if resolved.tag == "Array" and resolved.data:
        return resolved.data[0]

    # What: Slice [T] -> T
    if resolved.tag == "Slice":
        return resolved.data

    return ctx.fresh_infer()


def _infer_loop(expr: Any, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of while/for/loop expressions."""
    data = expr.data
    if expr.tag == "While":
        cond_ty, _ = infer_expr(data["cond"], ctx)
        unify(cond_ty, Ty.mk_bool(), ctx, span)
        infer_expr(data["body"], ctx)
        return Ty.mk_unit()
    if expr.tag == "For":
        # What: Pass 2.24q71 -- extract element type from the iteratee and pass
        #       it to the for-loop pattern binding.
        # Why:  Per rustc for-loop desugaring (hir_lowering/src/expr.rs), `for x in iter`
        #       calls `IntoIterator::into_iter(iter)` and binds `x` to the Iterator::Item
        #       type. Without extracting the element type from iter_ty, the for-loop
        #       binding stays Infer, causing all field accesses on the loop variable to
        #       fail. This was the root cause of Class 1 q68 errors in regalloc.ub
        #       (place.local), crate_to_elf.ub (fn_.name), and others.
        iter_ty, _ = infer_expr(data["iter"], ctx)
        elem_ty = _extract_for_loop_elem_type(ctx.resolve(iter_ty), ctx)
        ctx.push_scope()
        infer_pattern(data["pat"], elem_ty, ctx)
        infer_expr(data["body"], ctx)
        ctx.pop_scope()
        return Ty.mk_unit()
    if expr.tag == "Loop":
        infer_expr(data["body"], ctx)
        # What: loop { } type is never unless break provides a value.
        return ctx.fresh_infer()
    return Ty.mk_unit()


def _infer_match(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a match expression."""
    scrutinee_ty, _ = infer_expr(data["expr"], ctx)
    arms = data.get("arms") or []
    result_ty = ctx.fresh_infer()

    for arm in arms:
        ctx.push_scope()
        if arm.pattern:
            infer_pattern(arm.pattern, scrutinee_ty, ctx)
        if arm.guard:
            guard_ty, _ = infer_expr(arm.guard, ctx)
            unify(guard_ty, Ty.mk_bool(), ctx, span)
        if arm.body:
            body_ty, _ = infer_expr(arm.body, ctx)
            unify(result_ty, body_ty, ctx, span)
        ctx.pop_scope()

    return ctx.resolve(result_ty)


def _infer_closure(data: dict, ctx: TypeContext, span: Optional[Span]) -> Ty:
    """What: Infer type of a closure expression."""
    ctx.push_scope()
    param_tys: List[Ty] = []
    for param in (data.get("params") or []):
        if param.ty:
            ty = ast_type_to_mir_ty(param.ty, ctx)
        else:
            ty = ctx.fresh_infer()
        param_tys.append(ty)
        # Pass 2.24q103: closure params can be arbitrary patterns (tuple destructure,
        # struct destructure, etc). Delegate to infer_pattern so nested bindings get
        # registered — fixes `|(i, p)| ...` and similar in encoder.ub / map() chains.
        if param.pattern is not None:
            infer_pattern(param.pattern, ty, ctx)

    ret_ty = ast_type_to_mir_ty(data.get("ret_ty"), ctx) if data.get("ret_ty") else ctx.fresh_infer()
    old_return = ctx.return_ty
    ctx.return_ty = ret_ty

    body_ty, _ = infer_expr(data["body"], ctx)
    unify(ret_ty, body_ty, ctx, span)

    ctx.return_ty = old_return
    ctx.pop_scope()

    return Ty.mk_fn(FnSig(inputs=tuple(param_tys), output=ctx.resolve(ret_ty)))


# =============================================================================
# SECTION 7 -- Statement and Pattern Inference
# =============================================================================

def infer_stmt(stmt: ast.Stmt, ctx: TypeContext) -> None:
    """
    What: Infer types within a statement.
    Why:  let-bindings introduce new type bindings; expression statements
          are type-checked for side effects.
    """
    if stmt is None:
        return

    tag = stmt.tag
    span = stmt.span

    if tag == "Let":
        data = stmt.data
        # What: Determine the type from annotation or inference.
        if data.get("ty"):
            declared_ty = ast_type_to_mir_ty(data["ty"], ctx)
        else:
            declared_ty = ctx.fresh_infer()
        # What: Infer the initializer type and unify with declared type.
        if data.get("init"):
            init_ty, _ = infer_expr(data["init"], ctx, expected_ty=declared_ty)
            unify(declared_ty, init_ty, ctx, span)
        # What: Bind the pattern.
        if data.get("pat"):
            infer_pattern(data["pat"], ctx.resolve(declared_ty), ctx)

    elif tag == "Expr" or tag == "Semi":
        infer_expr(stmt.data, ctx)

    elif tag == "Item":
        # What: Nested items are handled at the item level, not here.
        pass


def _resolve_tuple_struct_variant_fields(
    data: dict, ctx: TypeContext, expected_ty: Ty
) -> List[Ty]:
    """
    What: Look up the field types for a TupleStruct pattern's variant.
    Why:  Pass 2.24q71 -- per rustc check_pat_tuple_struct, when matching
          `Statement::Assign(place, rvalue)`, the sub-pattern types must come
          from the enum variant's field definitions, not fresh Infer variables.

          Resolution strategy (mirrors rustc's variant_res_to_ty):
          1. If path has 2+ segments (e.g., Statement::Assign), use segment[0]
             as enum name, segment[-1] as variant name.
          2. If path has 1 segment (e.g., Some, None, Ok, Err), search all
             registered enum_variants for a matching variant name.
          3. If expected_ty is a known enum, look up the variant in that enum
             (forward-flow from match scrutinee type).
          4. Fall back to empty list (all sub-patterns get fresh Infer).

          Pass 2.24q73: variant field types may contain generic parameters (T, E,
          K, V) when the enum is generic (Option<T>, Result<T,E>). These must be
          substituted with the concrete types from expected_ty's generic args.
          Per rustc hir_typeck/src/pat.rs::check_pat_tuple_struct, the variant's
          field types are instantiated with the pattern's type arguments.
    """
    path = data.get("path")
    if not path:
        return []

    segments = getattr(path, "segments", None) or []
    if not segments:
        return []

    # What: Extract candidate enum name and variant name from the path.
    enum_name = ""
    variant_name = ""
    if len(segments) >= 2:
        enum_name = segments[-2].ident if hasattr(segments[-2], "ident") else str(segments[-2])
        variant_name = segments[-1].ident if hasattr(segments[-1], "ident") else str(segments[-1])
    elif len(segments) == 1:
        variant_name = segments[0].ident if hasattr(segments[0], "ident") else str(segments[0])

    # What: Helper to apply generic parameter substitution to resolved field types.
    # Why:  Pass 2.24q73 -- when matching on a concrete instantiation like
    #       Option<Place>, the variant field type T must become Place. The
    #       expected_ty carries the concrete generic args; the enum_name
    #       determines the generic param -> position mapping.
    def _subst_field_tys(field_tys: List[Ty], source_enum_name: str) -> List[Ty]:
        resolved_expected = ctx.resolve(expected_ty)
        # What: Strip Ref for &Option<T>, &Result<T,E> etc. (match auto-deref).
        if resolved_expected.tag == "Ref" and resolved_expected.data:
            resolved_expected = ctx.resolve(resolved_expected.data[1])
        if resolved_expected.tag != "Path" or not isinstance(resolved_expected.data, tuple):
            return field_tys
        _, exp_generics = resolved_expected.data
        if not exp_generics or not hasattr(exp_generics, 'args') or not exp_generics.args:
            return field_tys
        # What: Build substitution map from known generic params of the enum.
        subst = _build_generic_subst(source_enum_name, exp_generics)
        if not subst:
            return field_tys
        return [_apply_type_subst(fty, subst, ctx) for fty in field_tys]

    # What: Strategy 1 -- direct enum_name::variant_name lookup.
    if enum_name and enum_name in ctx.enum_variants:
        for vname, vkind, vfields in ctx.enum_variants[enum_name]:
            if vname == variant_name:
                raw = [fty for (_fname, fty) in vfields]
                return _subst_field_tys(raw, enum_name)

    # What: Strategy 2 -- single-segment variant name (e.g., Some, Ok, Err).
    #       Search all registered enums for a matching variant.
    if not enum_name and variant_name:
        for ename, variants in ctx.enum_variants.items():
            for vname, vkind, vfields in variants:
                if vname == variant_name:
                    raw = [fty for (_fname, fty) in vfields]
                    return _subst_field_tys(raw, ename)

    # What: Strategy 3 -- use expected_ty (from match scrutinee) to find the enum.
    resolved_expected = ctx.resolve(expected_ty)
    if resolved_expected.tag == "Ref" and resolved_expected.data:
        resolved_expected = ctx.resolve(resolved_expected.data[1])
    if resolved_expected.tag == "Path" and isinstance(resolved_expected.data, tuple):
        exp_name = resolved_expected.data[0]
        if exp_name in ctx.enum_variants:
            for vname, vkind, vfields in ctx.enum_variants[exp_name]:
                if vname == variant_name:
                    raw = [fty for (_fname, fty) in vfields]
                    return _subst_field_tys(raw, exp_name)

    return []


def _build_generic_subst(type_name: str, generic_args: 'GenericArgs') -> dict:
    """
    What: Build a substitution map from a type's generic parameter names to
          concrete types from the provided generic arguments.
    Why:  Pass 2.24q73 -- per rustc SubstsRef, generic enum/struct types have
          positionally-ordered type parameters. This function maps parameter
          names to concrete types from the instantiation site.
    """
    _KNOWN_GENERIC_PARAMS: dict = {
        "Option": ["T"],
        "Result": ["T", "E"],
        "Vec": ["T"],
        "HashMap": ["K", "V"],
        "HashSet": ["T"],
        "Box": ["T"],
        "BTreeMap": ["K", "V"],
        "VecIter": ["T"],
        "VecIntoIter": ["T"],
        "OptionIter": ["T"],
    }
    param_names = _KNOWN_GENERIC_PARAMS.get(type_name)
    if param_names is None:
        if len(generic_args.args) == 1:
            param_names = ["T"]
        elif len(generic_args.args) == 2:
            param_names = ["T", "U"]
        else:
            return {}
    subst: dict = {}
    for i, pname in enumerate(param_names):
        if i < len(generic_args.args):
            subst[pname] = generic_args.args[i]
    return subst


def infer_pattern(pat: ast.Pattern, expected_ty: Ty,
                  ctx: TypeContext) -> None:
    """
    What: Infer and bind types from a pattern, checking against expected_ty.
    Why:  Patterns introduce bindings (let x = ...) and destructure types
          (let (a, b) = ...). Each binding gets the corresponding sub-type.
    """
    if pat is None:
        return

    tag = pat.tag

    if tag == "Ident":
        data = pat.data
        name = data["name"] if isinstance(data, dict) else str(data)
        ctx.bind(name, expected_ty)

    elif tag == "Wildcard":
        pass  # What: Wildcard consumes the value without binding.

    elif tag == "Tuple":
        pats = pat.data or []
        resolved = ctx.resolve(expected_ty)
        if resolved.tag == "Tuple" and resolved.data and len(pats) == len(resolved.data):
            for sub_pat, sub_ty in zip(pats, resolved.data):
                infer_pattern(sub_pat, sub_ty, ctx)
        else:
            for sub_pat in pats:
                infer_pattern(sub_pat, ctx.fresh_infer(), ctx)

    elif tag == "Struct":
        data = pat.data
        # What: Pass 2.24q71 -- bind struct field patterns with types from the
        #       struct_fields registry, not fresh Infer.
        # Why:  Per rustc check_pat_struct (hir_typeck/src/pat.rs), struct patterns
        #       must resolve field types from the struct definition. Without this,
        #       bindings inside struct patterns stay Infer and downstream field
        #       accesses on those bindings fail with q68 errors.
        struct_name = ""
        if data.get("path"):
            segs = getattr(data["path"], "segments", None) or []
            if segs:
                struct_name = segs[-1].ident if hasattr(segs[-1], "ident") else str(segs[-1])
        struct_field_types: Dict[str, Ty] = {}
        if struct_name and struct_name in ctx.struct_fields:
            for fname, fty in ctx.struct_fields[struct_name]:
                struct_field_types[fname] = fty
        for fp in (data.get("fields") or []):
            if hasattr(fp, "pattern"):
                field_name = getattr(fp, "name", None) or getattr(fp, "ident", None) or ""
                field_ty = struct_field_types.get(field_name, ctx.fresh_infer())
                infer_pattern(fp.pattern, field_ty, ctx)

    elif tag == "TupleStruct":
        data = pat.data
        pats = data.get("pats") or []
        # What: Pass 2.24q71 -- resolve enum variant field types from enum_variants
        #       registry instead of using fresh Infer for each sub-pattern.
        # Why:  Per rustc check_pat_tuple_struct (hir_typeck/src/pat.rs), TupleStruct
        #       patterns like `Statement::Assign(place, rvalue)` must look up the
        #       variant's field types. Without this, destructured bindings stay Infer
        #       and all field accesses on them fail (the root cause of ~20 Class 1
        #       q68 errors across regalloc.ub, lower.ub, type_inference.ub, etc.).
        #       Pass 2.24q72: cross-file enum seeding re-enabled after unifying
        #       stub builder tags with positional indices. Resolves both same-file
        #       and cross-file enum variant field types.
        variant_field_tys = _resolve_tuple_struct_variant_fields(data, ctx, expected_ty)
        for i, sub_pat in enumerate(pats):
            if i < len(variant_field_tys):
                infer_pattern(sub_pat, variant_field_tys[i], ctx)
            else:
                infer_pattern(sub_pat, ctx.fresh_infer(), ctx)

    elif tag == "Ref":
        data = pat.data
        inner_ty = ctx.fresh_infer()
        mut = Mutability.MUT if data.get("is_mut") else Mutability.IMMUT
        ref_ty = Ty.mk_ref(Region(), inner_ty, mut)
        unify(expected_ty, ref_ty, ctx, pat.span)
        infer_pattern(data["pat"], inner_ty, ctx)

    elif tag == "Or":
        pats = pat.data or []
        for sub_pat in pats:
            infer_pattern(sub_pat, expected_ty, ctx)

    elif tag == "Lit":
        # What: Literal patterns have a known type.
        lit_ty = _infer_lit(pat.data, ctx, expected_ty)
        unify(expected_ty, lit_ty, ctx, pat.span)

    elif tag == "Path":
        # What: Path patterns are enum variant constructors or constants.
        pass

    elif tag == "Range":
        pass  # What: Range patterns -- bounds checked separately.

    elif tag == "Rest":
        pass  # What: Rest pattern (..) -- no binding.


# =============================================================================
# SECTION 8 -- Function-level Inference Entry Point
# =============================================================================

def infer_fn(item_fn: Any, ctx: TypeContext) -> Tuple[List[Tuple[str, Ty]], Ty]:
    """
    What: Infer types for a function body.
    Why:  Entry point for type inference on a function item. Sets up the
          parameter scope, return type, and runs inference on the body.

    Returns:
        (param_name_ty_pairs, return_ty)
    """
    ctx.push_scope()

    # What: Set up return type.
    if item_fn.ret_type:
        ret_ty = ast_type_to_mir_ty(item_fn.ret_type, ctx)
    else:
        ret_ty = Ty.mk_unit()
    ctx.return_ty = ret_ty

    # What: Set up parameters.
    param_pairs: List[Tuple[str, Ty]] = []
    for param in (item_fn.params or []):
        if param.is_self or param.is_ref_self or param.is_mut_self or param.is_ref_mut_self:
            # What: Self parameter -- type comes from the impl context.
            param_pairs.append(("self", Ty.mk_path("Self")))
            ctx.bind("self", Ty.mk_path("Self"))
            continue

        if param.ty:
            ty = ast_type_to_mir_ty(param.ty, ctx)
        else:
            ty = ctx.fresh_infer()

        name = ""
        if param.pattern:
            if param.pattern.tag == "Ident":
                data = param.pattern.data
                name = data["name"] if isinstance(data, dict) else str(data)
            ctx.bind(name or "_", ty)

        param_pairs.append((name, ty))

    # What: Infer the body.
    if item_fn.body:
        body_ty, _ = infer_expr(item_fn.body, ctx)
        unify(body_ty, ret_ty, ctx, item_fn.span)

    ctx.pop_scope()

    return (param_pairs, ctx.resolve(ret_ty))


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/type_inference.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
# exports: TypeContext, TraitObligation, unify, ast_type_to_mir_ty,
#          infer_expr, infer_stmt, infer_pattern, infer_fn
# version: 0.1.1 (Pass 2.14n -- added const_values registry to TypeContext)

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
# Lines:      2309
