"""
UBELoER v4.0.0 Phase 2.3 -- AST to MIR Lowering
===================================================
What: Transforms a typed AST (Crate) into a typed, borrow-checked MIR (MirCrate).
      For each function body, builds a CFG of basic blocks with explicit temporaries,
      desugars control flow (if, while, for, match, ? operator, closures, async),
      and runs type inference + borrow checking.
Why:  The AST is too high-level for codegen. The MIR normalizes everything into
      a flat CFG where every sub-expression has a named temporary, every branch is
      a terminator, and every type is concrete. This makes bytecode emission (Pass 2.4)
      and MOM microop scheduling (Pass 2.5) straightforward.

Integration:
    - Consumes: parser/ast.py AST nodes
    - Produces: mir/mir.py MIR nodes
    - Uses: mir/type_inference.py for type checking
    - Uses: mir/borrow_check_bridge.py for ownership validation
    - Uses: mir/const_eval.py for const item evaluation
    - Uses: types/trait_resolver.py for monomorphization

Owns: FnLowerer, lower_crate
Depends on: __future__, dataclasses, typing, sys, os, ubeloer_primitives, re, traceback
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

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
    MirCrate, MirItem, MirFn, MirStruct, MirEnum, MirTrait, MirImpl,
    MirConst as MirConstItem, MirStatic as MirStaticItem, MirTypeAlias,
    MirBody, Local, LocalId, BasicBlock, BasicBlockId,
    Statement, Terminator, Place, PlaceElem, Rvalue, Operand,
    Ty, IntTy, UIntTy, FloatTy, FnSig, GenericArgs, Region,
    Const, BinOp as MirBinOp, UnOp, CastKind, AggregateKind,
    Mutability, SwitchTargets,
)
from ubeloer_primitives.self_compiler.mir.type_inference import (
    TypeContext, infer_expr, infer_stmt, infer_fn, infer_pattern,
    ast_type_to_mir_ty, unify, _resolve_tuple_struct_variant_fields,
)
from ubeloer_primitives.self_compiler.mir.diagnostics import (
    LowerError, TypeError, BorrowError, ConstEvalError,
)
from ubeloer_primitives.self_compiler.mir.const_eval import (
    eval_enum_discriminant,
)


# =============================================================================
# SECTION 0.5 -- Primitive Type Name Set (Pass 2.24q56)
# =============================================================================

# What: Set of primitive type names for which method calls should always use
#       type-qualified symbols (e.g., u16::to_le_bytes instead of bare to_le_bytes).
# Why:  Primitive type methods are runtime intrinsics, not user-defined functions.
#       They won't appear in fn_registry. Without qualified names, all integer
#       to_le_bytes calls collapse to one symbol, making width discrimination
#       impossible at link time. The ELF emission path needs correct byte widths.
_PRIMITIVE_TYPE_NAMES: Set[str] = {
    "u8", "u16", "u32", "u64", "u128", "usize",
    "i8", "i16", "i32", "i64", "i128", "isize",
    "f32", "f64", "bool", "char",
}

# What: Generic stdlib container type names whose derived `Clone` impl MUST NOT
#       be lowered/registered as a `Type::clone` method.
# Why:  R86 -- the stdlib generic Clone impls
#         impl<T: Clone> Clone for Option<T> {
#             fn clone(&self) -> Self {
#                 match self { Some(val) => Some(val.clone()), None => None } } }
#       (option.ub:117, result.ub:108, boxed.ub:45, collections/vec.ub:141,
#       collections/hashmap.ub:162, collections/hashset.ub:46,
#       collections/btreemap.ub:48, string/mod.ub:60) get monomorphized into a
#       type-erased Type::clone whose inner `val.clone()` binds to Self::clone
#       (RECURSING into Type::clone) rather than the payload's concrete T::clone,
#       and lacks a scalar-passthrough guard. On a scalar payload the derived body
#       derefs an int value as a pointer -> SIGSEGV; a freshly-built canon crashes
#       compiling even `fn main()->i32{return 7;}` for exactly this reason.
#
#       The KNOWN-GOOD canon (8ed25db_WORKING.elf) emits ZERO derived clone methods
#       for any of these types -- every `.clone()` is routed to the bare "clone"
#       symbol, which the stubs builder maps to __ubeloer_clone
#       (stdlib_stubs_builder.py:627). That intrinsic HAS the scalar guard
#       (`cmp $0x10000,%rdi; jae .Lclone_heap; ret`), so scalars pass through and
#       heap payloads get a size-parameterized memcpy. Suppressing emission +
#       registration of these derived clone methods (and routing call-sites to the
#       intrinsic) reproduces the known-good structure.
_CONTAINER_CLONE_SUPPRESS_TYPES: Set[str] = {
    "Option", "Result", "Box", "Vec", "String",
    "HashMap", "HashSet", "BTreeMap",
}


def _impl_self_type_name(item_impl) -> str:
    """What: Head type name of an impl block's self-type (e.g. 'Option')."""
    self_type = getattr(item_impl, "self_type", None)
    if self_type is not None and getattr(self_type, "tag", None) == "Path" and self_type.data:
        if hasattr(self_type.data, "segments") and self_type.data.segments:
            return self_type.data.segments[0].ident
    return ""


def _impl_trait_name(item_impl) -> Optional[str]:
    """What: Trait name of an impl block (e.g. 'Clone'), or None for inherent impls."""
    trait_path = getattr(item_impl, "trait_path", None)
    if trait_path is not None and hasattr(trait_path, "segments") and trait_path.segments:
        return trait_path.segments[0].ident
    return None


def _is_suppressed_container_clone(item_impl, method_name: str) -> bool:
    """
    What: True when (method == 'clone') AND (impl trait == 'Clone') AND the self-type
          is a generic stdlib container (Option/Result/Box/Vec/String/HashMap/
          HashSet/BTreeMap).
    Why:  R86 -- these derived clone bodies recurse into Self::clone on a type-erased
          payload and crash on scalars (see _CONTAINER_CLONE_SUPPRESS_TYPES). The
          known-good canon emits none of them; .clone() routes to __ubeloer_clone.
          Suppress both lowering (emission) and fn_registry registration so the
          qualifier falls back to the bare "clone" intrinsic symbol.
    """
    if method_name != "clone":
        return False
    if _impl_trait_name(item_impl) != "Clone":
        return False
    return _impl_self_type_name(item_impl) in _CONTAINER_CLONE_SUPPRESS_TYPES


# What: Per-container-type set of INHERENT methods that the known-good canon
#       routes to a runtime intrinsic (smart-dispatch / hashmap_* assembly)
#       rather than to a synthesized derived body.
# Why:  R86 cascade -- the stdlib `impl<K: Hash+Eq, V> HashMap<K, V>` data methods
#         fn insert(&mut self, ...) { ... let old = std::mem::replace(v, value); ... }
#       (hashmap.ub:34) get monomorphized into a type-erased HashMap::insert whose
#       `&mut self.buckets[idx]` inner-place address mis-lowers to NULL, so the
#       std::mem::replace call passes rdi=0 -> `__ubeloer_mem_replace` derefs 0x0
#       -> SIGSEGV (crash: compute_liveness -> Self::insert -> __ubeloer_mem_replace).
#       The KNOWN-GOOD canon (8ed25db_WORKING.elf) emits ZERO derived HashMap data
#       methods: every .insert()/.get()/.remove()/.contains_key() is routed to the
#       bare method symbol, which the stubs builder maps to the smart-dispatch
#       intrinsics (stdlib_stubs_builder.py:656-672 -- "insert"->__ubeloer_smart_insert,
#       "get"->__ubeloer_smart_get, "remove"->__ubeloer_smart_remove, and the
#       HashMap:: qualified forms to __ubeloer_hashmap_*). Suppressing emission +
#       registration of these derived methods (and routing call-sites to the bare
#       symbol) reproduces the known-good structure. Mirrors the clone fix.
_CONTAINER_INTRINSIC_METHODS: Dict[str, Set[str]] = {
    "HashMap": {"insert", "get", "remove", "contains_key"},
}


def _is_suppressed_container_method(item_impl, method_name: str) -> bool:
    """
    What: True when (impl is an INHERENT impl, no trait) AND the self-type is a
          generic stdlib container AND the method is one routed to a runtime
          intrinsic by the known-good canon (see _CONTAINER_INTRINSIC_METHODS).
    Why:  R86 cascade -- these inherent data methods (e.g. HashMap::insert) get
          monomorphized into type-erased derived bodies whose `&mut self.field`
          place addresses mis-lower to NULL, crashing in __ubeloer_mem_replace /
          intrinsic call sites. The known-good canon emits none of them; the call
          routes to the bare method symbol (-> smart-dispatch intrinsic). Suppress
          both lowering (emission) and fn_registry registration so the qualifier
          in _lower_method_call falls back to the bare intrinsic symbol.
    """
    if _impl_trait_name(item_impl) is not None:
        return False
    type_name = _impl_self_type_name(item_impl)
    return method_name in _CONTAINER_INTRINSIC_METHODS.get(type_name, set())

# What: Enum tuple-variant constructors that have dedicated assembly constructors
#       in emit/runtime/stdlib_stubs_builder.py (_ALLOC_REDIRECTS) and must NOT be
#       replaced by the q131 generic ENUM-aggregate lowering.
# Why:  MopOperand::Reg/Mem heap-COPY their stack-local PhysReg payload (q138) so it
#       survives past map_instruction into the encoder; Option/Result use a fixed
#       cell layout the is_some/is_ok runtime intrinsics rely on. A plain aggregate
#       stores the payload pointer as-is, which dangles (reg_index reads cls=garbage
#       -> SIGSEGV) or breaks the layout contract. Source of truth for this set is
#       _ALLOC_REDIRECTS in stdlib_stubs_builder.py.
_DEDICATED_VARIANT_CTORS: Set[str] = {
    "Option::Some", "Result::Ok", "Result::Err",
    "MopOperand::Reg", "MopOperand::Mem",
}

# =============================================================================
# SECTION 1 -- AST BinOp to MIR BinOp Mapping
# =============================================================================

# What: Map from AST operator tags to MIR BinOp enum values.
# Why:  The AST uses string tags; the MIR uses a proper enum.
_BINOP_MAP: Dict[str, MirBinOp] = {
    "Add": MirBinOp.ADD,
    "Sub": MirBinOp.SUB,
    "Mul": MirBinOp.MUL,
    "Div": MirBinOp.DIV,
    "Rem": MirBinOp.REM,
    "BitAnd": MirBinOp.BIT_AND,
    "BitOr": MirBinOp.BIT_OR,
    "BitXor": MirBinOp.BIT_XOR,
    "Shl": MirBinOp.SHL,
    "Shr": MirBinOp.SHR,
    "Eq": MirBinOp.EQ,
    "Ne": MirBinOp.NE,
    "Lt": MirBinOp.LT,
    "Gt": MirBinOp.GT,
    "Le": MirBinOp.LE,
    "Ge": MirBinOp.GE,
}

_UNOP_MAP: Dict[str, UnOp] = {
    "Neg": UnOp.NEG,
    "Not": UnOp.NOT,
}

# What: B9-phase1 -- overloadable arithmetic/bitwise binops mapped to their
#       canonical operator-trait method names. `a + b` on a user struct/enum with
#       an `impl Add` desugars to `Type::add(a, b)`.
# Why:  Binary-op lowering unconditionally emitted a primitive Rvalue::BinaryOp for
#       every operand kind -- on two struct pointers that is an integer ADD of two
#       addresses (garbage), and the result temp (typed as the struct) is then
#       field-derefed -> SIGSEGV. When the LHS is a user type and `Type::method` is
#       registered, route to the impl (mirrors an explicit `a.add(b)` call, which
#       already works). Kept in LOCKSTEP with mir/lower.ub::lower_binary.
_OVERLOAD_METHODS: Dict[str, str] = {
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "Rem": "rem",
    "BitAnd": "bitand",
    "BitOr": "bitor",
    "BitXor": "bitxor",
    "Shl": "shl",
    "Shr": "shr",
}


# =============================================================================
# SECTION 1b -- Type Name Extraction Helpers (Pass 2.13a)
# =============================================================================

def _mk_single_path(name: str) -> "ast.Path":
    """
    What: B7 D2 -- build a single-segment ast.Path from a bare name (`Some`,
          `None`, `Ok`, `Err`, or a synthetic binding name).
    Why:  The Option/Result combinator desugar constructs match patterns / ctor
          calls out of these bare names; both .py and .ub build the SAME AST shape,
          then hand it to the existing lower_expr/lower_match machinery.
    """
    return ast.Path(segments=[ast.PathSegment(ident=name)])


def _extract_type_name(ty: Ty) -> str:
    """
    What: Extract the concrete type name from a Ty, stripping references.
    Why:  Method call resolution needs the owning type name to construct
          the mangled `Type::method` function name. Handles Path, Ref,
          primitive integer/float types, and inference-resolved types.

          Pass 2.15 fix: Path data may be a bare string ("Lexer") or a
          tuple ("Self", GenericArgs(...)). Handle both forms.

          Pass 2.24q56 fix: Handle Int/UInt/Float tags for primitive method
          calls like u16::to_le_bytes, u32::to_le_bytes, u64::to_le_bytes.
          Without this, all integer to_le_bytes calls resolve to a single
          bare "to_le_bytes" symbol with no type-width discrimination.
    """
    if ty.tag == "Path":
        if isinstance(ty.data, str):
            return ty.data
        if isinstance(ty.data, tuple) and len(ty.data) >= 1 and isinstance(ty.data[0], str):
            return ty.data[0]
        return ""
    if ty.tag == "Ref" and ty.data:
        _, inner, _ = ty.data
        return _extract_type_name(inner)
    # What: Handle the built-in Str tag.
    # Why:  Ty::Str is the type-level representation of &str's inner type.
    #       Without this, method calls on &str receivers (e.g., self_type_name.is_empty())
    #       get an empty type name, preventing type-aware dispatch to String::is_empty.
    if ty.tag == "Str":
        return "str"
    # What: Map primitive integer/float types to their canonical names.
    # Why:  Pass 2.24q56 -- enables type-qualified method resolution for
    #       primitives (e.g., u16::to_le_bytes vs u64::to_le_bytes).
    #       NOTE: Uses ty.data.name (enum member name) instead of isinstance()
    #       because Python may load UIntTy/IntTy from different module paths
    #       (src.directives... vs ubeloer_primitives...) creating distinct classes
    #       that fail isinstance checks despite being semantically identical.
    if ty.tag == "UInt" and hasattr(ty.data, "name"):
        _UINT_NAMES = {
            "U8": "u8", "U16": "u16", "U32": "u32",
            "U64": "u64", "U128": "u128", "USIZE": "usize",
        }
        return _UINT_NAMES.get(ty.data.name, "")
    if ty.tag == "Int" and hasattr(ty.data, "name"):
        _INT_NAMES = {
            "I8": "i8", "I16": "i16", "I32": "i32",
            "I64": "i64", "I128": "i128", "ISIZE": "isize",
        }
        return _INT_NAMES.get(ty.data.name, "")
    return ""


def _extract_inner_type_name(ty: Ty) -> str:
    """
    What: Extract the inner type name from a reference type (&T -> T name).
    Why:  When the receiver is `&self` or `&mut self`, the inferred type is
          `&Counter` but the impl methods are registered under `Counter::method`.
    """
    if ty.tag == "Ref" and ty.data:
        _, inner, _ = ty.data
        if inner.tag == "Path":
            if isinstance(inner.data, str):
                return inner.data
            if isinstance(inner.data, tuple) and len(inner.data) >= 1 and isinstance(inner.data[0], str):
                return inner.data[0]
    return ""


def _fmt_ty_is_scalar(ty: Ty) -> bool:
    """What: Is `ty` a scalar the format! Debug renderer can emit inline?
    (int/uint, bool, char, f32/f64, &str/String). Mirrors fmt_ty_is_scalar
    (mir_ty_is_integer/bool/char/float + ty_is_stringy)."""
    if ty.tag in ("Int", "UInt"):
        return True
    if ty.tag == "Bool" or _extract_type_name(ty) == "bool":
        return True
    if ty.tag == "Char" or _extract_type_name(ty) == "char":
        return True
    if ty.tag == "Float" or _extract_type_name(ty) in ("f64", "f32"):
        return True
    if _extract_type_name(ty) in ("String", "str"):
        return True
    return False


# What: BUG #3 (mirrors mir/lower.ub:container_method_symbol) -- map a BARE builtin
#       container-method symbol to its DIRECT, UNSHADOWABLE intrinsic ONLY when a user
#       free fn of the same bare name exists (is_known_fn). No collision -> return the
#       name UNCHANGED (byte-identical emission for every non-colliding program).
# Why:  Container methods lower to a BARE symbol ("insert"/"get"/"push"/"len"/...). The
#       link-time redirect maps bare->intrinsic only for UNRESOLVED names; a user
#       `fn insert` RESOLVES "insert" so the redirect is skipped and the HashMap `.insert`
#       binds to the USER fn. Emitting the direct intrinsic (already registered, never a
#       user identifier) makes the container method unshadowable while the user fn keeps
#       the bare name. The target is EXACTLY the redirect's own choice.
def _container_method_symbol(type_ctx, bare: str) -> str:
    # get_mut reuses the get intrinsic: both return the interior pointer to the
    # value cell (Option<&V> / Option<&mut V>). Emitting bare "get_mut" fell
    # through to a loud-sink noop stub returning garbage -> the match/deref of it
    # as an Option cell SIGSEGV'd. Route it through get's own resolution (bare
    # "get" -> link redirect -> __ubeloer_smart_get; direct intrinsic when a user
    # `fn get` shadows) so `*v = x` stores back through the bucket slot pointer.
    if bare == "get_mut":
        return "get" if not type_ctx.is_known_fn("get") else "__ubeloer_smart_get"
    if not type_ctx.is_known_fn(bare):
        return bare
    _m = {
        "insert": "__ubeloer_smart_insert",
        "get": "__ubeloer_smart_get",
        "contains_key": "__ubeloer_hashmap_contains_key",
        "remove": "__ubeloer_smart_remove",
        "push": "__ubeloer_vec_push",
        "push_byte": "__ubeloer_vec_push_byte",
        "pop": "__ubeloer_vec_pop",
        "len": "__ubeloer_vec_len",
    }
    return _m.get(bare, bare)


# =============================================================================
# SECTION 2 -- FnLowerer (Per-Function Lowering Context)
# =============================================================================

class FnLowerer:
    """
    What: Lowers a single function body from AST to MIR.
    Why:  Each function has its own MirBody, local table, and CFG. This class
          manages the state for lowering one function.

    State:
        body: MirBody being constructed.
        current_block: ID of the block we are appending statements to.
        type_ctx: TypeContext for type inference.
        loop_stack: Stack of (loop_header, after_loop, break_dest) for loop desugaring.
    """

    def __init__(self, type_ctx: TypeContext,
                 fn_qualified_name: str = "") -> None:
        self.body = MirBody()
        self.current_block: BasicBlockId = 0
        self.type_ctx = type_ctx
        # What: Stack of (continue_target, break_target) for loop desugaring.
        self.loop_stack: List[Tuple[BasicBlockId, BasicBlockId]] = []
        # What: Map from variable name to local ID.
        self.name_to_local: Dict[str, LocalId] = {}
        # What: Qualified name of the function being lowered (e.g., "ElfWriter::build").
        # Why:  Pass 2.24q68 -- used to construct scoped names for local struct
        #       definitions so they register with unique keys in type_ctx.struct_fields
        #       and don't collide with top-level structs sharing field names.
        self.fn_qualified_name: str = fn_qualified_name
        # What: B7 D3 -- the enclosing fn's declared return type (set in
        #       lower_fn_body). Used by _lower_try to detect a `?` that crosses
        #       error types and must route through From::from.
        self.return_ty: Optional[Ty] = None
        # What: Monotonic counter for local struct scoped-name uniqueness.
        # Why:  Nested blocks or sibling scopes could theoretically define structs
        #       with the same bare name; counter prevents collision (per mrustc DefId).
        self._local_struct_counter: int = 0
        # What: Map from bare local struct name to its scoped registration name.
        # Why:  When _lower_struct_expr encounters a struct literal, it needs to map
        #       the bare name (from source) to the scoped name (in struct_fields) so
        #       the local's type carries the scoped name for field resolution.
        self._local_struct_names: Dict[str, str] = {}
        # What: Monotonic counter for closure synthetic fn naming.
        # Why:  Each closure within a function gets a unique deterministic name
        #       based on the enclosing function + counter. Determinism matters for
        #       bit-identical Stage 2 vs Stage 3 bootstrap verification.
        self._closure_counter: int = 0
        # What: Capturing-closure (Phase 1) bookkeeping -- parallel lists keyed by
        #       the closure-value local (env pointer). Mirrors mir/lower.ub's
        #       FnLowerer.cap_var_locals / cap_var_names / cap_var_ncaps.
        # Why:  A capturing closure `let f = |x| x+n` reifies to a heap env {n};
        #       the call site `f(x)` must DIRECT-call the lifted __closure fn with
        #       the env fields threaded as leading args (defunctionalization).
        self._cap_var_locals: List[int] = []
        self._cap_var_names: List[str] = []
        self._cap_var_ncaps: List[int] = []
        # What: Per-vec STORAGE-MODE registry -- locals that are BYTE-PACKED (grown by
        #       push_byte, 1 byte/elem) rather than word-stored (8 bytes/elem). Mirrors
        #       mir/lower.ub's FnLowerer.bytepacked_vec_locals (same shape as the proven
        #       slice_qword_locals per-source shadow).
        # Why:  `for x in &vec![1u8,..]` desugars to a counted index loop whose stride
        #       MUST match the actual storage width. Keying stride on the u8 TYPE is wrong
        #       (a Vec<u8> grown by plain `push` is word-stored). This registry keys the
        #       for-vec stride on STORAGE, populated at the exact push_byte decision sites
        #       and consulted in _lower_for_vec. Default (not-in-registry) = word-stride 8,
        #       identical to prior behavior -- so word-stored buffers stay stride-8 and
        #       canon == stage2 is preserved.
        self._bytepacked_vec_locals: List[int] = []

    def lower_fn_body(self, item_fn: ast.ItemFn) -> MirBody:
        """
        What: Lower an entire function body to MIR.
        Why:  Creates the return local (_0), parameter locals, then lowers
              the body expression into basic blocks.
        """
        # What: Run type inference to get concrete types.
        param_pairs, ret_ty = infer_fn(item_fn, self.type_ctx)

        # What: B7 D3 -- remember the enclosing fn's declared return type so
        #       _lower_try can decide whether `?` must invoke From::from (the inner
        #       Result's Err type differs from this fn's Err type). Mirrors
        #       mir/lower.ub's FnLowerer.return_ty field.
        self.return_ty = self.type_ctx.resolve(ret_ty)

        # What: Create return local (_0).
        self.body.new_local(ret_ty, Mutability.IMMUT, name="_return")

        # What: Create parameter locals.
        # Why:  Pass 2.24q56 -- also bind parameter names in type_ctx so that
        #       _lower_method_call can re-infer receiver types during lowering.
        #       Without this, `self.field.to_le_bytes()` can't resolve `self` to
        #       its struct type, causing all to_le_bytes calls to emit bare symbols
        #       instead of type-qualified names (u16::to_le_bytes, etc.).
        for name, ty in param_pairs:
            local_id = self.body.new_local(ty, Mutability.IMMUT, name=name)
            if name:
                self.name_to_local[name] = local_id
                self.type_ctx.bind(name, ty)
        self.body.arg_count = len(param_pairs)

        # What: Create entry block.
        entry = self.body.new_block()
        self.current_block = entry

        # What: Lower the body.
        if item_fn.body:
            result_place = self._lower_expr(item_fn.body)
            # What: Assign the result to _0 (return local).
            if result_place is not None:
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=0),
                        Rvalue.use(Operand.copy(result_place)),
                        source_info=item_fn.span,
                    ),
                )
            # What: Add return terminator.
            self.body.set_terminator(
                self.current_block,
                Terminator.return_(source_info=item_fn.span),
            )
        else:
            self.body.set_terminator(
                self.current_block,
                Terminator.return_(source_info=item_fn.span),
            )

        return self.body

    # -----------------------------------------------------------------
    # Expression Lowering
    # -----------------------------------------------------------------

    def _lower_expr(self, expr: ast.Expr) -> Optional[Place]:
        """
        What: Lower an AST expression to MIR statements + a result Place.
        Why:  Each sub-expression gets decomposed into a temporary local.
              The function returns the Place holding the result.
        """
        if expr is None:
            return None

        tag = expr.tag
        span = expr.span

        if tag == "Lit":
            return self._lower_lit(expr, span)

        if tag == "Path":
            return self._lower_path_expr(expr, span)

        if tag == "Binary":
            return self._lower_binary(expr.data, span)

        if tag == "Unary":
            return self._lower_unary(expr.data, span)

        if tag == "Call":
            return self._lower_call(expr.data, span)

        if tag == "MethodCall":
            return self._lower_method_call(expr.data, span)

        if tag == "Field":
            return self._lower_field(expr.data, span)

        if tag == "Index":
            return self._lower_index(expr.data, span)

        if tag == "Tuple":
            return self._lower_tuple(expr.data or [], span)

        if tag == "Array":
            return self._lower_array(expr.data or [], span)

        if tag == "Repeat":
            return self._lower_repeat(expr.data, span)

        if tag == "Struct":
            return self._lower_struct_expr(expr.data, span)

        if tag == "Block":
            return self._lower_block(expr.data, span)

        if tag == "If":
            return self._lower_if(expr.data, span)

        if tag == "While":
            return self._lower_while(expr.data, span)

        if tag == "For":
            return self._lower_for(expr.data, span)

        if tag == "Loop":
            return self._lower_loop(expr.data, span)

        if tag == "Match":
            return self._lower_match(expr.data, span)

        if tag == "Break":
            return self._lower_break(expr.data, span)

        if tag == "Continue":
            return self._lower_continue(expr.data, span)

        if tag == "Return":
            return self._lower_return(expr.data, span)

        if tag == "Ref":
            return self._lower_ref(expr.data, span)

        if tag == "Deref":
            return self._lower_deref(expr.data, span)

        if tag == "As":
            return self._lower_as(expr.data, span)

        if tag == "Closure":
            return self._lower_closure(expr.data, span)

        if tag == "Try":
            return self._lower_try(expr.data, span)

        if tag == "Assign" or tag == "AssignOp":
            return self._lower_assign(expr, span)

        if tag == "Paren":
            return self._lower_expr(expr.data)

        if tag == "Range":
            return self._lower_range(expr.data, span)

        if tag == "Await":
            return self._lower_await(expr.data, span)

        if tag == "AsyncBlock":
            return self._lower_async_block(expr.data, span)

        # What: Unrecognized expression -- create a placeholder temp.
        ty = self.type_ctx.fresh_infer()
        tmp = self.body.new_temp(ty, span)
        return Place(local=tmp)

    # -----------------------------------------------------------------
    # Expression Lowering: Specific Cases
    # -----------------------------------------------------------------

    def _lower_lit(self, expr: ast.Expr, span: Optional[Span]) -> Place:
        """What: Lower a literal to a constant assignment to a temp."""
        lit = expr.data
        inferred_ty, _ = infer_expr(expr, self.type_ctx)
        ty = self.type_ctx.resolve(inferred_ty)

        # What: Convert LitKind to Const.
        lit_tag = lit.tag if hasattr(lit, "tag") else "Int"
        lit_val = lit.value if hasattr(lit, "value") else 0

        if lit_tag == "Int":
            const = Const.scalar(lit_val, ty)
        elif lit_tag == "Float":
            const = Const.scalar(lit_val, ty)
        elif lit_tag == "Bool":
            const = Const.scalar(lit_val, ty)
        elif lit_tag in ("String", "RawString"):
            const = Const.scalar(lit_val, ty)
        elif lit_tag == "Char":
            const = Const.scalar(lit_val, ty)
        # What: Byte literals (b'\n', b'A', etc.) carry their integer byte value.
        # Why:  Bug L fix. Without this case, byte literals default to 0. The lexer's
        #       advance() method compares as_bytes()[pos] against b'\n' (=10) to track
        #       newlines. With value 0, the newline check always fails, making line/col
        #       tracking stuck on line 1.
        elif lit_tag == "Byte":
            const = Const.scalar(lit_val, ty)
        elif lit_tag == "ByteString":
            const = Const.scalar(lit_val, ty)
        else:
            const = Const.scalar(0, ty)

        tmp = self.body.new_temp(ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.constant(const)),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    # -----------------------------------------------------------------
    # format! general desugar (mirrors mir/lower.ub fmt_* helpers)
    # -----------------------------------------------------------------

    def _fmt_scan_holes(self, fmt: str) -> Tuple[bool, int]:
        """What: Validate a format string is composed ONLY of literals, `{{`,
        `}}`, bare `{}` holes, and `{:?}` Debug holes; return (ok, hole_count).
        Any OTHER `{` (e.g. `{:x}`/width/precision/`{0}`) or a lone `}` ->
        ok=False (falls to the safe empty String). Mirrors fmt_scan_holes."""
        n = len(fmt)
        i = 0
        holes = 0
        ok = True
        while i < n and ok:
            b = ord(fmt[i])
            if b == 123:  # '{'
                if i + 1 < n and ord(fmt[i + 1]) == 123:
                    i += 2
                elif i + 1 < n and ord(fmt[i + 1]) == 125:
                    holes += 1
                    i += 2
                elif (i + 3 < n and ord(fmt[i + 1]) == 58
                      and ord(fmt[i + 2]) == 63 and ord(fmt[i + 3]) == 125):
                    # `{:?}` Debug spec -> a valid hole (int/&str rendered by the
                    # build loop). Other specs still fail scan -> safe empty.
                    holes += 1
                    i += 4
                else:
                    ok = False
            elif b == 125:  # '}'
                if i + 1 < n and ord(fmt[i + 1]) == 125:
                    i += 2
                else:
                    ok = False
            else:
                i += 1
        return (ok, holes)

    def _fmt_expr_is_int(self, e) -> bool:
        """What: Non-emitting classify: is `e` an int literal or a local of
        integer type? Mirrors fmt_expr_is_int (lookup_local+local_ty_at)."""
        if hasattr(e, "tag") and e.tag == "Lit" and hasattr(e.data, "tag"):
            if e.data.tag in ("Int", "Byte"):
                return True
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and lty.tag in ("Int", "UInt"):
                        return True
        return False

    def _fmt_expr_is_str(self, e) -> bool:
        """What: Non-emitting classify: is `e` a string/raw-string literal, or a
        local of &str/String type? Mirrors fmt_expr_is_str (Self::ty_is_stringy);
        the local-type check reuses the _extract_type_name in ("String","str")
        lockstep already used by _operand_is_stringy."""
        if hasattr(e, "tag") and e.tag == "Lit" and hasattr(e.data, "tag"):
            if e.data.tag in ("String", "RawString"):
                return True
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and _extract_type_name(lty) in ("String", "str"):
                        return True
        return False

    # What: bool-valued expression SHAPES that need no type inference, shared by
    #       _fmt_expr_is_bool. Comparison and logical operators always yield bool
    #       in well-typed code whatever their operands are. Arithmetic/bitwise ops
    #       are deliberately ABSENT: `a & b` is bool only when both operands are,
    #       and misjudging it would render an integer as "true"/"false" -- a new
    #       silent-wrong worse than the one being fixed.
    _FMT_BOOL_BINOPS = frozenset(
        ("Eq", "Ne", "Lt", "Gt", "Le", "Ge", "And", "Or"))

    def _fmt_expr_is_bool(self, e) -> bool:
        """What: Non-emitting classify: is `e` a bool literal, a local of bool
        type, or a COMPUTED bool rvalue (`n > 3`, `a && b`, `!x`)? Mirrors
        fmt_expr_is_bool (lookup_local + mir_ty_is_bool).

        Why:  Without the rvalue arms a computed bool failed classification,
              _fmt_build_string bailed, and the format! None arm handed back an
              EMPTY String -- rc 0 with "" where "true" belonged. This is the same
              rvalue widening the integer sibling already has.

        DIVERGENCE (mir/lower.ub is AHEAD here, deliberately): the .ub classifier
        also resolves a bool-returning METHOD via TypeContext.lookup_method_ret.
        That registry has no counterpart in this file (this file likewise lacks
        the whole fmt_arg_int_ty computed-INT inference the .ub side grew), so the
        method arm is NOT mirrored rather than inventing unverifiable plumbing.
        The .ub side is the one that builds canon; the self-compiler's own sources
        contain ZERO format! call sites, so this gap cannot affect the bootstrap.
        """
        if hasattr(e, "tag") and e.tag == "Lit" and hasattr(e.data, "tag"):
            if e.data.tag == "Bool":
                return True
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and (lty.tag == "Bool"
                                            or _extract_type_name(lty) == "bool"):
                        return True
        # `( <bool> )` -- peel the paren.
        if hasattr(e, "tag") and e.tag == "Paren":
            return self._fmt_expr_is_bool(e.data)
        # Comparison / logical operator -> always bool.
        if hasattr(e, "tag") and e.tag == "Binary" and isinstance(e.data, dict):
            op = e.data.get("op")
            if op is not None and getattr(op, "tag", None) in self._FMT_BOOL_BINOPS:
                return True
        # `!x` is bool ONLY when x is bool -- on an integer `!` is bitwise NOT and
        # yields an integer, so recurse instead of returning true (keeps `!5` out).
        if hasattr(e, "tag") and e.tag == "Unary" and isinstance(e.data, dict):
            op = e.data.get("op")
            if op is not None and getattr(op, "tag", None) == "Not":
                inner = e.data.get("expr")
                if inner is not None:
                    return self._fmt_expr_is_bool(inner)
        return False

    def _fmt_expr_is_char(self, e) -> bool:
        """What: Non-emitting classify: is `e` a char literal or a local of char
        type? Mirrors fmt_expr_is_char (lookup_local + mir_ty_is_char)."""
        if hasattr(e, "tag") and e.tag == "Lit" and hasattr(e.data, "tag"):
            if e.data.tag == "Char":
                return True
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and (lty.tag == "Char"
                                            or _extract_type_name(lty) == "char"):
                        return True
        return False

    def _fmt_expr_is_float(self, e) -> bool:
        """What: Non-emitting classify: is `e` a float literal or a local of
        float type? Mirrors fmt_expr_is_float (lookup_local + mir_ty_is_float)."""
        if hasattr(e, "tag") and e.tag == "Lit" and hasattr(e.data, "tag"):
            if e.data.tag == "Float":
                return True
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and (lty.tag == "Float"
                                            or _extract_type_name(lty) in ("f64", "f32")):
                        return True
        return False

    def _fmt_ty_is_flat_scalar_struct(self, ty) -> bool:
        """What: Is `ty` a derive(Debug)-renderable struct? Thin wrapper over the
        depth-bounded recursive _fmt_ty_is_debug_struct (depth 0). Mirrors
        fmt_ty_is_flat_scalar_struct."""
        return self._fmt_ty_is_debug_struct(ty, 0)

    def _fmt_ty_is_debug_struct(self, ty, depth) -> bool:
        """What: Is `ty` a derive(Debug)-renderable struct -- registered in
        struct_fields with >=1 field, every field being EITHER a scalar OR itself
        a debug-renderable struct (recurse). Depth-bounded (>8 -> False) to refuse
        cyclic/self-referential types. A non-scalar non-struct field (Vec/Option/
        enum/tuple/array/Box/&ref) makes this False so the arg falls through to the
        safe empty-String path. Mirrors fmt_ty_is_debug_struct."""
        if depth > 8:
            return False
        if ty.tag != "Path":
            return False
        name = _extract_type_name(ty)
        fields = self.type_ctx.struct_fields.get(name)
        if fields is None:
            return False
        if len(fields) < 1:
            return False
        for (_fname, fty) in fields:
            if not (_fmt_ty_is_scalar(fty)
                    or self._fmt_ty_is_debug_struct(fty, depth + 1)):
                return False
        return True

    def _fmt_expr_is_struct(self, e) -> bool:
        """What: Non-emitting classify: is `e` a single-segment path local whose
        type is a flat scalar-field struct? Mirrors fmt_expr_is_struct."""
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and self._fmt_ty_is_flat_scalar_struct(lty):
                        return True
        return False

    def _fmt_struct_name_of_expr(self, e) -> str:
        """What: The struct type name of a single-segment path local (or "" if
        not a struct-typed local). Mirrors fmt_struct_name_of_expr."""
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and lty.tag == "Path":
                        return _extract_type_name(lty)
        return ""

    def _fmt_emit_lit_str(self, res_local, s: str,
                          span: Optional[Span]) -> None:
        """What: push_str a literal string segment onto res_local. Mirrors
        fmt_emit_lit_str."""
        self._fmt_emit_concat(res_local, self._fmt_lower_str_lit(s, span), span)

    def _fmt_emit_scalar_by_ty(self, res_local, place: Place, fty,
                               span: Optional[Span]) -> None:
        """What: Render a scalar VALUE (at `place`, of type `fty`) in Debug form
        onto res_local -- the per-field renderer used by struct Debug. int->
        decimal, bool->true/false, char->'c' (quoted), float->dtoa, &str/String->
        "s" (quoted). Mirrors fmt_emit_scalar_by_ty (a Ty-keyed sibling of the
        expr-keyed inline dispatch in _fmt_build_string; kept separate so the
        working top-level path is not perturbed)."""
        if fty.tag in ("Int", "UInt"):
            to_tmp = self.body.new_temp(Ty.mk_path("String"), span)
            ts_cont = self.body.new_block()
            self.body.set_terminator(
                self.current_block,
                Terminator.call(
                    func=Operand.constant(Const.unevaluated("i64::to_string")),
                    args=[Operand.copy(place)],
                    destination=Place(local=to_tmp),
                    target=ts_cont,
                    source_info=span,
                ),
            )
            self.current_block = ts_cont
            self._fmt_emit_concat(res_local, Place(local=to_tmp), span)
        elif fty.tag == "Bool" or _extract_type_name(fty) == "bool":
            true_blk = self.body.new_block()
            false_blk = self.body.new_block()
            join_blk = self.body.new_block()
            self.body.set_terminator(
                self.current_block,
                Terminator.switch_int(
                    Operand.copy(place),
                    SwitchTargets(values=[(1, true_blk)], otherwise=false_blk),
                    source_info=span,
                ),
            )
            self.current_block = true_blk
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("true", span), span)
            self.body.set_terminator(
                self.current_block, Terminator.goto(join_blk, source_info=span))
            self.current_block = false_blk
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("false", span), span)
            self.body.set_terminator(
                self.current_block, Terminator.goto(join_blk, source_info=span))
            self.current_block = join_blk
        elif fty.tag == "Char" or _extract_type_name(fty) == "char":
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("'", span), span)
            self._fmt_emit_push_char(res_local, place, span)
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("'", span), span)
        elif fty.tag == "Float" or _extract_type_name(fty) in ("f64", "f32"):
            self._fmt_emit_float(res_local, place, span)
        else:
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("\"", span), span)
            self._fmt_emit_concat(res_local, place, span)
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit("\"", span), span)

    def _fmt_struct_name_of_ty(self, ty) -> str:
        """What: The struct type name of a Ty::Path (or "" for any non-Path ty:
        Ref/Tuple/Array/etc.). Used to recurse into a struct-typed field during
        derive(Debug). Mirrors fmt_struct_name_of_ty."""
        if ty.tag == "Path":
            return _extract_type_name(ty)
        return ""

    def _fmt_emit_struct(self, res_local, arg_place: Place, e,
                         span: Optional[Span]) -> None:
        """What: Render the struct-typed expr `e` at `arg_place` in single-line
        derive(Debug) form. Resolves the struct name from `e` then delegates to
        the name-driven recursive core. Mirrors fmt_emit_struct."""
        sname = self._fmt_struct_name_of_expr(e)
        self._fmt_emit_struct_named(res_local, arg_place, sname, span)

    def _fmt_emit_struct_named(self, res_local, arg_place: Place, sname,
                               span: Optional[Span]) -> None:
        """What: Render struct `sname` at `arg_place` in single-line derive(Debug)
        form: `Name { field: val, field: val }`. Each field VALUE is a `arg.fieldN`
        Place; a SCALAR field is rendered by its type, a STRUCT-typed field
        RECURSES into this same core (nested `Name { ... }`). Mirrors
        fmt_emit_struct_named."""
        fields = list(self.type_ctx.struct_fields.get(sname) or [])
        self._fmt_emit_lit_str(res_local, sname, span)
        self._fmt_emit_lit_str(res_local, " { ", span)
        efi = 0
        while efi < len(fields):
            if efi > 0:
                self._fmt_emit_lit_str(res_local, ", ", span)
            self._fmt_emit_lit_str(res_local, fields[efi][0], span)
            self._fmt_emit_lit_str(res_local, ": ", span)
            fty = fields[efi][1]
            if _fmt_ty_is_scalar(fty):
                fproj = list(arg_place.projection) + [PlaceElem.field(efi)]
                fplace = Place(local=arg_place.local, projection=fproj)
                self._fmt_emit_scalar_by_ty(res_local, fplace, fty, span)
            else:
                fsub_name = self._fmt_struct_name_of_ty(fty)
                if len(fsub_name) > 0:
                    # Materialize the struct-typed field into a fresh temp via a
                    # single-Field Copy (mirrors _lower_field), then recurse on
                    # the temp's FLAT place. A raw multi-element Field projection
                    # would mis-resolve the inner offset against the outer type.
                    sub_tmp = self.body.new_temp(fty, span)
                    cproj = list(arg_place.projection) + [PlaceElem.field(efi, fty)]
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=sub_tmp),
                            Rvalue.use(Operand.copy(Place(
                                local=arg_place.local, projection=cproj))),
                            source_info=span,
                        ),
                    )
                    self._fmt_emit_struct_named(
                        res_local, Place(local=sub_tmp), fsub_name, span)
            efi += 1
        self._fmt_emit_lit_str(res_local, " }", span)

    def _fmt_ty_is_scalar_enum(self, ty) -> bool:
        """What: Is `ty` an enum (registered in enum_variants) EVERY variant of
        which has ALL-scalar payload fields (unit variants trivially pass)?
        First-cut derive(Debug) restriction -- if ANY variant has a non-scalar
        payload (nested enum/struct, Vec, Box, Option, tuple) the WHOLE enum is
        refused so the arg falls through to the safe empty-String path. Mirrors
        fmt_ty_is_scalar_enum. Reads via the enum_variants_get accessor (a plain-
        `self` TypeContext receiver) so the .ub self-host lowers a real HashMap
        get, not a Vec index (nested-field container-dispatch collision)."""
        if ty.tag != "Path":
            return False
        name = _extract_type_name(ty)
        variants = self.type_ctx.enum_variants_get(name)
        if variants is None:
            return False
        for (_vname, _vkind, vfields) in variants:
            for (_fname, fty) in vfields:
                if not _fmt_ty_is_scalar(fty):
                    return False
        return True

    def _fmt_expr_is_enum(self, e) -> bool:
        """What: Non-emitting classify: is `e` a single-segment path local whose
        type is an all-scalar-payload enum? Mirrors fmt_expr_is_enum."""
        if hasattr(e, "tag") and e.tag == "Path":
            p = e.data
            if len(p.segments) == 1:
                nm = p.segments[0].ident
                if nm in self.name_to_local:
                    lty = self._local_type(self.name_to_local[nm])
                    if lty is not None and self._fmt_ty_is_scalar_enum(lty):
                        return True
        return False

    def _fmt_emit_enum(self, res_local, arg_place: Place, e,
                       span: Optional[Span]) -> None:
        """What: Render an enum at `arg_place` in derive(Debug) form -- variant
        NAME ONLY (no enum-name prefix), matching Rust derive(Debug): unit ->
        `Name`; tuple -> `Name(v, ...)`; struct -> `Name { f: v, ... }`.
        Dispatch is a SwitchInt over Rvalue::Discriminant (the SAME runtime tag
        the match lowering uses, resolved via lookup_variant_disc); each payload
        VALUE is a `arg.field(idx+1)` Place (tag at field 0) rendered by its
        scalar type. Mirrors fmt_emit_enum."""
        ename = self._fmt_struct_name_of_expr(e)
        variants = list(self.type_ctx.enum_variants_get(ename) or [])
        discr_local = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=discr_local),
                Rvalue.discriminant(
                    Place(local=arg_place.local,
                          projection=list(arg_place.projection)))))
        join_blk = self.body.new_block()
        fallback_blk = self.body.new_block()
        variant_blocks = []
        sw_values = []
        vi = 0
        while vi < len(variants):
            vblk = self.body.new_block()
            variant_blocks.append(vblk)
            dv = vi
            d = self.type_ctx.lookup_variant_disc(ename, variants[vi][0])
            if d is not None:
                dv = d
            sw_values.append((dv, vblk))
            vi += 1
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(
                Operand.copy(Place(local=discr_local)),
                SwitchTargets(values=sw_values, otherwise=fallback_blk),
                source_info=span,
            ),
        )
        self.current_block = fallback_blk
        self.body.set_terminator(
            self.current_block, Terminator.goto(join_blk, source_info=span))
        vj = 0
        while vj < len(variants):
            self.current_block = variant_blocks[vj]
            vname = variants[vj][0]
            vkind = variants[vj][1]
            vfields = variants[vj][2]
            nvf = len(vfields)
            self._fmt_emit_lit_str(res_local, vname, span)
            if vkind == "Tuple":
                self._fmt_emit_lit_str(res_local, "(", span)
                tfi = 0
                while tfi < nvf:
                    if tfi > 0:
                        self._fmt_emit_lit_str(res_local, ", ", span)
                    tproj = list(arg_place.projection) + [
                        PlaceElem.field(tfi + 1)]
                    tplace = Place(local=arg_place.local, projection=tproj)
                    self._fmt_emit_scalar_by_ty(
                        res_local, tplace, vfields[tfi][1], span)
                    tfi += 1
                self._fmt_emit_lit_str(res_local, ")", span)
            elif vkind == "Struct":
                self._fmt_emit_lit_str(res_local, " { ", span)
                sfi = 0
                while sfi < nvf:
                    if sfi > 0:
                        self._fmt_emit_lit_str(res_local, ", ", span)
                    sfname = vfields[sfi][0] if vfields[sfi][0] is not None else ""
                    self._fmt_emit_lit_str(res_local, sfname, span)
                    self._fmt_emit_lit_str(res_local, ": ", span)
                    sproj = list(arg_place.projection) + [
                        PlaceElem.field(sfi + 1)]
                    splace = Place(local=arg_place.local, projection=sproj)
                    self._fmt_emit_scalar_by_ty(
                        res_local, splace, vfields[sfi][1], span)
                    sfi += 1
                self._fmt_emit_lit_str(res_local, " }", span)
            self.body.set_terminator(
                self.current_block, Terminator.goto(join_blk, source_info=span))
            vj += 1
        self.current_block = join_blk

    def _fmt_emit_frac_digit(self, res_local, frac_place: Place, div: int,
                             span: Optional[Span]) -> None:
        """What: Push the decimal digit `(frac/div)%10` (as an ASCII byte) onto
        res_local via String::push. Mirrors fmt_emit_frac_digit."""
        q = self.body.new_temp(Ty.mk_int(IntTy.I64), span)
        self.body.push_stmt(self.current_block, Statement.assign(
            Place(local=q),
            Rvalue.binary_op(MirBinOp.DIV, Operand.copy(frac_place),
                             Operand.constant(Const.scalar(div, Ty.mk_int(IntTy.I64)))),
            source_info=span))
        d = self.body.new_temp(Ty.mk_int(IntTy.I64), span)
        self.body.push_stmt(self.current_block, Statement.assign(
            Place(local=d),
            Rvalue.binary_op(MirBinOp.REM, Operand.copy(Place(local=q)),
                             Operand.constant(Const.scalar(10, Ty.mk_int(IntTy.I64)))),
            source_info=span))
        ch = self.body.new_temp(Ty.mk_char(), span)
        self.body.push_stmt(self.current_block, Statement.assign(
            Place(local=ch),
            Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=d)),
                             Operand.constant(Const.scalar(48, Ty.mk_int(IntTy.I64)))),
            source_info=span))
        self._fmt_emit_push_char(res_local, Place(local=ch), span)

    def _fmt_emit_float(self, res_local, arg_place: Place,
                        span: Optional[Span]) -> None:
        """What: Render an f64 (or f32, which UBELoER carries as its f64 widening)
        as a SHORTEST-ROUND-TRIP decimal String, byte-identical to Rust's Display.

        The whole render is delegated to __ubeloer_fmt_f64_str, an exact-integer
        Dragon4 (Steele-White) renderer emitted as a flat machine-code blob by BOTH
        sides: emit/elf/crate_to_elf.ub's emit_fmt_f64_body (stage2, and so every
        binary either compiler emits) and builder.py's _fmt_f64_blob_asm (canon's
        own binary). Both mirrors are GENERATED from one compile of
        emit/runtime/fmt_f64_shortest.c by emit/runtime/gen_fmt_f64_blob.py, so they
        cannot drift; `gen_fmt_f64_blob.py --check` re-derives and diffs them.

        What this replaced: a bounded-precision TRUNCATING dtoa (integer part via
        i64::to_string plus at most 6 fractional digits) wrapped in hand-rolled
        guards for NaN, the sign, infinity and a 2^53 exactness split. All of those
        concerns now live inside the blob, which handles them exactly -- NaN of
        either sign -> "NaN", +/-inf -> "inf"/"-inf", -0.0 -> "-0" -- so the 671333b
        non-finite/-0.0 behaviour is PRESERVED, just relocated. The truncation limits
        go with it: 5e-7 rendered "0" and now renders "0.0000005"; |x| >= 2^63
        rendered garbage from a saturating cast and now renders the full positional
        expansion; above ~1.8e17 the old renderer emitted more significant digits
        than Rust and now emits Rust's shortest form.

        The bits are taken by a bare Rvalue.use, NOT a cast: UBELoER holds an f64 in
        a general-purpose register as its raw IEEE-754 bit pattern, so f64 -> u64 is
        a zero-instruction reinterpret (exactly what f64::to_bits lowers to). A
        Rvalue.cast would emit cvttsd2si and CONVERT -- 1.5 would arrive as 1.

        The CALLER allocates because the blob must stay RELOCATION-FREE -- that is
        the property that lets both sides emit it as flat bytes with no linker
        machinery in .ub. 1104 bytes covers the worst case (4 header + 1078 digits
        for 5e-324 + NUL).

        The helper returns its buffer, so the String binds straight to the call's
        destination and `buf` never stays live across the call -- a deliberate dodge
        of the slot-allocator defect where a local defined before a Call and read
        only after a later branch join is treated as dead across it. This body is
        also entirely straight-line so that defect has no branch join to fire on.

        NOT IN SCOPE: the {:.N} precision path is untouched (separate half-even bug).
        Mirrors fmt_emit_float in mir/lower.ub."""
        buf = self.body.new_temp(Ty.mk_uint(UIntTy.U64), span)
        alloc_cont = self.body.new_block()
        self.body.set_terminator(self.current_block, Terminator.call(
            func=Operand.constant(Const.unevaluated("__ubeloer_alloc")),
            args=[Operand.constant(Const.scalar(1104, Ty.mk_int(IntTy.I64))),
                  Operand.constant(Const.scalar(16, Ty.mk_int(IntTy.I64)))],
            destination=Place(local=buf), target=alloc_cont, source_info=span))
        self.current_block = alloc_cont
        bits = self.body.new_temp(Ty.mk_uint(UIntTy.U64), span)
        self.body.push_stmt(self.current_block, Statement.assign(
            Place(local=bits), Rvalue.use(Operand.copy(arg_place)),
            source_info=span))
        s = self.body.new_temp(Ty.mk_path("String"), span)
        fmt_cont = self.body.new_block()
        self.body.set_terminator(self.current_block, Terminator.call(
            func=Operand.constant(Const.unevaluated("__ubeloer_fmt_f64_str")),
            args=[Operand.copy(Place(local=bits)), Operand.copy(Place(local=buf))],
            destination=Place(local=s), target=fmt_cont, source_info=span))
        self.current_block = fmt_cont
        self._fmt_emit_concat(res_local, Place(local=s), span)

    def _fmt_lower_str_lit(self, s: str, span: Optional[Span]) -> Place:
        """What: Lower a literal string SEGMENT to a Place via the standard
        string-literal path (so it serializes identically to every other
        string literal). Mirrors `self.lower_lit(ast::LitKind::String(seg))`."""
        return self._lower_lit(ast.Expr.Lit(ast.LitKind.String_(s)), span)

    def _fmt_emit_concat(self, res_local, append: Place,
                         span: Optional[Span]) -> None:
        """What: Emit `res_local = push_str(res_local, append)` (push_str binds
        to __ubeloer_str_concat, returns a NEW String ptr written back).
        Mirrors fmt_emit_concat."""
        result_tmp = self.body.new_temp(Ty.mk_path("String"), span)
        cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("push_str")),
                args=[Operand.copy(Place(local=res_local)),
                      Operand.copy(append)],
                destination=Place(local=result_tmp),
                target=cont,
                source_info=span,
            ),
        )
        self.current_block = cont
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=res_local),
                Rvalue.use(Operand.copy(Place(local=result_tmp))),
                source_info=span,
            ),
        )

    def _fmt_emit_push_char(self, res_local, char_place: Place,
                            span: Optional[Span]) -> None:
        """What: Emit `res_local = String::push(res_local, char)` (String::push
        binds to __ubeloer_string_push, appends the char's low byte, returns a
        NEW String ptr written back). Mirrors fmt_emit_push_char."""
        result_tmp = self.body.new_temp(Ty.mk_path("String"), span)
        cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("String::push")),
                args=[Operand.copy(Place(local=res_local)),
                      Operand.copy(char_place)],
                destination=Place(local=result_tmp),
                target=cont,
                source_info=span,
            ),
        )
        self.current_block = cont
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=res_local),
                Rvalue.use(Operand.copy(Place(local=result_tmp))),
                source_info=span,
            ),
        )

    def _fmt_build_string(self, args, span: Optional[Span]) -> Optional[Place]:
        """What: Desugar `format!(<str-lit>, ints...)` into a real *String built
        by String::new() + push_str per literal segment / rendered int arg.
        Returns None (fall through) if unhandleable. Mirrors fmt_build_string."""
        if len(args) < 1:
            return None
        _fmt = args[0]
        if not (hasattr(_fmt, "tag") and _fmt.tag == "Lit"
                and hasattr(_fmt.data, "tag")
                and _fmt.data.tag in ("String", "RawString")):
            return None
        fmt_str = _fmt.data.value
        scan_ok, holes = self._fmt_scan_holes(fmt_str)
        if not scan_ok:
            return None
        if holes != len(args) - 1:
            return None
        # PHASE 2: classify each value arg as int OR &str/String (non-emitting).
        # A hole that is neither falls through to the safe empty-String path.
        for k in range(1, len(args)):
            if not (self._fmt_expr_is_int(args[k])
                    or self._fmt_expr_is_str(args[k])
                    or self._fmt_expr_is_bool(args[k])
                    or self._fmt_expr_is_char(args[k])
                    or self._fmt_expr_is_float(args[k])
                    or self._fmt_expr_is_struct(args[k])
                    or self._fmt_expr_is_enum(args[k])):
                return None
        # PHASE 3 (committed): lower value args in order.
        arg_places = []
        for k in range(1, len(args)):
            p = self._lower_expr(args[k])
            arg_places.append(p if p is not None else Place(local=0))
        # String::new() -> res_local.
        res_local = self.body.new_temp(Ty.mk_path("String"), span)
        new_cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("String::new")),
                args=[],
                destination=Place(local=res_local),
                target=new_cont,
                source_info=span,
            ),
        )
        self.current_block = new_cont
        seg = ""
        fi = 0
        fn2 = len(fmt_str)
        arg_k = 0
        while fi < fn2:
            fb = ord(fmt_str[fi])
            if fb == 123:  # '{'
                if fi + 1 < fn2 and ord(fmt_str[fi + 1]) == 123:
                    seg += "{"
                    fi += 2
                else:
                    # `{:?}` Debug spec is signalled by ':' after '{' (the scanner
                    # already validated the full `{:?}` shape); plain `{}` Display
                    # otherwise. int Debug == Display; &str/String Debug wraps in "".
                    is_debug = (fi + 1 < fn2 and ord(fmt_str[fi + 1]) == 58)
                    if len(seg) > 0:
                        self._fmt_emit_concat(
                            res_local, self._fmt_lower_str_lit(seg, span), span)
                        seg = ""
                    if self._fmt_expr_is_int(args[arg_k + 1]):
                        # int: decimal via i64::to_string for both {} and {:?}.
                        to_tmp = self.body.new_temp(Ty.mk_path("String"), span)
                        ts_cont = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.call(
                                func=Operand.constant(
                                    Const.unevaluated("i64::to_string")),
                                args=[Operand.copy(arg_places[arg_k])],
                                destination=Place(local=to_tmp),
                                target=ts_cont,
                                source_info=span,
                            ),
                        )
                        self.current_block = ts_cont
                        self._fmt_emit_concat(
                            res_local, Place(local=to_tmp), span)
                    elif self._fmt_expr_is_bool(args[arg_k + 1]):
                        # bool: render "true"/"false" by branching on the value.
                        # Debug == Display for bool (no quote-wrapping).
                        true_blk = self.body.new_block()
                        false_blk = self.body.new_block()
                        join_blk = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.switch_int(
                                Operand.copy(arg_places[arg_k]),
                                SwitchTargets(values=[(1, true_blk)],
                                              otherwise=false_blk),
                                source_info=span,
                            ),
                        )
                        self.current_block = true_blk
                        self._fmt_emit_concat(
                            res_local, self._fmt_lower_str_lit("true", span), span)
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.goto(join_blk, source_info=span))
                        self.current_block = false_blk
                        self._fmt_emit_concat(
                            res_local, self._fmt_lower_str_lit("false", span), span)
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.goto(join_blk, source_info=span))
                        self.current_block = join_blk
                    elif self._fmt_expr_is_char(args[arg_k + 1]):
                        # char: Display pushes the raw char byte; Debug wraps it
                        # in single-quotes (`A` -> `'A'`) via String::push.
                        if is_debug:
                            self._fmt_emit_concat(
                                res_local, self._fmt_lower_str_lit("'", span), span)
                        self._fmt_emit_push_char(
                            res_local, arg_places[arg_k], span)
                        if is_debug:
                            self._fmt_emit_concat(
                                res_local, self._fmt_lower_str_lit("'", span), span)
                    elif self._fmt_expr_is_float(args[arg_k + 1]):
                        # float: render via bounded-precision truncating dtoa
                        # (Display form; {:?} whole-number ".0" suffix is a follow-on).
                        self._fmt_emit_float(res_local, arg_places[arg_k], span)
                    elif self._fmt_expr_is_struct(args[arg_k + 1]):
                        # flat scalar-field struct: single-line derive(Debug) form
                        # `Name { field: val, ... }`. Renders identically for {} and
                        # {:?} (structs have no Display; the {:?} spec is the target).
                        self._fmt_emit_struct(
                            res_local, arg_places[arg_k], args[arg_k + 1], span)
                    elif self._fmt_expr_is_enum(args[arg_k + 1]):
                        # all-scalar-payload enum: derive(Debug) variant form
                        # `Name` / `Name(v, ...)` / `Name { f: v, ... }` (variant
                        # name only, no enum-name prefix). SwitchInt over the
                        # discriminant selects the arm. Renders identically for {}
                        # and {:?} (enums have no Display; the {:?} spec is target).
                        self._fmt_emit_enum(
                            res_local, arg_places[arg_k], args[arg_k + 1], span)
                    else:
                        # &str/String hole. Display push_str's the content raw;
                        # Debug wraps it in double-quotes (`hi` -> `"hi"`).
                        # (Escaping of control chars in Debug is a follow-on.)
                        if is_debug:
                            self._fmt_emit_concat(
                                res_local, self._fmt_lower_str_lit("\"", span), span)
                        self._fmt_emit_concat(res_local, arg_places[arg_k], span)
                        if is_debug:
                            self._fmt_emit_concat(
                                res_local, self._fmt_lower_str_lit("\"", span), span)
                    arg_k += 1
                    fi += (4 if is_debug else 2)
            elif fb == 125:  # '}' (validated: only occurs as '}}')
                seg += "}"
                fi += 2
            else:
                seg += fmt_str[fi]
                fi += 1
        if len(seg) > 0:
            self._fmt_emit_concat(
                res_local, self._fmt_lower_str_lit(seg, span), span)
        return Place(local=res_local)

    def _lower_path_expr(self, expr: ast.Expr, span: Optional[Span]) -> Place:
        """
        What: Lower a path expression (variable reference or enum variant constructor).
        Why:  Single-segment paths resolve to local variables. Multi-segment paths
              like `TokenKind::Fn` are enum unit-variant constructors or qualified
              names. These must emit a Call to the qualified name so the interpreter's
              stdlib dispatch produces the correct [tag, payload] value. Without this,
              unit variants fall through to a placeholder temp (value 0), corrupting
              the token stream.

              The enum may be defined in a different .ub file (e.g. TokenKind in
              token.ub used from lexer.ub), so we cannot rely on enum_variants
              being populated in this file's TypeContext. Instead, any multi-segment
              path whose first segment is NOT a local variable is treated as a
              qualified constructor/function reference and emitted as a Call.
        """
        path = expr.data
        if path and hasattr(path, "segments") and path.segments:
            # What: Single-segment path -> local variable lookup.
            if len(path.segments) == 1:
                name = path.segments[0].ident
                if name in self.name_to_local:
                    return Place(local=self.name_to_local[name])

                # What: Module-level const inlining.
                # Why:  Pass 2.14n fix -- const items (e.g. `const PREC_ADD: u8 = 10;`)
                #       are not in the function's local scope. Without this, they fall
                #       through to the placeholder path (value 0), silently dropping
                #       the const value. We inline the scalar value as a constant operand.
                if name in self.type_ctx.const_values:
                    const_val = self.type_ctx.const_values[name]
                    if isinstance(const_val, bool):
                        ty = Ty.mk_path("bool")
                        const = Const.scalar(const_val, ty)
                    elif isinstance(const_val, int):
                        ty = Ty.mk_path("i32")
                        const = Const.scalar(const_val, ty)
                    elif isinstance(const_val, float):
                        ty = Ty.mk_path("f64")
                        const = Const.scalar(const_val, ty)
                    else:
                        const = None
                    if const is not None:
                        tmp = self.body.new_temp(ty, span)
                        self.body.push_stmt(
                            self.current_block,
                            Statement.assign(
                                Place(local=tmp),
                                Rvalue.use(Operand.constant(const)),
                                source_info=span,
                            ),
                        )
                        return Place(local=tmp)
                    # What: Non-scalar const (e.g., array literal) -- lower the expression.
                    # Why:  Pass 2.24q61 -- array consts like ELF_IDENT: [u8; 16] are stored
                    #       as AST expressions in const_values. Re-lower them at each use
                    #       site to produce the correct heap-allocated aggregate.
                    if hasattr(const_val, 'tag'):
                        return self._lower_expr(const_val)

                # What: Extern static global read.
                # Why:  Pass 2.23a4 -- extern statics (e.g., __ubeloer_argc) are
                #       linker-resolved globals. They produce an ExternStatic const
                #       that codegen translates to a LOAD_EXTERN microop, emitting
                #       a RIP-relative load with a relocation for the symbol.
                if hasattr(self.type_ctx, 'extern_statics') and name in self.type_ctx.extern_statics:
                    ty = self.type_ctx.lookup(name) or Ty.mk_path("i32")
                    const = Const.extern_static(name, ty)
                    tmp = self.body.new_temp(ty, span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=tmp),
                            Rvalue.use(Operand.constant(const)),
                            source_info=span,
                        ),
                    )
                    return Place(local=tmp)

                # What: Bare `None` -> Option::None constructor call.
                # Why:  Pass 2.14o fix -- `None` as a single-segment path is
                #       Option::None, not a local variable or const. Without this,
                #       it falls through to the unresolved-path placeholder (value 0).
                #       Since Option uses tag 0 for Some and 1 for None, a bare 0
                #       is misinterpreted as Some by compiled match dispatch. Emit
                #       a Call to "None" so the interpreter's _stdlib_dispatch
                #       returns [1, 0] (the correct Option::None representation).
                if name in ("None", "Some", "Ok", "Err", "Vec", "String",
                            "Box", "HashMap", "HashSet", "Operand", "Const",
                            "Ty", "Place", "Rvalue", "Statement", "Terminator",
                            "MirBinOp", "Mutability", "AggregateKind", "Opcode",
                            "ConstKind", "MicroopKind", "Span", "TokenKind",
                            "Region", "PlaceElem", "SwitchTargets", "Local",
                            "BasicBlock", "MirBody", "MirFn", "MirItem",
                            "Instruction", "ConstEntry", "BytecodeFn",
                            "Diagnostic", "MirError", "TypeError", "LowerError",
                            "format"):
                    func_op = Operand.constant(Const.unevaluated(name))
                    ty, _ = infer_expr(expr, self.type_ctx)
                    result_ty = self.type_ctx.resolve(ty)
                    result = self.body.new_temp(result_ty, span)
                    cont_block = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.call(
                            func=func_op,
                            args=[],
                            destination=Place(local=result),
                            target=cont_block,
                            source_info=span,
                        ),
                    )
                    self.current_block = cont_block
                    return Place(local=result)

                # What: Closure Stage 0 -- a bare reference to a KNOWN FUNCTION in
                #       VALUE position (e.g. `let f = add1`) reifies to the fn's real
                #       .text code address via LeaSym, instead of the inert placeholder
                #       temp (the SIGSEGV bug: a fn-value held a garbage const, so a
                #       later `f(5)` did `call *garbage`).
                # Why:  This arm is value-position-only: a path that is the CALLEE of a
                #       Call is lowered by _lower_call (resolved to a direct CALL, never
                #       reaching _lower_path_expr), so the direct-call route is
                #       unchanged. Runs AFTER the local/const/extern/constructor checks
                #       above (those shadow a fn name) and BEFORE the placeholder
                #       fall-through (an unknown name stays a placeholder). The temp is
                #       a bare 64-bit code pointer (usize); the Rvalue is a
                #       Const.unevaluated(name), which codegen's _lower_const routes to
                #       a fn-address const + LeaSym.
                if self.type_ctx.is_known_fn(name):
                    ty = Ty.mk_path("usize")
                    tmp = self.body.new_temp(ty, span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=tmp),
                            Rvalue.use(Operand.constant(Const.unevaluated(name))),
                            source_info=span,
                        ),
                    )
                    return Place(local=tmp)

            # What: Multi-segment path -> emit Call to qualified name.
            # Why:  Paths like `TokenKind::Fn`, `Result::Ok`, `Option::None`
            #       are enum variant constructors used as values. The first
            #       segment is a type name (not a local variable), and the
            #       second is the variant. Emitting a Call with the qualified
            #       name routes through codegen's negative fn_id path to
            #       _stdlib_dispatch, which knows how to construct [tag, payload].
            #       This also handles cross-file enum references where the enum
            #       is defined in a different .ub file and not registered in
            #       this file's TypeContext.
            if len(path.segments) >= 2:
                first_seg = path.segments[0].ident
                if first_seg not in self.name_to_local:
                    # Pass 2.24q101: strip module-alias prefixes (`use foo::bar as I`)
                    # so `I::emit_mov_r_imm` falls back to top-level `emit_mov_r_imm`.
                    segs_for_lookup = path.segments
                    if first_seg in self.type_ctx.module_aliases:
                        segs_for_lookup = path.segments[1:]
                    qualified = "::".join(seg.ident for seg in segs_for_lookup) if segs_for_lookup else first_seg

                    # What: Check for associated const (Type::CONST) before emitting Call.
                    # Why:  Pass 2.24q62 -- impl-block consts like `Elf64Ehdr::SIZE` are
                    #       registered in const_values under their qualified name during
                    #       _pre_register_item. Without this check, they fall through to
                    #       Terminator.call which resolves to a noop stub returning a
                    #       data-segment address, corrupting offset arithmetic.
                    if qualified in self.type_ctx.const_values:
                        const_val = self.type_ctx.const_values[qualified]
                        if isinstance(const_val, bool):
                            ty = Ty.mk_path("bool")
                            const = Const.scalar(const_val, ty)
                        elif isinstance(const_val, int):
                            ty = Ty.mk_path("i32")
                            const = Const.scalar(const_val, ty)
                        elif isinstance(const_val, float):
                            ty = Ty.mk_path("f64")
                            const = Const.scalar(const_val, ty)
                        else:
                            const = None
                        if const is not None:
                            tmp = self.body.new_temp(ty, span)
                            self.body.push_stmt(
                                self.current_block,
                                Statement.assign(
                                    Place(local=tmp),
                                    Rvalue.use(Operand.constant(const)),
                                    source_info=span,
                                ),
                            )
                            return Place(local=tmp)

                    func_op = Operand.constant(Const.unevaluated(qualified))
                    ty, _ = infer_expr(expr, self.type_ctx)
                    result_ty = self.type_ctx.resolve(ty)
                    result = self.body.new_temp(result_ty, span)
                    cont_block = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.call(
                            func=func_op,
                            args=[],
                            destination=Place(local=result),
                            target=cont_block,
                            source_info=span,
                        ),
                    )
                    self.current_block = cont_block
                    return Place(local=result)

        # What: UNIT-STRUCT construction by bare name -- `~result FrameEmitter`,
        #       no braces, no args. A zero-field struct named as a plain
        #       single-segment path IS a complete value expression, but every
        #       lookup above misses it: it is not a local, not a const, and the
        #       tuple-struct arm in _lower_call requires BOTH a Call node and
        #       len(decl) > 0. It therefore fell into the placeholder tail below
        #       and became a NEVER-ASSIGNED temp typed by fresh_infer rather than
        #       Ty::Path(X) -- malformed MIR on the LIVE self-host path
        #       (mom/frame.ub:122 `FrameEmitter`, mom/regalloc_lower.ub:326
        #       `X86_64RegFile`). Emit the empty aggregate the source asked for.
        # MEASURED SCOPE -- do not overstate this fix: probes covering direct
        #       construction, annotated binding, unit-struct-as-struct-field,
        #       factory fn and TRAIT dispatch returned the SAME values with and
        #       without this arm (4 and 3, both matching rustc). A zero-field
        #       struct carries no bits, so the uninitialised temp was
        #       observationally BENIGN in every case constructible here. This
        #       arm makes the MIR well-formed and clears 2 of the 4 loud-sink
        #       false positives; it is NOT a demonstrated runtime-value repair.
        # Why the EMPTINESS guard is load-bearing: `is not None and len == 0`
        #       admits ONLY a struct that is DECLARED with zero fields. A
        #       NON-empty struct named bare is a REAL error and MUST keep
        #       warning, so this must never be widened to "any known type name"
        #       -- that would silence the exact defect class this loud sink
        #       exists to expose. Note struct_fields stores [] for a unit
        #       struct and [] is FALSY, so the None test must be explicit; a
        #       bare truthiness check would make this arm dead code.
        # Lockstep: mir/lower.ub::lower_path_expr, same arm, same guard.
        if len(path.segments) == 1:
            _us_name = path.segments[0].ident
            _us_fields = self.type_ctx.struct_fields.get(_us_name)
            if (_us_fields is not None and len(_us_fields) == 0
                    and _us_name not in self.name_to_local):
                _us_tmp = self.body.new_temp(Ty.mk_path(_us_name), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=_us_tmp),
                        Rvalue.aggregate(AggregateKind.STRUCT, _us_name, []),
                        source_info=span,
                    ),
                )
                return Place(local=_us_tmp)

        # What: Unresolved path -- LOUD SINK. Every lookup above failed, so this
        #       mints a temp that is NEVER ASSIGNED and hands it back as a Place.
        #       The name is announced on stderr before it is swallowed.
        # Why:  @LOUD-SINK (K1: returns an uninitialised value). Silently, an
        #       unresolved name became a garbage value with no diagnostic at any
        #       stage -- the compiler accepted it and emitted plausible-but-wrong
        #       code. A one-run enumeration over the self-host build names the
        #       whole class at once, and every site so far has been a RESOLVER
        #       GAP on LEGITIMATE code -- ZERO genuine undefined variables.
        #       RE-MEASURE, DO NOT INHERIT: the .ub-side copy of this list went
        #       stale once. As RE-MEASURED 2026-07-21 after the unit-struct arm
        #       above, the bundle compiles with 2 open sites -- one `matches!`
        #       wildcard (`_`) and `MAGIC`, the latter still firing despite
        #       having been filed as CLOSED (only its `b` half was fixed) --
        #       down from 4; the two unit-struct constructions are now closed
        #       by the arm above. Earlier, the four closed by the or-pattern fix were
        #       lower_pattern_binding's missing Or arm on the .ub side -- a
        #       MIRROR GAP against the "Or" arm this file has at _lower_pattern_
        #       binding, which is why canon never showed them.
        # Why NOT a hard error: because the list is all false positives from
        #       resolver gaps, erroring here fails the self-host build on its own
        #       source. It stays a WARNING that keeps compiling until those gaps
        #       are closed; the gaps are the work-list, not this line. Do NOT
        #       weaken it back to silence -- the silence is what hid them.
        # Lockstep: mir/lower.ub::lower_path_expr tail. Message text identical.
        _unresolved = "::".join(s.ident for s in path.segments) if path.segments else "<empty-path>"
        print("ubeloer: warning: unresolved path `%s` lowered to an uninitialised placeholder"
              % _unresolved, file=sys.stderr)
        ty, _ = infer_expr(expr, self.type_ctx)
        tmp = self.body.new_temp(self.type_ctx.resolve(ty), span)
        return Place(local=tmp)

    def _c2_binop_rhs_inline_const(self, op_tag, rhs_expr):
        """
        What: Optimizer C2 -- if `op_tag` is an imm-able op (Add/Sub/BitAnd/BitOr/BitXor)
              and `rhs_expr` is a bare integer LITERAL, return the inline Const that
              would otherwise be materialized into a fresh temp; else None. Typed via the
              SAME isolated infer_expr(lit) that _lower_lit uses, so the operand is
              identical to the temp it replaces. Mirrors mir/lower.ub.
        """
        if op_tag not in ("Add", "Sub", "BitAnd", "BitOr", "BitXor"):
            return None
        if not (hasattr(rhs_expr, "tag") and rhs_expr.tag == "Lit"):
            return None
        lit = rhs_expr.data
        lit_tag = lit.tag if hasattr(lit, "tag") else None
        if lit_tag != "Int":
            return None
        lit_val = lit.value if hasattr(lit, "value") else 0
        inferred_ty, _ = infer_expr(rhs_expr, self.type_ctx)
        ty = self.type_ctx.resolve(inferred_ty)
        return Const.scalar(lit_val, ty)

    def _lower_binary(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a binary operation to MIR.
        Why:  Short-circuit ops (&& / ||) MUST NOT eagerly evaluate the RHS --
              the RHS is only evaluated inside a conditional branch. All other
              binary ops evaluate both sides eagerly.
        """
        op = data["op"]
        op_tag = op.tag if hasattr(op, "tag") else str(op)

        # What: Short-circuiting logical ops are desugared to control flow.
        # Why:  `a && b` must skip evaluating `b` when `a` is false.
        #       `a || b` must skip evaluating `b` when `a` is true.
        #       We evaluate LHS here but pass the raw RHS expression to
        #       _lower_short_circuit, which evaluates it only in the
        #       conditional branch. Bug fix: previously evaluated both sides
        #       eagerly at lines 368-369 before checking the op, which emitted
        #       MIR instructions for the RHS unconditionally, defeating
        #       short-circuit semantics and causing infinite loops in
        #       `!self.is_at_end() && is_ident_continue(self.peek())`.
        if op_tag == "And":
            lhs_place = self._lower_expr(data["lhs"])
            return self._lower_short_circuit(lhs_place, data["rhs"], True, span)
        if op_tag == "Or":
            lhs_place = self._lower_expr(data["lhs"])
            return self._lower_short_circuit(lhs_place, data["rhs"], False, span)

        # B9-phase1 -- OPERATOR OVERLOADING. If this is an overloadable arithmetic/
        #   bitwise op AND the LHS resolves to a user struct/enum (NOT a primitive or
        #   String/str, both handled elsewhere) AND `Type::method` is registered,
        #   DESUGAR `a + b` into the AST method call `a.add(b)` and lower it through
        #   the existing (proven) method-call path. Without this, the primitive
        #   Rvalue::BinaryOp below runs on two struct POINTERS (integer add of
        #   addresses -> garbage), and the struct-typed result temp SIGSEGVs on the
        #   next field deref. The is_known_fn(`Type::method`) check is the real gate:
        #   no impl -> fall through to the unchanged primitive path (so int/String
        #   binops are untouched). Placed BEFORE lowering lhs/rhs so the desugared
        #   method call evaluates each operand exactly once. Kept in LOCKSTEP with
        #   mir/lower.ub::lower_binary.
        ov_method = _OVERLOAD_METHODS.get(op_tag)
        if ov_method is not None:
            lhs_ty_ov, _ = infer_expr(data["lhs"], self.type_ctx)
            ov_type_name = _extract_type_name(self.type_ctx.resolve(lhs_ty_ov))
            # Fallback (mirrors mir/lower.ub): when infer_expr cannot resolve a bare
            # local's type to a concrete name, recover it from the local's DECLARED
            # type -- exactly what the method-call path does. (Canon's .ub infer_expr
            # returns empty here where Stage-0 Python resolves it, so the .ub twin
            # SIGSEGVs without this fallback; kept in both for lockstep.)
            if not ov_type_name:
                lhs_e = data["lhs"]
                if getattr(lhs_e, "tag", None) == "Path":
                    p = lhs_e.data
                    if p and getattr(p, "segments", None) and len(p.segments) == 1:
                        nm = p.segments[0].ident
                        if nm in self.name_to_local:
                            lt = self._local_type(self.name_to_local[nm])
                            if lt is not None:
                                ov_type_name = _extract_type_name(lt)
            # Anonymous nested op like `a+b+b` (Binary LHS): the leftmost operand is a
            # struct local. Resolve the type from that atom (chained struct ops are
            # homogeneous). Lockstep with lower.ub.
            if not ov_type_name:
                lhs_e = data["lhs"]
                if getattr(lhs_e, "tag", None) == "Binary":
                    nested = lhs_e.data.get("lhs")
                    if nested is not None and getattr(nested, "tag", None) == "Path":
                        p = nested.data
                        if p and getattr(p, "segments", None) and len(p.segments) == 1:
                            nm = p.segments[0].ident
                            if nm in self.name_to_local:
                                lt = self._local_type(self.name_to_local[nm])
                                if lt is not None:
                                    ov_type_name = _extract_type_name(lt)
            if (ov_type_name
                    and ov_type_name not in _PRIMITIVE_TYPE_NAMES
                    and ov_type_name not in ("String", "str")):
                ov_candidate = f"{ov_type_name}::{ov_method}"
                if self.type_ctx.is_known_fn(ov_candidate):
                    ov_data = {"receiver": data["lhs"],
                               "method": ov_method,
                               "args": [data["rhs"]]}
                    return self._lower_method_call(ov_data, span)

        # What: Non-short-circuit ops -- evaluate both sides eagerly.
        # What: Optimizer C2 (mirrors mir/lower.ub) -- keep an integer-LITERAL RHS of an
        #       imm-able op (Add/Sub/BitAnd/BitOr/BitXor) INLINE as a Const operand
        #       instead of materializing it into a fresh temp (which codegen emits as a
        #       LoadImm). With the constant inline, codegen's imm-form ALU fires,
        #       eliminating the const load. None for every other RHS/op (temp lowering).
        lhs_place = self._lower_expr(data["lhs"])
        rhs_inline = self._c2_binop_rhs_inline_const(op_tag, data["rhs"])
        rhs_place = None if rhs_inline is not None else self._lower_expr(data["rhs"])

        mir_op = _BINOP_MAP.get(op_tag)
        if mir_op is None:
            # What: Assignment ops, range, as -- handled by parent.
            ty, _ = infer_expr(ast.Expr("Binary", data, span), self.type_ctx)
            tmp = self.body.new_temp(self.type_ctx.resolve(ty), span)
            return Place(local=tmp)

        ty, _ = infer_expr(ast.Expr("Binary", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        tmp = self.body.new_temp(result_ty, span)

        # #354 -- CONTENT string equality. See mir/lower.ub for the full rationale:
        #   native String/&str == compares only the DATA POINTER (the first word =
        #   [u32 len][first 4 content bytes]), so two equal-content Strings at distinct
        #   addresses (String::from is identity -> distinct .rodata occurrences) compared
        #   UNEQUAL. When BOTH operands are String/&str, route to the runtime
        #   __ubeloer_str_eq (length + byte memcmp on the [u32 len @0][content @4] layout);
        #   Ne negates via (eq == 0). Non-stringy Eq/Ne fall through to the existing word /
        #   Ref-deref path below (unchanged). Kept in LOCKSTEP with mir/lower.ub so canon
        #   (oracle-built via this .py) and stage2 (self-built via .ub) agree.
        if mir_op in (MirBinOp.EQ, MirBinOp.NE) and lhs_place and rhs_place:
            if (self._operand_is_stringy(data["lhs"])
                    and self._operand_is_stringy(data["rhs"])):
                a_op = Operand.copy(Place(local=lhs_place.local, projection=lhs_place.projection))
                b_op = Operand.copy(Place(local=rhs_place.local, projection=rhs_place.projection))
                seq = self.body.new_temp(Ty.mk_bool(), span)
                func_op = Operand.constant(Const.unevaluated("__ubeloer_str_eq"))
                cont_block = self.body.new_block()
                self.body.set_terminator(
                    self.current_block,
                    Terminator.call(
                        func=func_op,
                        args=[a_op, b_op],
                        destination=Place(local=seq),
                        target=cont_block,
                        source_info=span,
                    ),
                )
                self.current_block = cont_block
                if mir_op == MirBinOp.NE:
                    # Ne: result = (str_eq == 0) -- integer Eq path on a 0/1 scalar.
                    self.body.push_stmt(self.current_block, Statement.assign(
                        Place(local=tmp),
                        Rvalue.binary_op(
                            MirBinOp.EQ,
                            Operand.copy(Place(local=seq)),
                            Operand.constant(Const.scalar(0, Ty.mk_bool())),
                        ),
                        source_info=span))
                else:
                    self.body.push_stmt(self.current_block, Statement.assign(
                        Place(local=tmp),
                        Rvalue.use(Operand.copy(Place(local=seq))),
                        source_info=span))
                return Place(local=tmp)

            # What: Enum ==/!= compares DISCRIMINANTS, not the raw payload words.
            # Why:  enum equality previously always evaluated to false -- even for
            #       identical variants -- because it fell through to the generic scalar
            #       compare below. `match` and the `as` discriminant cast on the SAME
            #       values were already correct, so the tag was reachable; only `==`/`!=`
            #       had no path to it. The dangerous part is that half the truth table was
            #       accidentally right (unequal variants DO compare false), so a test
            #       checking only the not-equal case passed. Corpus twin `enumeqdiscr`
            #       pins both halves. Uses the ALREADY-LOWERED places -- an earlier attempt
            #       lowered the operands itself ahead of the normal path and crashed.
            #       Payload variants compare BY VARIANT, not structurally:
            #       P::Y(3) == P::Y(9) is true. Kept in LOCKSTEP with
            #       mir/lower.ub::eqne_place_is_enum + the enum branch in lower_binary.
            if self._place_is_enum(lhs_place) and self._place_is_enum(rhs_place):
                eld = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(self.current_block, Statement.assign(
                    Place(local=eld), Rvalue.discriminant(lhs_place), source_info=span))
                erd = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(self.current_block, Statement.assign(
                    Place(local=erd), Rvalue.discriminant(rhs_place), source_info=span))
                self.body.push_stmt(self.current_block, Statement.assign(
                    Place(local=tmp),
                    Rvalue.binary_op(
                        mir_op,
                        Operand.copy(Place(local=eld)),
                        Operand.copy(Place(local=erd)),
                    ),
                    source_info=span))
                return Place(local=tmp)

        lhs_op = Operand.copy(lhs_place) if lhs_place else Operand.constant(Const.scalar(0, result_ty))
        # What: Optimizer C2 -- an inlined integer-literal RHS rides as a Const operand
        #       (rhs_place was deliberately not lowered to a temp).
        if rhs_place:
            rhs_op = Operand.copy(rhs_place)
        elif rhs_inline is not None:
            rhs_op = Operand.constant(rhs_inline)
        else:
            rhs_op = Operand.constant(Const.scalar(0, result_ty))

        if mir_op in (MirBinOp.EQ, MirBinOp.NE) and lhs_place and rhs_place:
            lhs_ty = self._local_type(lhs_place.local)
            rhs_ty = self._local_type(rhs_place.local)
            if ((lhs_ty and lhs_ty.tag == "Ref") or (rhs_ty and rhs_ty.tag == "Ref")):
                lhs_deref = self.body.new_temp(Ty.mk_uint(UIntTy.USIZE), span)
                self.body.push_stmt(self.current_block, Statement.assign(
                    Place(local=lhs_deref),
                    Rvalue.use(Operand.copy(Place(local=lhs_place.local, projection=[PlaceElem.deref()]))),
                    source_info=span))
                rhs_deref = self.body.new_temp(Ty.mk_uint(UIntTy.USIZE), span)
                self.body.push_stmt(self.current_block, Statement.assign(
                    Place(local=rhs_deref),
                    Rvalue.use(Operand.copy(Place(local=rhs_place.local, projection=[PlaceElem.deref()]))),
                    source_info=span))
                lhs_op = Operand.copy(Place(local=lhs_deref))
                rhs_op = Operand.copy(Place(local=rhs_deref))

        # PART (b) -- INTEGER-WIDTH TRUNCATION. A sub-64 Add/Sub/Mul/Shl result is held
        #   64-bit and must WRAP to its declared width (i32 100000*100000 ->
        #   1410065408, not 10^10). We re-cast `tmp` to the operand's DECLARED sub-64 int
        #   type with an explicit Cast(MISC) -- the Cast lowering (codegen PART a)
        #   masks/sign-extends to that width. The width comes from the AST operand's
        #   DECLARED local type (NOT inferred result_ty, which mislabels the compiler's
        #   own usize math as i32 and crashes it). Decided BEFORE the push.
        trunc_ty = None
        if mir_op in (MirBinOp.ADD, MirBinOp.SUB, MirBinOp.MUL, MirBinOp.SHL):
            trunc_ty = self._binop_trunc_ty(data["lhs"], data["rhs"])

        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.binary_op(mir_op, lhs_op, rhs_op),
                source_info=span,
            ),
        )

        if trunc_ty is not None:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=tmp),
                    Rvalue.cast(CastKind.MISC, Operand.copy(Place(local=tmp)), trunc_ty),
                    source_info=span,
                ),
            )
        return Place(local=tmp)

    def _binop_trunc_ty(self, lhs_e, rhs_e):
        """What: Declared sub-64 int type (i8/i16/i32/u8/u16/u32) of a binop's operands
        for width truncation (PART b), or None. Reads the operand's DECLARED local type,
        so only genuinely sub-64-typed arithmetic is truncated. lhs first, then rhs."""
        lt = self._operand_decl_subint_ty(lhs_e)
        if lt is not None:
            return lt
        return self._operand_decl_subint_ty(rhs_e)

    def _operand_is_stringy(self, e) -> bool:
        """What: #354 -- True iff AST operand `e` resolves to a String / &str / str /
        &String (so an Eq/Ne over it routes to __ubeloer_str_eq). String literal first,
        then a single-segment Path local's DECLARED type via _local_type, then infer_expr
        as the fallback for Call/MethodCall (String::from(..) etc.). Mirrors
        mir/lower.ub::eqne_operand_is_stringy; kept in lockstep so canon == stage2."""
        # 1. string / raw-string literal -> &str (structural, always reliable).
        if e is not None and getattr(e, "tag", None) == "Lit":
            lit = e.data
            lt = lit.tag if hasattr(lit, "tag") else None
            if lt in ("String", "RawString"):
                return True
        # 2. single-segment Path local -> DECLARED type.
        if e is not None and getattr(e, "tag", None) == "Path":
            path = e.data
            if path and getattr(path, "segments", None) and len(path.segments) == 1:
                name = path.segments[0].ident
                if name in self.name_to_local:
                    lid = self.name_to_local[name]
                    t = self._local_type(lid)
                    if t is not None and _extract_type_name(t) in ("String", "str"):
                        return True
        # 2b. string-returning method call -> stringy. Mirrors the MethodCall arm
        #     of mir/lower.ub::eqne_operand_is_stringy (added with the to_uppercase
        #     batch, extended here to the full String-returning set). `to_string()`
        #     yields a String for ANY receiver (n.to_string() etc.); the rest
        #     require a stringy receiver so a custom `foo.trim()` returning a
        #     non-string is not misclassified. The receiver check reuses this same
        #     predicate (infer-inclusive) — consistent with how .py resolves
        #     Field/Index receivers via inference where .ub uses explicit branches.
        if e is not None and getattr(e, "tag", None) == "MethodCall":
            md = e.data
            mname = md.get("method", "") if isinstance(md, dict) else ""
            if mname == "to_string":
                return True
            margs = (md.get("args") or []) if isinstance(md, dict) else []
            if self._operand_is_stringy(md.get("receiver")):
                if not margs and mname in (
                    "to_uppercase", "to_lowercase", "trim",
                    "trim_start", "trim_end", "as_str",
                ):
                    return True
                if mname in ("replace", "repeat"):
                    return True
        # 3. fallback: infer_expr resolved type.
        ty, _ = infer_expr(e, self.type_ctx)
        t = self.type_ctx.resolve(ty)
        return _extract_type_name(t) in ("String", "str")

    def _place_is_enum(self, place) -> bool:
        """What: Is this ALREADY-LOWERED place a value of a registered enum?
        Why:  the eq/ne site needs to know whether to compare discriminants instead of
              raw words. Reads the LOWERED local's recorded type rather than re-running
              infer_expr mid-lowering -- an earlier attempt at this fix lowered operands
              ahead of the normal path and crashed the compiler. Kept in LOCKSTEP with
              mir/lower.ub::eqne_place_is_enum."""
        if place is None:
            return False
        ty = self._local_type(place.local)
        if ty is None:
            return False
        name = _extract_type_name(self.type_ctx.resolve(ty))
        if not name:
            return False
        return self.type_ctx.enum_variants_get(name) is not None

    def _operand_decl_subint_ty(self, e):
        """What: If `e` is a single-segment Path bound to a local whose DECLARED type is
        a sub-64 Int/UInt, return that type; else None."""
        if e is not None and getattr(e, "tag", None) == "Path":
            path = e.data
            if path and getattr(path, "segments", None) and len(path.segments) == 1:
                name = path.segments[0].ident
                if name in self.name_to_local:
                    lid = self.name_to_local[name]
                    if lid < len(self.body.locals):
                        t = self.body.locals[lid].ty
                        if self._ty_is_subint(t):
                            return t
        return None

    def _ty_is_subint(self, ty) -> bool:
        """What: True iff ty is a sub-64 integer (i8/i16/i32/u8/u16/u32)."""
        if ty is None:
            return False
        if ty.tag == "Int":
            name = ty.data.name if hasattr(ty.data, "name") else str(ty.data)
            return name in ("I8", "I16", "I32")
        if ty.tag == "UInt":
            name = ty.data.name if hasattr(ty.data, "name") else str(ty.data)
            return name in ("U8", "U16", "U32")
        return False

    def _local_type(self, local_id) -> Optional[Ty]:
        """What: Get the MIR type of a local variable."""
        if local_id < len(self.body.locals):
            return self.body.locals[local_id].ty
        return None

    def _lower_short_circuit(self, lhs_place: Optional[Place],
                             rhs_expr: ast.Expr,
                             is_and: bool,
                             span: Optional[Span]) -> Place:
        """
        What: Lower short-circuit logical operators (&& / ||) to control flow.
        Why:  `a && b` becomes: if a { b } else { false }
              `a || b` becomes: if a { true } else { b }
        """
        result_ty = Ty.mk_bool()
        result = self.body.new_temp(result_ty, span)

        then_block = self.body.new_block()
        else_block = self.body.new_block()
        merge_block = self.body.new_block()

        # What: SwitchInt on lhs.
        lhs_op = Operand.copy(lhs_place) if lhs_place else Operand.constant(Const.scalar(False, result_ty))
        if is_and:
            targets = SwitchTargets(values=[(1, then_block)], otherwise=else_block)
        else:
            targets = SwitchTargets(values=[(1, else_block)], otherwise=then_block)

        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(lhs_op, targets, source_info=span),
        )

        if is_and:
            # What: then_block evaluates rhs and stores result.
            self.current_block = then_block
            rhs_place = self._lower_expr(rhs_expr)
            rhs_op = Operand.copy(rhs_place) if rhs_place else Operand.constant(Const.scalar(False, result_ty))
            self.body.push_stmt(
                self.current_block,
                Statement.assign(Place(local=result), Rvalue.use(rhs_op), source_info=span),
            )
            self.body.set_terminator(self.current_block, Terminator.goto(merge_block, source_info=span))

            # What: else_block stores false.
            self.body.push_stmt(
                else_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.constant(Const.scalar(False, result_ty))),
                    source_info=span,
                ),
            )
            self.body.set_terminator(else_block, Terminator.goto(merge_block, source_info=span))
        else:
            # What: then_block evaluates rhs (|| short-circuit: then=false, else=true).
            self.current_block = then_block
            rhs_place = self._lower_expr(rhs_expr)
            rhs_op = Operand.copy(rhs_place) if rhs_place else Operand.constant(Const.scalar(True, result_ty))
            self.body.push_stmt(
                self.current_block,
                Statement.assign(Place(local=result), Rvalue.use(rhs_op), source_info=span),
            )
            self.body.set_terminator(self.current_block, Terminator.goto(merge_block, source_info=span))

            self.body.push_stmt(
                else_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.constant(Const.scalar(True, result_ty))),
                    source_info=span,
                ),
            )
            self.body.set_terminator(else_block, Terminator.goto(merge_block, source_info=span))

        self.current_block = merge_block
        return Place(local=result)

    def _lower_unary(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower a unary operation to MIR."""
        inner_place = self._lower_expr(data["expr"])
        op = data["op"]
        op_tag = op.tag if hasattr(op, "tag") else str(op)

        if op_tag in ("Ref", "RefMut"):
            return self._lower_ref(
                {"expr": data["expr"], "is_mut": op_tag == "RefMut"}, span,
            )
        if op_tag == "Deref":
            return self._lower_deref(data["expr"], span)

        mir_op = _UNOP_MAP.get(op_tag)
        if mir_op is None:
            return inner_place or Place(local=self.body.new_temp(Ty.mk_unit(), span))

        ty, _ = infer_expr(ast.Expr("Unary", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        tmp = self.body.new_temp(result_ty, span)

        inner_op = Operand.copy(inner_place) if inner_place else Operand.constant(Const.scalar(0, result_ty))
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.unary_op(mir_op, inner_op),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    # What: The recognized char-class predicate builtin names. LOCKSTEP with
    #       mir/lower.ub lower_call's cc_* dispatch. Each desugars INLINE to an
    #       integer-compare boolean expr on the char codepoint; no runtime helper.
    _CC_PREDS = frozenset((
        "is_digit", "is_hex_digit", "is_alpha", "is_lower", "is_upper",
        "is_alnum", "is_whitespace", "is_ident_start", "is_ident_continue",
    ))

    def _cc_char_lit(self, ch: str) -> "ast.Expr":
        # What: build the AST char-literal expr `'<ch>'`.
        return ast.Expr.Lit(ast.LitKind.Char(ch))

    def _cc_ge(self, c: "ast.Expr", ch: str) -> "ast.Expr":
        return ast.Expr.Binary(ast.BinOp.Ge(), c, self._cc_char_lit(ch))

    def _cc_le(self, c: "ast.Expr", ch: str) -> "ast.Expr":
        return ast.Expr.Binary(ast.BinOp.Le(), c, self._cc_char_lit(ch))

    def _cc_eq(self, c: "ast.Expr", ch: str) -> "ast.Expr":
        return ast.Expr.Binary(ast.BinOp.Eq(), c, self._cc_char_lit(ch))

    def _cc_and(self, a: "ast.Expr", b: "ast.Expr") -> "ast.Expr":
        return ast.Expr.Binary(ast.BinOp.And(), a, b)

    def _cc_or(self, a: "ast.Expr", b: "ast.Expr") -> "ast.Expr":
        return ast.Expr.Binary(ast.BinOp.Or(), a, b)

    def _cc_range(self, c: "ast.Expr", lo: str, hi: str) -> "ast.Expr":
        # What: `c >= lo && c <= hi`.
        return self._cc_and(self._cc_ge(c, lo), self._cc_le(c, hi))

    def _cc_build_pred(self, name: str, c: "ast.Expr") -> "Optional[ast.Expr]":
        """
        What: Build the desugared boolean AST expr for a char-class predicate.
        Why:  LOCKSTEP with mir/lower.ub cc_* dispatch -- same expression shape,
              so the Python stage-0 and the native canon agree bit-for-bit.
              `c` (the char arg expr) is reused across sub-exprs; each comparison
              re-reads the codepoint (matches .ub's per-comparison `.clone()`).
        """
        if name == "is_digit":
            return self._cc_range(c, '0', '9')
        if name == "is_lower":
            return self._cc_range(c, 'a', 'z')
        if name == "is_upper":
            return self._cc_range(c, 'A', 'Z')
        if name == "is_alpha":
            return self._cc_or(self._cc_range(c, 'a', 'z'),
                               self._cc_range(c, 'A', 'Z'))
        if name == "is_hex_digit":
            return self._cc_or(self._cc_or(self._cc_range(c, '0', '9'),
                                           self._cc_range(c, 'a', 'f')),
                               self._cc_range(c, 'A', 'F'))
        if name == "is_alnum":
            return self._cc_or(self._cc_or(self._cc_range(c, 'a', 'z'),
                                           self._cc_range(c, 'A', 'Z')),
                               self._cc_range(c, '0', '9'))
        if name == "is_whitespace":
            return self._cc_or(self._cc_or(self._cc_or(self._cc_eq(c, ' '),
                                                       self._cc_eq(c, '\t')),
                                           self._cc_eq(c, '\n')),
                               self._cc_eq(c, '\r'))
        if name == "is_ident_start":
            return self._cc_or(self._cc_or(self._cc_range(c, 'a', 'z'),
                                           self._cc_range(c, 'A', 'Z')),
                               self._cc_eq(c, '_'))
        if name == "is_ident_continue":
            return self._cc_or(self._cc_or(self._cc_or(self._cc_range(c, 'a', 'z'),
                                                       self._cc_range(c, 'A', 'Z')),
                                           self._cc_range(c, '0', '9')),
                               self._cc_eq(c, '_'))
        return None

    def _lower_call(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a function call to a Call terminator.
        Why:  Pass 2.13a extension: multi-segment paths (e.g., `Counter::new()`)
              are joined into the mangled name `Counter::new` for the Unevaluated
              const operand, so the codegen can resolve associated-function calls.
        """
        # What: Check if the function expression is a direct path reference
        #       (named function call like `factorial(x)` or `Counter::new()`).
        # Why:  Direct function paths must emit Unevaluated const operands so
        #       the codegen can resolve them to function IDs by name. If we
        #       lower through _lower_path_expr, we get a Copy to a placeholder
        #       temp that the codegen cannot resolve. Bug fix from Pass 2.12.
        #       Pass 2.13a: multi-segment paths are joined with "::" to form
        #       qualified names that match the mangled impl-method names.
        func_expr = data["func"]
        func_op = None
        if (func_expr and hasattr(func_expr, "tag") and func_expr.tag == "Path"
                and func_expr.data and hasattr(func_expr.data, "segments")
                and func_expr.data.segments):
            segments = func_expr.data.segments
            # What: Conditionally strip leading module-alias prefix from multi-segment
            #       call paths, only when the qualified name does NOT already resolve.
            # Why:  q133 stripped unconditionally when segments[0] was a module alias.
            #       This broke stdlib-namespace intrinsics: `ptr::read(x)` stripped to
            #       bare `read`, which misses the `"ptr::read"` redirect key in
            #       stdlib_stubs_builder and instead links to the user-defined POSIX
            #       read() wrapper in syscalls.ub -- returning -EBADF, corrupting
            #       Result tags, exit 40 (ERR_LEX). q134 refines: strip only if the
            #       QUALIFIED name (before stripping) is NOT already registered in
            #       fn_registry. `ptr::read` IS registered (lower.py:5506) so it
            #       stays qualified and matches the redirect. `I::emit_push_r` is
            #       NOT registered (only bare `emit_push_r` is) so it strips to the
            #       bare name. This covers all module-alias-prefixed stdlib intrinsics
            #       (ptr::read, ptr::write, ptr::copy, alloc::alloc, etc.) which are
            #       pre-seeded in fn_registry at lower_crate time.
            if (len(segments) >= 2
                    and segments[0].ident in self.type_ctx.module_aliases):
                qualified = "::".join(seg.ident for seg in segments)
                if qualified not in self.type_ctx.fn_registry:
                    segments = segments[1:]
            if len(segments) == 1:
                fn_name = segments[0].ident
            else:
                # What: Multi-segment path (e.g., Counter::new) -> join with "::".
                fn_name = "::".join(seg.ident for seg in segments)
            # What: q125 — substitute Self at the call site with the enclosing
            #       impl's concrete type name. The body's symbol is mangled to
            #       ConcreteType::method (lower.py:5081/5626); without this
            #       rewrite, Self::method emits an unresolved name that the
            #       linker silently falls through to a noop stub or wrong
            #       symbol, producing arg-order corruption in compiled code
            #       (live probe: stage1.elf SIGSEGV at si_addr=0x4a3 inside
            #       Self::vaddr_for_offset). Self is bound in type_registry by
            #       _lower_fn_item (lower.py:5072) when this fn is in an impl.
            if "Self" in fn_name and segments[0].ident == "Self":
                self_ty = self.type_ctx.type_registry.get("Self")
                if self_ty is not None and self_ty.tag == "Path":
                    self_name = _extract_type_name(self_ty)
                    if self_name and self_name != "Self":
                        fn_name = self_name + fn_name[len("Self"):]
            # What: char-class predicate builtins -- is_digit/is_hex_digit/is_alpha/
            #       is_lower/is_upper/is_alnum/is_whitespace/is_ident_start/
            #       is_ident_continue desugar INLINE to integer-compare boolean
            #       exprs on the char's codepoint (a char is a small int at
            #       runtime), then lower via the existing _lower_expr (comparisons
            #       and &&/|| already work). No runtime helper, no new opcode.
            # Why:  LOCKSTEP with mir/lower.ub lower_call's cc_* dispatch so the
            #       Python stage-0 and the native canon recognize the same names.
            #       The compiler's own .ub source does NOT call these bare names
            #       (it uses `.is_ascii_digit()` methods / `char_suffix_is_*`
            #       free fns), so self-host is unaffected -- but user single-file
            #       programs get these builtins with no import, like println!.
            _cc_args = data.get("args") or []
            if fn_name in self._CC_PREDS and len(_cc_args) == 1:
                _cc_d = self._cc_build_pred(fn_name, _cc_args[0])
                if _cc_d is not None:
                    _cc_p = self._lower_expr(_cc_d)
                    if _cc_p is not None:
                        return _cc_p
            # What: b12 -- desugar `format!("{}", <int>)` (single BARE `{}` hole, one
            #       integer arg) into a `to_string(<int>)` call, which the linker binds
            #       to __ubeloer_int_to_str (any symbol ending in "to_string" resolves
            #       there), returning a real *String [u32 len][digits]. Native format!
            #       is otherwise a feature gap -- it links to a noop stub returning a
            #       null/empty String (the compiler works around it with hand-built
            #       byte loops, e.g. encoder.ub). Only the bare-`{}`+integer shape is
            #       handled; a format string with any prefix/suffix, multiple holes, a
            #       non-literal format, or a non-integer arg FALLS THROUGH to the
            #       generic (empty-String) path unchanged -- so the compiler's own
            #       `format!("__fn_{}", ..)` (prefix) / `{:?}` sites are untouched, and
            #       a str/other arg never mis-routes to the integer runtime. Mirrors
            #       mir/lower.ub. DOCUMENTED SCOPE: `format!` supports exactly the same
            #       surface `println!("{}", <int>)` does (single integer hole).
            if fn_name == "format":
                _f_args = data.get("args") or []
                if len(_f_args) == 2:
                    _f_fmt = _f_args[0]
                    _f_a1 = _f_args[1]
                    _f_is_lit_bare_hole = (
                        hasattr(_f_fmt, "tag") and _f_fmt.tag == "Lit"
                        and hasattr(_f_fmt.data, "tag")
                        and _f_fmt.data.tag in ("String", "RawString")
                        and _f_fmt.data.value == "{}")
                    # What: the bare-`{}` fast path lowers its arg EAGERLY to read
                    #       int-ness off the lowered place type, then falls through
                    #       to _fmt_build_string, which lowers the SAME arg a second
                    #       time. That was harmless only while _fmt_build_string
                    #       accepted nothing but Lit/Path args, whose re-lowering has
                    #       no side effects. Now that a bool RVALUE classifies, an
                    #       effectful bool arg would be emitted -- and EXECUTED --
                    #       TWICE (measured: a counting method reported calls=2
                    #       without this guard, calls=1 with it). So skip the fast
                    #       path for anything that classifies as bool: it cannot be
                    #       the int this path renders, and _fmt_build_string is the
                    #       single owner of bool rendering. The check is non-emitting.
                    #       Mirrors mir/lower.ub.
                    if _f_is_lit_bare_hole and not self._fmt_expr_is_bool(_f_a1):
                        # What: lower the arg ONCE; decide int-ness from its LOWERED
                        #       place type (the proven channel, as in vec!) plus a
                        #       direct integer-LITERAL check (a bare `42` is the
                        #       ambiguous {integer} until constrained). Mirrors
                        #       mir/lower.ub exactly for canon==stage2 parity.
                        _f_val_place = self._lower_expr(_f_a1)
                        _f_arg_is_int = (
                            hasattr(_f_a1, "tag") and _f_a1.tag == "Lit"
                            and hasattr(_f_a1.data, "tag")
                            and _f_a1.data.tag in ("Int", "Byte"))
                        if (not _f_arg_is_int and _f_val_place is not None
                                and _f_val_place.local < len(self.body.locals)):
                            _f_lty = self.body.locals[_f_val_place.local].ty
                            _f_arg_is_int = (_f_lty is not None
                                             and _f_lty.tag in ("Int", "UInt"))
                        if _f_arg_is_int:
                            _f_val_op = (Operand.copy(_f_val_place) if _f_val_place
                                         else Operand.constant(
                                             Const.scalar(0, Ty.mk_unit())))
                            _f_res = self.body.new_temp(Ty.mk_path("String"), span)
                            _f_cont = self.body.new_block()
                            # What: the "::"-qualified name binds to
                            #       __ubeloer_int_to_str (is_to_string_symbol: any
                            #       "*::to_string"); a BARE "to_string" free-fn call
                            #       does NOT reach that binding.
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.call(
                                    func=Operand.constant(
                                        Const.unevaluated("i64::to_string")),
                                    args=[_f_val_op],
                                    destination=Place(local=_f_res),
                                    target=_f_cont,
                                    source_info=span,
                                ),
                            )
                            self.current_block = _f_cont
                            return Place(local=_f_res)
                # What: GENERAL format! -- literal text + multi bare `{}` holes with
                #       integer args (and pure-literal `format!("lit")`). Mirrors
                #       mir/lower.ub fmt_build_string EXACTLY (same temp/block order,
                #       same String::new + push_str chain) so canon(.py-built) ==
                #       stage2(.ub-built). Falls through (returns None) for `{:?}`/
                #       specs, non-int/str args, or arg-count mismatch -- those keep
                #       the pre-existing empty-String behavior with ZERO MIR change.
                _fb = self._fmt_build_string(_f_args, span)
                if _fb is not None:
                    return _fb
                # SAFETY: an unsupported hole (&str Display / {:?} debug / arg
                #   mismatch) must NOT fall through to the generic "format" callee
                #   -- that symbol is noop-whitelisted and links to a stub returning
                #   0/NULL, so the result String has a NULL data ptr and SIGSEGVs on
                #   any real consume (push_str/as_bytes/index). Build a VALID heap
                #   String instead (String::new -> __ubeloer_string_new).
                # What: LOUD FALL-THROUGH -- fill that String with the
                #   <UBELOER:UNPRINTABLE-FMT-ARG> sentinel rather than leaving it
                #   empty.
                # Why: the empty String was a SILENT sink that hid two confirmed bugs,
                #   and it has BLAST RADIUS -- one unclassifiable hole drops the WHOLE
                #   format, deleting the surrounding literal text too, at rc 0. This is
                #   the SAME sentinel the println! path already emits for the identical
                #   condition (codegen try_lower_print_int), so the two macros agree.
                #   Deliberately NOT a refuse-91: acceptance is unchanged, programs that
                #   compile today keep compiling -- only the rendered bytes become
                #   honest. Mirrors the None arm in mir/lower.ub EXACTLY (same
                #   temp/block order, same String::new + push_str) so canon == stage2.
                _f_empty = self.body.new_temp(Ty.mk_path("String"), span)
                _f_empty_cont = self.body.new_block()
                self.body.set_terminator(
                    self.current_block,
                    Terminator.call(
                        func=Operand.constant(Const.unevaluated("String::new")),
                        args=[],
                        destination=Place(local=_f_empty),
                        target=_f_empty_cont,
                        source_info=span,
                    ),
                )
                self.current_block = _f_empty_cont
                _f_sentinel = self._fmt_lower_str_lit(
                    "<UBELOER:UNPRINTABLE-FMT-ARG>", span)
                self._fmt_emit_concat(_f_empty, _f_sentinel, span)
                return Place(local=_f_empty)
            # What: FLOAT DISPLAY (S3) -- println!/print! with a float arg. The
            #       bytecode print path has no float branch (codegen fmt_render
            #       refuses argk==5; try_lower_print_int emits the
            #       <UBELOER:UNPRINTABLE-FMT-ARG> sentinel), so delegate to the
            #       SAME dtoa format! uses: build the fully-rendered String via
            #       _fmt_build_string, then RE-ISSUE the print as
            #       `<macro>!("{}", <string>)`. Codegen already prints a String
            #       arg (argk==2) and appends println!'s newline.
            # Why:  Fires ONLY when some value arg is a float. Every float print
            #       was already broken (sentinel), so this cannot regress a
            #       working case; non-float prints keep the fast bytecode path
            #       untouched. If _fmt_build_string bails (non-literal fmt /
            #       unhandleable arg / hole-count mismatch) it returns None
            #       BEFORE emitting any MIR, so we fall through to the generic
            #       Call unchanged (sentinel) with no double-lowering. Mirrors
            #       mir/lower.ub lower_call. NOTE: the compiler source has zero
            #       float prints, so this branch never fires while building
            #       canon -- it is exercised only by corpus twins (printfloat).
            if fn_name in ("println", "print"):
                _pf_args = data.get("args") or []
                if len(_pf_args) >= 2:
                    _pf_has_float = any(
                        self._fmt_expr_is_float(_pf_args[_k])
                        for _k in range(1, len(_pf_args)))
                    _pf_has_struct = any(
                        self._fmt_expr_is_struct(_pf_args[_k])
                        for _k in range(1, len(_pf_args)))
                    _pf_has_enum = any(
                        self._fmt_expr_is_enum(_pf_args[_k])
                        for _k in range(1, len(_pf_args)))
                    if _pf_has_float or _pf_has_struct or _pf_has_enum:
                        _pf_str = self._fmt_build_string(_pf_args, span)
                        if _pf_str is not None:
                            _pf_fmt = self._fmt_lower_str_lit("{}", span)
                            _pf_result = self.body.new_temp(Ty.mk_unit(), span)
                            _pf_cont = self.body.new_block()
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.call(
                                    func=Operand.constant(
                                        Const.unevaluated(fn_name)),
                                    args=[Operand.copy(_pf_fmt),
                                          Operand.copy(_pf_str)],
                                    destination=Place(local=_pf_result),
                                    target=_pf_cont,
                                    source_info=span,
                                ),
                            )
                            self.current_block = _pf_cont
                            return Place(local=_pf_result)
            # What: R56 (#365-livenessloop ROOT) -- desugar
            #       mem::replace(&mut <place>, new) into explicit read-old / write-new
            #       MIR statements (old = *place_addr; *place_addr = new; -> old).
            # Why:  The native ABI passes `&mut self.buckets` as the field's pointer
            #       VALUE (addr_of_place q92 emits LoadMem on the last field, NOT a
            #       slot address), but __ubeloer_mem_replace treats arg0 as &dest and
            #       derefs/writes through it. HashMap::grow's
            #         let old = mem::replace(&mut self.buckets, Vec::with_capacity(n))
            #       therefore mem::replace'd through self.buckets[0] (the Vec `buf`
            #       field, null) -> the returned `old_buckets` was 0 -> `for bucket
            #       in old_buckets` called Vec::len(0) -> SIGSEGV at Vec::len+17
            #       (gdb-confirmed: Self::grow <- Self::insert <- build_keyword_table
            #       <- Lexer::new, the compiler's FIRST HashMap grow). The Stage-0
            #       Python path works via object refs, so this desugar is a no-op for
            #       it (place semantics are identical) but is REQUIRED for native.
            #       Mirrors the vec! desugar precedent below. Only the &mut-place form
            #       is desugared; any other shape falls through to the generic Call.
            if fn_name in ("mem::replace", "std::mem::replace"):
                _mr_args = data.get("args") or []
                if len(_mr_args) == 2:
                    _dest_arg = _mr_args[0]
                    _dest_place_expr = None
                    if (hasattr(_dest_arg, "tag") and _dest_arg.tag == "Ref"
                            and isinstance(_dest_arg.data, dict)):
                        _dest_place_expr = _dest_arg.data.get("expr")
                    if _dest_place_expr is not None:
                        # What: Build an assignable Place for the borrowed location.
                        if (hasattr(_dest_place_expr, "tag")
                                and _dest_place_expr.tag == "Field"
                                and isinstance(_dest_place_expr.data, dict)):
                            _dest_place = self._lower_field_place(
                                _dest_place_expr.data, span)
                        elif (hasattr(_dest_place_expr, "tag")
                                and _dest_place_expr.tag == "Index"
                                and isinstance(_dest_place_expr.data, dict)):
                            _dest_place = self._lower_index_place(
                                _dest_place_expr.data, span)
                        else:
                            _dest_place = self._lower_expr(_dest_place_expr)
                        if _dest_place is not None:
                            _old_ty = self.body.locals[_dest_place.local].ty
                            if _dest_place.projection:
                                # Resolve the projected field/element type.
                                _old_ty, _ = infer_expr(
                                    _dest_place_expr, self.type_ctx)
                                _old_ty = self.type_ctx.resolve(_old_ty)
                            # old = *place   (read current value before overwrite)
                            _old_temp = self.body.new_temp(_old_ty, span)
                            self.body.push_stmt(
                                self.current_block,
                                Statement.assign(
                                    Place(local=_old_temp),
                                    Rvalue.use(Operand.copy(_dest_place)),
                                    source_info=span,
                                ),
                            )
                            # *place = new_value
                            _new_place = self._lower_expr(_mr_args[1])
                            _new_op = (Operand.copy(_new_place) if _new_place
                                       else Operand.constant(
                                           Const.scalar(0, Ty.mk_unit())))
                            self.body.push_stmt(
                                self.current_block,
                                Statement.assign(
                                    _dest_place,
                                    Rvalue.use(_new_op),
                                    source_info=span,
                                ),
                            )
                            return Place(local=_old_temp)

            # What: Desugar vec![...] macro into Vec::new() + Vec::push() per element.
            # Why:  Pass 2.24q43 — parser emits vec![a, b, c] as Call(Path("vec"), [a, b, c]).
            #       Linker can't resolve bare "vec" symbol, so it falls back to a noop
            #       tagged-cell stub in .rodata → Vec::push → Vec::grow writes to .rodata
            #       → SIGSEGV. Desugaring to Vec::new + N×Vec::push is the structural fix.
            #       245 call sites affected.
            if fn_name == "vec":
                # What: Lower all arguments first (these become push operands).
                raw_args = data.get("args") or []

                # vec![elem; n] — parser emits Call(Path("vec"), [Expr::Repeat(elem, n)]).
                # Lower::Repeat arm handles ARRAY repeat; for vec, desugar to new + n pushes.
                if len(raw_args) == 1 and raw_args[0].tag == "Repeat":
                    rep = raw_args[0].data
                    rep_elem = rep["elem"]
                    rep_count = rep["count"]
                    # count must be an integer literal for a static-size desugar
                    _lk = rep_count.data.get("lit") if isinstance(rep_count.data, dict) else None
                    count_lit = None
                    if _lk is not None and getattr(_lk, "tag", None) == "Int":
                        count_lit = _lk.value
                    if count_lit is None:
                        # fall back: just push single lower of the Repeat (existing path)
                        arg_places = [self._lower_expr(raw_args[0])]
                    else:
                        # typed as repeat of the same operand
                        rep_place = self._lower_expr(rep_elem)
                        if rep_place is not None:
                            elem_ty_rb = self.body.locals[rep_place.local].ty
                        else:
                            elem_ty_rb = self.type_ctx.fresh_infer()
                        vec_ty_rb = Ty.mk_path("Vec", GenericArgs((elem_ty_rb,)))
                        vec_local_rb = self.body.new_temp(vec_ty_rb, span)
                        new_cont_rb = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.call(
                                func=Operand.constant(Const.unevaluated("Vec::new")),
                                args=[],
                                destination=Place(local=vec_local_rb),
                                target=new_cont_rb,
                                source_info=span,
                            ),
                        )
                        self.current_block = new_cont_rb
                        unit_ty_rb = Ty.mk_unit()
                        for _ in range(int(count_lit)):
                            op = (Operand.copy(rep_place) if rep_place
                                  else Operand.constant(Const.scalar(0, elem_ty_rb)))
                            pd = self.body.new_temp(unit_ty_rb, span)
                            pc = self.body.new_block()
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.call(
                                    func=Operand.constant(Const.unevaluated("Vec::push")),
                                    args=[Operand.copy(Place(local=vec_local_rb)), op],
                                    destination=Place(local=pd),
                                    target=pc,
                                    source_info=span,
                                ),
                            )
                            self.current_block = pc
                        return Place(local=vec_local_rb)
                arg_places = [self._lower_expr(a) for a in raw_args]

                # What: Determine Vec element type from first arg, or fall back to Infer.
                if arg_places:
                    first_arg_ty = self.body.locals[arg_places[0].local].ty
                    vec_ty = Ty.mk_path("Vec", GenericArgs((first_arg_ty,)))
                else:
                    vec_ty = Ty.mk_path("Vec", GenericArgs((self.type_ctx.fresh_infer(),)))

                # What: Emit Vec::new() call → allocate empty Vec.
                vec_local = self.body.new_temp(vec_ty, span)
                new_cont = self.body.new_block()
                self.body.set_terminator(
                    self.current_block,
                    Terminator.call(
                        func=Operand.constant(Const.unevaluated("Vec::new")),
                        args=[],
                        destination=Place(local=vec_local),
                        target=new_cont,
                        source_info=span,
                    ),
                )
                self.current_block = new_cont

                # What: Emit Vec::push (or Vec::push_byte for u8) per element.
                # Why:  Each push appends one element; after all pushes, vec_local
                #       holds the fully populated Vec matching vec![...] semantics.
                #       Pass 2.24q53: use push_byte for Vec<u8> (stride 1).
                unit_ty = Ty.mk_unit()
                push_fn_name = "Vec::push"
                if (arg_places
                        and self._is_byte_type(
                            self.body.locals[arg_places[0].local].ty)):
                    push_fn_name = "Vec::push_byte"
                    # What: Mark this macro-built vec as byte-packed so a subsequent
                    #       `for x in &vec![..]` strides by 1 (VEC_GET_BYTE) not 8.
                    #       Mirrors lower.ub's bytepacked_vec_locals population.
                    self._bytepacked_vec_locals.append(vec_local)
                for ap in arg_places:
                    arg_op = Operand.copy(ap) if ap else Operand.constant(Const.scalar(0, unit_ty))
                    push_dest = self.body.new_temp(unit_ty, span)
                    push_cont = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.call(
                            func=Operand.constant(Const.unevaluated(push_fn_name)),
                            args=[Operand.copy(Place(local=vec_local)), arg_op],
                            destination=Place(local=push_dest),
                            target=push_cont,
                            source_info=span,
                        ),
                    )
                    self.current_block = push_cont

                return Place(local=vec_local)

            # What: q131 -- lower multi-field enum tuple-variant constructors as
            #       ENUM aggregates instead of Calls.
            # Why:  A constructor like Statement::Assign(place, rvalue) was lowered
            #       to Call(Unevaluated("Statement::Assign"), [place, rvalue]). The
            #       linker resolves that symbol to a per-variant tagged-stub
            #       (mov rsi,rdi; lea rdi,[tag-cell]; jmp __ubeloer_alloc_variant)
            #       that builds a FIXED 2-slot {tag, payload} cell from ONLY the
            #       first argument -- every field past index 0 was silently
            #       dropped (proven by tri_a=7/tri_b=0/tri_c=0). Emitting an ENUM
            #       aggregate [tag, f0, f1, ...] makes codegen alloc (1+N) slots
            #       and store every field, matching the destructure's field(i+1)
            #       projection (TupleStruct binding ~line 5130). The tag is the
            #       variant's positional index, which q72 unified across SwitchInt
            #       (_resolve_pattern_variant_tag) and the stub builder's
            #       variant_tag_map -- so the constructed tag == the match tag.
            #       Falls back to the Call path when the variant is unresolvable
            #       (cross-file enum not seeded), so no regression is possible.
            # What: BUG #1 (mirrors mir/lower.ub:lower_call) -- single-segment tuple-struct
            #       constructor `Name(args)`. A `Name(args)` whose Name is a declared struct
            #       (not a local) is a tuple-struct ctor, not a fn call; without this it
            #       emits Const.unevaluated("Name") -> unwired symbol -> NULL -> the first
            #       `w.0` field access SIGSEGVs. Lower the args POSITIONALLY (call order ==
            #       declaration order) into a Struct aggregate, exactly like a `Name{_0:..}`
            #       literal. Arity guard (field count == arg count) keeps a coincidentally-
            #       named fn on the Call path. struct_fields is a dict (one entry per
            #       struct, no duplication) so len() is the true field count.
            if (len(segments) == 1 and fn_name not in self.name_to_local):
                _decl = self.type_ctx.struct_fields.get(fn_name)
                _raw_args = data.get("args") or []
                if _decl is not None and len(_decl) > 0 and len(_decl) == len(_raw_args):
                    _sops = []
                    for _a in _raw_args:
                        _p = self._lower_expr(_a)
                        _sops.append(Operand.copy(_p) if _p
                                     else Operand.constant(Const.scalar(0, Ty.mk_unit())))
                    _sres = self.body.new_temp(Ty.mk_path(fn_name), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=_sres),
                            Rvalue.aggregate(AggregateKind.STRUCT, fn_name, _sops),
                            source_info=span,
                        ),
                    )
                    return Place(local=_sres)

            _ev_result = self._try_lower_enum_variant_aggregate(fn_name, data, span)
            if _ev_result is not None:
                return _ev_result

            # What: Capturing-closure dispatch -- `f(x)` where f is a local holding a
            #       capturing-closure env. DIRECT-call the lifted __closure fn with the
            #       env fields threaded as leading args. Mirrors mir/lower.ub's
            #       lower_call capturing intercept.
            if fn_name in self.name_to_local:
                _cf_local = self.name_to_local[fn_name]
                _cf_ci = self._cap_find_closure(_cf_local)
                if _cf_ci >= 0:
                    return self._cap_lower_capturing_call(
                        func_expr, _cf_local, _cf_ci, data, span)

            if fn_name not in self.name_to_local:
                # What: Named function reference -- emit as Unevaluated const.
                func_op = Operand.constant(Const.unevaluated(fn_name))

        if func_op is None:
            func_place = self._lower_expr(func_expr)
            func_op = Operand.copy(func_place) if func_place else Operand.constant(Const.unevaluated("unknown"))

        # R224 -- callee identity for the slice-descriptor decision (single-segment
        #   free-fn name; "" for qualified/indirect callees -> no wrapping).
        callee_name = self._call_callee_name(func_expr)

        # R224 -- lower each arg, wrapping an ARRAY source in a {data_ptr,len} slice
        #   descriptor when it feeds a `&[T]` param (see _maybe_slice_descriptor). A
        #   Vec/`&Vec` source already IS a descriptor and passes through untouched.
        raw_args = data.get("args") or []
        arg_ops = []
        for _sai in range(len(raw_args)):
            # Phase 2 (closure escape): a CAPTURING closure passed by value as a
            # fn-typed arg would hand the callee an ENV pointer that it invokes as a
            # code pointer (SIGSEGV). Substitute the code-pointer __panic_oob trap so
            # the callee's indirect call lands on a LOUD panic (exit 101), never a
            # silent crash. A correct env-threaded escape ABI is deferred (Phase 3).
            if self._cap_arg_is_capturing(raw_args[_sai]) >= 0:
                _capt = self.body.new_temp(Ty.mk_path("usize"), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=_capt),
                        Rvalue.use(Operand.constant(Const.unevaluated("__panic_oob"))),
                        source_info=span,
                    ),
                )
                arg_ops.append(Operand.copy(Place(local=_capt)))
                continue
            _ap = self._lower_expr(raw_args[_sai])
            _wrapped = self._maybe_slice_descriptor(callee_name, _sai, raw_args[_sai], _ap, span)
            if _wrapped is not None:
                arg_ops.append(Operand.copy(_wrapped))
            else:
                arg_ops.append(Operand.constant(Const.scalar(0, Ty.mk_unit())))

        ty, _ = infer_expr(ast.Expr("Call", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)

        cont_block = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=func_op,
                args=arg_ops,
                destination=Place(local=result),
                target=cont_block,
                source_info=span,
            ),
        )
        self.current_block = cont_block
        return Place(local=result)

    def _call_callee_name(self, func_expr) -> str:
        """
        What: R224 -- single-segment name of a direct call's callee (`f(..)` -> "f"),
              else "" for a qualified/indirect callee. Keys the slice-param shadow only;
              a wrong/empty name yields -1 in slice_param_stride (no descriptor built).
        """
        if (func_expr and hasattr(func_expr, "tag") and func_expr.tag == "Path"
                and func_expr.data and hasattr(func_expr.data, "segments")
                and func_expr.data.segments):
            segs = func_expr.data.segments
            if len(segs) == 1:
                return segs[0].ident
        return ""

    def _maybe_slice_descriptor(self, callee: str, idx: int, arg_expr, ap,
                                span: Optional[Span]):
        """
        What: R224 -- when arg `idx` feeds a `&[T]` slice param of `callee` AND the arg
              is `&<array>` (fixed-array LOCAL or array LITERAL), build a 2-word slice
              DESCRIPTOR {data_ptr = array block address, len = N} and return its address
              (ONE thin slot). Otherwise return `ap` unchanged. Behavioral lockstep with
              lower.ub's maybe_slice_descriptor: a Vec/`&Vec` source is passed through,
              and a `&[T;N]` array-ref (Ref-of-Array inner) is NOT wrapped (stays R154).
        """
        if not callee:
            return ap
        stride = self.type_ctx.slice_param_stride(callee, idx)
        if stride < 0:
            return ap
        # R254 (item TT) NOT mirrored -- the .ub adds a TT branch here that byte-packs a
        #   PATH-LOCAL which is an ARRAY-source slice local (slice_qword_locals) fed to a
        #   stride-1 `&[u8]` param. That branch is keyed on slice_qword_locals membership, a
        #   per-source stride shadow the .py deliberately does NOT track (see the R239 note in
        #   _lower_stmt Let: CPython infer resolves the stride in _lower_index directly). Like
        #   R239, this stays .ub-only: the compiler's OWN .ub bundle has NO `let x:&[u8]=&arr;
        #   f(x)` construct (grep=0), so the TT branch NEVER fires when .py builds canon (canon
        #   md5 unaffected by it), and the crucible parity gate would surface any drift should
        #   one ever enter the bundle. Corpus progs (paramarru8_local) are compiled by the
        #   NATIVE canon/stage2 (.ub logic), where the TT branch DOES fire -- not by this .py.
        n = self._slice_arg_array_len(arg_expr)
        if n < 0:
            return ap
        if ap is None:
            return ap
        # R249 -- a BYTE (u8/i8, stride-1) `&[u8]` param fed a QWORD-slotted [u8;N] array
        #   source needs a BYTE-PACKED copy: the array splays each u8 into an 8-byte slot,
        #   but the callee indexes/iterates a `&[u8]` at stride 1. Materialize a real
        #   byte-packed Vec<u8> and pass `&vec` so stride-1 reads land on consecutive bytes
        #   (item paramarru8: xs[1] must read 20, not byte 1 of slot0 = 0). Non-byte params
        #   (stride 8) keep the thin descriptor -- the qword array matches their stride-8
        #   element load. Behavioral lockstep with lower.ub's build_bytepacked_slice.
        if stride == 1:
            return self._build_bytepacked_slice(ap, n, span)
        i64_ty = Ty.mk_int(IntTy.I64)
        cell_ops = [Operand.copy(ap), Operand.constant(Const.scalar(n, i64_ty))]
        cell_ty = Ty.mk_array(i64_ty, 2)
        cell_local = self.body.new_temp(cell_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cell_local),
                Rvalue.aggregate(AggregateKind.ARRAY, None, cell_ops),
                source_info=span,
            ),
        )
        return Place(local=cell_local)

    def _build_bytepacked_slice(self, data_place, n: int, span: Optional[Span]) -> Place:
        """
        What: R249 -- materialize a byte-PACKED Vec<u8> holding the N u8 elements of a
              QWORD-slotted [u8;N] array source, and return `&vec` so a `&[u8]` param reads
              it at stride 1. (1) thin {arr_ptr,N} qword descriptor over the source so
              element i reads with a stride-8 Index (the array's native slotting); (2)
              Vec::new(); (3) N x Vec::push_byte(vec, elem_i) -- appends one byte AND
              maintains vec.len; (4) `&vec`. Behavioral lockstep with lower.ub's
              build_bytepacked_slice (the .ub emits the BARE `push_byte` symbol via
              container_method_symbol; the .py uses the qualified `Vec::push_byte`, exactly
              as the two producers' vec! desugars differ).
        Why:  push_byte's byte-packed store makes the callee's stride-1 index/iter correct,
              and the real Vec carries a correct len@8 for the callee's bounds check (a
              hand-built descriptor with a mis-set len is what __panic_oob'd the earlier
              materialization trial).
        """
        # (1) thin qword descriptor over the source array (for stride-8 element reads).
        i64_ty = Ty.mk_int(IntTy.I64)
        desc_ops = [Operand.copy(data_place), Operand.constant(Const.scalar(n, i64_ty))]
        desc_ty = Ty.mk_array(i64_ty, 2)
        desc_local = self.body.new_temp(desc_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=desc_local),
                Rvalue.aggregate(AggregateKind.ARRAY, None, desc_ops),
                source_info=span,
            ),
        )
        # (2) Vec::new() -> empty byte-packed heap Vec<u8>.
        vec_ty = Ty.mk_path("Vec", GenericArgs((Ty.mk_uint(UIntTy.U8),)))
        vec_local = self.body.new_temp(vec_ty, span)
        new_cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::new")),
                args=[],
                destination=Place(local=vec_local),
                target=new_cont,
                source_info=span,
            ),
        )
        self.current_block = new_cont
        # (3) push each qword-slotted u8 as a byte.
        usize_ty = Ty.mk_uint(UIntTy.USIZE)
        unit_ty = Ty.mk_unit()
        for i in range(n):
            idx_local = self.body.new_temp(usize_ty, span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=idx_local),
                    Rvalue.use(Operand.constant(Const.scalar(i, usize_ty))),
                    source_info=span,
                ),
            )
            elem_local = self.body.new_temp(i64_ty, span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=elem_local),
                    Rvalue.use(Operand.copy(Place(
                        local=desc_local,
                        projection=[PlaceElem.index(idx_local, elem_size=8)],
                    ))),
                    source_info=span,
                ),
            )
            push_dest = self.body.new_temp(unit_ty, span)
            push_cont = self.body.new_block()
            self.body.set_terminator(
                self.current_block,
                Terminator.call(
                    func=Operand.constant(Const.unevaluated("Vec::push_byte")),
                    args=[Operand.copy(Place(local=vec_local)),
                          Operand.copy(Place(local=elem_local))],
                    destination=Place(local=push_dest),
                    target=push_cont,
                    source_info=span,
                ),
            )
            self.current_block = push_cont
        # (4) &vec -- the address is what a `&[u8]` param expects ({data_ptr@0,len@8}).
        ref_ty = Ty.mk_ref(Region(), vec_ty, Mutability.IMMUT)
        ref_local = self.body.new_temp(ref_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=ref_local),
                Rvalue.ref(Region(), Mutability.IMMUT, Place(local=vec_local)),
                source_info=span,
            ),
        )
        return Place(local=ref_local)

    def _slice_arg_array_len(self, arg_expr) -> int:
        """
        What: R224 -- N when `arg_expr` is `&<array>` (fixed-array LOCAL or array
              LITERAL), else -1. Peels the outer `&`; an array LITERAL yields its element
              count directly, and a Path/local is inferred and accepted ONLY when its type
              is a DIRECT `[T;N]` (NOT `&[T;N]`, which stays on the R154 inline path --
              lockstep with lower.ub's local_array_count, which does no inner-Ref peel).
        """
        if not (hasattr(arg_expr, "tag") and arg_expr.tag == "Ref"):
            return -1
        ref_data = arg_expr.data
        if not isinstance(ref_data, dict):
            return -1
        inner = ref_data.get("expr")
        if inner is None:
            return -1
        if inner.tag == "Array":
            elems = inner.data or []
            return len(elems)
        try:
            inferred_ty, _ = infer_expr(inner, self.type_ctx)
            resolved = self.type_ctx.resolve(inferred_ty)
        except Exception:
            return -1
        if (resolved.tag == "Array" and isinstance(resolved.data, tuple)
                and len(resolved.data) == 2):
            _elem, count = resolved.data
            if isinstance(count, int) and count > 0:
                return count
        return -1

    def _lower_int_bit_method(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: B2b -- synthesize integer bit methods in pure MIR (LOCKSTEP with
              mir/lower.ub `lower_int_bit_method`). count_ones/count_zeros/
              leading_zeros/trailing_zeros/rotate_left/rotate_right/swap_bytes/
              reverse_bits via width-parameterized SWAR sequences. The receiver is
              evaluated ONCE into an unsigned width-N temp so all `>>` are logical.
        Why:  Otherwise these 8 methods fall through to the generic dispatch -> an
              undefined symbol -> noop stub -> 0 for every input (the @LOUD-SINK
              noop-stub class).
        NOTE: The self-compiler source never self-uses these methods, so this path
              is NOT exercised by the canon build; it exists for .py/.ub lockstep
              and future self-use. The authoritative, oracle+parity-verified locus
              is the .ub twin.
        """
        method = data.get("method", "")
        receiver = data["receiver"]
        args = data.get("args") or []
        rty, _ = infer_expr(receiver, self.type_ctx)
        tn = _extract_type_name(self.type_ctx.resolve(rty))
        if tn in ("u8", "i8"):
            w = 8
        elif tn in ("u16", "i16"):
            w = 16
        elif tn in ("u64", "i64", "usize", "isize"):
            w = 64
        else:
            w = 32
        uty = {8: Ty.mk_uint(UIntTy.U8), 16: Ty.mk_uint(UIntTy.U16),
               32: Ty.mk_uint(UIntTy.U32), 64: Ty.mk_uint(UIntTy.U64)}[w]
        u32ty = Ty.mk_uint(UIntTy.U32)
        # A raw MIR BinaryOp does NOT self-mask to the operand width (only the
        # source-level lower_binary path does), so shifts/mul/add can retain bits
        # above bit N. Mask every synthesized result back to N bits for w<64;
        # w==64 wraps naturally at the machine word. LOCKSTEP with emit_mask/ty_mask
        # in mir/lower.ub.
        _mask = {8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: None}[w]

        def emit_mask(t):
            if _mask is None:
                return t
            t2 = self.body.new_temp(uty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=t2), Rvalue.binary_op(
                    MirBinOp.BIT_AND, Operand.copy(Place(local=t)),
                    Operand.constant(Const.scalar(_mask, uty)))))
            return t2

        def ci(src, op, imm):
            t = self.body.new_temp(uty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=t), Rvalue.binary_op(
                    op, Operand.copy(Place(local=src)),
                    Operand.constant(Const.scalar(imm, uty)))))
            return emit_mask(t)

        def ic(imm, op, src):
            t = self.body.new_temp(uty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=t), Rvalue.binary_op(
                    op, Operand.constant(Const.scalar(imm, uty)),
                    Operand.copy(Place(local=src)))))
            return emit_mask(t)

        def ll(a, op, b):
            t = self.body.new_temp(uty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=t), Rvalue.binary_op(
                    op, Operand.copy(Place(local=a)),
                    Operand.copy(Place(local=b)))))
            return emit_mask(t)

        def use(src, ty):
            t = self.body.new_temp(ty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=t), Rvalue.use(Operand.copy(Place(local=src)))))
            return t

        def swar_swap(v, sh, mask):
            a2 = ci(ci(v, MirBinOp.SHR, sh), MirBinOp.BIT_AND, mask)
            b2 = ci(ci(v, MirBinOp.BIT_AND, mask), MirBinOp.SHL, sh)
            return ll(a2, MirBinOp.BIT_OR, b2)

        def swar_halves(v, sh):
            return ll(ci(v, MirBinOp.SHR, sh), MirBinOp.BIT_OR, ci(v, MirBinOp.SHL, sh))

        def fold_or(f, s):
            return ll(f, MirBinOp.BIT_OR, ci(f, MirBinOp.SHR, s))

        _POP = {
            8:  (85, 51, 15, None, None),
            16: (21845, 13107, 3855, 257, 8),
            32: (1431655765, 858993459, 252645135, 16843009, 24),
            64: (6148914691236517205, 3689348814741910323,
                 1085102592571150095, 72340172838076673, 56),
        }

        def count_ones(x):
            m1, m2, m4, mul, sh = _POP[w]
            s1m = ci(ci(x, MirBinOp.SHR, 1), MirBinOp.BIT_AND, m1)
            x1 = ll(x, MirBinOp.SUB, s1m)
            x1a = ci(x1, MirBinOp.BIT_AND, m2)
            s2m = ci(ci(x1, MirBinOp.SHR, 2), MirBinOp.BIT_AND, m2)
            x2 = ll(x1a, MirBinOp.ADD, s2m)
            x3s = ll(x2, MirBinOp.ADD, ci(x2, MirBinOp.SHR, 4))
            x3 = ci(x3s, MirBinOp.BIT_AND, m4)
            if mul is None:
                return x3
            return ci(ci(x3, MirBinOp.MUL, mul), MirBinOp.SHR, sh)

        def count_zeros(x):
            return ic(w, MirBinOp.SUB, count_ones(x))

        def leading_zeros(x):
            shifts = {8: [1, 2, 4], 16: [1, 2, 4, 8],
                      32: [1, 2, 4, 8, 16], 64: [1, 2, 4, 8, 16, 32]}[w]
            f = x
            for s in shifts:
                f = fold_or(f, s)
            return ic(w, MirBinOp.SUB, count_ones(f))

        def trailing_zeros(x):
            neg = ic(0, MirBinOp.SUB, x)
            andv = ll(x, MirBinOp.BIT_AND, neg)
            m1 = ci(andv, MirBinOp.SUB, 1)
            return count_ones(m1)

        def rotate(x, k, is_left):
            km = ci(k, MirBinOp.REM, w)
            nmk = ci(ic(w, MirBinOp.SUB, km), MirBinOp.REM, w)
            if is_left:
                lft = ll(x, MirBinOp.SHL, km)
                rgt = ll(x, MirBinOp.SHR, nmk)
            else:
                lft = ll(x, MirBinOp.SHR, km)
                rgt = ll(x, MirBinOp.SHL, nmk)
            return ll(lft, MirBinOp.BIT_OR, rgt)

        def swap_bytes(x):
            if w == 8:
                return use(x, uty)
            if w == 16:
                return swar_halves(x, 8)
            if w == 32:
                terms = [ci(ci(x, MirBinOp.SHR, 24), MirBinOp.BIT_AND, 255),
                         ci(ci(x, MirBinOp.SHR, 8), MirBinOp.BIT_AND, 65280),
                         ci(ci(x, MirBinOp.SHL, 8), MirBinOp.BIT_AND, 16711680),
                         ci(x, MirBinOp.SHL, 24)]
            else:
                terms = [ci(ci(x, MirBinOp.SHR, 56), MirBinOp.BIT_AND, 255),
                         ci(ci(x, MirBinOp.SHR, 40), MirBinOp.BIT_AND, 65280),
                         ci(ci(x, MirBinOp.SHR, 24), MirBinOp.BIT_AND, 16711680),
                         ci(ci(x, MirBinOp.SHR, 8), MirBinOp.BIT_AND, 4278190080),
                         ci(ci(x, MirBinOp.SHL, 8), MirBinOp.BIT_AND, 1095216660480),
                         ci(ci(x, MirBinOp.SHL, 24), MirBinOp.BIT_AND, 280375465082880),
                         ci(ci(x, MirBinOp.SHL, 40), MirBinOp.BIT_AND, 71776119061217280),
                         ci(x, MirBinOp.SHL, 56)]
            r = terms[0]
            for t in terms[1:]:
                r = ll(r, MirBinOp.BIT_OR, t)
            return r

        def reverse_bits(x):
            if w == 8:
                v = swar_swap(x, 1, 85)
                v = swar_swap(v, 2, 51)
                return swar_halves(v, 4)
            if w == 16:
                v = swar_swap(x, 1, 21845)
                v = swar_swap(v, 2, 13107)
                v = swar_swap(v, 4, 3855)
                return swar_halves(v, 8)
            if w == 32:
                v = swar_swap(x, 1, 1431655765)
                v = swar_swap(v, 2, 858993459)
                v = swar_swap(v, 4, 252645135)
                v = swar_swap(v, 8, 16711935)
                return swar_halves(v, 16)
            v = swar_swap(x, 1, 6148914691236517205)
            v = swar_swap(v, 2, 3689348814741910323)
            v = swar_swap(v, 4, 1085102592571150095)
            v = swar_swap(v, 8, 71777214294589695)
            v = swar_swap(v, 16, 281470681808895)
            return swar_halves(v, 32)

        recv_opt = self._lower_expr(receiver)
        recv_op = (Operand.copy(recv_opt) if recv_opt
                   else Operand.constant(Const.scalar(0, uty)))
        x = self.body.new_temp(uty, span)
        self.body.push_stmt(self.current_block, Statement.assign(
            Place(local=x), Rvalue.use(recv_op)))

        if method == "count_ones":
            return Place(local=use(count_ones(x), u32ty))
        if method == "count_zeros":
            return Place(local=use(count_zeros(x), u32ty))
        if method == "leading_zeros":
            return Place(local=use(leading_zeros(x), u32ty))
        if method == "trailing_zeros":
            return Place(local=use(trailing_zeros(x), u32ty))
        if method == "swap_bytes":
            return Place(local=swap_bytes(x))
        if method == "reverse_bits":
            return Place(local=reverse_bits(x))
        if method in ("rotate_left", "rotate_right"):
            k_opt = self._lower_expr(args[0])
            k_op = (Operand.copy(k_opt) if k_opt
                    else Operand.constant(Const.scalar(0, uty)))
            k = self.body.new_temp(uty, span)
            self.body.push_stmt(self.current_block, Statement.assign(
                Place(local=k), Rvalue.use(k_op)))
            return Place(local=rotate(x, k, method == "rotate_left"))
        return Place(local=x)

    def _lower_method_call(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a method call to a Call terminator with receiver as first arg.
        Why:  Method calls `obj.method(args)` are desugared to
              `Type::method(obj, args)` with the mangled qualified name.
              The receiver type is inferred to resolve the correct impl method.
              Pass 2.13a: static dispatch via mangled name lookup.
        """
        # What: q93 — detect hashmap.keys().cloned().collect() chain.
        # Why:  keys(), cloned(), collect() are all noop stubs. The chain must be
        #       lowered to a single HashMap::keys_collect runtime call that returns
        #       a real Vec of HashMap keys.
        chain_result = self._detect_keys_collect_chain(data, span)
        if chain_result is not None:
            return chain_result

        # What: Detect <iterable>.iter().map(|x| expr).collect::<Vec<T>>() chain.
        # Why:  iter(), map(), collect() all fall through to noop stubs at link time
        #       that return VARIANT WRAPPERS ([tag, payload] 16-byte cells) instead
        #       of real Vec{data,len,cap}. The caller treats the wrapper as a Vec:
        #       len() reads the tag as the "length" → garbage → spurious arg-count
        #       mismatches → crash. This is the root cause of all cross-function
        #       CALL SIGSEGVs in Stage 1 (infer_call and record_term_uses build
        #       arg_tys via .iter().map().collect()). Lowering the chain to a real
        #       Vec::new + index-loop + closure-call + Vec::push sequence produces
        #       a genuine Vec with correct data/len/cap layout.
        imc_result = self._detect_iter_map_collect_chain(data, span)
        if imc_result is not None:
            return imc_result

        # What: q93 — detect vec.sort() and redirect to Vec::sort runtime stub.
        sort_result = self._detect_vec_sort(data, span)
        if sort_result is not None:
            return sort_result

        # What: q178 — detect vec.sort_by(|a, b| keyA.cmp(&keyB)) and synthesize an
        #       in-place comparison sort, honoring the closure's key expressions.
        # Why:  `sort_by` has NO runtime stub (stdlib_stubs_builder maps only
        #       `sort`/`Vec::sort`), so it compiles to a NOOP in the native binary.
        #       The self-compiler's two linear-scan allocators call sort_by to order
        #       live ranges/active lists by start point; an unsorted scan produces a
        #       wrong allocation → register clobber. (Stage-0 Python regalloc uses
        #       list.sort and is unaffected, which masked this as a "native-only"
        #       miscompile.) Synthesizing the sort from proven MIR (Vec::len, VEC_GET,
        #       VEC_SET, LT, counter loops) gives the native allocator a real sort.
        sort_by_result = self._detect_vec_sort_by(data, span)
        if sort_by_result is not None:
            return sort_by_result

        # What: B4 batch22 -- `m.entry(k).or_insert(d)` / `.or_insert_with(f)` desugar
        #       to a get-or-insert that yields &mut V. Must run BEFORE the receiver is
        #       lowered (it never lowers the `.entry(k)` call standalone -- it extracts
        #       m/k from it). Returns None (clean fall-through) for any non-entry shape.
        entry_result = self._detect_entry_or_insert(data, span)
        if entry_result is not None:
            return entry_result

        # What: 2026-09-29 key-kind lane (Option B). .ub/.py LOCKSTEP with
        #       mir/lower.ub lower_method_call: a ref key into a heap place is
        #       canonicalized to its pointee VALUE before dispatch, so insert/
        #       get/remove/contains_key all hash the same scalar.
        #       `m.get(&r.field)` -> `m.get(r.field)`; bound-ref path
        #       `let kr = &r.field; m.get(kr)` -> `m.get(*kr)`.
        #       A heap-arena address sits below the intrinsic's heap_end
        #       heuristic, which otherwise hashes the ADDRESS as the key.
        #       repro_s/dd/bb/cc class: docs/probe_battery/ring0_repros/.
        _margs = data.get("args") or []
        if data.get("method", "") in ("get", "get_mut", "contains_key", "remove", "insert") and _margs:
            _karg = _margs[0]
            _strip = None
            if getattr(_karg, "tag", None) == "Ref":
                _ki = _karg.data.get("expr") if isinstance(_karg.data, dict) else None
                if getattr(_ki, "tag", None) in ("Field", "Index"):
                    _strip = _ki
            elif getattr(_karg, "tag", None) == "Path" and len(_karg.data.segments) == 1:
                _knm = _karg.data.segments[0].ident
                if _knm in self.name_to_local and \
                        self.type_ctx.resolve(self._local_type(self.name_to_local[_knm])).tag == "Ref":
                    # bound to a &T local: strip to a deref of the ref
                    _strip = Expr.DerefExpr(_karg, span=getattr(_karg, "span", None))
            if _strip is not None:
                _new_args = [_strip] + _margs[1:]
                _nd = dict(data)
                _nd["args"] = _new_args
                return self._lower_method_call(_nd, span)

        # What: `x.to_bits()` (f64) -> a bare Rvalue::Use retyped to u64.
        # Why:  .ub/.py LOCKSTEP with mir/lower.ub's lower_method_call to_bits arm.
        #       UBELoER's ABI carries an f64 in a GENERAL PURPOSE register as its raw
        #       IEEE-754 bit pattern (emit_ffloor_body's prologue is `movq xmm0,rdi` and
        #       its epilogue `movq rax,xmm0` -- the float arrives and leaves in a GP reg
        #       as BITS), so f64 -> u64 reinterpret costs ZERO instructions: it is the
        #       exact inverse of the from_bits identity reinterpret. It must NOT be a
        #       Cast -- Rvalue.cast would fire cvttsd2si and CONVERT 1.5 -> 1 rather than
        #       reinterpret. Without this arm `to_bits` falls to the generic dispatch and,
        #       because "to_bits" sits on crate_to_elf.ub's is_selfhost_noop_allowed list,
        #       ships as a noop stub returning 0 with rc 0 and NO diagnostic (a K1 silent
        #       sink). codegen/serialize.ub's write_f64 depends on this: while stubbed it
        #       serialized every f64 as eight ZERO bytes.
        if data.get("method", "") == "to_bits" and not (data.get("args") or []):
            _tb_rt, _ = infer_expr(data["receiver"], self.type_ctx)
            if self.type_ctx.resolve(_tb_rt).tag == "Float":
                tb_recv = self._lower_expr(data["receiver"])
                tb_op = (Operand.copy(tb_recv) if tb_recv
                         else Operand.constant(Const.scalar(0, Ty.mk_float(FloatTy.F64))))
                tb_dest = self.body.new_temp(Ty.mk_uint(UIntTy.U64), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=tb_dest),
                        Rvalue.use(tb_op),
                        source_info=span,
                    ),
                )
                return Place(local=tb_dest)

        # What: R181 BUG-A -- `x.sqrt()` (f64) -> Call(__ubeloer_fsqrt, [recv]).
        # Why:  .ub/.py LOCKSTEP with mir/lower.ub's lower_method_call sqrt arm. Without
        #       a route, `.sqrt()` falls to the generic dispatch -> an unwired noop ->
        #       0 for every input. The 1-arg helper (SQRTSD) is emitted byte-identically
        #       by builder.py (canon runtime) and emit_fsqrt_body in crate_to_elf.ub
        #       (stage2). Result is typed f64.
        if data.get("method", "") in ("sqrt", "exp", "ln", "sin", "cos", "tanh") and not (data.get("args") or []):
            sq_recv = self._lower_expr(data["receiver"])
            sq_op = (Operand.copy(sq_recv) if sq_recv
                     else Operand.constant(Const.scalar(0, Ty.mk_float(FloatTy.F64))))
            sq_dest = self.body.new_temp(Ty.mk_float(FloatTy.F64), span)
            sq_cont = self.body.new_block()
            _fsmap = {"sqrt": "__ubeloer_fsqrt", "exp": "__ubeloer_exp",
                      "ln": "__ubeloer_ln", "sin": "__ubeloer_sin",
                      "cos": "__ubeloer_cos", "tanh": "__ubeloer_tanh"}
            self.body.set_terminator(
                self.current_block,
                Terminator.call(
                    func=Operand.constant(Const.unevaluated(_fsmap[data["method"]])),
                    args=[sq_op],
                    destination=Place(local=sq_dest),
                    target=sq_cont,
                    source_info=span,
                ),
            )
            self.current_block = sq_cont
            return Place(local=sq_dest)

        # What: B2b -- integer bit methods (LOCKSTEP with mir/lower.ub's
        #       lower_method_call arm gated by recv_is_integer). Gate by exact
        #       name + arg-count + integer receiver, then synthesize in pure MIR.
        _bm = data.get("method", "")
        _bargs = data.get("args") or []
        _bit0 = ("count_ones", "count_zeros", "leading_zeros",
                 "trailing_zeros", "swap_bytes", "reverse_bits")
        if (((_bm in _bit0 and len(_bargs) == 0)
             or (_bm in ("rotate_left", "rotate_right") and len(_bargs) == 1))
                and data.get("receiver") is not None):
            _rt, _ = infer_expr(data["receiver"], self.type_ctx)
            if self.type_ctx.resolve(_rt).tag in ("UInt", "Int"):
                return self._lower_int_bit_method(data, span)

        # What: B7 D2 -- Option/Result FnOnce combinators desugar to an inline match
        #       (map/and_then/map_err/or_else/unwrap_or_else/filter). Must run BEFORE
        #       the receiver is lowered, since the desugar re-lowers it as the match
        #       scrutinee. Returns None (falls through) for non-Option/Result receivers.
        _cmb = self._try_lower_option_result_combinator(data, span)
        if _cmb is not None:
            return _cmb

        recv_place = self._lower_expr(data["receiver"])
        # R222 (item I): a `&mut String` receiver is a REAL reference (Dir 2). The
        # String VALUE is one deref past the reference, so auto-deref the receiver
        # place -- this drives BOTH the method arg (Copy(*s)) and the push_str/
        # String::push write-back (*s = result, a store THROUGH the ref that reaches
        # the caller's String). Strictly Ref(String, MUT); see the helper.
        recv_place = self._mut_string_ref_autoderef(data.get("receiver"), recv_place)
        arg_places = [self._lower_expr(a) for a in (data.get("args") or [])]

        ty, _ = infer_expr(ast.Expr("MethodCall", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)

        # What: Resolve the method to a qualified name (Type::method).
        # Why:  The receiver's type determines which impl provides the method.
        #       We infer the receiver type, extract the type name, and construct
        #       the mangled name for the Unevaluated const operand.
        method_name = data.get("method", "")
        qualified_name = method_name  # What: Fallback to bare name.

        # What: Infer receiver type to get the owning type name.
        recv_expr = data.get("receiver")
        if recv_expr is not None:
            recv_ty, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_recv_ty = self.type_ctx.resolve(recv_ty)
            type_name = _extract_type_name(resolved_recv_ty)
            # Anonymous nested op receiver like `a.add(b).add(b)`'s desugared form
            # `(a+b).add(b)`: infer_expr can't resolve the Binary's type on canon, so
            # recover it from the leftmost struct atom (chained struct ops are
            # homogeneous). Lockstep with mir/lower.ub lower_method_call.
            if not type_name and getattr(recv_expr, "tag", None) == "Binary":
                nested = recv_expr.data.get("lhs")
                if nested is not None and getattr(nested, "tag", None) == "Path":
                    ip = nested.data
                    if ip and getattr(ip, "segments", None) and len(ip.segments) == 1:
                        nm = ip.segments[0].ident
                        if nm in self.name_to_local:
                            lt = self._local_type(self.name_to_local[nm])
                            if lt is not None:
                                type_name = _extract_type_name(lt)
            if type_name:
                candidate = f"{type_name}::{method_name}"
                # What: Check if the qualified name is registered.
                if candidate in self.type_ctx.fn_registry:
                    qualified_name = candidate
                # What: Pass 2.24q56 -- primitive type methods always use qualified name.
                # Why:  Primitive types (u8, u16, u32, u64, i8..i64, usize, isize) have
                #       methods like to_le_bytes that need type-width discrimination at
                #       link time. These are NOT in fn_registry (they're runtime intrinsics,
                #       not user-defined functions). Always emit the qualified name so the
                #       stubs builder can route u16::to_le_bytes, u32::to_le_bytes, etc.
                #       to width-specific assembly implementations.
                elif type_name in _PRIMITIVE_TYPE_NAMES:
                    qualified_name = candidate
                else:
                    # What: Try stripping references (&T -> T).
                    inner_name = _extract_inner_type_name(resolved_recv_ty)
                    if inner_name:
                        candidate2 = f"{inner_name}::{method_name}"
                        if candidate2 in self.type_ctx.fn_registry:
                            qualified_name = candidate2
                        elif inner_name in _PRIMITIVE_TYPE_NAMES:
                            qualified_name = candidate2

        # What: Monomorphize Vec<u8>::push to byte-stride variant.
        # Why:  Pass 2.24q53 -- the generic Vec::push calls __ubeloer_ptr_add
        #       (stride 8) and __ubeloer_ptr_write (8-byte store). For Vec<u8>,
        #       this wastes 8x memory and exhausts the 4MB heap after ~131K pushes.
        #       Redirect to Vec::push_byte which uses stride 1 + byte store.
        #       Also handle Vec<u8>::extend (calls push internally).
        if method_name == "push" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            if self._is_vec_u8_type(resolved_check):
                qualified_name = "Vec::push_byte"
                # What: Mark this byte-packed receiver local so a subsequent
                #       `for x in &recv` strides by 1 (VEC_GET_BYTE) not 8.
                #       Mirrors lower.ub's bytepacked_vec_locals population; only a
                #       single-segment Path receiver is resolvable to a local.
                if recv_expr.tag == "Path":
                    _bpv_data = recv_expr.data
                    _bpv_name = None
                    if getattr(_bpv_data, "segments", None) and len(_bpv_data.segments) == 1:
                        _bpv_name = _bpv_data.segments[0].ident
                    elif isinstance(_bpv_data, str):
                        _bpv_name = _bpv_data
                    if _bpv_name and _bpv_name in self.name_to_local:
                        self._bytepacked_vec_locals.append(self.name_to_local[_bpv_name])
            # What: Route String::push(char) to the String-layout intrinsic.
            # Why:  L1 string-literal output -- the bare/Vec push dispatch sends
            #       String::push to __ubeloer_vec_push (stride-8 WORD push on Vec
            #       layout {data@0,len@8,cap@16}), which overwrites the String's
            #       u32 len @0 with a buffer pointer and stores chars stride-8 in a
            #       separate buffer -- so as_bytes() reads garbage. The lexer builds
            #       every string-literal via value.push(escaped), the ONLY push(char)
            #       site in the compiler. Native String layout is [u32 len @0]
            #       [content @4][NUL]; String::push -> __ubeloer_string_push mirrors
            #       __ubeloer_str_concat and returns a NEW string. The receiver
            #       write-back (recv = result) is handled below, like push_str.
            #       Mirrors the type detection used by the is_empty block.
            elif _extract_type_name(resolved_check) in ("String", "str"):
                qualified_name = "String::push"

        # Pass 2.24q99 fix: Vec<u8>::extend(&Vec<u8>) → Vec::extend_from_slice.
        # The default `extend` dispatches to noop __ubeloer_alloc_variant, causing
        # silent data loss in encode_fn's result.extend(&encoded.bytes) call.
        # Vec layout {data,len,cap} is binary-compatible with fat-ptr {data,len}
        # for the first 16 bytes, so &Vec<T> works as &[T] for extend_from_slice.
        # Pass 2.24q101: route non-u8 Vecs to word-stride variant.
        if method_name == "extend" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            if self._is_vec_u8_type(resolved_check):
                qualified_name = "Vec::extend_from_slice"
            else:
                qualified_name = "Vec::extend_from_slice_words"

        # What: Monomorphize Vec<u8>::clone to byte-stride variant.
        # Why:  Pass 2.24q59 -- the compiled Vec::clone (from generic vec.ub) calls
        #       Vec::with_capacity(self.len) then a push loop. with_capacity computes
        #       alloc(cap * size_of::<T>()) where size_of returns 8 (bootstrap stub).
        #       The push inside clone uses ptr_add (stride 8). For Vec<u8>, this
        #       over-allocates by 8x AND stores bytes at 8-byte intervals, corrupting
        #       the data layout. When a Vec<u8> previously grown by push_byte/
        #       extend_from_slice (byte-stride intrinsics) is cloned, the capacity
        #       mismatch causes alloc with a garbage size → OOM SIGSEGV in alloc.
        #       Fix: redirect Vec<u8>::clone to __ubeloer_vec_clone_bytes which does
        #       a correct byte-stride memcpy clone.
        if method_name == "clone" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            if self._is_vec_u8_type(resolved_check):
                qualified_name = "Vec::clone_bytes"
                # What: Mark the clone RESULT local byte-packed. Vec::clone_bytes does
                #       a byte-stride memcpy, so `result` is physically a 1-byte-packed
                #       buffer; without this a later `for x in clone.iter()` strides by
                #       the DEFAULT 8 and reads off the end (only byte0 of each word
                #       survives). Mirrors lower.ub's registration of dst_local in
                #       try_lower_vec_clone_deep under is_byte_elem. The let-init
                #       propagate then carries the flag onto the bound name.
                self._bytepacked_vec_locals.append(result)
            # What: Route generic-container .clone() to the __ubeloer_clone intrinsic
            #       (bare "clone" symbol) instead of a synthesized derived method.
            # Why:  R86 DURABLE FIX -- the stdlib generic Clone impls
            #         impl<T: Clone> Clone for Option<T> {
            #             fn clone(&self) -> Self {
            #                 match self { Some(val) => Some(val.clone()), None => None } } }
            #       (option.ub:117, result.ub:108, boxed.ub:45, vec.ub:141,
            #       hashmap.ub:162, hashset.ub:46, btreemap.ub:48, string/mod.ub:60)
            #       cause the compiler to synthesize a MONOMORPHIZED, type-erased
            #       Option::clone whose inner `val.clone()` binds back to Self::clone
            #       (i.e. it RECURSES into Option::clone) rather than the payload's
            #       concrete T::clone, and lacks any scalar-passthrough guard. On a
            #       scalar payload (e.g. Option<i32>) the derived body derefs the int
            #       value as a pointer -> SIGSEGV. A freshly-built canon crashes
            #       compiling even `fn main()->i32{return 7;}` for exactly this reason
            #       (crash: lower_fn_item -> Option::clone -> Option::clone deref of
            #       0x1f/0x19).
            #
            #       The KNOWN-GOOD canon (8ed25db_WORKING.elf) has ZERO derived
            #       Option::clone / Result::clone / Box::clone / Vec::clone /
            #       String::clone / HashMap::clone / HashSet::clone / BTreeMap::clone /
            #       Self::clone symbols: every such .clone() is routed to the bare
            #       "clone" symbol, which the stubs builder maps to __ubeloer_clone
            #       (stdlib_stubs_builder.py:627). That intrinsic HAS the scalar guard
            #       (`cmp $0x10000,%rdi; jae .Lclone_heap; ret`), so scalar payloads
            #       pass through unchanged and heap payloads get a size-parameterized
            #       memcpy. Forcing qualified_name back to "clone" here suppresses the
            #       qualified-name binding from line ~1136 (which would otherwise pick
            #       up the recursive derived method registered in fn_registry) and
            #       reproduces the known-good structure.
            #
            #       CANNOT just delete the stdlib impls: compiler internals depend on
            #       clone bodies and a stripped-impl build still core-dumps on trivial.
            #       The fix MUST live in clone RESOLUTION/ROUTING, not deletion.
            #
            #       Vec<u8> stays on Vec::clone_bytes (handled above) -- it needs the
            #       byte-stride memcpy variant, not the word-stride generic clone.
            elif self._is_generic_container_clone_type(resolved_check):
                qualified_name = "clone"

        # What: Route String/&str .clone() to the identity intrinsic (String::clone),
        #       NOT the generic bare "clone" -> __ubeloer_clone.
        # Why:  A native String is a shared [u32_len @0][content][NUL] pointer;
        #       String::from and String::as_str are ALREADY identity (this backend has
        #       no separate owned-String type), so .clone() is just sharing the pointer
        #       -- no copy. The generic-container block above sweeps String into the
        #       bare "clone" symbol, which resolves to __ubeloer_clone(src, size). But
        #       "String"/"str" are in NEITHER struct_fields NOR enum_variants, so the
        #       size arg below stays 0, and __ubeloer_clone's size==0 fallback does a
        #       FIXED-64-byte memcpy of the String. For content >60 bytes that both
        #       TRUNCATES the string (silent correctness bug) AND overreads the source
        #       into the compiler's adjacent heap -- a live pointer whose ASLR bits leak
        #       into .rodata, making canon->stage2 nondeterministic (blocks the sha256
        #       fixpoint). "String::clone" maps to __ubeloer_identity (stubs) / is routed
        #       to identity in crate_to_elf.ub, eliminating the copy. The derived
        #       String::clone body is suppressed by R86, so no recursive method binds.
        #       This overrides the container block's forced bare "clone" for String/str.
        if method_name == "clone" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            recv_type_name = _extract_type_name(resolved_check)
            if recv_type_name in ("String", "str"):
                qualified_name = "String::clone"

        # What: Route String/&str .to_string() to String::clone (identity), NOT the
        #       bare "to_string" symbol, which Stage-0 links to __ubeloer_int_to_str
        #       (any symbol ending in "to_string" resolves there). A native String is
        #       already a shared [u32 len][content] pointer, so .to_string() is the
        #       identity. Without this arm a literal/&str receiver falls through with
        #       the bare "to_string" qualifier and the LINKER mis-routes it to the
        #       integer formatter, rendering the receiver POINTER as decimal digits.
        #       Mirrors mir/lower.ub lower_method_call's to_string arm (:18757-18769).
        if method_name == "to_string" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            recv_type_name = _extract_type_name(resolved_check)
            if recv_type_name in ("String", "str"):
                qualified_name = "String::clone"

        # What: Route HashMap data methods (insert/get/remove/contains_key) to the
        #       bare method symbol so the stubs builder maps them to the
        #       smart-dispatch intrinsics, instead of binding to a synthesized
        #       derived HashMap::insert body.
        # Why:  R86 cascade DURABLE FIX -- the inherent `impl<K: Hash+Eq, V>
        #       HashMap<K, V>` data methods (hashmap.ub:34+) monomorphize into
        #       type-erased derived bodies whose `&mut self.buckets[idx]` inner
        #       place address mis-lowers to NULL. HashMap::insert's
        #         let old = std::mem::replace(v, value);
        #       then passes rdi=0 to __ubeloer_mem_replace, which derefs 0x0 ->
        #       SIGSEGV (crash: compute_liveness -> Self::insert ->
        #       __ubeloer_mem_replace, rdi=0x0). The KNOWN-GOOD canon emits no
        #       derived HashMap data methods; every .insert()/.get()/.remove()/
        #       .contains_key() routes to the bare symbol, which the stubs builder
        #       maps to __ubeloer_smart_insert/get/remove (stdlib_stubs_builder.py:
        #       656-672) and crate_to_elf's is_hm_*_symbol smart dispatch. Forcing
        #       the bare name here suppresses the qualified-name binding (~line 1199
        #       which would pick up the recursive derived method) and reproduces the
        #       known-good structure. _lower_impl_item / _pre_register_item also
        #       suppress emission + registration of the derived bodies. Mirrors the
        #       clone routing block above.
        if method_name in ("insert", "get", "remove", "contains_key") and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            if self._is_hashmap_intrinsic_method_type(resolved_check):
                qualified_name = method_name
                # What: Scalar-value inserts must route to the ALWAYS-box intrinsic.
                # Why:  The bare "insert" symbol maps to __ubeloer_smart_insert
                #       (stdlib_stubs_builder.py:666 / _container_method_symbol:351),
                #       whose <0x10000 value/pointer heuristic stores integer values
                #       >= 65536 RAW -> a later __ubeloer_load_ptr derefs the raw
                #       offset as a pointer -> SIGSEGV. Canon's ConstEmitter offset_map
                #       (HashMap<usize,usize>) holds data-segment byte offsets that
                #       cross 65536 once a program has >64KB of const data (this is the
                #       read_dir / large-prelude bundle crash). __ubeloer_smart_insert_boxed
                #       (same 3-arg (map,key,val) ABI) boxes unconditionally, so the box
                #       pointer -- always >= arena base -- passes the value gate as a real
                #       pointer. Mirrors mir/lower.ub ty_is_boxable_scalar_f4 gate
                #       (lower.ub:869, 9604-9613); closes the stage-0 lockstep lag.
                if (method_name == "insert"
                        and self._hashmap_scalar_val_ty(resolved_check) is not None):
                    qualified_name = "__ubeloer_smart_insert_boxed"

        # What: Route String::is_empty to the String-layout intrinsic.
        # Why:  String layout is {len: u32 @0, data @4} -- len at offset 0, 4 bytes.
        #       Vec layout is {data @0, len @8, cap @16} -- len at offset 8, 8 bytes.
        #       The bare "is_empty" stub uses Vec layout (mov 8(%rdi),%rax), which reads
        #       past the String header into adjacent rodata and returns false for empty
        #       strings. This caused all top-level function names to get a "::" prefix
        #       (is_empty("") returned false), breaking entry-point resolution.
        #       "String" is not in _PRIMITIVE_TYPE_NAMES and String::is_empty is not in
        #       fn_registry (it is a runtime intrinsic), so the qualifier logic above
        #       falls back to bare "is_empty". Explicit type-aware dispatch here ensures
        #       the qualified "String::is_empty" is emitted, which the stubs builder
        #       routes to __ubeloer_string_is_empty (u32 len at offset 0).
        #       Handles both Ty::Path("String") and Ty::Str (&str inner type).
        if method_name == "is_empty" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            recv_type_name = _extract_type_name(resolved_check)
            if recv_type_name in ("String", "str"):
                qualified_name = "String::is_empty"

        # What: Route String/&str .len() to the String-layout intrinsic.
        # Why:  L5 -- bare "len" maps to __ubeloer_dual_len, which assumes the Vec
        #       layout {data@0,len@8,cap@16} and reads 8 bytes at offset 8. A native
        #       String is [u32 len @0][content @4], so dual_len reads past the header
        #       and returns garbage/0. The "String::len"/"str::len" redirect maps to
        #       __ubeloer_str_len which reads the u32 length at offset 0 correctly.
        #       Only fires when the receiver resolves to String/str, leaving Vec::len
        #       (and the generic dual_len) untouched. Mirrors the is_empty branch.
        if method_name == "len" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            recv_type_name = _extract_type_name(resolved_check)
            if recv_type_name in ("String", "str"):
                qualified_name = "String::len"

        # What: item MM (R246) LOCKSTEP -- route String/&str .contains/.starts_with/
        #       .ends_with(needle) to the String-layout substring intrinsics, mirroring
        #       mir/lower.ub's redirect arms (:6748/:6753/:6758). lower.ub carried these
        #       explicit arms; the .py relied on the fn_registry generic qualifier
        #       ("String::contains" in fn_registry), which yields the SAME name for a
        #       plain-String receiver -- so this is a NO-OP for every currently-green
        #       plain-String call (the corpus-green invariant proves canon already emits
        #       "String::contains"/etc there). It becomes load-bearing for a TUPLE-FIELD
        #       String receiver `t.0.contains(..)`: item MM makes lower.ub force
        #       type_name="String" for a String tuple element (native-safe tuple_field_recv_
        #       name), so lower.ub emits "String::contains"; CPython infer already resolves
        #       t.0 to String here, so this arm makes lower.py emit the IDENTICAL qualified
        #       name -> canon == stage2 on the compiler's own tuple-field method calls
        #       (the parity gap the prior attempt tripped by NOT mirroring). Gated on a
        #       genuine String/str receiver, so Vec/HashSet/user `contains` are untouched.
        if method_name in ("contains", "starts_with", "ends_with") and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            recv_type_name = _extract_type_name(resolved_check)
            if recv_type_name in ("String", "str"):
                qualified_name = "String::" + method_name

        # What: Monomorphize Vec<T>::extend_from_slice to word-stride variant for non-u8.
        # Why:  Pass 2.24q101 -- __ubeloer_vec_extend_bytes copies src.len BYTES via
        #       rep movsb (stride 1). For Vec<usize>/Vec<T> where T is 8 bytes, the fat-ptr
        #       len field counts ELEMENTS not bytes, so a 3-element source (24 bytes) only
        #       copies 3 bytes, corrupting the destination. This caused SIGSEGV in
        #       ElfWriter::build when compiling 2+ function programs: ordered_indices
        #       (Vec<usize>) extend_from_slice produced {0,0,0} instead of {0,1,2}.
        #       Route non-u8 Vecs to Vec::extend_from_slice_words (-> __ubeloer_vec_extend_words)
        #       which copies len*8 bytes (stride 8).
        if method_name == "extend_from_slice" and recv_expr is not None:
            recv_ty_check, _ = infer_expr(recv_expr, self.type_ctx)
            resolved_check = self.type_ctx.resolve(recv_ty_check)
            if not self._is_vec_u8_type(resolved_check):
                qualified_name = "Vec::extend_from_slice_words"

        # What: Detect extend_from_slice with &[u8; N] array argument.
        # Why:  Pass 2.24q61 -- the VM stores [u8; N] arrays with 8-byte stride
        #       (each u8 element occupies 8 bytes in the ALLOC aggregate).
        #       extend_from_slice's intrinsic (__ubeloer_vec_extend_bytes) expects
        #       a fat pointer to packed byte data (stride 1). Passing a stride-8
        #       array pointer causes the intrinsic to copy the wrong bytes.
        #       When the argument is &[u8; N], redirect to extend_from_array which
        #       reads stride-8 elements and writes them packed. The argument is
        #       replaced with (array_ptr, N) -- two args instead of one.
        _array_count_for_extend = None
        if method_name == "extend_from_slice":
            # What: Check if the argument is &expr where expr evaluates to [u8; N].
            # Why:  Pass 2.24q61+q62 -- the VM stores [u8; N] arrays with 8-byte stride
            #       (each u8 element occupies 8 bytes in the ALLOC aggregate).
            #       extend_from_slice's intrinsic (__ubeloer_vec_extend_bytes) expects
            #       a fat pointer to packed byte data (stride 1). Passing a stride-8
            #       array pointer causes the intrinsic to either copy wrong bytes or
            #       silently noop (when the first element value < 0x1000, it fails the
            #       pointer validation guard). Redirect to extend_from_array which
            #       reads stride-8 elements and writes them packed.
            #
            #       Patterns detected:
            #         (a) &self.field where field is [u8; N]  (e.g., &self.e_ident)
            #         (b) &expr.method() where method returns [u8; N]  (e.g., &self.e_type.to_le_bytes())
            #         (c) &any_expr with inferred type [u8; N]  (generic fallback)
            _args_raw = data.get("args") or []
            if len(_args_raw) == 1:
                _arg_expr = _args_raw[0]
                if (hasattr(_arg_expr, 'tag') and _arg_expr.tag == "Ref"
                        and hasattr(_arg_expr, 'data') and _arg_expr.data):
                    _ref_inner = _arg_expr.data.get("expr") if isinstance(_arg_expr.data, dict) else _arg_expr.data
                    if hasattr(_ref_inner, 'tag'):
                        # What: Infer the inner expression's type to check for Array.
                        # Why:  Pass 2.24q62 -- generalized from q61's Field-only check.
                        #       Works for Field access (&self.e_ident), MethodCall return
                        #       (&self.e_type.to_le_bytes()), and any other expression
                        #       that produces [u8; N]. The type inferrer resolves Field
                        #       via struct_fields and MethodCall via fn_registry return types.
                        _inner_ty, _ = infer_expr(_ref_inner, self.type_ctx)
                        _inner_resolved = self.type_ctx.resolve(_inner_ty)
                        if _inner_resolved.tag == "Array" and _inner_resolved.data:
                            _elem_ty, _count = _inner_resolved.data
                            if isinstance(_count, int) and _count > 0:
                                qualified_name = "Vec::extend_from_array"
                                _array_count_for_extend = _count

        # What: BUG #3 (mirrors mir/lower.ub) -- rewrite a builtin container method's BARE
        #       symbol to its unshadowable intrinsic when a user free fn of the same name
        #       exists; no-op for every non-colliding call (String::push / A::val / len
        #       with no user `fn len` etc. are returned unchanged).
        func_op = Operand.constant(Const.unevaluated(
            _container_method_symbol(self.type_ctx, qualified_name)))

        all_args = [Operand.copy(recv_place) if recv_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))]
        all_args.extend(
            Operand.copy(p) if p else Operand.constant(Const.scalar(0, Ty.mk_unit())) for p in arg_places
        )

        # What: For extend_from_array, add the array element count as a third argument.
        # Why:  Pass 2.24q61 -- the extend_from_array intrinsic needs the element count
        #       to know how many stride-8 elements to copy. The compiled function has
        #       3 args: (self, array_ptr, count) mapped to (rdi, rsi, rdx).
        if _array_count_for_extend is not None:
            count_ty = Ty.mk_uint(UIntTy.U64)
            all_args.append(
                Operand.constant(Const.scalar(_array_count_for_extend, count_ty))
            )

        # What: For generic clone calls, pass the struct size as the second argument.
        # Why:  Pass 2.24q100 fix -- __ubeloer_clone needs the allocation size to
        #       perform a complete copy. Previously it used a hardcoded 64-byte
        #       (8-field) copy, which truncated structs with >8 fields (TypeContext
        #       has 10 fields, MicroopInterpreter has 16). The field count is looked
        #       up from struct_fields; if not found, size 0 triggers the 64-byte
        #       fallback in the runtime stub.
        if (qualified_name == "clone" or qualified_name.endswith("::clone")) \
                and qualified_name not in ("Vec::clone_bytes", "Vec::clone"):
            clone_size_bytes = 0
            if recv_expr is not None:
                recv_ty_for_size, _ = infer_expr(recv_expr, self.type_ctx)
                resolved_for_size = self.type_ctx.resolve(recv_ty_for_size)
                size_type_name = _extract_type_name(resolved_for_size)
                if not size_type_name:
                    size_type_name = _extract_inner_type_name(resolved_for_size)
                if size_type_name and size_type_name in self.type_ctx.struct_fields:
                    clone_size_bytes = len(self.type_ctx.struct_fields[size_type_name]) * 8
                elif size_type_name and size_type_name in self.type_ctx.enum_variants:
                    # What: Compute clone size for enum types from enum_variants.
                    # Why:  q335 -- enum types (Ty, Expr, BinOp, etc.) are registered
                    #       in enum_variants, NOT struct_fields. Without this branch,
                    #       clone_size_bytes stays 0 and __ubeloer_clone falls back to
                    #       64 bytes, overreading the source allocation (e.g. a 24-byte
                    #       Ty::Path cell) and corrupting adjacent heap memory. The
                    #       enum cell layout is [tag, field0, ..., fieldN] = (1+N)*8
                    #       bytes, where N is the max field count across all variants
                    #       (the clone must cover the largest variant since the runtime
                    #       stub does a flat memcpy without inspecting the tag).
                    max_fields = 0
                    for _vname, _vkind, vfields in self.type_ctx.enum_variants[size_type_name]:
                        if len(vfields) > max_fields:
                            max_fields = len(vfields)
                    clone_size_bytes = (1 + max_fields) * 8
            size_ty = Ty.mk_uint(UIntTy.U64)
            all_args.append(
                Operand.constant(Const.scalar(clone_size_bytes, size_ty))
            )

        cont_block = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=func_op,
                args=all_args,
                destination=Place(local=result),
                target=cont_block,
                source_info=span,
            ),
        )
        self.current_block = cont_block

        # What: Phase 0 string-runtime -- push_str write-back.
        # Why:  push_str(recv, arg) allocates a NEW concatenated string (bump
        #       allocator can't grow in place). The receiver local must be updated
        #       to point to the new string, otherwise subsequent push_str calls
        #       re-concat with the OLD value. Emit: recv_place = result.
        #       This is analogous to how Rust's String::push_str mutates in place,
        #       but here we model mutation as rebinding (functional update).
        if method_name == "push_str" and recv_place is not None:
            # R218 (item J): the write-back TARGET is the receiver's ASSIGNABLE place,
            # not the value-copy recv_place. A Field/Index receiver was copied into a
            # DEAD temp by _lower_field/_lower_index, so rebinding that temp loses the
            # mutation. Write through the field projection / element place instead.
            wb_place = self._pushstr_writeback_target(recv_expr, recv_place)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    wb_place,
                    Rvalue.use(Operand.copy(Place(local=result))),
                    source_info=span,
                ),
            )

        # What: L1 string-runtime -- String::push(char) write-back.
        # Why:  __ubeloer_string_push allocates a NEW string (bump allocator can't
        #       grow in place), so the receiver local must rebind to the returned
        #       new string. Without this, accumulation in a loop (the lexer's
        #       value.push(escaped)) silently drops every char after the first.
        #       Gated on qualified_name == "String::push" so Vec/Vec<u8> pushes
        #       (which mutate in place and return unit) are unaffected.
        if (method_name == "push"
                and qualified_name == "String::push"
                and recv_place is not None):
            # R218 (item J): same assignable-place write-back as push_str above --
            # a Field/Index char-push receiver must write through its real place.
            wb_place = self._pushstr_writeback_target(recv_expr, recv_place)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    wb_place,
                    Rvalue.use(Operand.copy(Place(local=result))),
                    source_info=span,
                ),
            )

        return Place(local=result)

    def _mut_string_ref_autoderef(self, recv_expr, recv_place):
        """
        What: R222 (item I) -- auto-deref a `&mut String` method receiver so its
              String VALUE (one deref past the reference) drives the call arg and the
              push_str/String::push write-back.
        Why:  A `&mut String` is now a REAL reference (Dir 2): the caller frame-homes
              the String local and passes the slot ADDRESS (codegen/lower.ub
              collect_addr_taken), so the param holds &String-value, not the value
              itself. Method dispatch and the write-back both read the receiver PLACE;
              dereferencing it once makes the arg Copy(*s) and the write-back store
              THROUGH the ref (*s = result), which lands in the caller's homed slot ->
              caller-visible mutation. STRICTLY gated on Ref(String, MUT): `&String`
              (immut) stays thin, and `&mut Vec` / `&mut i64` / `&mut struct` / LOCAL
              String push_str are untouched (their receiver type is not Ref(String,MUT)).
              Mirrors mir/lower.ub::mut_string_ref_autoderef; parity is the proof.
        """
        if recv_place is None or recv_place.projection:
            # Only a bare-local receiver (the &mut String param / binding). A projected
            # receiver keeps its place (its write-back is handled by
            # _pushstr_writeback_target's Field/Index arms).
            return recv_place
        # Gate on the receiver LOCAL's DECLARED type -- NOT infer_expr. The native
        # inferrer collapses a method receiver's Ty::Ref to the pointee, so an
        # infer_expr-based Ref match never fires on canon; the stored param/binding type
        # is a concrete Ty::Ref(String, MUT) (the native-safe channel codegen uses).
        lty = self._local_type(recv_place.local)
        if lty is None:
            return recv_place
        resolved = self.type_ctx.resolve(lty)
        if resolved.tag != "Ref":
            return recv_place
        _region, pointee, mut = resolved.data
        if mut != Mutability.MUT:
            return recv_place
        pointee_r = self.type_ctx.resolve(pointee)
        if _extract_type_name(pointee_r) != "String":
            return recv_place
        return Place(local=recv_place.local, projection=[PlaceElem.deref()])

    def _pushstr_writeback_target(self, recv_expr, fallback):
        """
        What: R218 (item J) -- compute the ASSIGNABLE write-back target for a
              push_str / String::push receiver (the new string is stored here after
              the concat/push intrinsic returns).
        Why:  The generic dispatch read the receiver's VALUE for the call arg; for a
              Field/Index receiver that copies the field/element into a DEAD temp, so
              rebinding it silently loses the mutation (the PLACE-vs-VALUE class:
              Pass2.15 field-assign LHS, q3 &mut self.field, q335c *r=v are the prior
              members). Derive the write-back place from the receiver's LHS-place
              lowering instead:
                Field -> _lower_field_place  (write through the field projection)
                Index -> _lower_index_place  (write through the element place)
                else (Path/local) -> the fallback place. For a LOCAL String this is
                     the local itself (rebind = correct). For a `&mut String` param
                     (item I, R222) the fallback ALREADY carries a Deref projection
                     (_mut_string_ref_autoderef ran upstream), so the write-back is
                     *s = result -- a store THROUGH the ref that reaches the caller.
              Mirrors mir/lower.ub::pushstr_writeback_target; parity is the proof.
        """
        if recv_expr is not None:
            if recv_expr.tag == "Field":
                return self._lower_field_place(recv_expr.data, recv_expr.span)
            if recv_expr.tag == "Index":
                return self._lower_index_place(recv_expr.data, recv_expr.span)
        return fallback

    def _detect_keys_collect_chain(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """
        What: Detect hashmap.keys().cloned().collect() or hashmap.keys().collect()
              and lower to a single HashMap::keys_collect call.
        Why:  q93 — keys(), cloned(), collect() are all noop stubs that return
              variant wrappers instead of real iterators/Vecs. Detecting the chain
              at the AST level lets us bypass the stubs entirely and emit a single
              runtime call that iterates the HashMap buckets and returns a Vec.
        """
        method = data.get("method", "")
        if method != "collect":
            return None
        recv = data.get("receiver")
        if recv is None or recv.tag != "MethodCall":
            return None
        inner = recv.data if isinstance(recv.data, dict) else {}
        inner_method = inner.get("method", "")
        hashmap_receiver = None
        if inner_method == "cloned":
            # .keys().cloned().collect()
            inner_recv = inner.get("receiver")
            if inner_recv and inner_recv.tag == "MethodCall":
                inner2 = inner_recv.data if isinstance(inner_recv.data, dict) else {}
                if inner2.get("method") == "keys":
                    hashmap_receiver = inner2.get("receiver")
        elif inner_method == "keys":
            # .keys().collect() (without cloned)
            hashmap_receiver = inner.get("receiver")
        if hashmap_receiver is None:
            return None

        recv_place = self._lower_expr(hashmap_receiver)
        result_ty = Ty("Path", ("Vec",))
        result = self.body.new_temp(result_ty, span)
        cont_block = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("HashMap::keys_collect")),
                args=[Operand.copy(recv_place)],
                destination=Place(local=result),
                target=cont_block,
                source_info=span,
            ),
        )
        self.current_block = cont_block
        return Place(local=result)

    def _detect_vec_sort(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """
        What: Detect vec.sort() and redirect to Vec::sort runtime stub.
        Why:  q93 — sort() is a noop stub. We emit a call to Vec::sort which
              performs an in-place insertion sort on 8-byte elements.
        """
        method = data.get("method", "")
        if method != "sort":
            return None
        recv = data.get("receiver")
        if recv is None:
            return None
        recv_place = self._lower_expr(recv)
        result_ty = Ty("Unit", None)
        result = self.body.new_temp(result_ty, span)
        cont_block = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::sort")),
                args=[Operand.copy(recv_place)],
                destination=Place(local=result),
                target=cont_block,
                source_info=span,
            ),
        )
        self.current_block = cont_block
        return Place(local=result)

    def _detect_entry_or_insert(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """
        What: Desugar `m.entry(k).or_insert(d)` and `m.entry(k).or_insert_with(f)`
              into a get-or-insert that reuses the working contains_key/insert/get_mut
              intrinsics and yields `&mut V`:
                { if !m.contains_key(&k) { m.insert(k, <d | f()>); } m.get_mut(&k).unwrap() }
              The surrounding `*<expr> = x` / `*<expr> += n` stores THROUGH the returned
              interior pointer -- get_mut(&k).unwrap() infers to a Ref type, so
              _lower_deref_place appends the Deref and the store reaches the map slot.
              Returns None (clean fall-through -- NO MIR emitted) for any non-entry shape.
        Why:  B4 batch22 -- `entry`/`or_insert`/`or_insert_with` have NO runtime
              intrinsic; they fell through to noop tagged-cell stubs, so the `+= n`
              was lost and a new key never got its default. This desugar is asm-free:
              it reuses get_mut (a real interior pointer since batch21) plus the
              existing contains_key/insert. `.or_insert_with(f)` evaluates the default
              ONLY on insert: a 0-arg closure `|| e` inlines its body `e`, any other
              callable f becomes `f()`. Recognizes the `.entry(k)` receiver + its
              `.or_insert(_)`/`.or_insert_with(_)` continuation as ONE unit (the
              `.entry` call is never lowered on its own). Mirrors
              mir/lower.ub::detect_entry_or_insert -- parity is the proof.
        """
        method = data.get("method", "")
        if method not in ("or_insert", "or_insert_with"):
            return None
        args = data.get("args") or []
        if len(args) != 1:
            return None
        recv = data.get("receiver")
        if recv is None or getattr(recv, "tag", None) != "MethodCall":
            return None
        inner = recv.data if isinstance(recv.data, dict) else {}
        if inner.get("method", "") != "entry":
            return None
        entry_args = inner.get("args") or []
        if len(entry_args) != 1:
            return None
        m = inner.get("receiver")
        if m is None:
            return None
        k = entry_args[0]

        # What: value expr -- or_insert(d) uses d directly; or_insert_with(f) uses f().
        #       The f() call sits INSIDE the `if !contains_key` branch below, so the
        #       default is built only when actually inserting (lazy, matching Rust).
        #       f() covers both the fn/path form `or_insert_with(Vec::new)` (the
        #       compiler's own writer.ub site) and a closure literal `|| e` (an IIFE).
        if method == "or_insert":
            value_expr = args[0]
        else:
            value_expr = ast.Expr.Call(args[0], [], span)

        # What: { if !m.contains_key(&k) { m.insert(k, value_expr); } m.get_mut(&k).unwrap() }
        contains = ast.Expr.MethodCall(m, "contains_key",
                                       [ast.Expr.RefExpr(k, False, span)], span)
        not_contains = ast.Expr.Unary(ast.UnaryOp.Not(span), contains, span)
        insert_call = ast.Expr.MethodCall(m, "insert", [k, value_expr], span)
        then_block = ast.Expr.Block([ast.Stmt.SemiStmt(insert_call, span)], None, span)
        if_expr = ast.Expr.IfExpr(not_contains, then_block, None, span)
        get_mut_call = ast.Expr.MethodCall(m, "get_mut",
                                           [ast.Expr.RefExpr(k, False, span)], span)
        unwrap_call = ast.Expr.MethodCall(get_mut_call, "unwrap", [], span)
        desugar = ast.Expr.Block([ast.Stmt.SemiStmt(if_expr, span)], unwrap_call, span)
        return self._lower_expr(desugar)

    def _closure_param_name(self, p: Any) -> Optional[str]:
        """
        What: Extract a closure parameter's bound name across parser variations.
        Why:  Closure params may be ast.Param (with .pattern), bare Pattern nodes,
              dicts, or strings. Mirrors the robust extraction in
              _lower_iter_map_collect so sort_by closures bind reliably.
        """
        if hasattr(p, 'pattern') and p.pattern is not None:
            pat = p.pattern
            if hasattr(pat, 'tag') and pat.tag == "Ident":
                pdata = pat.data
                return pdata["name"] if isinstance(pdata, dict) else str(pdata)
            if hasattr(pat, 'data') and isinstance(pat.data, dict):
                return pat.data.get("name")
        if hasattr(p, 'tag') and p.tag == "Ident":
            pdata = p.data
            return pdata["name"] if isinstance(pdata, dict) else str(pdata)
        if isinstance(p, dict):
            if "pat" in p:
                pat = p["pat"]
                if hasattr(pat, 'tag') and pat.tag == "Ident":
                    pdata = pat.data
                    return pdata["name"] if isinstance(pdata, dict) else str(pdata)
            if "name" in p:
                return p["name"]
        if isinstance(p, str):
            return p
        return None

    def _detect_vec_sort_by(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """
        What: Detect vec.sort_by(|a, b| keyA.cmp(&keyB)) and synthesize an in-place
              ascending sort. Returns None (clean fall-through) for any shape we do
              not handle — VALIDATION HERE EMITS NO MIR, so falling through is safe.
        Why:  q178 — sort_by has no runtime stub and compiles to a noop natively,
              leaving the self-compiler's linear-scan allocators with unsorted live
              ranges → register clobber. We honor the comparator's key expressions
              (deref + field/tuple load) rather than sorting raw pointer values.

        Scope: the comparator must be `|a, b| <keyA>.cmp(&<keyB>)` where keyA is in
              terms of param a and keyB in terms of param b. ALL sort_by sites in the
              self-compiler (regalloc_lower.ub, codegen/regalloc.ub, mom/adapter.ub)
              match this shape. Other shapes fall through to the (noop) default — no
              worse than today, and surfaced loudly the first time one appears.
        """
        if data.get("method", "") != "sort_by":
            return None
        recv = data.get("receiver")
        args = data.get("args") or []
        if recv is None or len(args) != 1:
            return None
        closure = args[0]
        if not hasattr(closure, 'tag') or closure.tag != "Closure":
            return None
        cdata = closure.data if isinstance(closure.data, dict) else {}
        params = cdata.get("params") or []
        if len(params) != 2:
            return None
        a_name = self._closure_param_name(params[0])
        b_name = self._closure_param_name(params[1])
        if a_name is None or b_name is None:
            return None
        body = cdata.get("body")
        if body is None or not hasattr(body, 'tag') or body.tag != "MethodCall":
            return None
        bdata = body.data if isinstance(body.data, dict) else {}
        if bdata.get("method") != "cmp":
            return None
        bargs = bdata.get("args") or []
        key_a = bdata.get("receiver")
        if key_a is None or len(bargs) != 1:
            return None
        key_b = bargs[0]
        # What: cmp's argument is typically `&b.field` — strip the borrow.
        if hasattr(key_b, 'tag') and key_b.tag == "Ref":
            kbd = key_b.data if isinstance(key_b.data, dict) else {}
            key_b = kbd.get("expr", key_b)
        if key_b is None:
            return None
        # What: Preferred path — emit a THIN call to a standalone, deduped sort
        #       helper so the enclosing fn (e.g. allocate) keeps its baseline
        #       register pressure. INLINING the sort here bloats the caller's
        #       live-range set (whole-function liveness, no holes) and pushes it
        #       into the spill path. Falls back to inline only if the element type
        #       cannot be rendered to source.
        field_name = None
        if (getattr(key_a, 'tag', None) == "Field" and isinstance(key_a.data, dict)):
            kexpr = key_a.data.get("expr")
            if (getattr(kexpr, 'tag', None) == "Path"
                    and self._path_is_name(kexpr, a_name)):
                field_name = key_a.data.get("name")
        # What: Only take the thin-fn path for a SYMMETRIC same-field comparator
        #       (`a.f.cmp(&b.f)`) — the helper sorts by `v[idx].f` on both sides.
        # Why:  An asymmetric comparator (`a.x.cmp(&b.y)`) would be mis-sorted by a
        #       single-field helper; route it to the inline path, which lowers keyA
        #       and keyB independently and honors both.
        if field_name is not None and self._field_on_param(key_b, b_name, field_name):
            standalone = self._emit_standalone_sort(recv, field_name, span)
            if standalone is not None:
                return standalone
        # What: Fallback — inline synthesis (correct, but bloats the caller).
        return self._lower_vec_sort_by(recv, a_name, b_name, key_a, key_b, span)

    def _field_on_param(self, expr: ast.Expr, param: str, field: str) -> bool:
        """What: True if expr is exactly `<param>.<field>` (a Field on a bare Path)."""
        if getattr(expr, 'tag', None) != "Field" or not isinstance(expr.data, dict):
            return False
        base = expr.data.get("expr")
        return (getattr(base, 'tag', None) == "Path"
                and self._path_is_name(base, param)
                and expr.data.get("name") == field)

    def _path_is_name(self, path_expr: ast.Expr, name: str) -> bool:
        """What: True if a Path expr is the bare identifier `name`."""
        d = path_expr.data
        if isinstance(d, str):
            return d == name
        if isinstance(d, dict):
            return d.get("name") == name or d.get("segments") == [name]
        if isinstance(d, (list, tuple)) and len(d) == 1:
            return d[0] == name
        return str(d) == name

    def _render_ty_source(self, ty: Ty) -> Optional[str]:
        """
        What: Render a resolved MIR Ty back to UBELoER source text, for the
              element-type annotation of a synthesized standalone sort helper.
        Why:  The helper is produced by generating source and parsing it; the
              element type must round-trip. Handles the shapes seen at real
              sort_by sites (named structs, usize/int tuples). Returns None for
              anything it cannot faithfully render → caller falls back to inline.
        """
        tag = getattr(ty, 'tag', None)
        if tag == "Path" and isinstance(ty.data, tuple):
            name, generics = ty.data
            if generics is not None and getattr(generics, 'args', None):
                inner = [self._render_ty_source(g) for g in generics.args]
                if any(x is None for x in inner):
                    return None
                return f"{name}<{', '.join(inner)}>"
            return str(name)
        if tag == "Tuple" and isinstance(ty.data, (list, tuple)):
            parts = [self._render_ty_source(c) for c in ty.data]
            if any(x is None for x in parts):
                return None
            return f"({', '.join(parts)})"
        if tag == "UInt":
            m = {"USIZE": "usize", "U64": "u64", "U32": "u32",
                 "U16": "u16", "U8": "u8"}
            return m.get(getattr(ty.data, 'name', None))
        if tag == "Int":
            m = {"ISIZE": "isize", "I64": "i64", "I32": "i32",
                 "I16": "i16", "I8": "i8"}
            return m.get(getattr(ty.data, 'name', None))
        if tag == "Bool":
            return "bool"
        return None

    def _emit_standalone_sort(self, recv_expr: ast.Expr, field_name: str,
                              span: Optional[Span]) -> Optional[Place]:
        """
        What: Ensure a standalone ascending-sort helper exists for (element type,
              key field), then emit a thin call `__sortby_X(recv)`. Returns the
              call's (unit) result Place, or None to fall back to inline.
        Why:  Keeps the calling fn's register pressure at baseline. The helper is
              generated as ordinary source and lowered via the normal pipeline, so
              it reuses while-loops, VEC_GET/VEC_SET, field access, and reassign —
              all individually proven. One helper per (type, field), deduped and
              shared across call sites; names are deterministic (bit-identity).
        """
        elem_ty = self._resolve_vec_elem_type(recv_expr, span)
        elem_src = self._render_ty_source(elem_ty)
        if elem_src is None:
            return None

        combo_key = (elem_src, str(field_name))
        helpers = getattr(self.type_ctx, '_sortby_helpers', None)
        if helpers is None:
            helpers = {}
            self.type_ctx._sortby_helpers = helpers

        helper_name = helpers.get(combo_key)
        if helper_name is None:
            # What: Derive a deterministic, collision-free identifier.
            import re as _re
            base = _re.sub(r'[^0-9A-Za-z]+', '_',
                           f"{elem_src}_{field_name}").strip('_')
            helper_name = f"__sortby_{base}"
            used = {v for v in helpers.values()}
            if helper_name in used:
                helper_name = f"{helper_name}_{len(helpers)}"
            if not self._build_sort_helper(helper_name, elem_src, str(field_name), span):
                return None
            helpers[combo_key] = helper_name

        result = self.body.new_temp(Ty.mk_unit(), span)
        cont = self.body.new_block()
        self.body.set_terminator(self.current_block, Terminator.call(
            func=Operand.constant(Const.unevaluated(helper_name)),
            args=[Operand.copy(self._lower_expr(recv_expr))],
            destination=Place(local=result), target=cont, source_info=span))
        self.current_block = cont
        return Place(local=result)

    def _build_sort_helper(self, name: str, elem_src: str, field: str,
                           span: Optional[Span]) -> bool:
        """
        What: Generate, parse, and lower a standalone ascending bubble-sort helper
              `fn name(v: Vec<elem_src>) { ... v[j].field ... }`; register it and
              stash it for collection by lower_crate. Returns True on success.
        Why:  Reuses the full normal lowering pipeline (no hand-built MIR) and
              isolates the sort's register pressure in its own function.
        """
        # What: `.field` is a struct field (v[j].start) or a tuple index (v[j].0);
        #       both are valid postfix accesses, so render uniformly.
        src = (
            f"fn {name}(v: Vec<{elem_src}>) {{\n"
            f"    let n: usize = v.len();\n"
            f"    let mut i: usize = 0;\n"
            f"    while i < n {{\n"
            f"        let mut j: usize = 0;\n"
            f"        while j + 1 < n {{\n"
            f"            if v[j + 1].{field} < v[j].{field} {{\n"
            f"                let t = v[j];\n"
            f"                v[j] = v[j + 1];\n"
            f"                v[j + 1] = t;\n"
            f"            }}\n"
            f"            j = j + 1;\n"
            f"        }}\n"
            f"        i = i + 1;\n"
            f"    }}\n"
            f"}}\n"
        )
        try:
            from ubeloer_primitives.self_compiler.lexer.lexer import Lexer as _Lexer
            from ubeloer_primitives.self_compiler.parser.parser import Parser as _Parser
            toks = _Lexer(src).tokenize()
            crate = _Parser(toks).parse_crate()
            # What: ast.Item wraps the fn; _lower_fn_item wants the inner ItemFn
            #       (item.data), per the impl-method lowering at _lower_impl_item.
            item_fn = None
            for it in crate.items:
                if getattr(it, 'tag', None) == "Fn":
                    item_fn = it.data
                    break
            if item_fn is None:
                return False
            mir_fn = _lower_fn_item(item_fn, self.type_ctx)
            param_tys = [t for _, t in mir_fn.params]
            self.type_ctx.register_fn(name, param_tys, mir_fn.return_type)
            if not hasattr(self.type_ctx, '_synthetic_closure_fns'):
                self.type_ctx._synthetic_closure_fns = []
            self.type_ctx._synthetic_closure_fns.append(mir_fn)
            return True
        except Exception:
            return False

    def _lower_vec_sort_by(self, recv_expr: ast.Expr, a_name: str, b_name: str,
                           key_a: ast.Expr, key_b: ast.Expr,
                           span: Optional[Span]) -> Place:
        """
        What: Emit an in-place bubble sort over recv, swapping adjacent elements
              when the comparator reports them out of ascending order.
        Why:  Bubble sort is the simplest correct, STABLE (swaps only on strict
              greater), DETERMINISTIC sort — determinism is what Stage2==Stage3
              bit-identity needs (it need not match Stage-0 Python's order). Built
              entirely from proven MIR: Vec::len, VEC_GET (index read), VEC_SET
              (index write), MirBinOp.LT/ADD, counter loops. n is the vreg count;
              O(n^2) is a correctness-first choice (perf follow-up if self-compile
              time regresses).

        Emitted MIR equivalent:
            let n = Vec::len(&recv);
            let mut i = 0;
            while i < n {
                let mut j = 0;
                while j + 1 < n {
                    let ej  = recv[j];
                    let ej1 = recv[j + 1];
                    let ka = { a = ej;  keyA };   // honor comparator key on a
                    let kb = { b = ej1; keyB };   // honor comparator key on b
                    if kb < ka { recv[j] = ej1; recv[j + 1] = ej; }  // out of order
                    j += 1;
                }
                i += 1;
            }
            ()
        """
        i64 = Ty.mk_int(IntTy.I64)
        bool_ty = Ty.mk_path("bool")

        recv_place = self._lower_expr(recv_expr)
        if recv_place is None:
            return None
        elem_ty = self._resolve_vec_elem_type(recv_expr, span)

        def idx_place(idx_local: int) -> Place:
            base_proj = list(recv_place.projection) if recv_place.projection else []
            return Place(local=recv_place.local, projection=base_proj + [PlaceElem.index(idx_local)])

        def stmt_const(blk: int, dst: int, val: int, ty: Ty) -> None:
            self.body.push_stmt(blk, Statement.assign(
                Place(local=dst), Rvalue.use(Operand.constant(Const.scalar(val, ty))),
                source_info=span))

        def stmt_binop(blk: int, dst: int, op: Any, a_local: int, b_local: int) -> None:
            self.body.push_stmt(blk, Statement.assign(
                Place(local=dst),
                Rvalue.binary_op(op, Operand.copy(Place(local=a_local)),
                                 Operand.copy(Place(local=b_local))),
                source_info=span))

        def add_const(blk: int, a_local: int, k: int) -> int:
            one = self.body.new_temp(i64, span)
            stmt_const(blk, one, k, i64)
            out = self.body.new_temp(i64, span)
            stmt_binop(blk, out, MirBinOp.ADD, a_local, one)
            return out

        def read_idx(blk: int, idx_local: int) -> int:
            out = self.body.new_temp(elem_ty, span)
            self.body.push_stmt(blk, Statement.assign(
                Place(local=out), Rvalue.use(Operand.copy(idx_place(idx_local))),
                source_info=span))
            return out

        def write_idx(blk: int, idx_local: int, src_local: int) -> None:
            self.body.push_stmt(blk, Statement.assign(
                idx_place(idx_local), Rvalue.use(Operand.copy(Place(local=src_local))),
                source_info=span))

        def lower_key(key_expr: ast.Expr, pname: str, elem_local: int) -> Optional[Place]:
            # What: Bind the comparator param to the element local, then inline-lower
            #       the key expression in the current scope (same technique as map).
            old = self.name_to_local.get(pname)
            self.name_to_local[pname] = elem_local
            self.type_ctx.bind(pname, elem_ty)
            kp = self._lower_expr(key_expr)
            if old is not None:
                self.name_to_local[pname] = old
            else:
                self.name_to_local.pop(pname, None)
            return kp

        # ---- n = Vec::len(recv) ----
        n_local = self.body.new_temp(i64, span)
        len_cont = self.body.new_block()
        self.body.set_terminator(self.current_block, Terminator.call(
            func=Operand.constant(Const.unevaluated("Vec::len")),
            args=[Operand.copy(recv_place)],
            destination=Place(local=n_local), target=len_cont, source_info=span))
        self.current_block = len_cont

        # ---- i = 0 ----
        i_local = self.body.new_temp(i64, span)
        stmt_const(self.current_block, i_local, 0, i64)

        outer_header = self.body.new_block()
        outer_body = self.body.new_block()
        inner_header = self.body.new_block()
        inner_body = self.body.new_block()
        swap_block = self.body.new_block()
        inner_next = self.body.new_block()
        outer_next = self.body.new_block()
        done = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(outer_header, source_info=span))

        # ---- outer_header: i < n ? -> outer_body | done ----
        oc = self.body.new_temp(bool_ty, span)
        stmt_binop(outer_header, oc, MirBinOp.LT, i_local, n_local)
        self.body.set_terminator(outer_header, Terminator.switch_int(
            Operand.copy(Place(local=oc)),
            SwitchTargets(values=[(1, outer_body)], otherwise=done), source_info=span))

        # ---- outer_body: j = 0; goto inner_header ----
        j_local = self.body.new_temp(i64, span)
        stmt_const(outer_body, j_local, 0, i64)
        self.body.set_terminator(outer_body, Terminator.goto(inner_header, source_info=span))

        # ---- inner_header: (j + 1) < n ? -> inner_body | outer_next ----
        jp1_h = add_const(inner_header, j_local, 1)
        ic = self.body.new_temp(bool_ty, span)
        stmt_binop(inner_header, ic, MirBinOp.LT, jp1_h, n_local)
        self.body.set_terminator(inner_header, Terminator.switch_int(
            Operand.copy(Place(local=ic)),
            SwitchTargets(values=[(1, inner_body)], otherwise=outer_next), source_info=span))

        # ---- inner_body: read adjacent, lower keys, decide swap ----
        self.current_block = inner_body
        jp1_b = add_const(inner_body, j_local, 1)
        ej = read_idx(inner_body, j_local)
        ej1 = read_idx(inner_body, jp1_b)
        ka = lower_key(key_a, a_name, ej)
        kb = lower_key(key_b, b_name, ej1)
        if ka is None or kb is None:
            # What: Keys did not lower (unresolved element type). Degrade to no-swap
            #       so the loop is a harmless pass-through rather than broken MIR.
            cur = self.current_block
            self.body.set_terminator(cur, Terminator.goto(inner_next, source_info=span))
        else:
            cur = self.current_block
            # What: swap when out of ascending order, i.e. key(recv[j]) > key(recv[j+1]).
            #       With ka=key(recv[j]), kb=key(recv[j+1]) that is `kb < ka` → LT(kb, ka).
            swap_cond = self.body.new_temp(bool_ty, span)
            self.body.push_stmt(cur, Statement.assign(
                Place(local=swap_cond),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(kb), Operand.copy(ka)),
                source_info=span))
            self.body.set_terminator(cur, Terminator.switch_int(
                Operand.copy(Place(local=swap_cond)),
                SwitchTargets(values=[(1, swap_block)], otherwise=inner_next), source_info=span))

        # ---- swap_block: recv[j] = ej1; recv[j+1] = ej; goto inner_next ----
        jp1_s = add_const(swap_block, j_local, 1)
        write_idx(swap_block, j_local, ej1)
        write_idx(swap_block, jp1_s, ej)
        self.body.set_terminator(swap_block, Terminator.goto(inner_next, source_info=span))

        # ---- inner_next: j += 1; goto inner_header ----
        j_inc = add_const(inner_next, j_local, 1)
        self.body.push_stmt(inner_next, Statement.assign(
            Place(local=j_local), Rvalue.use(Operand.copy(Place(local=j_inc))),
            source_info=span))
        self.body.set_terminator(inner_next, Terminator.goto(inner_header, source_info=span))

        # ---- outer_next: i += 1; goto outer_header ----
        i_inc = add_const(outer_next, i_local, 1)
        self.body.push_stmt(outer_next, Statement.assign(
            Place(local=i_local), Rvalue.use(Operand.copy(Place(local=i_inc))),
            source_info=span))
        self.body.set_terminator(outer_next, Terminator.goto(outer_header, source_info=span))

        # ---- done: result is unit (sort_by mutates in place) ----
        self.current_block = done
        res = self.body.new_temp(Ty.mk_unit(), span)
        stmt_const(done, res, 0, Ty.mk_unit())
        return Place(local=res)

    def _detect_iter_map_collect_chain(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """
        What: Detect <iterable>.iter().map(|x| expr).collect() chain and lower to
              a Vec-building loop: Vec::new() + for-each-element { push(closure(elem)) }.
        Why:  iter(), map(), collect() are noop stubs that return VARIANT WRAPPERS
              instead of real Vecs. The chain .iter().map(|x| f(x)).collect::<Vec<T>>()
              is used pervasively in the self-compiler (infer_call, record_term_uses,
              type resolution) to build arg_tys / param_tys vectors. Without proper
              lowering, the "Vec" returned by collect() is actually a 16-byte
              [tag, payload] cell; Vec::len reads the tag as length → garbage →
              every cross-function call in Stage 1 SIGSEGVs.

        Chain shape (AST):
            MethodCall{method:"collect",
              receiver: MethodCall{method:"map",
                receiver: MethodCall{method:"iter"/"iter_mut"/"into_iter",
                  receiver: <ITERABLE>},
                args:[<CLOSURE>]}}

        Also handles the two-link variant (without explicit .iter()):
            MethodCall{method:"collect",
              receiver: MethodCall{method:"map",
                receiver: <ITERABLE>,
                args:[<CLOSURE>]}}

        Lowering strategy: synthesize MIR directly, reusing existing building blocks:
            - Vec::new() allocation (from vec![] desugaring, lines ~899-911)
            - Vec::len + counter loop (from _lower_for_vec, lines ~2976-3092)
            - Closure → synthetic fn (from _lower_closure, lines ~4694-4777)
            - Terminator.call to invoke synthetic fn per element
            - Vec::push per mapped result

        Scope: Vec<T> iterable with a single-param closure producing Vec<U>.
        Deferred: HashMap iteration, multi-param closures, nested map chains,
                  filter_map, flat_map — these don't appear in the call-typechecking
                  hot path and can be added incrementally.
        """
        method = data.get("method", "")
        if method != "collect":
            return None
        recv = data.get("receiver")
        if recv is None or not hasattr(recv, 'tag') or recv.tag != "MethodCall":
            return None
        map_data = recv.data if isinstance(recv.data, dict) else {}
        if map_data.get("method") != "map":
            return None

        # What: Extract the closure argument from .map(closure).
        # Why:  The closure is the transformation applied to each element.
        #       Must be exactly one argument (the closure/fn).
        map_args = map_data.get("args") or []
        if len(map_args) != 1:
            return None
        closure_expr = map_args[0]

        # What: Unwrap the iterable from the .iter()/.iter_mut()/.into_iter() layer.
        # Why:  The map receiver is either iter_call(iterable) or a bare iterable.
        #       We need the underlying Vec-typed expression for the index loop.
        map_recv = map_data.get("receiver")
        if map_recv is None:
            return None

        iterable_expr = map_recv
        if hasattr(map_recv, 'tag') and map_recv.tag == "MethodCall":
            inner_data = map_recv.data if isinstance(map_recv.data, dict) else {}
            inner_method = inner_data.get("method", "")
            if inner_method in ("iter", "iter_mut", "into_iter"):
                iterable_inner = inner_data.get("receiver")
                if iterable_inner is not None:
                    iterable_expr = iterable_inner

        # What: Verify the iterable is Vec-typed using the existing detector.
        # Why:  The index-loop lowering (Vec::len + VEC_GET) only works for Vec.
        #       Other collection types need different iteration mechanics.
        #       _detect_vec_iter_source handles bare Vec, &Vec, self.field, etc.
        vec_source = self._detect_vec_iter_source(iterable_expr, span)
        if vec_source is None:
            # What: Also try the map receiver directly (handles cases where
            #       iter() was already stripped or iterable is a bare Vec path).
            vec_source = self._detect_vec_iter_source(map_recv, span)
        if vec_source is None:
            return None

        # What: Validate closure shape — must be a Closure AST node with params.
        # Why:  We need to inline-lower the closure body in the loop. Path expressions
        #       (bare fn references) are not inlinable and fall through to default lowering.
        if not hasattr(closure_expr, 'tag'):
            return None

        return self._lower_iter_map_collect(vec_source, closure_expr, span)

    def _lower_iter_map_collect(self, vec_source: ast.Expr, closure_expr: ast.Expr,
                                span: Optional[Span]) -> Place:
        """
        What: Lower an iter-map-collect chain to Vec::new + index loop + inline closure + push.
        Why:  Produces a genuine Vec{data,len,cap} instead of the noop-stub variant wrapper.
              Reuses existing MIR building blocks (Vec::new, Vec::len, counter loop, VEC_GET
              index projection, Vec::push) for maximum reliability.

              CRITICAL DESIGN CHOICE: the closure body is INLINED in the loop, NOT lowered
              to a separate synthetic function. The closures in the self-compiler capture
              enclosing scope (self, ctx, etc.) — e.g., |a| self.lower_expr(a). Captures
              are not implemented in _lower_closure (deferred to FnMut/FnOnce dispatch).
              Inlining avoids the capture problem entirely: we bind the closure parameter
              name to the loop element, then lower the closure body expression in the
              current scope, where self/ctx/etc. are naturally visible as enclosing locals.

        Emitted MIR equivalent:
            let __acc: Vec<T> = Vec::new();
            let __len = Vec::len(&vec_source);
            let mut __i: i64 = 0;
            while __i < __len {
                let __elem = vec_source[__i];     // VEC_GET index projection
                let <param> = __elem;             // bind closure param name
                let __mapped = <closure body>;    // inline closure body expression
                Vec::push(&mut __acc, __mapped);  // push mapped value
                __i += 1;
            }
            __acc  // result
        """
        # ---- Step 1: Extract closure parameter name and body ----
        # What: Get the single parameter name and body expression from the Closure AST node.
        # Why:  We need the param name to bind to each element, and the body to inline-lower.
        #       For Path expressions (bare fn references), we fall through to None (not inlinable).
        closure_param_name = None
        closure_body_expr = None
        if closure_expr.tag == "Closure":
            cdata = closure_expr.data if isinstance(closure_expr.data, dict) else {}
            params = cdata.get("params") or []
            if len(params) >= 1:
                # What: Extract first param name from the closure's parameter list.
                # Why:  Closure params can be:
                #       (a) ast.Param objects with .pattern (Pattern node) — standard parser output
                #       (b) Pattern nodes directly (tag="Ident", data={"name": ...})
                #       (c) dicts with "pat" or "name" keys
                #       (d) bare strings
                #       We handle all forms to be robust across parser variations.
                p0 = params[0]
                # What: ast.Param object — extract .pattern.data["name"].
                if hasattr(p0, 'pattern') and p0.pattern is not None:
                    pat = p0.pattern
                    if hasattr(pat, 'tag') and pat.tag == "Ident":
                        pdata = pat.data
                        closure_param_name = pdata["name"] if isinstance(pdata, dict) else str(pdata)
                    elif hasattr(pat, 'data') and isinstance(pat.data, dict):
                        closure_param_name = pat.data.get("name")
                # What: Direct Pattern node.
                elif hasattr(p0, 'tag') and p0.tag == "Ident":
                    pdata = p0.data
                    closure_param_name = pdata["name"] if isinstance(pdata, dict) else str(pdata)
                # What: Dict with "pat" key.
                elif isinstance(p0, dict):
                    if "pat" in p0:
                        pat = p0["pat"]
                        if hasattr(pat, 'tag') and pat.tag == "Ident":
                            pdata = pat.data
                            closure_param_name = pdata["name"] if isinstance(pdata, dict) else str(pdata)
                    elif "name" in p0:
                        closure_param_name = p0["name"]
                # What: Bare string.
                elif isinstance(p0, str):
                    closure_param_name = p0
            closure_body_expr = cdata.get("body")
        if closure_param_name is None or closure_body_expr is None:
            return None  # What: Cannot inline — fall through to default method-call lowering.

        # ---- Step 2: Vec::new() — allocate the accumulator ----
        # What: Emit Vec::new() call to create an empty result Vec.
        # Why:  Reuses the vec![] desugaring pattern. The result Vec will be populated
        #       by push calls inside the loop.
        acc_ty = Ty.mk_path("Vec")
        acc_local = self.body.new_temp(acc_ty, span)
        new_cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::new")),
                args=[],
                destination=Place(local=acc_local),
                target=new_cont,
                source_info=span,
            ),
        )
        self.current_block = new_cont

        # ---- Step 3: Lower the iterable Vec and get its length ----
        # What: Lower the Vec source expression and call Vec::len.
        # Why:  Mirrors _lower_for_vec — evaluate the Vec once, get len for the loop bound.
        vec_place = self._lower_expr(vec_source)
        counter_ty = Ty.mk_int(IntTy.I64)
        len_local = self.body.new_temp(counter_ty, span)
        len_cont = self.body.new_block()
        vec_op = Operand.copy(vec_place) if vec_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::len")),
                args=[vec_op],
                destination=Place(local=len_local),
                target=len_cont,
                source_info=span,
            ),
        )
        self.current_block = len_cont

        # ---- Step 4: Counter initialized to 0 ----
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # ---- Step 5: Build loop CFG: header -> body | after ----
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header — compare counter < len.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # ---- Step 6: Body — VEC_GET element, inline closure body, push result ----
        self.current_block = body_block

        # What: Access vec[counter] via Index projection (VEC_GET at codegen).
        elem_ty = self._resolve_vec_elem_type(vec_source, span)
        elem_local = self.body.new_temp(elem_ty, span)
        vec_indexed = Place(
            local=vec_place.local if vec_place else 0,
            projection=list(vec_place.projection if vec_place and vec_place.projection else [])
            + [PlaceElem.index(counter)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(vec_indexed)),
                source_info=span,
            ),
        )

        # What: Bind the closure parameter name to the element local.
        # Why:  Inlining the closure body in the current scope means all references
        #       to the parameter name (e.g., `a` in `|a| self.lower_expr(a)`) resolve
        #       to this local. Enclosing-scope names (self, ctx, etc.) remain visible
        #       because we're still inside the same FnLowerer method body. This avoids
        #       the capture problem entirely.
        old_binding = self.name_to_local.get(closure_param_name)
        self.name_to_local[closure_param_name] = elem_local
        self.type_ctx.bind(closure_param_name, elem_ty)

        # What: Inline-lower the closure body expression.
        # Why:  _lower_expr processes the body AST in the current scope. The closure
        #       param is bound above; self/ctx/etc. are visible as enclosing locals.
        #       The result Place holds the mapped value for this iteration.
        mapped_place = self._lower_expr(closure_body_expr)

        # What: Restore the previous binding for the param name (if any).
        # Why:  The param name might shadow an outer variable that's needed after the
        #       loop. Restoring prevents name-resolution corruption.
        if old_binding is not None:
            self.name_to_local[closure_param_name] = old_binding
        else:
            self.name_to_local.pop(closure_param_name, None)

        # What: Push the mapped result into the accumulator Vec.
        # Why:  Vec::push appends one 8-byte element. This matches the word-stride
        #       Vec layout used throughout the bootstrap.
        push_dest = self.body.new_temp(Ty.mk_unit(), span)
        push_cont = self.body.new_block()
        mapped_op = Operand.copy(mapped_place) if mapped_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::push")),
                args=[Operand.copy(Place(local=acc_local)), mapped_op],
                destination=Place(local=push_dest),
                target=push_cont,
                source_info=span,
            ),
        )
        self.current_block = push_cont

        # ---- Step 7: Increment counter, loop back to header ----
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # ---- Step 8: After loop — return accumulator Vec ----
        self.current_block = after_block
        return Place(local=acc_local)

    def _resolve_field_index(self, base_place: Place, field_name: str) -> int:
        """
        What: Resolve a named field to its integer index in the struct layout.
        Why:  Shared by _lower_field (reads) and _lower_field_place (writes).
              Pass 2.15 addition: extracted from _lower_field to avoid duplicating
              the resolution logic for the assignment-LHS path.

              Numeric field names (tuple access: x.0, x.1) are returned directly.
              Named field names (struct access: x.pos, x.line) are looked up in
              the struct_fields registry by base type.

              Pass 2.24q68: removed the fallback heuristic that searched ALL
              registered structs when the base type was unresolved. That heuristic
              returned wrong indices when field names collided across structs
              (e.g., "info" in SectionEntry idx 6 vs ElfSection idx 7). Per
              rustc/mrustc/Go/Zig, field resolution REQUIRES a resolved receiver
              type. If the type is unknown, it is a compiler bug (analogous to
              mrustc's BUG() at from_hir.cpp:2564).
        """
        try:
            return int(field_name)
        except (ValueError, TypeError):
            pass

        field_idx = 0
        resolved = False
        base_local = base_place.local
        if base_local < len(self.body.locals):
            # What: Pass 2.24q69 -- structurally resolve the local's type before
            #       extracting a name. Locals are initialized with `Ty::Infer(N)`
            #       at let-binding time; the inference pass binds N -> concrete
            #       type via the substitution table but does NOT rewrite the
            #       local's stored `ty` field. Field access must chase the
            #       substitution chain (this is rustc's `structurally_resolve_type`
            #       at hir_typeck/src/expr.rs entry of `check_expr_field`).
            base_ty = self.type_ctx.resolve(self.body.locals[base_local].ty)
            type_name = _extract_type_name(base_ty)
            if not type_name:
                type_name = _extract_inner_type_name(base_ty)
            # What: Pass 2.24q70 -- resolve Self to the concrete impl-block type name.
            # Why:  Inside an impl block, `self` has type Path('Self'). Field access
            #       on Self must resolve to the concrete type's struct_fields entry.
            #       Per rustc, Self is an alias set by the impl block (lower.py:4705).
            if type_name == "Self":
                self_resolved = self.type_ctx.type_registry.get("Self")
                if self_resolved and self_resolved.tag == "Path" and self_resolved.data:
                    if isinstance(self_resolved.data, tuple) and len(self_resolved.data) >= 1:
                        type_name = self_resolved.data[0]
            if type_name and type_name in self.type_ctx.struct_fields:
                for idx, (fname, _fty) in enumerate(self.type_ctx.struct_fields[type_name]):
                    if fname == field_name:
                        field_idx = idx
                        resolved = True
                        break

        # What: Hard error when field cannot be resolved from a known struct type.
        # Why:  Pass 2.24q68 -- the previous fallback (searching ALL structs for any
        #       matching field name) silently returned wrong indices when field names
        #       collided across structs. Per canonical compiler design (rustc E0609,
        #       mrustc BUG(), Go tcDot error, Zig failWithBadStructFieldAccess), field
        #       resolution requires the receiver type to be fully resolved. If it isn't,
        #       the upstream type propagation is broken and must be fixed there.
        if not resolved:
            base_ty_repr = ""
            if base_local < len(self.body.locals):
                base_ty_repr = repr(self.body.locals[base_local].ty)
            raise LowerError(
                f"q68: unresolved field '{field_name}' on type {base_ty_repr} "
                f"(local _{base_local}). No matching struct in struct_fields. "
                f"Registered structs: {list(self.type_ctx.struct_fields.keys())}",
                span=None,
            )

        return field_idx

    def _lower_field(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a field access (READ) to a copy into a temp.
        Why:  For rvalue positions (e.g., `let x = self.pos;`), the field value
              is copied into a fresh temporary. The result Place is that temp.
        """
        base_place = self._lower_expr(data["expr"])
        field_name = data.get("name", "")

        if base_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        field_idx = self._resolve_field_index(base_place, field_name)

        ty, _ = infer_expr(ast.Expr("Field", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        tmp = self.body.new_temp(result_ty, span)

        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.copy(Place(
                    local=base_place.local,
                    projection=base_place.projection + [PlaceElem.field(field_idx, result_ty)],
                ))),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_field_place(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a field access as an assignable Place (for LHS of assignment).
        Why:  Pass 2.15 addition. When the LHS of `self.pos = value` is lowered,
              we must NOT copy the field into a temp (which _lower_field does).
              Instead, we return a Place with the field projection so the assignment
              writes directly to the struct field.
              e.g., `self.pos = 5` -> Place(local=self, projection=[Field(1, usize)])
        """
        base_place = self._lower_expr(data["expr"])
        field_name = data.get("name", "")

        if base_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        field_idx = self._resolve_field_index(base_place, field_name)

        ty, _ = infer_expr(ast.Expr("Field", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)

        # 2026-09-27 (ring0 lane root-fix): `&(rel.field)` where `rel` is a
        # REFERENCE binding (e.g. `for rel in &v`) must DEREF before the Field
        # projection — otherwise Rvalue::Ref takes the address of the pointer
        # slot itself and downstream uses (e.g. HashMap keys) read pointer bits
        # (writer.ub old_to_new_sym miss class). Mirrors lower.ub lower_field_place.
        proj = list(base_place.projection)
        if (0 <= base_place.local < len(self.body.locals)):
            base_ty = self.type_ctx.resolve(self.body.locals[base_place.local].ty)
            if getattr(base_ty, "tag", None) == "Ref":
                proj.append(PlaceElem.deref())
        proj.append(PlaceElem.field(field_idx, result_ty))

        return Place(
            local=base_place.local,
            projection=proj,
        )

    def _lower_index_place(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower an index operation as an assignable Place (LHS of `v[i] = x`).
        Why:  q169 -- _lower_index reads the element into a temp (rvalue copy), so
              assigning to that temp is a silent no-op. For assignment LHS we must
              return a Place carrying the Index projection so codegen's
              _store_to_place emits VEC_SET (store) rather than VEC_GET (read).
              Mirrors _lower_field_place for the Field case. This is the root fix
              for the dropped JMP/BrIf backpatch (codegen/lower.ub:192) that left
              every forward branch target at its placeholder 0.
        """
        base_place = self._lower_expr(data["expr"])
        idx_place = self._lower_expr(data["index"])

        if base_place is None or idx_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        ty, _ = infer_expr(ast.Expr("Index", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        is_byte = self._is_byte_type(result_ty)

        return Place(
            local=base_place.local,
            projection=base_place.projection + [PlaceElem.index(
                idx_place.local,
                elem_size=1 if is_byte else 8,
            )],
        )

    def _is_byte_type(self, ty: Ty) -> bool:
        """
        What: Check if a resolved type is a single-byte scalar (u8 or i8).
        Why:  Index projections on byte arrays (e.g., as_bytes()[pos]) need
              byte-width load (stride 1) instead of qword (stride 8).
              (Bug A.2 helper -- Pass 2.24q5)
        """
        if ty.tag == "UInt" and ty.data == UIntTy.U8:
            return True
        if ty.tag == "Int" and ty.data == IntTy.I8:
            return True
        return False

    def _vec_iter_stride(self, vec_expr, iter_local: int) -> int:
        """
        What: Byte-vs-word element stride for a `for x in <vec>` read. Mirrors
              lower.ub's vec_iter_stride: the byte-packed registry OR the DECLARED
              element type (of a path-local or a struct field) being Vec<u8> selects
              stride 1 (VEC_GET_BYTE); everything else stays word-stride 8.
        Why:  A byte-packed Vec<u8> reaching a for-loop via a &Vec<u8> param or a
              struct field is NOT in _bytepacked_vec_locals (that set is per-function,
              populated only at push sites). The old `1 if registered else 8` then
              read it at word-stride 8 over a 1-byte-packed alloc -> every-8th-byte +
              an OOB heap read past the end (the trusted=True elision hid the
              overrun): silent-wrong + memory disclosure. Detection keys on the
              DECLARED type via local_path_vec_elem / field_vec_elem (NOT infer):
              infer over-classifies word-stored byte buffers and would corrupt the
              compiler's own buffers. Kept behaviorally identical to lower.ub's
              vec_iter_stride so canon == stage2 (parity/fixpoint) over the bundle.
        """
        # Registry: byte-packed push-grown vecs (already stride 1 pre-fix).
        if iter_local in self._bytepacked_vec_locals:
            return 1
        # base_decl: a &Vec<u8> PARAM (declared type peels to u8). Restricted to
        # PARAMS (local id in [1, arg_count]) -- NOT arbitrary path-locals: a local
        # Vec<u8> declared but word-stored (u8 not provable at its push site) reads
        # correctly at word-stride 8, and the compiler's own source has such a local,
        # so flipping every declared-Vec<u8> path-local corrupts canon->stage2. A
        # PARAM inherits the caller's (byte-packed) layout and IS read at stride 1
        # by lower_index_place today, so the param arm is the self-host-safe residual.
        if getattr(vec_expr, "tag", None) == "Path" and (
                1 <= iter_local <= getattr(self.body, "arg_count", 0)):
            name = self._single_seg_path_name(vec_expr)
            if name is not None and name in self.name_to_local:
                lid = self.name_to_local[name]
                if lid < len(self.body.locals) and self._is_vec_u8_type(
                        self.body.locals[lid].ty):
                    return 1
        # base_field: struct field whose DECLARED type is Vec<u8>.
        if (getattr(vec_expr, "tag", None) == "Field"
                and isinstance(vec_expr.data, dict)):
            if self._field_decl_is_vec_u8(vec_expr.data.get("expr"),
                                          vec_expr.data.get("name", "")):
                return 1
        return 8

    def _single_seg_path_name(self, path_expr) -> Optional[str]:
        """What: The bare identifier of a single-segment Path expr, else None."""
        d = getattr(path_expr, "data", None)
        segs = getattr(d, "segments", None)
        if segs and len(segs) == 1:
            return segs[0].ident
        if isinstance(d, str):
            return d
        return None

    def _field_decl_is_vec_u8(self, base_expr, field_name: str) -> bool:
        """
        What: True iff `<base>.<field>` resolves via the struct registry to a Vec<u8>
              (or &Vec<u8>) field, using DECLARED types only. Mirrors lower.ub's
              field_vec_elem (base-local struct name -> struct_fields lookup, with an
              all-structs fallback when the struct name is unresolved).
        """
        if base_expr is None or getattr(base_expr, "tag", None) != "Path":
            return False
        bname = self._single_seg_path_name(base_expr)
        if bname is None or bname not in self.name_to_local:
            return False
        blid = self.name_to_local[bname]
        if blid >= len(self.body.locals):
            return False
        struct_ty = self.type_ctx.resolve(self.body.locals[blid].ty)
        if struct_ty.tag == "Ref" and struct_ty.data:
            _, struct_ty, _ = struct_ty.data
            struct_ty = self.type_ctx.resolve(struct_ty)
        struct_name = _extract_type_name(struct_ty)
        # Primary: the base local's resolved struct name (and the Self alias).
        for lookup_name in ((struct_name, "Self") if struct_name else ("Self",)):
            fields = self.type_ctx.struct_fields.get(lookup_name)
            if fields:
                for fname, fty in fields:
                    if fname == field_name:
                        return self._is_vec_u8_type(fty)
        # Fallback: struct name unresolved -> scan every struct for the field name.
        if not struct_name:
            for _sname, fields in self.type_ctx.struct_fields.items():
                for fname, fty in fields:
                    if fname == field_name:
                        return self._is_vec_u8_type(fty)
        return False

    def _is_vec_u8_type(self, ty: Ty) -> bool:
        """
        What: Check if a resolved type is Vec<u8> (including through references).
        Why:  Pass 2.24q53 -- Vec<u8>::push must use byte-stride operations
              (stride 1, byte-width store) instead of the default word-stride
              (stride 8, qword store). Without this, each byte push consumes
              8 bytes of buffer, exhausting the 4MB heap after ~131K pushes.
              Detection parallels _is_byte_type (Pass 2.24q5) for VEC_GET_BYTE.
        """
        # What: Strip references (&Vec<u8>, &mut Vec<u8>).
        if ty.tag == "Ref" and ty.data:
            _, inner, _ = ty.data
            return self._is_vec_u8_type(inner)
        # What: Check Path("Vec", GenericArgs((UInt(U8),))).
        if ty.tag == "Path" and isinstance(ty.data, tuple) and len(ty.data) >= 2:
            name, generics = ty.data[0], ty.data[1]
            if name == "Vec" and isinstance(generics, GenericArgs):
                if (generics.args
                        and len(generics.args) >= 1
                        and isinstance(generics.args[0], Ty)
                        and generics.args[0].tag == "UInt"
                        and generics.args[0].data == UIntTy.U8):
                    return True
        return False

    # What: Generic-container type names whose stdlib Clone impls synthesize a
    #       recursive/type-erased derived clone method that crashes on scalar
    #       payloads. These must route .clone() to the __ubeloer_clone intrinsic.
    # Why:  R86 -- see the clone-routing block in _lower_method_call (~line 1208).
    #       The known-good canon has ZERO derived clone methods for any of these;
    #       all are routed through the scalar-guarded __ubeloer_clone intrinsic.
    _GENERIC_CONTAINER_CLONE_TYPES: Set[str] = {
        "Option", "Result", "Box", "Vec", "String",
        "HashMap", "HashSet", "BTreeMap",
    }

    def _is_generic_container_clone_type(self, ty: Ty) -> bool:
        """
        What: Check if a resolved type is a generic stdlib container whose derived
              Clone impl must be bypassed in favor of the __ubeloer_clone intrinsic.
        Why:  R86 -- the stdlib `impl<T: Clone> Clone for Option<T>` (and Result/Box/
              Vec/String/HashMap/HashSet/BTreeMap) synthesizes a monomorphized,
              type-erased clone whose inner `val.clone()` recurses into Self::clone
              instead of the payload's concrete T::clone, and lacks a scalar guard.
              On a scalar payload this derefs an int as a pointer -> SIGSEGV (a fresh
              canon crashes compiling trivial). Routing .clone() on these types to the
              bare "clone" symbol (-> __ubeloer_clone, which HAS the scalar guard)
              reproduces the known-good binary structure.

              Resolves through references (&T, &mut T) and the `Self` alias (so a
              `self.clone()` inside one of these impls, or on a `Self`-typed value,
              also routes to the intrinsic -- the known-good has no Self::clone either).
        """
        # What: Strip references (&Option<T>, &mut Box<T>, ...).
        if ty.tag == "Ref" and ty.data:
            _, inner, _ = ty.data
            return self._is_generic_container_clone_type(inner)
        # What: Extract the head type name (handles Path bare-string and
        #       Path("Name", GenericArgs(...)) tuple forms).
        type_name = _extract_type_name(ty)
        # What: Resolve the `Self` alias to the concrete impl-block type, then retest.
        # Why:  Inside `impl<T: Clone> Clone for Option<T>`, a `self.clone()` infers as
        #       `Self`; the known-good routes that to the intrinsic too (no Self::clone).
        if type_name == "Self":
            self_resolved = self.type_ctx.type_registry.get("Self")
            if self_resolved is not None and self_resolved.tag != "Path":
                return self._is_generic_container_clone_type(
                    self.type_ctx.resolve(self_resolved))
            if self_resolved is not None:
                resolved_self_name = _extract_type_name(self_resolved)
                if resolved_self_name and resolved_self_name != "Self":
                    return resolved_self_name in self._GENERIC_CONTAINER_CLONE_TYPES
            # What: Bare `Self` with no concrete binding -> conservatively treat as a
            #       container clone (the known-good emits no Self::clone at all).
            return True
        return type_name in self._GENERIC_CONTAINER_CLONE_TYPES

    def _is_hashmap_intrinsic_method_type(self, ty: Ty) -> bool:
        """
        What: Check if a resolved receiver type is a HashMap (possibly behind a
              &/&mut reference or the `Self` alias inside a HashMap impl) whose
              inherent data methods must route to the smart-dispatch intrinsics.
        Why:  R86 cascade -- the derived HashMap::insert (and get/remove/
              contains_key) bodies mis-lower `&mut self.buckets` to NULL and crash
              in __ubeloer_mem_replace. The known-good canon routes these to the
              bare method symbol (-> __ubeloer_smart_insert/get/remove). Mirrors
              _is_generic_container_clone_type but scoped to HashMap data methods.
        """
        # What: Strip references (&HashMap, &mut HashMap).
        if ty.tag == "Ref" and ty.data:
            _, inner, _ = ty.data
            return self._is_hashmap_intrinsic_method_type(inner)
        type_name = _extract_type_name(ty)
        # What: Resolve the `Self` alias to the concrete impl-block type, then retest.
        # Why:  Inside `impl<K,V> HashMap<K,V>`, a `self.insert(...)` infers as
        #       `Self`; the known-good routes that to the intrinsic too.
        if type_name == "Self":
            self_resolved = self.type_ctx.type_registry.get("Self")
            if self_resolved is not None and self_resolved.tag != "Path":
                return self._is_hashmap_intrinsic_method_type(
                    self.type_ctx.resolve(self_resolved))
            if self_resolved is not None:
                resolved_self_name = _extract_type_name(self_resolved)
                if resolved_self_name and resolved_self_name != "Self":
                    return resolved_self_name == "HashMap"
            return False
        return type_name == "HashMap"

    def _hashmap_scalar_val_ty(self, ty: Ty) -> Optional[Ty]:
        """
        What: If a resolved receiver type is HashMap/BTreeMap<K, V> whose VALUE
              type V is a boxable scalar (Int/UInt/Float/Bool/Char), return the
              resolved V; else None.
        Why:  Scalar HashMap values MUST route .insert() to the always-box
              intrinsic __ubeloer_smart_insert_boxed, NOT the value/pointer
              heuristic __ubeloer_smart_insert (box if <0x10000, else store the
              value RAW as if it were already a pointer). Canon's own ConstEmitter
              offset_map (HashMap<usize,usize>, mom/const_emit.ub:34) holds
              data-segment byte offsets; once an offset crosses 65536 the heuristic
              stores it RAW and a later __ubeloer_load_ptr (mom/opcode_to_microop.ub:50,
              mom/adapter.ub:2314/2437) derefs it as a pointer -> SIGSEGV. Any
              program with >64KB of const data trips this. Stage-0 (this file)
              previously routed ALL inserts through the heuristic, lagging
              mir/lower.ub's ty_is_boxable_scalar_f4 gate (lower.ub:869, 9604-9613,
              9689-9757). This closes the lockstep gap. Mirrors _is_vec_u8_type's
              generic-arg read, but for the VALUE type at args[1].
        """
        # What: Strip references (&HashMap, &mut HashMap).
        if ty.tag == "Ref" and ty.data:
            _, inner, _ = ty.data
            return self._hashmap_scalar_val_ty(inner)
        if ty.tag == "Path" and isinstance(ty.data, tuple) and len(ty.data) >= 2:
            name, generics = ty.data[0], ty.data[1]
            if name in ("HashMap", "BTreeMap") and isinstance(generics, GenericArgs):
                if (generics.args
                        and len(generics.args) >= 2
                        and isinstance(generics.args[1], Ty)):
                    val_ty = self.type_ctx.resolve(generics.args[1])
                    if val_ty.tag in ("Int", "UInt", "Float", "Bool", "Char"):
                        return val_ty
        return None

    def _lower_index(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower an index operation to a Place projection."""
        # What: Detect range-indexed string slicing before lowering the index.
        # Why:  Pass 2.24q11 — Range index on &str was lowered to PlaceElem.index
        #       with the Range aggregate local. Codegen emits VEC_GET, which in
        #       native (MOM/x86) treats the aggregate pointer as a scalar integer,
        #       shifts left by 3, adds to data_ptr → SIGSEGV at garbage address.
        #       Fix: detect Range tag on the index expression AST node. Lower lo/hi
        #       as separate locals. Emit PlaceElem.subslice(lo, hi) which codegen
        #       maps to STR_SLICE(dest, str, lo, hi).
        index_expr = data.get("index")
        if (index_expr is not None
                and hasattr(index_expr, "tag")
                and index_expr.tag == "Range"):
            return self._lower_index_range_slice(data, index_expr, span)

        # What: Detect as_bytes() receiver bypass before lowering base.
        # Why:  Pass 2.24q80 — as_bytes() on &str is identity. VEC_GET_BYTE adds
        #       an extra dereference (loads data_ptr from [base+0]) which is wrong
        #       for raw str pointers. Bypass: emit BinOp::Add(str_ptr, idx) then
        #       Deref to load the byte directly. No VEC_GET_BYTE involved.
        is_str_byte = False
        base_expr_node = data.get("expr")
        if (base_expr_node is not None
                and hasattr(base_expr_node, "tag")
                and base_expr_node.tag == "MethodCall"
                and isinstance(base_expr_node.data, dict)
                and base_expr_node.data.get("method") == "as_bytes"):
            receiver = base_expr_node.data.get("receiver")
            if receiver is not None:
                base_place = self._lower_expr(receiver)
                is_str_byte = True
            else:
                base_place = self._lower_expr(data["expr"])
        else:
            base_place = self._lower_expr(data["expr"])

        idx_place = self._lower_expr(data["index"])

        if base_place is None or idx_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        if is_str_byte:
            result_ty = Ty.mk_uint(UIntTy.U8)
            data_start = self.body.new_temp(Ty.mk_uint(UIntTy.USIZE), span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=data_start),
                    Rvalue.binary_op(
                        MirBinOp.ADD,
                        Operand.copy(base_place),
                        Operand.constant(Const.scalar(4, Ty.mk_uint(UIntTy.USIZE))),
                    ),
                    source_info=span,
                ),
            )
            addr_local = self.body.new_temp(Ty.mk_uint(UIntTy.USIZE), span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=addr_local),
                    Rvalue.binary_op(
                        MirBinOp.ADD,
                        Operand.copy(Place(local=data_start)),
                        Operand.copy(idx_place),
                    ),
                    source_info=span,
                ),
            )
            tmp = self.body.new_temp(result_ty, span)
            cont = self.body.new_block()
            self.body.set_terminator(
                self.current_block,
                Terminator.call(
                    func=Operand.constant(Const.unevaluated("__ubeloer_load_byte")),
                    args=[Operand.copy(Place(local=addr_local))],
                    destination=Place(local=tmp),
                    target=cont,
                    source_info=span,
                ),
            )
            self.current_block = cont
            return Place(local=tmp)

        ty, _ = infer_expr(ast.Expr("Index", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        is_byte = self._is_byte_type(result_ty)

        tmp = self.body.new_temp(result_ty, span)

        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.copy(Place(
                    local=base_place.local,
                    projection=base_place.projection + [PlaceElem.index(
                        idx_place.local,
                        elem_size=1 if is_byte else 8,
                    )],
                ))),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_index_range_slice(self, data: dict, index_expr, span: Optional[Span]) -> Place:
        """
        What: Lower range-indexed string slicing to PlaceElem.subslice.
        Why:  Pass 2.24q11 — str[start..end] must emit STR_SLICE, not VEC_GET.
              VEC_GET in native codegen treats the index register as a scalar,
              causing SIGSEGV when the register actually holds a Range aggregate
              pointer. This method lowers lo/hi as separate locals and uses
              PlaceElem.subslice which codegen maps to the STR_SLICE opcode.
        """
        # What: Lower the base string expression.
        base_place = self._lower_expr(data["expr"])
        if base_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        # What: Extract and lower Range lo/hi bounds individually.
        # Why:  We need separate register locals for each bound, NOT a Range
        #       aggregate struct. The aggregate is what caused the SIGSEGV.
        range_data = index_expr.data
        lo_expr = range_data.get("lo") if isinstance(range_data, dict) else None
        hi_expr = range_data.get("hi") if isinstance(range_data, dict) else None

        # What: Lower lo bound (default to 0 if absent).
        if lo_expr is not None:
            lo_place = self._lower_expr(lo_expr)
        else:
            lo_place = Place(local=self.body.new_temp(Ty.mk_path("usize"), span))
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    lo_place,
                    Rvalue.use(Operand.constant(Const.scalar(0, Ty.mk_path("usize")))),
                    source_info=span,
                ),
            )

        # What: Lower hi bound (default to 0 — open-ended range sentinel).
        # Why:  The interpreter recognizes hi==0 with lo>0 as [lo..] (open-ended).
        #       STR_SLICE in native codegen must handle this too.
        if hi_expr is not None:
            hi_place = self._lower_expr(hi_expr)
        else:
            hi_place = Place(local=self.body.new_temp(Ty.mk_path("usize"), span))
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    hi_place,
                    Rvalue.use(Operand.constant(Const.scalar(0, Ty.mk_path("usize")))),
                    source_info=span,
                ),
            )

        if lo_place is None or hi_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        # What: Result type is &str (same as base type for string slicing).
        # Why:  A slice of a string produces a string reference.
        #       Pass 2.24q13 fix: mk_ref requires 3 args (Region, ty, mutability),
        #       was called with 1 in q11 — TypeError silently dropped entire Lexer impl.
        result_ty = Ty.mk_ref(Region(), Ty.mk_path("str"), Mutability.IMMUT)

        tmp = self.body.new_temp(result_ty, span)

        # What: Emit assignment using PlaceElem.subslice projection.
        # Why:  Codegen detects Subslice and emits STR_SLICE(dest, str, lo, hi)
        #       instead of VEC_GET which would corrupt the Range aggregate.
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.copy(Place(
                    local=base_place.local,
                    projection=base_place.projection + [PlaceElem.subslice(
                        lo_place.local,
                        hi_place.local,
                    )],
                ))),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_tuple(self, elems: list, span: Optional[Span]) -> Place:
        """What: Lower a tuple expression to an Aggregate rvalue."""
        elem_places = [self._lower_expr(e) for e in elems]
        if not elem_places:
            tmp = self.body.new_temp(Ty.mk_unit(), span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=tmp),
                    Rvalue.use(Operand.constant(Const.zero_sized(Ty.mk_unit()))),
                    source_info=span,
                ),
            )
            return Place(local=tmp)

        elem_tys = [self.body.locals[p.local].ty if p else Ty.mk_unit() for p in elem_places]
        result_ty = Ty.mk_tuple(elem_tys)
        tmp = self.body.new_temp(result_ty, span)

        ops = [Operand.copy(p) if p else Operand.constant(Const.scalar(0, Ty.mk_unit())) for p in elem_places]
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.aggregate(AggregateKind.TUPLE, None, ops),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_array(self, elems: list, span: Optional[Span]) -> Place:
        """What: Lower an array expression to an Aggregate rvalue."""
        elem_places = [self._lower_expr(e) for e in elems]
        elem_ty = self.body.locals[elem_places[0].local].ty if elem_places and elem_places[0] else Ty.mk_unit()
        result_ty = Ty.mk_array(elem_ty, len(elems))
        tmp = self.body.new_temp(result_ty, span)

        ops = [Operand.copy(p) if p else Operand.constant(Const.scalar(0, elem_ty)) for p in elem_places]
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.aggregate(AggregateKind.ARRAY, None, ops),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_repeat(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower an array repeat expression [elem; N] to a Repeat rvalue."""
        elem_expr = data["elem"]
        count_expr = data["count"]
        elem_place = self._lower_expr(elem_expr)
        elem_ty = self.body.locals[elem_place.local].ty if elem_place else Ty.mk_unit()

        count = 0
        if (isinstance(count_expr, ast.Expr) and count_expr.tag == "Lit"
                and hasattr(count_expr.data, "value")
                and isinstance(count_expr.data.value, int)):
            count = count_expr.data.value

        result_ty = Ty.mk_array(elem_ty, count)
        tmp = self.body.new_temp(result_ty, span)

        op = Operand.copy(elem_place) if elem_place else Operand.constant(Const.scalar(0, elem_ty))
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.repeat(op, count),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_struct_expr(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower a struct literal to an Aggregate rvalue."""
        path = data.get("path")
        name = ""
        if path and hasattr(path, "segments") and path.segments:
            name = path.segments[0].ident

        fields = data.get("fields") or []

        # What: lower each literal field's value in SOURCE order (UNCHANGED), then
        #       reorder the operands into declaration order below. Lowering in source
        #       order (NOT declaration order) keeps temp allocation identical to the
        #       .ub path so canon (this oracle) and stage2 (.ub) emit byte-identical
        #       MIR -- the crucible parity invariant.
        field_places = [(fname, self._lower_expr(fexpr)) for fname, fexpr in fields]

        result_ty = Ty.mk_path(name)
        tmp = self.body.new_temp(result_ty, span)

        # What: R180 -- FIELD-ORDER FIX (mirrors mir/lower.ub:struct_decl_order_ops). A
        #       struct literal's fields may appear in ANY order (`P { y: 2, x: 1 }` is
        #       valid Rust); field READS resolve by DECLARATION-order index
        #       (_resolve_field_index via struct_fields), so the Aggregate op at decl
        #       slot D must be the literal field whose name is declared at D, NOT the
        #       D-th SOURCE field. The old positional collect stored y@slot0/x@slot1
        #       for `P{y:2,x:1}` while `p.x` reads slot0 -> silently swapped (returned
        #       21 for an expect-12 program). This bug was ALSO in the oracle, so the
        #       corpus manifest expected values were generated wrong -- fixing here
        #       makes the manifest expected = the true Rust value.
        # Scope: regular `S { .. }` literals. A struct-PAYLOAD enum variant
        #       (`E::V { .. }`) routes here with name='E' and is NOT in struct_fields
        #       -> decl_fields empty -> positional fallback (separate, out of scope).
        decl_fields = self.type_ctx.struct_fields.get(name)
        if decl_fields and len(decl_fields) >= len(fields):
            place_by_name = {}
            for fname, p in field_places:
                if fname not in place_by_name:
                    place_by_name[fname] = p
            ops = []
            for dfname, _dfty in decl_fields:
                if dfname in place_by_name:
                    p = place_by_name[dfname]
                    op = Operand.copy(p) if p else Operand.constant(Const.scalar(0, Ty.mk_unit()))
                else:
                    op = Operand.constant(Const.scalar(0, Ty.mk_unit()))
                ops.append(op)
        else:
            # What: unknown struct (e.g. enum-payload variant) -- positional fallback,
            #       preserving the prior behavior for forms not in struct_fields.
            ops = [Operand.copy(p) if p else Operand.constant(Const.scalar(0, Ty.mk_unit()))
                   for _, p in field_places]
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.aggregate(AggregateKind.STRUCT, name, ops),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_block(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """What: Lower a block expression (stmts + optional tail expr).

        BUG A1: snapshot the name->local binding map on block entry and restore
        it on exit. A `let` inside this block rebinds a name in name_to_local;
        without restoring, an inner `{ let x = 22; }` permanently shadowed the
        outer `x` so the outer read resolved to the inner LocalId (a different
        slot) -> returned 22 not 11. Inner LocalIds/slots stay allocated
        (body.locals never shrinks); only the NAME bindings are retracted so the
        outer name re-surfaces. The tail is lowered BEFORE the restore (its expr
        may reference inner names, e.g. `let y = { let x = 10; x*2 };`); the
        tail's result is a Place (a LocalId), never a name, so restoring after is
        safe. Mirrors the .ub local_names shadow-length rollback (scope_drop_to).
        """
        saved_bindings = dict(self.name_to_local)
        stmts = data.get("stmts") or []
        for stmt in stmts:
            self._lower_stmt(stmt)
        tail = data.get("expr")
        if tail:
            tail_place = self._lower_expr(tail)
            self.name_to_local = saved_bindings
            return tail_place
        # What: Block without tail expression produces unit.
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.constant(Const.zero_sized(Ty.mk_unit()))),
                source_info=span,
            ),
        )
        self.name_to_local = saved_bindings
        return Place(local=tmp)

    def _lower_if(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower if/else to SwitchInt (plain if) or desugar to match (if-let).
        Why:  Plain `if cond { then } else { else }` becomes SwitchInt on cond.
              `if let PAT = EXPR { then } else { else }` desugars to
              `match EXPR { PAT => then, _ => else }` and delegates to
              _lower_match, which correctly evaluates the scrutinee, reads the
              discriminant, branches per arm, and destructures payload bindings.
              (q136 Bug A fix: prior code never lowered the scrutinee EXPR to MIR,
              leaving the pattern binding garbage and branching on a stale register.)
        """
        # What: Detect if-let vs plain if.
        # Why:  if-let requires full match desugaring; plain if only needs SwitchInt.
        cond_ast = data.get("cond")
        is_if_let = cond_ast is not None and getattr(cond_ast, "tag", None) == "Let"

        if is_if_let:
            # What: Desugar `if let PAT = EXPR { then } else { else }` into a
            #       synthetic match expression and delegate to _lower_match.
            # Why:  _lower_match correctly: (1) evaluates the scrutinee, (2) reads
            #       the discriminant, (3) branches per arm, (4) destructures the
            #       payload into the pattern's bindings. Reusing it avoids
            #       duplicating all that logic and fixes the original bug where
            #       the scrutinee was never lowered.
            let_data = cond_ast.data
            scrutinee_expr = let_data["expr"]
            let_pattern = let_data["pat"]

            # What: Build the then-arm (PAT => then-body).
            then_arm = ast.Arm(
                pattern=let_pattern,
                guard=None,
                body=data["then"],
                span=span,
            )

            # What: Build the else-arm (_ => else-body or unit block).
            # Why:  If there's no else branch, the wildcard arm produces unit,
            #       matching Rust's `if let` without else semantics.
            else_body = data.get("else")
            if else_body is None:
                # What: Synthesize a unit-producing block for the wildcard arm.
                else_body = ast.Expr("Block", {"stmts": [], "expr": None}, span)
            else_arm = ast.Arm(
                pattern=ast.Pattern.Wildcard(span=span),
                guard=None,
                body=else_body,
                span=span,
            )

            # What: Construct synthetic match data dict matching _lower_match's
            #       expected shape: {"expr": scrutinee, "arms": [arm, ...]}.
            match_data = {
                "expr": scrutinee_expr,
                "arms": [then_arm, else_arm],
            }

            # What: Pre-seed pattern type bindings before match lowering.
            # Why:  Pass 2.24q106 established that if-let pattern bindings must be
            #       visible during then-branch MIR lowering (infer_expr re-invoked
            #       for sub-expressions). _lower_match calls _lower_pattern_binding
            #       which handles destructuring, but the type context needs the
            #       binding names resolved before we enter arm body lowering.
            #       infer_pattern seeds the type context so names like `sp` in
            #       `if let Some(ref sp) = x { ... sp.clone() ... }` resolve.
            self.type_ctx.push_scope()
            if let_data.get("pat") and let_data.get("expr"):
                scrut_ty, _ = infer_expr(let_data["expr"], self.type_ctx)
                infer_pattern(let_data["pat"], scrut_ty, self.type_ctx)

            result_place = self._lower_match(match_data, span)

            self.type_ctx.pop_scope()
            return result_place

        # What: Plain if -- evaluate condition and SwitchInt.
        cond_place = self._lower_expr(data["cond"])

        ty, _ = infer_expr(ast.Expr("If", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)

        then_block = self.body.new_block()
        else_block = self.body.new_block()
        merge_block = self.body.new_block()

        cond_op = Operand.copy(cond_place) if cond_place else Operand.constant(Const.scalar(False, Ty.mk_bool()))
        targets = SwitchTargets(values=[(1, then_block)], otherwise=else_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(cond_op, targets, source_info=span),
        )

        # What: Lower then branch.
        self.current_block = then_block
        then_place = self._lower_expr(data["then"])
        if then_place:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.copy(then_place)),
                    source_info=span,
                ),
            )
        self.body.set_terminator(self.current_block, Terminator.goto(merge_block, source_info=span))

        # What: Lower else branch.
        self.current_block = else_block
        if data.get("else"):
            else_place = self._lower_expr(data["else"])
            if else_place:
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=result),
                        Rvalue.use(Operand.copy(else_place)),
                        source_info=span,
                    ),
                )
        else:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.constant(Const.zero_sized(Ty.mk_unit()))),
                    source_info=span,
                ),
            )
        self.body.set_terminator(self.current_block, Terminator.goto(merge_block, source_info=span))

        self.current_block = merge_block
        return Place(local=result)

    def _lower_while(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower while loop to CFG.
        Why:  `while cond { body }` becomes:
              - header: evaluate cond, SwitchInt: 1 -> body, 0 -> after
              - body: lower body, goto header
              - after: result is unit
        """
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header: evaluate condition.
        self.current_block = header
        cond_place = self._lower_expr(data["cond"])
        cond_op = Operand.copy(cond_place) if cond_place else Operand.constant(Const.scalar(False, Ty.mk_bool()))
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(self.current_block, Terminator.switch_int(cond_op, targets, source_info=span))

        # What: Body.
        self.loop_stack.append((header, after_block))
        self.current_block = body_block
        self._lower_expr(data["body"])
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _lower_for(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower for loop to desugared form.
        Why:  `for pat in iter { body }` desugars to:
              let mut __iter = IntoIterator::into_iter(iter);
              loop {
                  match Iterator::next(&mut __iter) {
                      None => break,
                      Some(pat) => { body }
                  }
              }

              Pass 2.24f: Range expressions (0..N) are special-cased to a direct
              counted loop (counter < hi comparison) instead of calling Iterator::next.
              This is necessary because Iterator::next for Range is a noop stub in
              the bootstrap stdlib, causing all for-in-range loops to exit without
              executing. The counted-loop desugaring matches what rustc MIR does
              for integer ranges.
        """
        # What: Detect Range-based for loops for direct counted lowering.
        # Why:  Pass 2.24f -- Iterator::next is a noop stub for Range during
        #       bootstrap. Without this, `for _ in 0..N { body }` never executes
        #       body, breaking HashMap::grow (which needs to push N Nones).
        iter_expr = data.get("iter")
        if iter_expr is not None and hasattr(iter_expr, "tag") and iter_expr.tag == "Range":
            return self._lower_for_range(data, iter_expr, span)

        # What: Detect .enumerate() on Vec iterators for index+element loops.
        # Why:  Pass 2.24i -- `for (i, x) in vec.iter().enumerate()` or
        #       `for (i, x) in vec.enumerate()` needs to pair a counter with
        #       each element. We detect the .enumerate() call, unwrap to find
        #       the underlying Vec, and emit a counted loop that binds both
        #       the index and element via tuple pattern destructuring.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            enumerate_inner = self._detect_enumerate_source(iter_expr)
            if enumerate_inner is not None:
                vec_source = self._detect_vec_iter_source(enumerate_inner, span)
                if vec_source is not None:
                    return self._lower_for_vec_enumerate(data, vec_source, span)

        # What: Detect Vec-based for loops for direct index-based lowering.
        # Why:  Pass 2.24h -- Iterator::next resolves to a noop stub for
        #       VecIntoIter during bootstrap (trait dispatch not yet wired).
        #       This rewrites `for x in vec` / `for x in &vec` / `for x in vec.iter()`
        #       to a counted index loop using VEC_GET, matching the Range precedent
        #       from Pass 2.24f. Handles: bare Vec locals, &vec refs, .iter() calls,
        #       self.field access (Place::Field), and &self.field (Ref of Field).
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            vec_source = self._detect_vec_iter_source(iter_expr, span)
            if vec_source is not None:
                return self._lower_for_vec(data, vec_source, span)

        # What: Detect HashMap-based for loops for direct bucket-scanning lowering.
        # Why:  Pass 2.24j -- Iterator::next for HashMapIter resolves to a noop stub
        #       during bootstrap. HashMap stores entries in Vec<Option<(K,V)>> buckets.
        #       We detect `for (k,v) in &hashmap` / `for x in hashmap.iter()` and
        #       lower to a counted loop over buckets, matching each against Some/None.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            hashmap_source = self._detect_hashmap_iter_source(iter_expr, span)
            if hashmap_source is not None:
                return self._lower_for_hashmap(data, hashmap_source, span, "kv")

        # What: Detect `for k in m.keys()` / `for v in m.values()` single-projection
        #       iteration and reuse the SAME bucket scan, binding only the (unboxed,
        #       typed) key or value.
        # Why:  keys()/values() otherwise fall through to Iterator::next (noop stub)
        #       -> index-out-of-bounds panic. They are projections of the same kv
        #       extraction the `for (k,v)` scan performs. Mirrors mir/lower.ub.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            kv_proj = self._detect_hashmap_keys_values_source(iter_expr, span)
            if kv_proj is not None:
                kv_src, kv_mode = kv_proj
                return self._lower_for_hashmap(data, kv_src, span, kv_mode)

        # What: R227 -- detect `for b in s.bytes()`, `s.as_bytes()`, or
        #       `s.as_bytes().iter()`/`.into_iter()` and lower a byte-stride counted loop.
        # Why:  Mirrors mir/lower.ub::detect_str_bytes_source (lockstep, canon == stage2).
        #       Placed BEFORE the slice/typed-slice detectors so str.as_bytes() is NOT
        #       mis-caught by _detect_typed_slice_iter (which would emit Vec::len/VEC_GET
        #       on a raw str pointer). The self-compiler bundle uses no such loop, so this
        #       never fires during the canon build; it keeps the .py oracle a faithful
        #       structural mirror of the native lower_for str-byte path.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            str_bytes_source = self._detect_str_bytes_source(iter_expr)
            if str_bytes_source is not None:
                return self._lower_for_str_bytes(data, str_bytes_source, span,
                                                 Ty.mk_uint(UIntTy.U8))

        # What: W -- detect `for c in s.chars()` and lower the SAME byte scan, binding
        #       the element as Ty.mk_char() (ASCII char == byte value).
        # Why:  Mirrors mir/lower.ub (lockstep, canon == stage2). Dormant during the canon
        #       build; keeps the .py oracle a faithful mirror of the native chars path.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            str_chars_source = self._detect_str_chars_source(iter_expr)
            if str_chars_source is not None:
                return self._lower_for_str_bytes(data, str_chars_source, span,
                                                 Ty.mk_char())

        # What: Detect slice-based for loops for direct index lowering with bounds.
        # Why:  Pass 2.24j -- `for x in &vec[start..end]` iterates over a sub-range
        #       of a Vec. We detect Index(vec_expr, Range(lo, hi)) patterns and
        #       lower to a counted loop from lo to hi using VEC_GET, mirroring the
        #       Vec iteration pattern but with explicit start/end bounds.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            slice_info = self._detect_slice_iter_source(iter_expr, span)
            if slice_info is not None:
                return self._lower_for_slice(data, slice_info, span)

        # What: Detect array-based for loops for direct index-based lowering.
        # Why:  Pass 2.24q14c -- `for x in &array` where array is [T; N] falls
        #       through to Iterator::next, which resolves to a tagged-cell noop
        #       stub at link time (SIGSEGV). Fixed-size arrays have a statically
        #       known length, so we emit a counted loop from 0 to N using index
        #       projection, matching the Vec iteration pattern from Pass 2.24h.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            array_info = self._detect_array_iter_source(iter_expr, span)
            if array_info is not None:
                array_expr, array_len = array_info
                return self._lower_for_array(data, array_expr, array_len, span)

        # What: Detect typed-slice for loops for direct index-based lowering.
        # Why:  Pass 2.24q68 -- `for x in slice_param` where the param is &[T]
        #       falls through to Iterator::next (noop stub), producing Infer-typed
        #       loop variables that break downstream field resolution. When the iter
        #       expression resolves to &[T] or [T] (Ref-of-Slice or bare Slice),
        #       we can lower as a Vec-style counted loop using Vec::len + VEC_GET.
        #       The element type T is extracted from the Slice type tag.
        if iter_expr is not None and hasattr(iter_expr, "tag"):
            slice_elem_ty = self._detect_typed_slice_iter(iter_expr, span)
            if slice_elem_ty is not None:
                return self._lower_for_typed_slice(data, iter_expr, slice_elem_ty, span)

        # What: Lower the iterator expression.
        iter_place = self._lower_expr(data["iter"])

        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header: call next().
        self.current_block = header
        next_result = self.body.new_temp(Ty.mk_path("Option"), span)

        cont_after_next = self.body.new_block()
        iter_op = Operand.copy(iter_place) if iter_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Iterator::next")),
                args=[iter_op],
                destination=Place(local=next_result),
                target=cont_after_next,
                source_info=span,
            ),
        )

        # What: SwitchInt on Option discriminant: Some(0) -> body, None(1) -> after.
        self.current_block = cont_after_next
        discr_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=discr_tmp),
                Rvalue.discriminant(Place(local=next_result)),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(0, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=discr_tmp)), targets, source_info=span),
        )

        # What: Body: bind pattern, lower body.
        self.loop_stack.append((header, after_block))
        self.current_block = body_block
        # What: Bind the pattern variable from the Some variant.
        if data.get("pat"):
            self._lower_pattern_binding(data["pat"], next_result, span)
        self._lower_expr(data["body"])
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _lower_for_range(self, data: dict, range_expr: ast.Expr,
                         span: Optional[Span]) -> Place:
        """
        What: Lower `for pat in lo..hi { body }` to a direct counted loop.
        Why:  Pass 2.24f -- Iterator::next is a noop stub for Range types during
              bootstrap. This desugars range-based for loops into:
                  let mut __i = lo;
                  while __i < hi {
                      let pat = __i;
                      body;
                      __i += 1;
                  }
              This produces correct counted loops without requiring a compiled
              Range::Iterator::next implementation.
        """
        range_data = range_expr.data

        # What: Lower lo and hi bound expressions.
        lo_place = self._lower_expr(range_data["lo"]) if range_data.get("lo") else None
        hi_place = self._lower_expr(range_data["hi"]) if range_data.get("hi") else None

        # What: Create counter local initialized to lo.
        counter_ty = Ty.mk_int(IntTy.I64)
        counter = self.body.new_temp(counter_ty, span)

        # What: Initialize counter = lo (or 0 if lo is absent).
        if lo_place is not None:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=counter),
                    Rvalue.use(Operand.copy(lo_place)),
                    source_info=span,
                ),
            )
        else:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=counter),
                    Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                    source_info=span,
                ),
            )

        # What: Create hi_local to hold the upper bound.
        hi_local = self.body.new_temp(counter_ty, span)
        if hi_place is not None:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=hi_local),
                    Rvalue.use(Operand.copy(hi_place)),
                    source_info=span,
                ),
            )
        else:
            # What: Absent hi = infinite loop (unusual, but handle gracefully).
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=hi_local),
                    Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                    source_info=span,
                ),
            )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < hi.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=hi_local))),
                source_info=span,
            ),
        )
        # What: Branch: if counter < hi → body; else → after.
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create latch block for counter increment.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to latch (which increments
        #       counter then gotos header), NOT directly to header.
        latch_block = self.body.new_block()

        # What: Body block: bind pattern variable (if any), execute body, increment counter.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Bind the loop pattern variable to the current counter value.
        # Why:  `for i in 0..N` needs `i` available in the body.
        if data.get("pat"):
            self._lower_pattern_binding_from_place(data["pat"], counter, span)

        # What: Execute the loop body.
        self._lower_expr(data["body"])

        # What: Fall through from body to latch block.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch block: increment counter, then goto header.
        # Why:  Pass 2.24q47 -- continue jumps here, ensuring counter always advances.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Loop back to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _detect_vec_iter_source(self, iter_expr: ast.Expr,
                                span: Optional[Span]) -> Optional[ast.Expr]:
        """
        What: Detect if an iter expression yields Vec elements and return the Vec source.
        Why:  Pass 2.24h -- Iterator::next dispatch doesn't resolve to VecIntoIter::next
              during bootstrap. We detect Vec iteration patterns and rewrite them to
              index-based loops. Returns the underlying Vec-typed expression (unwrapping
              &, .iter(), etc.) or None if not a Vec iteration.

        Handled patterns:
            - `for x in vec` (bare local/path of type Vec<T>)
            - `for x in &vec` (Ref of Vec<T>)
            - `for x in vec.iter()` (MethodCall .iter() on Vec<T>)
            - `for x in &self.field` (Ref of Field access on Vec<T>)
            - `for x in self.field` (bare Field access of type Vec<T>)

        Deferred patterns (Pass 2.24i+):
            - `for x in hashmap.keys()` / `.values()` / `.iter()`
            - `for x in option` / `for x in result`
            - `for x in slice_expr`
        """
        # What: Unwrap .iter() / .iter_mut() calls to get underlying receiver.
        # Why:  `.iter()` on a Vec returns an iterator, but the underlying data
        #       is still the Vec. We detect this and operate on the receiver instead.
        inner_expr = iter_expr
        if iter_expr.tag == "MethodCall":
            method = iter_expr.data.get("method", "") if isinstance(iter_expr.data, dict) else ""
            if method in ("iter", "iter_mut", "into_iter"):
                inner_expr = iter_expr.data.get("receiver", iter_expr)
            else:
                return None  # What: Other method calls are not Vec iteration.

        # What: Unwrap reference (&vec or &self.field).
        # Why:  `for x in &vec` borrows the Vec; the underlying type is still Vec<T>.
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
            else:
                return None

        # What: Check if the inner expression's type resolves to Vec.
        # Why:  Only Vec types get the index-loop optimization. Other collections
        #       (HashMap, BTreeMap) would need different iteration mechanics.
        try:
            inferred_ty, _ = infer_expr(inner_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
        except Exception:
            resolved_ty = None

        if resolved_ty is not None:
            # What: Strip Ref wrapper from resolved type (e.g., &Vec<T> -> Vec<T>).
            check_ty = resolved_ty
            if check_ty.tag == "Ref" and check_ty.data:
                _, check_ty, _ = check_ty.data

            # What: Check if the type is Vec (Path("Vec", ...)).
            if check_ty.tag == "Path":
                type_name = ""
                if isinstance(check_ty.data, str):
                    type_name = check_ty.data
                elif isinstance(check_ty.data, tuple) and len(check_ty.data) >= 1:
                    type_name = check_ty.data[0] if isinstance(check_ty.data[0], str) else ""
                if type_name == "Vec":
                    return inner_expr

        # What: Structural fallback for field access on parameters/locals.
        # Why:  Pass 2.24q31 -- after infer_fn pops its scope, parameter bindings
        #       are lost from type_ctx. infer_expr on `param.field` returns a fresh
        #       inference variable (not Vec), causing the above check to miss.
        #       This fallback structurally detects `local.field` patterns by looking
        #       up the local's type from self.body.locals (which persists) and
        #       resolving the struct's field type via struct_fields registry.
        #       Handles both `&self.field` and `&param.field` where param is a struct
        #       or &struct with a Vec-typed field.
        if inner_expr.tag == "Field":
            field_data = inner_expr.data
            if isinstance(field_data, dict):
                recv_expr = field_data.get("expr")
                field_name = field_data.get("name", "")
                if recv_expr and recv_expr.tag == "Path":
                    # What: Extract the receiver variable name from the path.
                    path_data = recv_expr.data
                    recv_name = None
                    if hasattr(path_data, "segments") and path_data.segments:
                        recv_name = path_data.segments[0].ident
                    elif isinstance(path_data, str):
                        recv_name = path_data

                    if recv_name and recv_name in self.name_to_local:
                        local_id = self.name_to_local[recv_name]
                        if local_id < len(self.body.locals):
                            local_ty = self.body.locals[local_id].ty
                            # What: Unwrap Ref (e.g., &MicroopCrate -> MicroopCrate).
                            struct_ty = self.type_ctx.resolve(local_ty)
                            if struct_ty.tag == "Ref" and struct_ty.data:
                                _, struct_ty, _ = struct_ty.data
                                struct_ty = self.type_ctx.resolve(struct_ty)
                            # What: Look up struct field type in the registry.
                            if struct_ty.tag == "Path" and struct_ty.data:
                                struct_name = ""
                                if isinstance(struct_ty.data, str):
                                    struct_name = struct_ty.data
                                elif isinstance(struct_ty.data, tuple) and len(struct_ty.data) >= 1:
                                    struct_name = struct_ty.data[0] if isinstance(struct_ty.data[0], str) else ""
                                # What: Also check "Self" alias for impl methods.
                                for lookup_name in (struct_name, "Self") if struct_name else ("Self",):
                                    if lookup_name in self.type_ctx.struct_fields:
                                        for fname, fty in self.type_ctx.struct_fields[lookup_name]:
                                            if fname == field_name:
                                                fty_resolved = self.type_ctx.resolve(fty)
                                                # What: Strip Ref from field type.
                                                if fty_resolved.tag == "Ref" and fty_resolved.data:
                                                    _, fty_resolved, _ = fty_resolved.data
                                                # What: Check if field is Vec.
                                                if fty_resolved.tag == "Path":
                                                    ft_name = ""
                                                    if isinstance(fty_resolved.data, str):
                                                        ft_name = fty_resolved.data
                                                    elif isinstance(fty_resolved.data, tuple) and len(fty_resolved.data) >= 1:
                                                        ft_name = fty_resolved.data[0] if isinstance(fty_resolved.data[0], str) else ""
                                                    if ft_name == "Vec":
                                                        return inner_expr
                                        break  # What: Found the struct, stop looking.

        return None

    def _detect_hashmap_iter_source(self, iter_expr: ast.Expr,
                                    span: Optional[Span]) -> Optional[ast.Expr]:
        """
        What: Detect if an iter expression yields HashMap entries and return the source.
        Why:  Pass 2.24j -- Iterator::next dispatch doesn't resolve to HashMapIter::next
              during bootstrap. We detect HashMap iteration patterns and rewrite them to
              bucket-scanning loops. Returns the underlying HashMap-typed expression
              (unwrapping &, .iter(), etc.) or None if not a HashMap iteration.

        Handled patterns:
            - `for x in &hashmap` (Ref of HashMap<K,V>)
            - `for x in hashmap.iter()` (MethodCall .iter() on HashMap<K,V>)
            - `for x in &self.field` where field is HashMap<K,V>
            - `for x in hashmap` (bare local of HashMap<K,V>)

        Deferred patterns:
            - `for k in hashmap.keys()`
            - `for v in hashmap.values()`
        """
        # What: Unwrap .iter() / .into_iter() calls to get underlying receiver.
        # Why:  `.iter()` on a HashMap returns an iterator; we operate on the receiver.
        inner_expr = iter_expr
        if iter_expr.tag == "MethodCall":
            method = iter_expr.data.get("method", "") if isinstance(iter_expr.data, dict) else ""
            if method in ("iter", "into_iter"):
                inner_expr = iter_expr.data.get("receiver", iter_expr)
            elif method in ("keys", "values"):
                # What: keys()/values() handled by _detect_hashmap_keys_values_source.
                return None
            else:
                return None  # What: Other method calls are not HashMap iteration.

        # What: Unwrap reference (&hashmap or &self.field).
        # Why:  `for x in &hashmap` borrows; the underlying type is still HashMap<K,V>.
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
            else:
                return None

        # What: Check if the inner expression's type resolves to HashMap.
        # Why:  Only HashMap types get the bucket-scan optimization.
        try:
            inferred_ty, _ = infer_expr(inner_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
        except Exception:
            return None  # What: Type inference failure -- fall through to generic path.

        # What: Strip Ref wrapper from resolved type.
        check_ty = resolved_ty
        if check_ty.tag == "Ref" and check_ty.data:
            _, check_ty, _ = check_ty.data

        # What: Check if the type is HashMap (Path("HashMap", ...)).
        if check_ty.tag == "Path":
            type_name = ""
            if isinstance(check_ty.data, str):
                type_name = check_ty.data
            elif isinstance(check_ty.data, tuple) and len(check_ty.data) >= 1:
                type_name = check_ty.data[0] if isinstance(check_ty.data[0], str) else ""
            if type_name == "HashMap":
                return inner_expr

        return None

    def _detect_hashmap_keys_values_source(self, iter_expr: ast.Expr,
                                           span: Optional[Span]) -> Optional[Tuple[ast.Expr, str]]:
        """
        What: Detect `for k in m.keys()` / `for v in m.values()` and return
              (hashmap_expr, "keys"|"values") so lower_for can reuse the bucket
              scan binding only the key or only the value.
        Why:  keys()/values() otherwise reach Iterator::next (noop stub) and panic
              (index out of bounds). The receiver must resolve to a HashMap.
              Mirrors mir/lower.ub::detect_hashmap_keys_values_source (lockstep).
        """
        if iter_expr.tag != "MethodCall":
            return None
        data = iter_expr.data if isinstance(iter_expr.data, dict) else {}
        method = data.get("method", "")
        if method not in ("keys", "values"):
            return None
        receiver = data.get("receiver")
        if receiver is None:
            return None
        # What: The receiver must resolve to a HashMap type.
        inner_expr = receiver
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
        try:
            inferred_ty, _ = infer_expr(inner_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
        except Exception:
            return None
        check_ty = resolved_ty
        if check_ty.tag == "Ref" and check_ty.data:
            _, check_ty, _ = check_ty.data
        if check_ty.tag == "Path":
            type_name = ""
            if isinstance(check_ty.data, str):
                type_name = check_ty.data
            elif isinstance(check_ty.data, tuple) and len(check_ty.data) >= 1:
                type_name = check_ty.data[0] if isinstance(check_ty.data[0], str) else ""
            if type_name == "HashMap":
                return (inner_expr, method)
        return None

    def _detect_slice_iter_source(self, iter_expr: ast.Expr,
                                  span: Optional[Span]) -> Optional[Tuple[ast.Expr, ast.Expr, ast.Expr]]:
        """
        What: Detect `for x in &vec[start..end]` slice iteration and return components.
        Why:  Pass 2.24j -- slice iteration is syntactically an Index expression with
              a Range as the index. We detect this pattern and return
              (vec_expr, start_expr, end_expr) for the lowerer to produce a counted
              loop from start to end.

        Handled patterns:
            - `for x in &vec[start..end]` (Ref of Index with Range)
            - `for x in vec[start..end]` (bare Index with Range)
            - `for x in &self.tokens[start..end]` (Ref of Field-Index with Range)

        Returns: (vec_expr, lo_expr, hi_expr) tuple or None.
        """
        # What: Unwrap reference wrapper if present.
        inner_expr = iter_expr
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
            else:
                return None

        # What: Check for Index(vec_expr, Range(lo, hi)) pattern.
        if inner_expr.tag != "Index":
            return None

        index_data = inner_expr.data
        if not isinstance(index_data, dict):
            return None

        vec_expr = index_data.get("expr")
        index_expr = index_data.get("index")
        if vec_expr is None or index_expr is None:
            return None

        # What: The index must be a Range expression (start..end).
        if not hasattr(index_expr, "tag") or index_expr.tag != "Range":
            return None

        range_data = index_expr.data
        if not isinstance(range_data, dict):
            return None

        lo_expr = range_data.get("lo")
        hi_expr = range_data.get("hi")

        # What: Both bounds must be present for slice iteration.
        # Why:  Open-ended slices (vec[start..] or vec[..end]) are less common and
        #       more complex to handle correctly; defer to future passes.
        if lo_expr is None or hi_expr is None:
            return None

        # What: Verify the base expression is a Vec (for VEC_GET access).
        # Why:  Only Vec supports the Index projection that codegen knows how to emit.
        try:
            inferred_ty, _ = infer_expr(vec_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
            check_ty = resolved_ty
            if check_ty.tag == "Ref" and check_ty.data:
                _, check_ty, _ = check_ty.data
            if check_ty.tag == "Path":
                type_name = ""
                if isinstance(check_ty.data, str):
                    type_name = check_ty.data
                elif isinstance(check_ty.data, tuple) and len(check_ty.data) >= 1:
                    type_name = check_ty.data[0] if isinstance(check_ty.data[0], str) else ""
                if type_name == "Vec":
                    return (vec_expr, lo_expr, hi_expr)
        except Exception:
            pass  # What: Type inference failure -- cannot confirm Vec; fall through.

        return None

    def _detect_array_iter_source(self, iter_expr: ast.Expr,
                                  span: Optional[Span]) -> Optional[Tuple[ast.Expr, int]]:
        """
        What: Detect if an iter expression iterates over a fixed-size array [T; N]
              and return (array_expr, N).
        Why:  Pass 2.24q14c -- `for x in &array` where array has type [T; N] was
              falling through to Iterator::next, which resolves to a tagged-cell
              noop stub at link time (causing SIGSEGV). Arrays have statically-known
              length, so we can emit a counted loop from 0 to N.

        Handled patterns:
            - `for x in &array` (Ref of array-typed local)
            - `for x in array` (bare array-typed local — into_iter semantics)
            - `for x in &self.field` where field is [T; N]

        Returns: (array_expr, count) or None.
        """
        # What: Unwrap .iter() call if present.
        inner_expr = iter_expr
        if iter_expr.tag == "MethodCall":
            method = iter_expr.data.get("method", "") if isinstance(iter_expr.data, dict) else ""
            if method in ("iter", "iter_mut", "into_iter"):
                inner_expr = iter_expr.data.get("receiver", iter_expr)
            else:
                return None

        # What: Unwrap reference wrapper (&array -> array).
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
            else:
                return None

        # What: Infer the type of the inner expression.
        # Why:  We need to confirm it's an Array type and extract the count.
        try:
            inferred_ty, _ = infer_expr(inner_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
        except Exception:
            return None

        # What: Strip Ref wrapper from resolved type.
        check_ty = resolved_ty
        if check_ty.tag == "Ref" and check_ty.data:
            _, check_ty, _ = check_ty.data

        # What: Check if the type is Array ([T; N]).
        # Why:  Array type is Ty("Array", (element_ty, count)).
        if check_ty.tag == "Array" and isinstance(check_ty.data, tuple) and len(check_ty.data) == 2:
            _elem_ty, count = check_ty.data
            if isinstance(count, int) and count > 0:
                return (inner_expr, count)

        return None

    def _detect_str_bytes_source(self, iter_expr) -> Optional[ast.Expr]:
        """
        What: R227 -- detect `for b in s.bytes()`, `s.as_bytes()`, or
              `s.as_bytes().iter()`/`.into_iter()`, returning the str/String receiver expr
              (or None). Peels an optional trailing .iter()/.into_iter() and accepts either
              the `.bytes()` or `.as_bytes()` byte source on a stringy receiver.
        Why:  Mirrors mir/lower.ub::detect_str_bytes_source (lockstep, canon == stage2).
              The .iter()/.into_iter() forms yield &u8 (body derefs *b) and the .bytes()
              form yields u8; both route to _lower_for_str_bytes, whose u8-value binding +
              no-op deref make *b and b read the byte identically.
        """
        if iter_expr is None or getattr(iter_expr, "tag", None) != "MethodCall":
            return None
        md = iter_expr.data
        if not isinstance(md, dict):
            return None
        method = md.get("method", "")
        margs = md.get("args") or []
        # Peel a trailing .iter()/.into_iter() and recurse on the receiver.
        if method in ("iter", "into_iter") and len(margs) == 0:
            return self._detect_str_bytes_source(md.get("receiver"))
        # Accept `<str>.as_bytes()` alongside `<str>.bytes()`.
        if method in ("bytes", "as_bytes") and len(margs) == 0:
            recv = md.get("receiver")
            if recv is not None and self._operand_is_stringy(recv):
                return recv
        return None

    def _detect_str_chars_source(self, iter_expr) -> Optional[ast.Expr]:
        """
        What: W -- detect `for c in s.chars()`, returning the str/String receiver expr
              (or None).
        Why:  Mirrors mir/lower.ub::detect_str_chars_source (lockstep, canon == stage2).
              Routes to _lower_for_str_bytes with Ty.mk_char() (ASCII char == byte value).
              Dormant during the canon build (the bundle uses no chars() for-loop); keeps
              the .py oracle a faithful structural mirror of the native path.
        """
        if iter_expr is None or getattr(iter_expr, "tag", None) != "MethodCall":
            return None
        md = iter_expr.data
        if not isinstance(md, dict):
            return None
        method = md.get("method", "")
        margs = md.get("args") or []
        if method == "chars" and len(margs) == 0:
            recv = md.get("receiver")
            if recv is not None and self._operand_is_stringy(recv):
                return recv
        return None

    def _lower_for_str_bytes(self, data: dict, str_expr: ast.Expr,
                             span: Optional[Span], elem_ty: Optional[Ty] = None) -> Place:
        """
        What: Lower `for b in s.bytes()` / `s.as_bytes()` / `s.as_bytes().iter()` OR
              `for c in s.chars()` (W) to a counted loop 0..len reading each byte via the
              str-pointer idiom (str+4+i, __ubeloer_load_byte). The element is bound typed
              `elem_ty` -- u8 for the byte sources, Ty.mk_char() for .chars() (ASCII char
              == byte value).
        Why:  Mirrors mir/lower.ub::lower_for_str_bytes (lockstep, canon == stage2). len =
              low byte of the u32 length prefix at str+0 (the from_str_radix path; strings
              short). The receiver is lowered ONCE into a fresh usize temp before the byte
              reads (the proven from_str_radix idiom). Binds the element to the VALUE; the
              body's `*b` (from the &u8-yielding .iter()/as_bytes forms) resolves to a no-op
              deref on a non-ref local, so `*b` and `b` both read the byte.
        """
        usize_ty = Ty.mk_uint(UIntTy.USIZE)
        i64_ty = Ty.mk_int(IntTy.I64)
        u8_ty = elem_ty if elem_ty is not None else Ty.mk_uint(UIntTy.U8)

        # Lower the str receiver ONCE and copy it into a fresh usize temp.
        sp = self._lower_expr(str_expr)
        str_local = self.body.new_temp(usize_ty, span)
        s_op = Operand.copy(sp) if sp else Operand.constant(Const.scalar(0, usize_ty))
        self.body.push_stmt(
            self.current_block,
            Statement.assign(Place(local=str_local), Rvalue.use(s_op), source_info=span),
        )

        # len = low byte of the u32 length prefix at str+0, via __ubeloer_load_byte.
        len_local = self.body.new_temp(i64_ty, span)
        len_cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("__ubeloer_load_byte")),
                args=[Operand.copy(Place(local=str_local))],
                destination=Place(local=len_local),
                target=len_cont,
                source_info=span,
            ),
        )
        self.current_block = len_cont

        # data_start = str_ptr + 4 (skip the u32 len prefix).
        data_start = self.body.new_temp(usize_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=data_start),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=str_local)),
                                 Operand.constant(Const.scalar(4, usize_ty))),
                source_info=span,
            ),
        )

        # counter i = 0.
        counter = self.body.new_temp(i64_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(Place(local=counter),
                             Rvalue.use(Operand.constant(Const.scalar(0, i64_ty))),
                             source_info=span),
        )

        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # header: i < len ?
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        latch_block = self.body.new_block()

        # body: addr = data_start + i; b = load_byte(addr); bind b (typed u8); body.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block
        addr_local = self.body.new_temp(usize_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=addr_local),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=data_start)),
                                 Operand.copy(Place(local=counter))),
                source_info=span,
            ),
        )
        b_local = self.body.new_temp(u8_ty, span)
        byte_cont = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("__ubeloer_load_byte")),
                args=[Operand.copy(Place(local=addr_local))],
                destination=Place(local=b_local),
                target=byte_cont,
                source_info=span,
            ),
        )
        self.current_block = byte_cont
        if data.get("pat"):
            self._lower_pattern_binding_from_place_typed(data["pat"], b_local, u8_ty, span)
        self._lower_expr(data["body"])
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # latch: i += 1; goto header.
        self.current_block = latch_block
        one_const = self.body.new_temp(i64_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(Place(local=one_const),
                             Rvalue.use(Operand.constant(Const.scalar(1, i64_ty))),
                             source_info=span),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _detect_typed_slice_iter(self, iter_expr: ast.Expr,
                                 span: Optional[Span]) -> Optional[Ty]:
        """
        What: Detect if an iter expression resolves to &[T] or [T] (typed slice)
              and return the element type T.
        Why:  Pass 2.24q68 -- `for x in slice_param` where slice_param: &[T] falls
              through to Iterator::next (noop stub), producing Infer-typed loop
              variables. When the iter type resolves to a Slice, we can extract T
              and emit a counted loop with correct element types. This complements
              _detect_slice_iter_source (which handles &vec[lo..hi] Range patterns)
              by handling bare typed-slice parameters and variables.

        Handled patterns:
            - `for x in param` where param: &[T]
            - `for x in slice_var` where slice_var: [T]
            - `for x in param.iter()` where param: &[T]

        Returns: element type T, or None if not a typed slice.
        """
        inner_expr = iter_expr
        # What: Unwrap .iter() call if present.
        if iter_expr.tag == "MethodCall":
            method_data = iter_expr.data
            if isinstance(method_data, dict):
                method = method_data.get("method", "")
                if method in ("iter", "iter_mut", "into_iter"):
                    inner_expr = method_data.get("receiver", iter_expr)
                else:
                    return None

        # What: Unwrap &expr wrapper.
        if inner_expr.tag == "Ref":
            ref_data = inner_expr.data
            if isinstance(ref_data, dict):
                inner_expr = ref_data.get("expr", inner_expr)
            else:
                return None

        try:
            inferred_ty, _ = infer_expr(inner_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
        except Exception:
            return None

        # What: Strip Ref wrapper from resolved type.
        check_ty = resolved_ty
        if check_ty.tag == "Ref" and check_ty.data:
            _, check_ty, _ = check_ty.data
            check_ty = self.type_ctx.resolve(check_ty)

        # What: Check if the type is Slice([T]).
        if check_ty.tag == "Slice" and check_ty.data is not None:
            return self.type_ctx.resolve(check_ty.data)

        return None

    def _lower_for_typed_slice(self, data: dict, iter_expr: ast.Expr,
                               elem_ty: Ty, span: Optional[Span]) -> Place:
        """
        What: Lower `for pat in slice_param { body }` to a counted index loop
              where slice_param is &[T] with known element type T.
        Why:  Pass 2.24q68 -- slice parameters (&[Elf64Phdr]) fall through to the
              generic Iterator::next path which produces Infer-typed loop variables.
              This desugars to the same pattern as _lower_for_vec:
                  let __slice = slice_param;
                  let __len = Vec::len(&__slice);  // VEC_LEN works on slices too
                  let mut __i: i64 = 0;
                  while __i < __len {
                      let pat = __slice[__i];  // VEC_GET at codegen
                      body;
                      __i += 1;
                  }
              The key difference from the generic path: we use the resolved element
              type T (from _detect_typed_slice_iter) instead of Infer, so downstream
              field accesses on the loop variable resolve correctly.
        """
        # What: Lower the slice expression.
        slice_place = self._lower_expr(iter_expr)

        counter_ty = Ty.mk_int(IntTy.I64)

        # What: Get length via Vec::len (which works for slices at the codegen level).
        len_local = self.body.new_temp(counter_ty, span)
        len_cont = self.body.new_block()
        slice_op = Operand.copy(slice_place) if slice_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::len")),
                args=[slice_op],
                destination=Place(local=len_local),
                target=len_cont,
                source_info=span,
            ),
        )
        self.current_block = len_cont

        # What: Create counter initialized to 0.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header: compare counter < len.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Latch block for counter increment.
        latch_block = self.body.new_block()

        # What: Body: index into slice, bind pattern, execute body.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Access slice[counter] via Index projection (VEC_GET at codegen).
        elem_local = self.body.new_temp(elem_ty, span)
        slice_indexed = Place(
            local=slice_place.local if slice_place else 0,
            projection=list(slice_place.projection if slice_place and slice_place.projection else [])
            + [PlaceElem.index(counter)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(slice_indexed)),
                source_info=span,
            ),
        )

        # What: Bind loop pattern to element value with correct type.
        if data.get("pat"):
            self._lower_pattern_binding_from_place_typed(data["pat"], elem_local, elem_ty, span)

        # What: Execute loop body.
        self._lower_expr(data["body"])

        # What: Fall through to latch.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch: increment counter, goto header.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Back-edge to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        self.loop_stack.pop()
        self.current_block = after_block

        return Place(local=self.body.new_temp(Ty.mk_unit(), span))

    def _detect_enumerate_source(self, iter_expr: ast.Expr) -> Optional[ast.Expr]:
        """
        What: Detect if iter_expr is a `.enumerate()` call and return the receiver.
        Why:  Pass 2.24i -- `.enumerate()` wraps an iterator with an index counter.
              We detect this pattern and unwrap to get the underlying iterator
              expression so it can be further classified (Vec, Range, etc.).

        Handled patterns:
            - `vec.enumerate()` -- direct enumerate on a collection
            - `vec.iter().enumerate()` -- enumerate on .iter() chain
            - `(&vec).enumerate()` -- enumerate on borrowed ref

        Returns the receiver expression (pre-enumerate) or None if not .enumerate().
        """
        if iter_expr.tag != "MethodCall":
            return None
        method_data = iter_expr.data
        if not isinstance(method_data, dict):
            return None
        method = method_data.get("method", "")
        if method != "enumerate":
            return None
        # What: Return the receiver -- the expression before .enumerate().
        return method_data.get("receiver")

    def _lower_for_vec_enumerate(self, data: dict, vec_expr: ast.Expr,
                                 span: Optional[Span]) -> Place:
        """
        What: Lower `for (i, elem) in vec.iter().enumerate() { body }` to a
              counted index loop with tuple pattern binding.
        Why:  Pass 2.24i -- .enumerate() produces (usize, T) tuples pairing
              each element with its index. We desugar to:
                  let __vec = <vec_expr>;
                  let __len = Vec::len(&__vec);
                  let mut __i: i64 = 0;
                  while __i < __len {
                      let __elem = __vec[__i];
                      // Bind tuple pattern (i, elem) against (__i, __elem)
                      body;
                      __i += 1;
                  }
              The tuple pattern (i, elem) is destructured using
              _lower_pattern_binding_from_place_typed with a synthesized tuple
              local holding (counter_value, element_value).
        """
        # What: Lower the Vec expression to get the vec local.
        vec_place = self._lower_expr(vec_expr)

        # What: Call Vec::len to get the length into a local.
        counter_ty = Ty.mk_int(IntTy.I64)
        len_local = self.body.new_temp(counter_ty, span)

        len_cont = self.body.new_block()
        vec_op = Operand.copy(vec_place) if vec_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::len")),
                args=[vec_op],
                destination=Place(local=len_local),
                target=len_cont,
                source_info=span,
            ),
        )
        self.current_block = len_cont

        # What: Create counter local initialized to 0.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < len.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        # What: Branch: if counter < len -> body; else -> after.
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create latch block for counter increment.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to latch (which increments
        #       counter then gotos header), NOT directly to header. Without this, continue
        #       skips the increment → infinite loop.
        latch_block = self.body.new_block()

        # What: Body block: create (index, element) tuple and bind pattern.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Access vec[counter] to get the element.
        elem_ty = self._resolve_vec_elem_type(vec_expr, span)
        elem_local = self.body.new_temp(elem_ty, span)
        # What: Choose the index stride via the shared byte-vs-word helper: the
        #       byte-packed registry OR the DECLARED element type (of a &Vec<u8> param
        #       or a struct field) being Vec<u8> drives stride 1 (VEC_GET_BYTE). Covers
        #       byte-packed vecs reaching enumerate through a &Vec<u8> param / struct
        #       field (NOT in _bytepacked_vec_locals). Everything else stays word-stride
        #       8, so canon == stage2. Mirrors lower.ub's lower_for_vec_enumerate ->
        #       vec_iter_stride.
        iter_local = vec_place.local if vec_place else 0
        iter_stride = self._vec_iter_stride(vec_expr, iter_local)
        vec_indexed = Place(
            local=vec_place.local if vec_place else 0,
            projection=list(vec_place.projection if vec_place and vec_place.projection else [])
            # Stage 2 elision (TRUSTED): enumerate header `counter < len` dominates
            #   this vec[counter] read -> provably in-bounds -> MOM elides the check.
            + [PlaceElem.index(counter, iter_stride, trusted=True)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(vec_indexed)),
                source_info=span,
            ),
        )

        # What: Directly bind pattern names to counter and elem_local, bypassing
        #       intermediate tuple creation + destructure.
        # Why:  Pass 2.24q45 -- the intermediate tuple caused regalloc liveness
        #       collision: tuple_local + field projections + named copies all compete
        #       for stack slots. Linear-scan assigned idx and elem to the same slot,
        #       so elem write clobbered idx -> SIGSEGV in ElfWriter::build.
        #       Fix: map pattern bindings directly to the already-existing counter
        #       and elem_local locals (no tuple aggregate, no field projections).
        if data.get("pat"):
            pat = data["pat"]
            if pat.tag == "Tuple":
                inner_pats = pat.data if isinstance(pat.data, list) else []
                # What: Bind first sub-pattern (index) directly to counter local.
                if len(inner_pats) >= 1 and inner_pats[0].tag == "Ident":
                    idx_pat_data = inner_pats[0].data
                    idx_name = idx_pat_data["name"] if isinstance(idx_pat_data, dict) else str(idx_pat_data)
                    if idx_name != "_":
                        self.name_to_local[idx_name] = counter
                        self.type_ctx.bind(idx_name, counter_ty)  # q104
                # What: Bind second sub-pattern (element) directly to elem_local.
                if len(inner_pats) >= 2 and inner_pats[1].tag == "Ident":
                    elem_pat_data = inner_pats[1].data
                    elem_name = elem_pat_data["name"] if isinstance(elem_pat_data, dict) else str(elem_pat_data)
                    if elem_name != "_":
                        self.name_to_local[elem_name] = elem_local
                        self.type_ctx.bind(elem_name, elem_ty)  # q104
                # What: Handle non-Ident sub-patterns (nested destructure) via fallback.
                # Why:  Rare case; if sub-pattern is complex, fall back to old path
                #       using the already-computed locals as source.
                if len(inner_pats) >= 1 and inner_pats[0].tag != "Ident" and inner_pats[0].tag != "Wildcard":
                    self._lower_pattern_binding_from_place_typed(inner_pats[0], counter, counter_ty, span)
                if len(inner_pats) >= 2 and inner_pats[1].tag != "Ident" and inner_pats[1].tag != "Wildcard":
                    self._lower_pattern_binding_from_place_typed(inner_pats[1], elem_local, elem_ty, span)
            elif pat.tag == "Ident":
                # What: Single ident pattern -- bind to the tuple-like pair? Unlikely
                #       for enumerate but handle gracefully: bind to counter.
                pat_data = pat.data
                name = pat_data["name"] if isinstance(pat_data, dict) else str(pat_data)
                if name != "_":
                    self.name_to_local[name] = counter
                    self.type_ctx.bind(name, counter_ty)  # q104
            # Wildcard or other patterns: no binding needed.

        # What: Execute the loop body.
        self._lower_expr(data["body"])

        # What: Fall through from body to latch block.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch block: increment counter, then goto header.
        # Why:  Pass 2.24q47 -- continue jumps here, ensuring counter always advances.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Loop back to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _lower_for_vec(self, data: dict, vec_expr: ast.Expr,
                       span: Optional[Span]) -> Place:
        """
        What: Lower `for pat in <vec-expression> { body }` to a direct index loop.
        Why:  Pass 2.24h -- Iterator::next for VecIntoIter resolves to a noop stub
              during bootstrap (trait method dispatch not yet wired to concrete impls).
              This desugars Vec-based for loops into:
                  let __vec = <vec_expr>;
                  let __len = Vec::len(&__vec);
                  let mut __i: i64 = 0;
                  while __i < __len {
                      let pat = __vec[__i];  // Index projection (VEC_GET)
                      body;
                      __i += 1;
                  }
              This produces correct iteration without requiring a compiled
              VecIntoIter::next implementation. Mirrors _lower_for_range structure.
        """
        # What: Lower the Vec expression to get the vec local.
        vec_place = self._lower_expr(vec_expr)

        # What: Call Vec::len to get the length into a local.
        # Why:  The len is evaluated once before the loop (loop-invariant).
        counter_ty = Ty.mk_int(IntTy.I64)
        len_local = self.body.new_temp(counter_ty, span)

        len_cont = self.body.new_block()
        vec_op = Operand.copy(vec_place) if vec_place else Operand.constant(Const.scalar(0, Ty.mk_unit()))
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated("Vec::len")),
                args=[vec_op],
                destination=Place(local=len_local),
                target=len_cont,
                source_info=span,
            ),
        )
        self.current_block = len_cont

        # What: Create counter local initialized to 0.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < len.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        # What: Branch: if counter < len -> body; else -> after.
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create latch block for counter increment.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to latch (which increments
        #       counter then gotos header), NOT directly to header.
        latch_block = self.body.new_block()

        # What: Body block: bind pattern variable from vec[counter], execute body, increment.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Access vec[counter] using Index projection (emits VEC_GET at codegen).
        # Why:  PlaceElem.index(counter) produces the Index projection that codegen
        #       translates to the VEC_GET opcode. The element type is inferred as the
        #       Vec's generic parameter T (or i64 fallback for unresolved generics).
        elem_ty = self._resolve_vec_elem_type(vec_expr, span)
        elem_local = self.body.new_temp(elem_ty, span)
        # What: Choose the index stride via the shared byte-vs-word helper: the
        #       byte-packed registry OR the DECLARED element type (of a &Vec<u8> param
        #       or a struct field) being Vec<u8> drives stride 1 (VEC_GET_BYTE). Covers
        #       byte-packed vecs that reach the loop through a &Vec<u8> param / struct
        #       field / fs::read-via-param (NOT in _bytepacked_vec_locals). Everything
        #       else stays word-stride 8, so canon == stage2 over the compiler's own
        #       word-stored buffers. Mirrors lower.ub's lower_for_vec -> vec_iter_stride.
        iter_local = vec_place.local if vec_place else 0
        iter_stride = self._vec_iter_stride(vec_expr, iter_local)
        vec_indexed = Place(
            local=vec_place.local if vec_place else 0,
            projection=list(vec_place.projection if vec_place and vec_place.projection else [])
            # Stage 2 elision (TRUSTED): the loop header `counter < len(vec)` dominates
            #   this vec[counter] read -> provably in-bounds -> MOM elides the check.
            + [PlaceElem.index(counter, iter_stride, trusted=True)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(vec_indexed)),
                source_info=span,
            ),
        )

        # What: Bind the loop pattern variable to the element value.
        if data.get("pat"):
            self._lower_pattern_binding_from_place_typed(data["pat"], elem_local, elem_ty, span)

        # What: Execute the loop body.
        self._lower_expr(data["body"])

        # What: Fall through from body to latch block.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch block: increment counter, then goto header.
        # Why:  Pass 2.24q47 -- continue jumps here, ensuring counter always advances.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Loop back to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _lower_for_array(self, data: dict, array_expr: ast.Expr,
                         array_len: int, span: Optional[Span]) -> Place:
        """
        What: Lower `for x in &array` to a counted index loop from 0 to N.
        Why:  Pass 2.24q14c -- Iterator::next for fixed-size arrays resolves to a
              tagged-cell noop stub during bootstrap (trait method dispatch not wired).
              Arrays have statically-known length N, so this desugars to:
                  let __arr = <array_expr>;
                  let mut __i: i64 = 0;
                  while __i < N {
                      let pat = __arr[__i];  // Index projection (VEC_GET)
                      body;
                      __i += 1;
                  }
              This produces correct iteration without requiring a compiled
              Iterator::next implementation. Mirrors _lower_for_vec structure but
              uses the compile-time constant N instead of calling Vec::len.
        """
        # What: Lower the array expression to get the array local.
        arr_place = self._lower_expr(array_expr)

        # What: Use the statically-known array length as the loop bound.
        counter_ty = Ty.mk_int(IntTy.I64)
        len_local = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=len_local),
                Rvalue.use(Operand.constant(Const.scalar(array_len, counter_ty))),
                source_info=span,
            ),
        )

        # What: Create counter local initialized to 0.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < len.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=len_local))),
                source_info=span,
            ),
        )
        # What: Branch: if counter < len -> body; else -> after.
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create latch block for counter increment.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to latch (which increments
        #       counter then gotos header), NOT directly to header.
        latch_block = self.body.new_block()

        # What: Body block: bind pattern variable from array[counter], execute body, increment.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Access array[counter] using Index projection (emits VEC_GET at codegen).
        # Why:  Arrays use the same Index projection as Vec; codegen translates
        #       PlaceElem.index(counter) to VEC_GET which performs base+index*8 access.
        elem_ty = self._resolve_array_elem_type(array_expr, span)
        elem_local = self.body.new_temp(elem_ty, span)
        arr_indexed = Place(
            local=arr_place.local if arr_place else 0,
            projection=list(arr_place.projection if arr_place and arr_place.projection else [])
            + [PlaceElem.index(counter)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(arr_indexed)),
                source_info=span,
            ),
        )

        # What: Bind the loop pattern variable to the element value.
        if data.get("pat"):
            self._lower_pattern_binding_from_place_typed(data["pat"], elem_local, elem_ty, span)

        # What: Execute the loop body.
        self._lower_expr(data["body"])

        # What: Fall through from body to latch block.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch block: increment counter, then goto header.
        # Why:  Pass 2.24q47 -- continue jumps here, ensuring counter always advances.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Loop back to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _resolve_array_elem_type(self, array_expr: ast.Expr,
                                 span: Optional[Span]) -> Ty:
        """
        What: Resolve the element type T from an array [T; N] expression.
        Why:  Pass 2.24q14c -- when binding the loop variable in `for x in &array`,
              we need the element type for the temporary local. Extracts T from
              the Array type; falls back to i64 if unresolvable.
        """
        try:
            inferred_ty, _ = infer_expr(array_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
            # What: Strip Ref wrapper.
            if resolved_ty.tag == "Ref" and resolved_ty.data:
                _, resolved_ty, _ = resolved_ty.data
            # What: Extract T from [T; N].
            if resolved_ty.tag == "Array" and isinstance(resolved_ty.data, tuple):
                elem_ty, _count = resolved_ty.data
                return elem_ty
        except Exception:
            pass
        # What: Fallback -- use i64 as default element type.
        # Why:  During bootstrap, array element types may not resolve fully.
        return Ty.mk_int(IntTy.I64)

    def _lower_for_hashmap(self, data: dict, hashmap_expr: ast.Expr,
                           span: Optional[Span], projection: str = "kv") -> Place:
        """
        What: Lower `for (key, val) in &hashmap { body }` to a bucket-scanning loop.
              `projection` selects what the loop pattern binds:
                "kv"     -> the (key, value) tuple pattern (default).
                "keys"   -> a single variable bound to each (unboxed) key.
                "values" -> a single variable bound to each (unboxed) value.
        Why:  Pass 2.24j -- Iterator::next for HashMapIter resolves to a noop stub
              during bootstrap. HashMap stores entries in Vec<Option<(K,V)>> buckets
              (field 0). We iterate over buckets by index, match each against
              Some((k,v)) / None, and execute the body only for Some entries.

              Lowered form:
                  let __buckets = &hashmap.buckets  // field 0
                  let __cap = hashmap.capacity      // field 2
                  let mut __i: i64 = 0
                  while __i < __cap {
                      let __bucket = __buckets[__i]
                      let __discr = discriminant(__bucket)
                      if __discr == 0 {  // Some
                          let __kv = field(0, __bucket)  // the (K,V) tuple inside Some
                          let key = __kv.0
                          let val = __kv.1
                          body
                      }
                      __i += 1
                  }
        """
        # What: Lower the HashMap expression to get the hashmap local.
        hashmap_place = self._lower_expr(hashmap_expr)

        counter_ty = Ty.mk_int(IntTy.I64)

        # What: Access hashmap.capacity (field 2) for the loop bound.
        # Why:  The capacity tells us how many bucket slots to scan.
        cap_local = self.body.new_temp(counter_ty, span)
        cap_place = Place(
            local=hashmap_place.local if hashmap_place else 0,
            projection=list(hashmap_place.projection if hashmap_place and hashmap_place.projection else [])
            + [PlaceElem.field(2, counter_ty)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cap_local),
                Rvalue.use(Operand.copy(cap_place)),
                source_info=span,
            ),
        )

        # What: Get a reference to the buckets Vec (field 0).
        # Why:  We need to index into the buckets Vec to check each slot.
        buckets_ty = Ty.mk_path("Vec")  # What: Vec<Option<(K,V)>> -- generic params unresolved at bootstrap.
        buckets_local = self.body.new_temp(buckets_ty, span)
        buckets_place = Place(
            local=hashmap_place.local if hashmap_place else 0,
            projection=list(hashmap_place.projection if hashmap_place and hashmap_place.projection else [])
            + [PlaceElem.field(0, buckets_ty)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=buckets_local),
                Rvalue.use(Operand.copy(buckets_place)),
                source_info=span,
            ),
        )

        # What: Create counter local initialized to 0.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < capacity.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=cap_local))),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create incr_block (latch) early so loop_stack can reference it.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to incr_block (which
        #       increments counter then gotos header), NOT directly to header.
        incr_block = self.body.new_block()

        # What: Body block: access buckets[counter], match discriminant, bind pattern if Some.
        self.loop_stack.append((incr_block, after_block))
        self.current_block = body_block

        # What: Access buckets[counter] -- one Option<(K,V)> slot.
        option_ty = Ty.mk_path("Option")
        bucket_local = self.body.new_temp(option_ty, span)
        buckets_indexed = Place(
            local=buckets_local,
            projection=[PlaceElem.index(counter)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=bucket_local),
                Rvalue.use(Operand.copy(buckets_indexed)),
                source_info=span,
            ),
        )

        # What: Read discriminant of the Option: Some=0, None=1.
        discr_local = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=discr_local),
                Rvalue.discriminant(Place(local=bucket_local)),
                source_info=span,
            ),
        )

        # What: Branch: if discriminant == 0 (Some) -> some_block; else -> incr_block.
        some_block = self.body.new_block()
        some_targets = SwitchTargets(values=[(0, some_block)], otherwise=incr_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=discr_local)), some_targets, source_info=span),
        )

        # What: Some block: extract the (K, V) tuple from the Some variant.
        # Why:  Option::Some wraps the inner value as field 0 of variant 0.
        #       The inner value is (K, V) which we then destructure via the loop pattern.
        self.current_block = some_block

        # What: Resolve (K, V) types, and SEPARATELY a "resolved" flag from a plain-bool
        #       predicate (NOT a bool packed in the (Ty,Ty,bool) return tuple, which the
        #       self-host codegen miscompiles in a (large,large,small) layout).
        # Why:  kv_resolved gates scalar box-unboxing: only unbox for a LOCAL-variable map
        #       (a shape both producers agree on); a field-accessed map -- where infer
        #       diverges between canon and stage2 -- falls to the type-agnostic whole-tuple
        #       binding on both. Mirrors mir/lower.ub (lockstep).
        kty, vty = self._resolve_hashmap_kv_types(hashmap_expr, span)
        kv_resolved = self._hashmap_recv_is_local(hashmap_expr)
        kv_tuple_ty = Ty("Tuple", [kty, vty])

        # What: Project field 1 from the Option to get the (K,V) tuple payload.
        # Why:  Option layout is {tag: u64, payload: T}. field(0) = tag at offset 0,
        #       field(1) = payload at offset 8. The compiled codegen uses stride-8
        #       field indexing, so field(1) correctly skips the discriminant.
        kv_local = self.body.new_temp(kv_tuple_ty, span)
        some_inner_place = Place(
            local=bucket_local,
            projection=[PlaceElem.field(1, kv_tuple_ty)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=kv_local),
                Rvalue.use(Operand.copy(some_inner_place)),
                source_info=span,
            ),
        )

        # What: Bind the loop pattern against the (unboxed, typed) key/value.
        # Why:  kv_local is a pointer to {key_box_ptr @ 0, val_box_ptr @ 8}. The raw
        #       fields are BOXED for scalar K/V: an int key box is {len:u32 @ 0, int @ 4}
        #       (FNV-string layout, so the int is at +4) and a scalar value box holds the
        #       value at +0 (matching HashMap::get + `*x`, which reads box[0]). Binding the
        #       raw box pointers (the pre-fix behaviour) yielded garbage arithmetic and an
        #       Infer type (UNPRINTABLE). We unbox to the real scalar and bind it typed so
        #       `*k`/`*v` no-op and `k`/`v` read the value (the str-bytes idiom).
        pat = data.get("pat")
        if projection == "keys":
            key_local = self._hashmap_unbox_field(kv_local, 0, kty, 4, kv_resolved, span)
            if pat:
                self._lower_pattern_binding_from_place_typed(pat, key_local, kty, span)
        elif projection == "values":
            val_local = self._hashmap_unbox_field(kv_local, 1, vty, 0, kv_resolved, span)
            if pat:
                self._lower_pattern_binding_from_place_typed(pat, val_local, vty, span)
        else:
            self._bind_hashmap_kv_pattern(pat, kv_local, kv_tuple_ty, kty, vty, kv_resolved, span)

        # What: Execute the loop body (only for Some entries).
        self._lower_expr(data["body"])

        # What: After body, jump to increment block.
        self.body.set_terminator(self.current_block, Terminator.goto(incr_block, source_info=span))

        # What: Increment block: counter = counter + 1, then back to header.
        self.current_block = incr_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _hashmap_unbox_field(self, kv_local: int, field_idx: int, elem_ty: Ty,
                             box_offset: int, resolved: bool, span: Optional[Span]) -> int:
        """
        What: Extract the key (field_idx 0) or value (field_idx 1) from a HashMap kv
              pair and unbox it to the real scalar. Returns a local holding the value
              typed `elem_ty`.
        Why:  kv_local -> {key_box_ptr @ 0, val_box_ptr @ 8}. For SCALAR K/V the slot is
              a pointer to a box; the raw int lives at `box + box_offset` (key box: +4,
              FNV-string {len,bytes}; value box: +0, matching HashMap::get). We read the
              box pointer, add the offset, and Deref -> the scalar. For NON-scalar K/V
              (String/Vec/struct) the slot IS the object pointer, so we bind it as-is.
              `resolved` is False when the K/V type is the (i64, i64) UNRESOLVED
              fallback (e.g. a field-accessed map); we then MUST NOT unbox (elem_ty is a
              false scalar that would deref a real object pointer), so take the direct
              non-scalar bind. Mirrors mir/lower.ub::hashmap_unbox_field (lockstep).
        """
        usize_ty = Ty.mk_uint(UIntTy.USIZE)
        # What: Unresolved fallback OR genuine non-scalar element (String/Vec/struct) ->
        #       the slot IS the object pointer; read it directly typed elem_ty (no unbox).
        if (not resolved) or elem_ty.tag not in ("Int", "UInt", "Float", "Bool", "Char"):
            out_local = self.body.new_temp(elem_ty, span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=out_local),
                    Rvalue.use(Operand.copy(Place(local=kv_local,
                                                   projection=[PlaceElem.field(field_idx, elem_ty)]))),
                    source_info=span,
                ),
            )
            return out_local
        # What: Read the box pointer from kv.field(field_idx).
        box_local = self.body.new_temp(usize_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=box_local),
                Rvalue.use(Operand.copy(Place(local=kv_local,
                                               projection=[PlaceElem.field(field_idx, usize_ty)]))),
                source_info=span,
            ),
        )
        # What: Scalar element -> unbox via Deref of (box_ptr + box_offset).
        #       box_offset==0 (value box) reduces to Deref(box_ptr); +4 (key box,
        #       {len,bytes} FNV layout) reads the int. Always emit the ADD so the
        #       .ub twin stays a straight-line mirror.
        addr_local = self.body.new_temp(usize_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=addr_local),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=box_local)),
                                 Operand.constant(Const.scalar(box_offset, usize_ty))),
                source_info=span,
            ),
        )
        out_local = self.body.new_temp(elem_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=out_local),
                Rvalue.use(Operand.copy(Place(local=addr_local, projection=[PlaceElem.deref()]))),
                source_info=span,
            ),
        )
        return out_local

    def _bind_hashmap_kv_pattern(self, pat: Optional[ast.Pattern], kv_local: int,
                                 kv_tuple_ty: Ty, kty: Ty, vty: Ty,
                                 resolved: bool, span: Optional[Span]) -> None:
        """
        What: Bind a `for (k, v) in &map` loop pattern to the UNBOXED key and value.
        Why:  A 2-tuple pattern with RESOLVED K/V types binds k <- unbox(key) and
              v <- unbox(value). When the types are UNRESOLVED (the (i64, i64) fallback,
              e.g. a field-accessed map), or the pattern is not a 2-tuple, we fall back
              to the legacy raw whole-tuple binding -- the clean-HEAD behavior, robust to
              unknown element types (never derefs a real object pointer). Mirrors
              mir/lower.ub (lockstep).
        """
        if pat is None:
            return
        # What: Unwrap a Ref pattern (&(k, v)).
        inner_pat = pat
        if inner_pat.tag == "Ref":
            ref_data = inner_pat.data
            inner_pat = ref_data.get("pat") if isinstance(ref_data, dict) else ref_data
        if resolved and inner_pat is not None and inner_pat.tag == "Tuple":
            sub_pats = inner_pat.data if isinstance(inner_pat.data, list) else []
            if len(sub_pats) == 2:
                key_local = self._hashmap_unbox_field(kv_local, 0, kty, 4, resolved, span)
                val_local = self._hashmap_unbox_field(kv_local, 1, vty, 0, resolved, span)
                self._lower_pattern_binding_from_place_typed(sub_pats[0], key_local, kty, span)
                self._lower_pattern_binding_from_place_typed(sub_pats[1], val_local, vty, span)
                return
        # What: Fallback -- legacy raw (K, V) tuple binding for unresolved / non-2-tuple.
        self._lower_pattern_binding_from_place_typed(pat, kv_local, kv_tuple_ty, span)

    def _resolve_hashmap_kv_types(self, hashmap_expr: ast.Expr,
                                  span: Optional[Span]) -> Tuple[Ty, Ty]:
        """
        What: Resolve the (K, V) types from a HashMap<K, V> expression.
        Why:  Pass 2.24j -- when binding the loop pattern in HashMap iteration,
              we need (K, V) types for the tuple destructuring temporaries.
              Falls back to (i64, i64) for unresolvable generics during bootstrap.
              The scalar-unbox decision does NOT depend on these types -- it is a
              separate plain-bool predicate (_hashmap_recv_is_local), so this returns a
              plain (Ty, Ty) with NO packed bool (a bool in a (Ty,Ty,bool) tuple
              self-host-miscompiles). Mirrors mir/lower.ub::resolve_hashmap_kv_types.
        """
        try:
            inferred_ty, _ = infer_expr(hashmap_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
            # What: Strip Ref wrapper.
            if resolved_ty.tag == "Ref" and resolved_ty.data:
                _, resolved_ty, _ = resolved_ty.data
            # What: Extract K, V from HashMap<K, V>.
            if resolved_ty.tag == "Path" and isinstance(resolved_ty.data, tuple):
                _name, generic_args = resolved_ty.data
                if generic_args and hasattr(generic_args, 'args') and len(generic_args.args) >= 2:
                    return (generic_args.args[0], generic_args.args[1])
        except Exception:
            pass
        # What: Second tier -- resolve K, V from a local variable's DECLARED type.
        sk, sv, ok = self._hashmap_local_kv_types(hashmap_expr)
        if ok:
            return (sk, sv)
        # What: Fallback -- (i64, i64) as default key/value types during bootstrap.
        return (Ty.mk_int(IntTy.I64), Ty.mk_int(IntTy.I64))

    def _hashmap_recv_is_local(self, hashmap_expr: ast.Expr) -> bool:
        """
        What: True iff the HashMap iteration receiver is a single-segment-Path LOCAL
              variable (`&m`, `m.iter()`, `m.keys()`-normalized ...), False for a
              field-accessed / complex receiver (`&self.m`).
        Why:  The scalar box-unbox gate. It MUST be byte-identical on both producers, so
              it is derived from AST shape + local lookup (NOT infer_expr, which diverges
              between canon and stage2 on a field-accessed map). Returned as a PLAIN bool
              (never packed in a (Ty,Ty,bool) tuple, which self-host-miscompiles).
              Mirrors mir/lower.ub::hashmap_recv_is_local (lockstep).
        """
        # What: Strip a leading Ref expr (&m -> m).
        inner = hashmap_expr
        if inner.tag == "Ref":
            ref_data = inner.data
            if isinstance(ref_data, dict):
                inner = ref_data.get("expr", inner)
        # What: Unwrap a .iter()/.into_iter() receiver (m.iter() -> m).
        src = inner
        if inner.tag == "MethodCall":
            mdata = inner.data if isinstance(inner.data, dict) else {}
            method = mdata.get("method", "")
            if method in ("iter", "into_iter"):
                src = mdata.get("receiver", inner)
        # What: Single-segment Path bound to a local -> a local-variable map.
        if src.tag != "Path":
            return False
        path = src.data
        if not (path and getattr(path, "segments", None) and len(path.segments) == 1):
            return False
        lname = path.segments[0].ident
        if lname not in self.name_to_local:
            return False
        return self.name_to_local[lname] >= 0

    def _hashmap_local_kv_types(self, e: ast.Expr) -> Tuple[Ty, Ty, bool]:
        """
        What: Resolve HashMap (K, V) from a local variable's DECLARED type when infer
              fails. Returns (K, V, True) on success, (i64, i64, False) otherwise.
        Why:  A `for (k,v) in &m` / `for x in m.iter()` where m is a local var whose
              declared type carries the generic args. Mirrors
              mir/lower.ub::hashmap_local_kv_types (lockstep) so the `resolved` verdict
              is byte-identical on both producers (canon == stage2).
        """
        i64i64 = (Ty.mk_int(IntTy.I64), Ty.mk_int(IntTy.I64), False)
        # What: Strip a leading Ref expr (&m -> m).
        inner = e
        if inner.tag == "Ref":
            ref_data = inner.data
            if isinstance(ref_data, dict):
                inner = ref_data.get("expr", inner)
        # What: Unwrap a .iter()/.into_iter() receiver (m.iter() -> m).
        src = inner
        if inner.tag == "MethodCall":
            mdata = inner.data if isinstance(inner.data, dict) else {}
            method = mdata.get("method", "")
            if method in ("iter", "into_iter"):
                src = mdata.get("receiver", inner)
        # What: Single-segment Path -> a local variable name.
        if src.tag != "Path":
            return i64i64
        path = src.data
        if not (path and getattr(path, "segments", None) and len(path.segments) == 1):
            return i64i64
        lname = path.segments[0].ident
        if lname not in self.name_to_local:
            return i64i64
        lid = self.name_to_local[lname]
        if lid >= len(self.body.locals):
            return i64i64
        lty = self.body.locals[lid].ty
        # What: Strip ONE Ref off the declared type (no type_ctx.resolve, to mirror .ub).
        base = lty
        if base is not None and base.tag == "Ref" and base.data:
            _, base, _ = base.data
        if base is not None and base.tag == "Path" and isinstance(base.data, tuple):
            _name, generic_args = base.data
            if generic_args and hasattr(generic_args, 'args') and len(generic_args.args) >= 2:
                return (generic_args.args[0], generic_args.args[1], True)
        return i64i64

    def _lower_for_slice(self, data: dict,
                         slice_info: Tuple[ast.Expr, ast.Expr, ast.Expr],
                         span: Optional[Span]) -> Place:
        """
        What: Lower `for pat in &vec[start..end] { body }` to a bounded index loop.
        Why:  Pass 2.24j -- slice iteration is a sub-range of a Vec. We desugar to:
                  let __vec = <vec_expr>;
                  let __lo = <start_expr>;
                  let __hi = <end_expr>;
                  let mut __i = __lo;
                  while __i < __hi {
                      let pat = __vec[__i];  // Index projection (VEC_GET)
                      body;
                      __i += 1;
                  }
              This reuses the same VEC_GET index projection as _lower_for_vec
              but with explicit start/end bounds from the slice Range expression.
        """
        vec_expr, lo_expr, hi_expr = slice_info

        # What: Lower the Vec expression.
        vec_place = self._lower_expr(vec_expr)

        counter_ty = Ty.mk_int(IntTy.I64)

        # What: Lower start bound expression.
        lo_place = self._lower_expr(lo_expr)
        # What: Lower end bound expression.
        hi_place = self._lower_expr(hi_expr)

        # What: Create hi_local to hold the upper bound.
        hi_local = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=hi_local),
                Rvalue.use(Operand.copy(hi_place) if hi_place else
                           Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Create counter initialized to lo.
        counter = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.use(Operand.copy(lo_place) if lo_place else
                           Operand.constant(Const.scalar(0, counter_ty))),
                source_info=span,
            ),
        )

        # What: Build CFG: header (compare) -> body | after.
        header = self.body.new_block()
        body_block = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        # What: Header block: compare counter < hi.
        self.current_block = header
        cmp_result = self.body.new_temp(Ty.mk_path("bool"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=cmp_result),
                Rvalue.binary_op(MirBinOp.LT, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=hi_local))),
                source_info=span,
            ),
        )
        targets = SwitchTargets(values=[(1, body_block)], otherwise=after_block)
        self.body.set_terminator(
            self.current_block,
            Terminator.switch_int(Operand.copy(Place(local=cmp_result)), targets, source_info=span),
        )

        # What: Create latch block for counter increment.
        # Why:  Pass 2.24q47 -- `continue` in body must jump to latch (which increments
        #       counter then gotos header), NOT directly to header.
        latch_block = self.body.new_block()

        # What: Body block: access vec[counter], bind pattern, execute body, increment.
        self.loop_stack.append((latch_block, after_block))
        self.current_block = body_block

        # What: Access vec[counter] using Index projection (VEC_GET).
        elem_ty = self._resolve_vec_elem_type(vec_expr, span)
        elem_local = self.body.new_temp(elem_ty, span)
        # What: Choose the index stride via the shared byte-vs-word helper: the
        #       byte-packed registry OR the DECLARED element type (of a &Vec<u8> param
        #       or a struct field) being Vec<u8> drives stride 1 (VEC_GET_BYTE). Covers
        #       byte-packed vecs reaching slice iteration through a &Vec<u8> param /
        #       struct field (NOT in _bytepacked_vec_locals). Everything else stays
        #       word-stride 8, so canon == stage2. Mirrors lower.ub's lower_for_slice ->
        #       vec_iter_stride.
        iter_local = vec_place.local if vec_place else 0
        iter_stride = self._vec_iter_stride(vec_expr, iter_local)
        vec_indexed = Place(
            local=vec_place.local if vec_place else 0,
            projection=list(vec_place.projection if vec_place and vec_place.projection else [])
            + [PlaceElem.index(counter, iter_stride)],
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=elem_local),
                Rvalue.use(Operand.copy(vec_indexed)),
                source_info=span,
            ),
        )

        # What: Bind the loop pattern to the element value.
        if data.get("pat"):
            self._lower_pattern_binding_from_place_typed(data["pat"], elem_local, elem_ty, span)

        # What: Execute the loop body.
        self._lower_expr(data["body"])

        # What: Fall through from body to latch block.
        self.body.set_terminator(self.current_block, Terminator.goto(latch_block, source_info=span))

        # What: Latch block: increment counter, then goto header.
        # Why:  Pass 2.24q47 -- continue jumps here, ensuring counter always advances.
        self.current_block = latch_block
        one_const = self.body.new_temp(counter_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=one_const),
                Rvalue.use(Operand.constant(Const.scalar(1, counter_ty))),
                source_info=span,
            ),
        )
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=counter),
                Rvalue.binary_op(MirBinOp.ADD, Operand.copy(Place(local=counter)),
                                 Operand.copy(Place(local=one_const))),
                source_info=span,
            ),
        )

        # What: Loop back to header.
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _resolve_vec_elem_type(self, vec_expr: ast.Expr,
                               span: Optional[Span]) -> Ty:
        """
        What: Resolve the element type T from a Vec<T> expression.
        Why:  Pass 2.24h -- when binding the loop variable in `for x in vec`,
              we need the element type for the temporary local. Extracts T from
              Vec<T>'s GenericArgs; falls back to i64 if unresolvable.
        """
        try:
            inferred_ty, _ = infer_expr(vec_expr, self.type_ctx)
            resolved_ty = self.type_ctx.resolve(inferred_ty)
            # What: Strip Ref wrapper.
            if resolved_ty.tag == "Ref" and resolved_ty.data:
                _, resolved_ty, _ = resolved_ty.data
            # What: Extract T from Vec<T>.
            if resolved_ty.tag == "Path" and isinstance(resolved_ty.data, tuple):
                _name, generic_args = resolved_ty.data
                if generic_args and hasattr(generic_args, 'args') and generic_args.args:
                    return generic_args.args[0]
        except Exception:
            pass
        # What: Fallback -- use i64 as default element type.
        # Why:  During bootstrap, Vec generic params may not resolve fully.
        #       i64 is the widest integer and matches the word-sized values
        #       stored in the Vec heap. This is safe for the bootstrap case.
        return Ty.mk_int(IntTy.I64)

    def _resolve_tuple_field_type(self, tuple_ty: Ty, index: int,
                                   span: Optional[Span]) -> Ty:
        """
        What: Resolve the i-th component type from a tuple type.
        Why:  Pass 2.24i -- tuple destructuring in for-loop patterns needs the
              type of each tuple field to create correctly-typed temporaries.
              Falls back to i64 when the tuple type is unresolvable (bootstrap).
        """
        # What: Tuple types are represented as Ty("Tuple", [ty0, ty1, ...]).
        if tuple_ty.tag == "Tuple" and isinstance(tuple_ty.data, (list, tuple)):
            if index < len(tuple_ty.data):
                return tuple_ty.data[index]
        # What: Struct-like tuples via Path with GenericArgs (e.g., (usize, T)).
        if tuple_ty.tag == "Path" and isinstance(tuple_ty.data, tuple):
            _name, generic_args = tuple_ty.data
            if generic_args and hasattr(generic_args, 'args') and generic_args.args:
                if index < len(generic_args.args):
                    return generic_args.args[index]
        # What: Fallback to i64 for unresolvable tuple component types.
        # Why:  During bootstrap, generic parameters may not resolve fully.
        #       i64 is the word-sized default that matches register-width values.
        return Ty.mk_int(IntTy.I64)

    def _lower_pattern_binding_from_place_typed(self, pat: ast.Pattern,
                                                source_local: int,
                                                elem_ty: Ty,
                                                span: Optional[Span]) -> None:
        """
        What: Bind a pattern variable to a typed value held in a local.
        Why:  Pass 2.24h -- for Vec-based for loops, the loop variable is bound
              from the element local with a known element type (not always i64
              like the range counter). Pass 2.24i extends to Tuple and Ref
              patterns for tuple destructuring in for-loop bindings (e.g.,
              `for (name, ty) in &params` or `for (i, x) in vec.enumerate()`).
        """
        if pat is None:
            return
        if pat.tag == "Wildcard":
            return
        if pat.tag == "Ident":
            pat_data = pat.data
            name = pat_data["name"] if isinstance(pat_data, dict) else str(pat_data)
            if name == "_":
                return
            # What: Create a named local with the element type and copy value into it.
            local_id = self.body.new_temp(elem_ty, span)
            self.name_to_local[name] = local_id
            # What: Pass 2.24q71 -- also bind in the type context so that nested
            #       for-loops and match arms can resolve the variable's type.
            # Why:  Without this, `for module in &crate_.modules { for fn_ in
            #       &module.functions { ... } }` fails because the inner loop's
            #       _resolve_vec_elem_type calls infer_expr(module.functions) which
            #       can't resolve `module`'s type. type_ctx.bind() makes the type
            #       available to the inference engine during the lowering pass.
            self.type_ctx.bind(name, elem_ty)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=local_id),
                    Rvalue.use(Operand.copy(Place(local=source_local))),
                    source_info=span,
                ),
            )
        elif pat.tag == "Tuple":
            # What: Destructure a tuple pattern by binding each sub-pattern to
            #       the corresponding field of the source value (field projection).
            # Why:  Pass 2.24i -- `for (a, b) in vec` needs each element of the
            #       tuple bound individually. Each field is at offset i (using
            #       PlaceElem.field(i, ty)) from the source local. The element
            #       type for each sub-pattern is resolved as the i-th component
            #       of the tuple type (or falls back to i64 for unresolved generics).
            inner_pats = pat.data if isinstance(pat.data, list) else []
            for i, sub_pat in enumerate(inner_pats):
                # What: Resolve sub-element type from the tuple's component types.
                sub_ty = self._resolve_tuple_field_type(elem_ty, i, span)
                # What: Project field i from the source local into a fresh temporary.
                field_local = self.body.new_temp(sub_ty, span)
                source_place = Place(
                    local=source_local,
                    projection=[PlaceElem.field(i, sub_ty)],
                )
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=field_local),
                        Rvalue.use(Operand.copy(source_place)),
                        source_info=span,
                    ),
                )
                # What: Recursively bind the sub-pattern to the projected field.
                self._lower_pattern_binding_from_place_typed(sub_pat, field_local, sub_ty, span)
        elif pat.tag == "Ref":
            # What: Unwrap a reference pattern (&pat or &mut pat) and recurse.
            # Why:  Pass 2.24i -- `for &(a, b) in vec` or `for (name, ty) in &params`
            #       produce Ref patterns when the iteration is by-reference. The Ref
            #       is already handled at the iteration level (borrowed iteration);
            #       we just unwrap and recurse on the inner pattern with same source/type.
            ref_data = pat.data
            if isinstance(ref_data, dict):
                inner_pat = ref_data.get("pat")
            else:
                inner_pat = ref_data
            if inner_pat is not None:
                self._lower_pattern_binding_from_place_typed(inner_pat, source_local, elem_ty, span)

    def _lower_pattern_binding_from_place(self, pat: ast.Pattern,
                                          source_local: int,
                                          span: Optional[Span]) -> None:
        """
        What: Bind a pattern variable to the value held in a local (direct copy).
        Why:  Pass 2.24f -- for range-based for loops, the loop variable is bound
              directly from the counter local (no Option unwrapping needed).
              Handles Ident patterns (named bindings) and Wildcard (no binding).
        """
        if pat is None:
            return
        if pat.tag == "Wildcard":
            return
        if pat.tag == "Ident":
            pat_data = pat.data
            name = pat_data["name"] if isinstance(pat_data, dict) else str(pat_data)
            if name == "_":
                return
            # What: Create a named local and copy counter value into it.
            counter_ty = Ty.mk_int(IntTy.I64)
            local_id = self.body.new_temp(counter_ty, span)
            self.name_to_local[name] = local_id
            # Pass 2.24q104: also bind in type context so subsequent infer_expr calls
            # (e.g. lowering `xs[i]`, `arr[i]`) can resolve `i`.
            self.type_ctx.bind(name, counter_ty)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=local_id),
                    Rvalue.use(Operand.copy(Place(local=source_local))),
                    source_info=span,
                ),
            )

    def _lower_loop(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower infinite loop to CFG.
        Why:  `loop { body }` -> header block with back-edge; break exits to after.
        """
        header = self.body.new_block()
        after_block = self.body.new_block()

        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))

        self.loop_stack.append((header, after_block))
        self.current_block = header
        self._lower_expr(data["body"])
        self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        self.loop_stack.pop()

        self.current_block = after_block
        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    # What: Well-known stdlib enum variants with fixed discriminant tags.
    # Why:  Option and Result are used pervasively but their enum definitions
    #       live outside the .ub source being compiled. Match arms using bare
    #       names (Some, None, Ok, Err) have single-segment paths that the
    #       qualified-name resolver cannot handle. These fixed tags must match
    #       the stdlib dispatch convention: Option::Some=0, Option::None=1,
    #       Result::Ok=0, Result::Err=1.
    _WELL_KNOWN_VARIANT_TAGS: Dict[str, int] = {
        "Some": 0,
        "None": 1,
        "Ok": 0,
        "Err": 1,
    }

    def _try_lower_enum_variant_aggregate(self, fn_name: str, data: dict,
                                          span: Optional[Span]) -> Optional[Place]:
        """
        What: If fn_name names an enum tuple-variant constructor with a resolvable
              positional tag and arity matching the call args, lower the call as an
              ENUM aggregate [tag, field0, field1, ...] and return its Place.
        Why:  q131 -- the per-variant tagged-stub + __ubeloer_alloc_variant path
              builds a fixed 2-slot {tag, payload} cell and drops every field past
              index 0. An ENUM aggregate stores all N fields (codegen allocs 1+N
              slots), matching the destructure's field(i+1) projection. Returns
              None for anything not a resolvable tuple-variant constructor so the
              caller keeps the existing Call path (no regression).
        """
        if "::" not in fn_name:
            return None
        # What: Defer to dedicated ownership/layout-aware constructors.
        # Why:  q131 -- some variants have specialized constructors registered in
        #       stdlib_stubs_builder (_ALLOC_REDIRECTS) that a plain aggregate
        #       cannot replicate: MopOperand::Reg/Mem heap-COPY their stack-local
        #       PhysReg payload (q138) so it doesn't dangle in the encoder
        #       (reg_index reads cls=garbage -> SIGSEGV otherwise); Option/Result
        #       use a fixed cell layout the is_some/is_ok runtime intrinsics depend
        #       on. Replacing these with an inline aggregate regresses those
        #       guarantees, so keep them on the Call->dedicated-ctor path. Module-
        #       prefixed forms (microop::MopOperand::Reg) have 3 segments and are
        #       skipped by the len==2 guard below, which also hits the redirect.
        if fn_name in _DEDICATED_VARIANT_CTORS:
            return None
        parts = fn_name.split("::")
        if len(parts) != 2:
            return None
        enum_name, variant_name = parts
        variants = self.type_ctx.enum_variants.get(enum_name)
        if not variants:
            return None
        raw_args = data.get("args") or []
        if not raw_args:
            return None
        for idx, vrec in enumerate(variants):
            vname = vrec[0]
            if vname != variant_name:
                continue
            vkind = vrec[1] if len(vrec) > 1 else None
            vfields = vrec[2] if len(vrec) > 2 else []
            # What: Only tuple variants whose declared arity matches the call.
            # Why:  Guards against an associated-function name colliding with a
            #       variant name; a real ctor's arg count equals its field count.
            #       vkind is "tuple" for same-file enums but "Tuple" for stdlib /
            #       cross-file seeded variants, so compare case-insensitively.
            if str(vkind).lower() != "tuple" or len(vfields) != len(raw_args):
                return None
            arg_places = [self._lower_expr(a) for a in raw_args]
            # enum-explicit-discriminants: store the resolved disc as the runtime
            # tag (dense data enums keep disc == idx). LOCKSTEP with lower.ub
            # try_lower_enum_variant_aggregate.
            _disc = self.type_ctx.lookup_variant_disc(enum_name, variant_name)
            _tag = _disc if _disc is not None else idx
            ops = [Operand.constant(Const.scalar(_tag, Ty.mk_int(IntTy.I64)))]
            for ap in arg_places:
                ops.append(
                    Operand.copy(ap) if ap
                    else Operand.constant(Const.scalar(0, Ty.mk_unit())))
            ty, _ = infer_expr(ast.Expr("Call", data, span), self.type_ctx)
            result_ty = self.type_ctx.resolve(ty)
            result = self.body.new_temp(result_ty, span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.aggregate(AggregateKind.ENUM, fn_name, ops),
                    source_info=span,
                ),
            )
            return Place(local=result)
        return None

    def _resolve_pattern_variant_tag(self, pat: ast.Pattern) -> Optional[int]:
        """
        What: Resolve an enum variant pattern to its discriminant tag integer.
        Why:  Match arm patterns like `TokenKind::Eof` need to produce the correct
              discriminant value for SwitchInt comparison. The tag must match what
              the enum variant constructor returns at runtime.

              Resolution strategy:
              1. Same-file enums: look up in type_ctx.enum_variants (fast path).
              2. Well-known stdlib variants (Some/None/Ok/Err): fixed tag values.
              3. Cross-file enums: not in enum_variants, return None so _lower_match
                 falls back to runtime tag comparison.
              4. Or-patterns: returns None (caller must use
                 _resolve_or_pattern_variant_tags for multi-tag expansion).

        Returns:
            The variant tag integer, or None if not resolvable at compile time.
        """
        if pat is None:
            return None

        # What: Or-patterns delegate to multi-tag resolver; single-tag API returns None.
        # Why:  Or-patterns expand to multiple tags; a single int cannot represent them.
        #       Callers that encounter Or must use _resolve_or_pattern_variant_tags.
        if pat.tag == "Or":
            return None

        # What: Path patterns (e.g., TokenKind::Eof, Option::None, None).
        if pat.tag == "Path":
            path = pat.data
            if path and hasattr(path, "segments"):
                if len(path.segments) >= 2:
                    enum_name = path.segments[0].ident
                    variant_name = path.segments[1].ident
                    if enum_name in self.type_ctx.enum_variants:
                        _discs = self.type_ctx.enum_discs.get(enum_name)
                        for idx, (vname, vkind, vfields) in enumerate(
                            self.type_ctx.enum_variants[enum_name]
                        ):
                            if vname == variant_name:
                                # enum-explicit-discriminants: dispatch on the
                                # resolved disc so a sparse `E{A=1,B=5,C=9}` match
                                # agrees with construction. Dense enums keep the
                                # ordinal (disc == idx). LOCKSTEP with lower.ub
                                # resolve_pattern_variant_tag's evt_disc read.
                                if _discs is not None and idx < len(_discs):
                                    return _discs[idx]
                                return idx
                # What: Single-segment path -- check well-known variants.
                # Why:  `None` in a match arm is a bare name, not `Option::None`.
                #       Same for `Some`, `Ok`, `Err` when used without qualification.
                if len(path.segments) == 1:
                    name = path.segments[0].ident
                    if name in self._WELL_KNOWN_VARIANT_TAGS:
                        return self._WELL_KNOWN_VARIANT_TAGS[name]
            return None

        # What: TupleStruct patterns (e.g., TokenKind::Ident(name), Some(kind)).
        if pat.tag == "TupleStruct":
            data = pat.data
            if data and "path" in data:
                path = data["path"]
                if path and hasattr(path, "segments"):
                    if len(path.segments) >= 2:
                        enum_name = path.segments[0].ident
                        variant_name = path.segments[1].ident
                        if enum_name in self.type_ctx.enum_variants:
                            _discs = self.type_ctx.enum_discs.get(enum_name)
                            for idx, (vname, vkind, vfields) in enumerate(
                                self.type_ctx.enum_variants[enum_name]
                            ):
                                if vname == variant_name:
                                    # enum-explicit-discriminants (see the Path
                                    # arm). Data variants carry no explicit disc,
                                    # so disc == idx and payload downcast layout
                                    # is unchanged.
                                    if _discs is not None and idx < len(_discs):
                                        return _discs[idx]
                                    return idx
                    # What: Single-segment tuple-struct -- check well-known variants.
                    # Why:  `Some(kind)` in a match arm is a single-segment pattern.
                    if len(path.segments) == 1:
                        name = path.segments[0].ident
                        if name in self._WELL_KNOWN_VARIANT_TAGS:
                            return self._WELL_KNOWN_VARIANT_TAGS[name]
            return None

        # What: Literal patterns (e.g., 42, 'x', true).
        if pat.tag == "Lit":
            lit = pat.data
            if hasattr(lit, "tag"):
                if lit.tag == "Int":
                    return int(lit.value) if lit.value is not None else 0
                if lit.tag == "Bool":
                    return 1 if lit.value else 0
                if lit.tag == "Char":
                    return ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else 0
                if lit.tag == "Byte":
                    return int(lit.value) if lit.value is not None else 0
            return None

        return None

    def _resolve_or_pattern_variant_tags(self, pat: ast.Pattern) -> Optional[List[int]]:
        """
        What: Resolve all sub-patterns in an Or-pattern to their discriminant tags.
        Why:  Or-patterns like `TokenKind::Fn | TokenKind::Struct | ...` expand to
              multiple discriminant values that all route to the same arm block.
              Returns a list of resolved tags, or None if any sub-pattern cannot
              be resolved (indicating runtime dispatch is needed).
        """
        if pat.tag != "Or":
            # What: Non-Or pattern -- delegate to single-tag resolver and wrap.
            tag = self._resolve_pattern_variant_tag(pat)
            return [tag] if tag is not None else None
        sub_pats = pat.data or []
        tags: List[int] = []
        for sub in sub_pats:
            tag = self._resolve_pattern_variant_tag(sub)
            if tag is None:
                return None
            tags.append(tag)
        return tags if tags else None

    def _scrutinee_is_ref_to_field(self, expr) -> bool:
        """
        What: Detect if match scrutinee expression is &struct.field form.
        Why:  Pass 2.24q24 -- when the scrutinee is &struct.field, _lower_ref
              produces a TRUE memory address (via lea_field) rather than the
              enum value. The discriminant load needs an extra dereference to
              first read the enum pointer from the field slot, then read the
              tag from the enum. This detects that specific pattern so we can
              insert a Deref projection into scrutinee_place.

              This does NOT fire for &vec[idx] (whose _addr_of_place returns
              the loaded element value via vec_get, not a field address), so
              HashMap's match &self.buckets[idx] remains correct with single
              discriminant load.
        """
        if not hasattr(expr, "tag"):
            return False
        # What: Direct Ref expression: Expr("Ref", {"expr": field_expr, ...})
        if expr.tag == "Ref" and isinstance(expr.data, dict):
            inner = expr.data.get("expr")
            if inner and hasattr(inner, "tag") and inner.tag == "Field":
                return True
        # What: UnaryOp Ref form: Expr("UnaryOp", {"op": Ref, "expr": field_expr})
        if expr.tag == "UnaryOp" and isinstance(expr.data, dict):
            op = expr.data.get("op")
            op_tag = op.tag if hasattr(op, "tag") else str(op) if op else ""
            if op_tag in ("Ref", "RefMut"):
                inner = expr.data.get("expr")
                if inner and hasattr(inner, "tag") and inner.tag == "Field":
                    return True
        return False

    def _scrutinee_ref_is_mut(self, expr) -> bool:
        """
        What: Detect if a &struct.field scrutinee uses &mut (vs &).
        Why:  Pass 2.24q39 -- immutable refs now return the field VALUE via
              LOAD_FIELD in _addr_of_place. Mutable refs still use LEA_FIELD
              (slot address). The q24 compensating Field(0) load must only apply
              to mutable refs; immutable refs already hold the enum pointer.
        """
        if not hasattr(expr, "tag"):
            return False
        if expr.tag == "Ref" and isinstance(expr.data, dict):
            return expr.data.get("is_mut", False)
        if expr.tag == "UnaryOp" and isinstance(expr.data, dict):
            op = expr.data.get("op")
            op_tag = op.tag if hasattr(op, "tag") else str(op) if op else ""
            return op_tag == "RefMut"
        return False

    def _try_str_match_chain(self, data: dict, span: Optional[Span]):
        """
        What: Rewrite a string-scrutinee `match` into nested if/else over `==`, or return
              None to leave the match on its normal path. Mirrors mir/lower.ub::
              try_lower_str_match -- keep the two in LOCKSTEP.
        Why:  `s == "a"` lowered correctly the whole time; only match-arm dispatch had no
              path to that comparison, so `match s { "a" => 1, _ => 9 }` returned 9 for
              every input. rustc likewise lowers a non-integral scrutinee to a compare-chain.

              Gates on the PATTERNS, not the scrutinee's inferred type: a String pattern can
              only match a string scrutinee, and the type gate was measured to reject the
              fix's own repro (a bare path for a `&str` param does not infer to Str here).

              Conservative -- returns None unless EVERY arm is a String literal or the
              trailing catch-all, and no arm has a guard. Anything else (Or-patterns,
              ranges, bindings) falls through to the existing path unchanged.
        """
        arms = data.get("arms") or []
        if not arms:
            return None

        def _eq(lk):
            return ast.Expr("Binary", {
                "op": ast.BinOp("Eq", span),
                "lhs": data["expr"],
                "rhs": ast.Expr("Lit", lk, span),
            }, span)

        def _str_lit(pat):
            """The LitKind of a string-literal pattern, else None."""
            if pat is None or pat.tag != "Lit":
                return None
            lk = pat.data
            if not hasattr(lk, "tag") or lk.tag != "String":
                return None
            return lk

        # One condition PER ARM, so an Or-pattern arm folds its alternatives into a single
        # `s=="a" or s=="b" or ...` test and keeps its body attached exactly once.
        conds = []
        bodies = []
        default_body = None
        for arm in arms:
            if getattr(arm, "guard", None) is not None:
                return None
            pat = getattr(arm, "pattern", None)
            if pat is None:
                return None
            # Why: a catch-all that is not LAST would make the arms after it unreachable in
            #      Rust but reachable in a compare-chain. Bail rather than change meaning.
            if default_body is not None:
                return None
            if pat.tag == "Wildcard":
                default_body = arm.body
                continue
            if pat.tag == "Or":
                subs = pat.data if isinstance(pat.data, list) else (pat.data or {}).get("pats") or []
                olits = [_str_lit(sp) for sp in subs]
                # Why: one non-string alternative disqualifies the whole arm -- never a
                #      partial rewrite that would silently drop the other alternatives.
                if not olits or any(lk is None for lk in olits):
                    return None
                cond = _eq(olits[0])
                for lk in olits[1:]:
                    cond = ast.Expr("Binary", {
                        "op": ast.BinOp("Or", span), "lhs": cond, "rhs": _eq(lk),
                    }, span)
                conds.append(cond)
                bodies.append(arm.body)
                continue
            lk = _str_lit(pat)
            if lk is None:
                return None
            conds.append(_eq(lk))
            bodies.append(arm.body)
        if not conds or default_body is None:
            return None
        # Build right-to-left: the catch-all is the innermost else.
        chain = default_body
        for i in range(len(conds) - 1, -1, -1):
            chain = ast.Expr("If", {"cond": conds[i], "then": bodies[i], "else": chain}, span)
        return chain

    def _lower_match(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower match expression to SwitchInt or chained conditional branches.
        Why:  Each arm is a basic block. The scrutinee is evaluated, its discriminant
              read, and used to select the appropriate arm.

              For enum patterns where the variant tag can be resolved at compile time
              (same-file enums), emits a SwitchInt with the correct tag values.

              For cross-file enum patterns where tags cannot be resolved at compile
              time, emits a chain of runtime comparisons: for each arm, call the
              variant constructor to get its tag, compare against the scrutinee's
              discriminant, and branch to the arm if matched.
        """
        # What: `match` over a STRING scrutinee -> a sequential compare-chain, not SwitchInt.
        # Why:  Kept in LOCKSTEP with mir/lower.ub::try_lower_str_match. The literal-pattern
        #       -> switch-value converter handles Int/Bool/Char/Byte and ends in an EMPTY
        #       `_` catch-all, so a String pattern produced no switch value and every string
        #       arm silently vanished into the wildcard. Placed at the top of _lower_match,
        #       the single chokepoint, so the string case never reaches the SwitchInt path.
        _str_chain = self._try_str_match_chain(data, span)
        if _str_chain is not None:
            return self._lower_expr(_str_chain)

        scrutinee_place = self._lower_expr(data["expr"])
        arms = data.get("arms") or []

        ty, _ = infer_expr(ast.Expr("Match", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)

        # What: Pass 2.24q73 -- compute scrutinee type for pattern binding type
        #       propagation. Used by _lower_pattern_binding to resolve variant
        #       field types instead of leaving them as Infer.
        # Why:  Per rustc MIR builder, match-arm bindings get their types from
        #       the scrutinee type (via typeck). Without this, TupleStruct pattern
        #       payloads are untyped and downstream field accesses fail.
        scrutinee_ty_for_binding, _ = infer_expr(data["expr"], self.type_ctx)
        scrutinee_ty_for_binding = self.type_ctx.resolve(scrutinee_ty_for_binding)

        # R215 -- allocate the arm blocks FIRST so they get LOWER block-IDs (earlier
        #   layout) and merge_block gets a HIGHER id (later layout), mirroring _lower_if's
        #   proven then/else/merge-last ordering. The match-result vreg is DEFINED in the
        #   arm blocks and USED at merge_block; compute_liveness models each vreg as a
        #   single [first_def, last_use] interval over the block-ID-ordered instruction
        #   stream and cannot represent used-before-defined-in-layout. With merge created
        #   FIRST (the old order) merge had a LOWER id than the arms, so the result's
        #   physreg was not held reserved across merge and the next operand lowered into
        #   merge (e.g. the RHS const in `(match x {..}) + 5`) reused it, clobbering the
        #   match result (returned 5+5=10, want 10+5=15). Only the block-ID VALUES change;
        #   every CFG edge is identical. Lockstep with mir/lower.ub lower_match.
        arm_blocks = []

        for i, arm in enumerate(arms):
            arm_block = self.body.new_block()
            arm_blocks.append(arm_block)
        merge_block = self.body.new_block()

        # What: F2 -- a match with ANY `if`-guard is REFUTABLE per guarded arm and
        #       must be lowered as a source-order sequential decision list (a jump
        #       table routes each value/tag to ONE arm and cannot express guard-false
        #       fall-through, nor correctly order an irrefutable guarded arm that
        #       PRECEDES a range/literal arm). arm_fail[i] is arm i's guard-false /
        #       next-candidate target (set by the guarded dispatch to arm i+1's test-
        #       entry block; merge_block for the last arm). Guard-free matches keep the
        #       untouched jump-table dispatch. Mirrors mir/lower.ub.
        has_guard = any(getattr(arm, "guard", None) is not None for arm in arms)

        # What: R206 (mirror of mir/lower.ub) -- also use the sequential decision list
        #       when the match has a REFUTABLE COMPOSITE arm (a Tuple / named Struct /
        #       plain single-seg tuple-struct carrying a literal / enum-variant / range
        #       sub-pattern), even with no guard. The jump table skips such composites
        #       (`match (3,4) { (3,4) => 1, (x,_) => x*10 }` returned 30, not 1).
        # Why:  SCOPED -- an all-binding composite stays irrefutable on the untouched
        #       fast path; only composites containing a refutable sub-pattern reroute.
        def _is_refutable_composite(pat):
            # SCOPED (R206): a refutable composite whose sub-patterns are literals /
            # ranges / bindings (reroute_safe). An enum-variant sub-pattern keeps the
            # untouched jump-table path (the bundle's ref-to-cross-file-enum tuples).
            if pat is None:
                return False
            if pat.tag == "Tuple" or pat.tag == "Struct":
                return (not self._pattern_is_irrefutable(pat)) and self._pattern_reroute_safe(pat)
            if pat.tag == "TupleStruct":
                name = self._pattern_struct_name(pat.data or {})
                if name and self.type_ctx.struct_fields.get(name):
                    return (not self._pattern_is_irrefutable(pat)) and self._pattern_reroute_safe(pat)
                # B7 D1: an ENUM-variant tuple-struct carrying a refutable inner
                # sub-pattern (`Outer::X(Inner::A)`) also reroutes to the decision list.
                return self._is_refutable_enum_composite(pat)
            return False
        has_refutable_composite = any(_is_refutable_composite(arm.pattern) for arm in arms)
        use_decision_list = has_guard or has_refutable_composite
        arm_fail = [merge_block for _ in arms]

        # What: Try to resolve all non-wildcard patterns to compile-time tag values.
        # Why:  If all patterns have known tags, use SwitchInt (fast path).
        #       If any pattern has an unknown tag (cross-file enum), fall back to
        #       runtime tag comparison chain. Or-patterns expand to multiple tags
        #       that all route to the same arm block.
        resolved_tags: List[Optional[int]] = []
        # What: Or-pattern multi-tag map: arm_index -> list of resolved tags.
        # Why:  Or-patterns like `A | B | C` produce multiple SwitchInt entries
        #       or multiple runtime comparisons, all targeting the same arm block.
        resolved_or_tags: Dict[int, List[int]] = {}
        has_wildcard_arm = False
        wildcard_arm_idx = -1
        needs_runtime_dispatch = False

        for i, arm in enumerate(arms):
            pat = arm.pattern
            # What: 0.4 -- a bare-Ident catch-all binding arm (`n => ..`) is
            #       irrefutable: it always matches and binds the scrutinee. Treat
            #       it as a catch-all (like Wildcard) so the SwitchInt otherwise
            #       routes to it; _lower_pattern_binding's Ident arm copies the
            #       scrutinee into the bound local. subpat None == a plain binding
            #       (an `@`-subpattern arm is refutable, so excluded). The FIRST
            #       catch-all wins (top-to-bottom arm order).
            _is_bare_ident_catchall = (
                pat is not None and pat.tag == "Ident"
                and (not isinstance(pat.data, dict) or pat.data.get("subpat") is None)
            )
            if pat is None or pat.tag == "Wildcard" or _is_bare_ident_catchall:
                resolved_tags.append(None)
                if not has_wildcard_arm:
                    has_wildcard_arm = True
                    wildcard_arm_idx = i
            elif pat.tag == "Or":
                # What: Or-pattern -- try to resolve all sub-pattern tags.
                # Why:  Each sub-pattern in `A | B | C` needs its own branch entry
                #       pointing to the shared arm block.
                or_tags = self._resolve_or_pattern_variant_tags(pat)
                if or_tags is not None:
                    resolved_or_tags[i] = or_tags
                    resolved_tags.append(None)  # placeholder; dispatch uses or_tags
                else:
                    resolved_tags.append(None)
                    if self._is_enum_variant_pattern(pat):
                        needs_runtime_dispatch = True
            else:
                tag = self._resolve_pattern_variant_tag(pat)
                resolved_tags.append(tag)
                # What: Check if this pattern is an enum variant that needs
                #       runtime dispatch (cross-file, tag not resolvable).
                if tag is None and self._is_enum_variant_pattern(pat):
                    needs_runtime_dispatch = True

        # What: Track the deref'd local for ref-to-field scrutinees.
        # Why:  Pass 2.24q25 -- q24 created deref_tmp for discriminant reads but
        #       did not propagate it to pattern bindings. When the scrutinee is
        #       &struct.field, pattern_source_local holds the loaded enum pointer
        #       so _lower_pattern_binding reads payload fields from the enum, not
        #       from the slot address.
        pattern_source_local = None

        # What: 0.5 -- range-pattern pre-dispatch. A `lo..=hi` / `lo..hi` arm lowers
        #       to `lo <= x && x <= hi` (`<` for the exclusive end), NOT a SwitchInt
        #       equality entry. _resolve_pattern_variant_tag returns None for Range, so
        #       without this a range arm got no SwitchInt entry and fell through to the
        #       wildcard / merge. Emit the bound comparisons here, before the SwitchInt
        #       / runtime dispatch, in top-to-bottom arm order: each range arm does two
        #       sequential boolean tests (lo, then hi) against the scalar scrutinee; a
        #       match jumps to the arm, a miss falls through, and the final fall-through
        #       carries the remaining literal/wildcard arms into the dispatch below.
        #       Mirrors mir/lower.ub's range pre-pass.
        #
        # What: F2 -- a guarded match handles its own ranges inside the sequential
        #       decision list below, so skip this jump-table range pre-dispatch when
        #       any arm is guarded.
        if scrutinee_place and not use_decision_list:
            _scrut_ty_for_range, _ = infer_expr(data["expr"], self.type_ctx)
            _scrut_ty_for_range = self.type_ctx.resolve(_scrut_ty_for_range)
            if _scrut_ty_for_range.tag not in ("Int", "UInt", "Char", "Bool"):
                _scrut_ty_for_range = Ty.mk_int(IntTy.I64)
            for i, arm in enumerate(arms):
                pat = arm.pattern
                if pat is None or pat.tag != "Range":
                    continue
                rdata = pat.data or {}
                lo_pat = rdata.get("lo")
                hi_pat = rdata.get("hi")
                inclusive = bool(rdata.get("inclusive"))

                def _bound_const(bp):
                    if bp is None or not hasattr(bp, "tag"):
                        return None
                    lit = bp.data if bp.tag == "Lit" else None
                    if lit is None or not hasattr(lit, "tag"):
                        return None
                    if lit.tag == "Int":
                        return int(lit.value) if lit.value is not None else 0
                    if lit.tag == "Bool":
                        return 1 if lit.value else 0
                    if lit.tag == "Char":
                        return ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else 0
                    if lit.tag == "Byte":
                        return int(lit.value) if lit.value is not None else 0
                    return None

                lo_val = _bound_const(lo_pat)
                hi_val = _bound_const(hi_pat)

                # What: lo <= x -- on false, skip this range arm.
                if lo_val is not None:
                    ge_tmp = self.body.new_temp(Ty.mk_bool(), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=ge_tmp),
                            Rvalue.binary_op(
                                MirBinOp.LE,
                                Operand.constant(Const.scalar(lo_val, _scrut_ty_for_range)),
                                Operand.copy(scrutinee_place),
                            ),
                            source_info=span,
                        ),
                    )
                    after_lo = self.body.new_block()
                    skip = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(Place(local=ge_tmp)),
                            SwitchTargets(values=[(1, after_lo)], otherwise=skip),
                            source_info=span,
                        ),
                    )
                    self.current_block = after_lo
                    _fall = skip
                else:
                    _fall = None

                # What: x <= hi (inclusive) or x < hi (exclusive). On match, jump to the
                #       arm; on miss, fall through to the next arm's checks.
                if hi_val is not None:
                    hi_op = MirBinOp.LE if inclusive else MirBinOp.LT
                    le_tmp = self.body.new_temp(Ty.mk_bool(), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=le_tmp),
                            Rvalue.binary_op(
                                hi_op,
                                Operand.copy(scrutinee_place),
                                Operand.constant(Const.scalar(hi_val, _scrut_ty_for_range)),
                            ),
                            source_info=span,
                        ),
                    )
                    next_check = self.body.new_block() if _fall is None else _fall
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(Place(local=le_tmp)),
                            SwitchTargets(values=[(1, arm_blocks[i])], otherwise=next_check),
                            source_info=span,
                        ),
                    )
                    self.current_block = next_check
                else:
                    # What: open-ended hi (`lo..`) -- lo<=x suffices.
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.goto(arm_blocks[i], source_info=span),
                    )
                    self.current_block = _fall if _fall is not None else self.body.new_block()

        if scrutinee_place and use_decision_list:
            # What: F2 -- GUARDED MATCH decision list (mirrors mir/lower.ub). Emit
            #       per-arm pattern tests in strict source order; a matching pattern
            #       routes control into arm_blocks[i], where (in the arm-body loop) the
            #       guard is tested after bindings. arm_fail[i] (this arm's guard-false /
            #       next-candidate) is the block where arm i+1's test is emitted, so
            #       guard-false CONTINUES trying the remaining arms -- ultimately the
            #       wildcard/merge. No guarded arm owns a jump-table slot or the
            #       wildcard, so a later same-value/same-tag arm stays reachable.
            _SCALAR_TY_TAGS_G = {"Int", "UInt", "Float", "Bool", "Char"}
            _g_scrut_ty, _ = infer_expr(data["expr"], self.type_ctx)
            _g_scrut_ty = self.type_ctx.resolve(_g_scrut_ty)
            _g_is_scalar = _g_scrut_ty.tag in _SCALAR_TY_TAGS_G
            if _g_is_scalar:
                # Scalar scrutinee: its value IS the discriminant.
                g_dispatch = scrutinee_place
            else:
                # Enum/ADT scrutinee: read the discriminant once, reuse per test.
                _g_discr = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=_g_discr),
                        Rvalue.discriminant(scrutinee_place),
                        source_info=span,
                    ),
                )
                g_dispatch = Place(local=_g_discr)

            def _g_lit_val(litpat):
                # Extract an integer SwitchInt key from a Lit pattern; None if not a
                # scalar literal.
                lit = getattr(litpat, "data", None)
                if lit is None or not hasattr(lit, "tag"):
                    return None
                if lit.tag == "Int":
                    return int(lit.value) if lit.value is not None else 0
                if lit.tag == "Bool":
                    return 1 if lit.value else 0
                if lit.tag == "Char":
                    return ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else None
                if lit.tag == "Byte":
                    return int(lit.value) if lit.value is not None else 0
                return None

            def _g_bound_const(bp):
                if bp is None or not hasattr(bp, "tag"):
                    return None
                lit = bp.data if bp.tag == "Lit" else None
                if lit is None or not hasattr(lit, "tag"):
                    return None
                if lit.tag == "Int":
                    return int(lit.value) if lit.value is not None else 0
                if lit.tag == "Bool":
                    return 1 if lit.value else 0
                if lit.tag == "Char":
                    return ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else 0
                if lit.tag == "Byte":
                    return int(lit.value) if lit.value is not None else 0
                return None

            def _g_emit_range(lo_val, hi_val, inclusive, target_blk):
                # lo <= x -- on false, skip this range arm.
                if lo_val is not None:
                    ge_tmp = self.body.new_temp(Ty.mk_bool(), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=ge_tmp),
                            Rvalue.binary_op(
                                MirBinOp.LE,
                                Operand.constant(Const.scalar(lo_val, Ty.mk_int(IntTy.I64))),
                                Operand.copy(scrutinee_place),
                            ),
                            source_info=span,
                        ),
                    )
                    after_lo = self.body.new_block()
                    skip = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(Place(local=ge_tmp)),
                            SwitchTargets(values=[(1, after_lo)], otherwise=skip),
                            source_info=span,
                        ),
                    )
                    self.current_block = after_lo
                    _fall = skip
                else:
                    _fall = None
                # x <= hi (inclusive) or x < hi (exclusive).
                if hi_val is not None:
                    hi_op = MirBinOp.LE if inclusive else MirBinOp.LT
                    le_tmp = self.body.new_temp(Ty.mk_bool(), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=le_tmp),
                            Rvalue.binary_op(
                                hi_op,
                                Operand.copy(scrutinee_place),
                                Operand.constant(Const.scalar(hi_val, Ty.mk_int(IntTy.I64))),
                            ),
                            source_info=span,
                        ),
                    )
                    next_check = self.body.new_block() if _fall is None else _fall
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(Place(local=le_tmp)),
                            SwitchTargets(values=[(1, target_blk)], otherwise=next_check),
                            source_info=span,
                        ),
                    )
                    self.current_block = next_check
                else:
                    # open-ended hi (`lo..`) -- lo<=x suffices.
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.goto(target_blk, source_info=span),
                    )
                    self.current_block = _fall if _fall is not None else self.body.new_block()

            for gi, garm in enumerate(arms):
                # The block where arm gi's test begins is arm (gi-1)'s guard-false /
                # pattern-miss fall-through target.
                if gi > 0:
                    arm_fail[gi - 1] = self.current_block
                gpat = garm.pattern
                # Irrefutable = Wildcard, bare-Ident, OR an all-irrefutable COMPOSITE
                # binding pattern (Tuple / plain tuple-struct / named struct): always
                # matches -> unconditional Goto, bindings applied before the guard test.
                # Enum variants and refutable composites are handled below / fall through.
                _g_irref = self._pattern_is_irrefutable(gpat)
                if _g_irref:
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.goto(arm_blocks[gi], source_info=span),
                    )
                    self.current_block = self.body.new_block()
                elif gpat.tag == "Range":
                    rdata = gpat.data or {}
                    _g_emit_range(
                        _g_bound_const(rdata.get("lo")),
                        _g_bound_const(rdata.get("hi")),
                        bool(rdata.get("inclusive")),
                        arm_blocks[gi],
                    )
                elif gpat.tag == "Lit":
                    lv = _g_lit_val(gpat)
                    if lv is not None:
                        g_next = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.switch_int(
                                Operand.copy(g_dispatch),
                                SwitchTargets(values=[(lv, arm_blocks[gi])], otherwise=g_next),
                                source_info=span,
                            ),
                        )
                        self.current_block = g_next
                elif gi in resolved_or_tags:
                    g_vals = [(t, arm_blocks[gi]) for t in resolved_or_tags[gi]]
                    g_next = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(g_dispatch),
                            SwitchTargets(values=g_vals, otherwise=g_next),
                            source_info=span,
                        ),
                    )
                    self.current_block = g_next
                elif gpat.tag == "Or":
                    g_or_vals = []
                    for gsub in (gpat.data or []):
                        if gsub is not None and gsub.tag == "Lit":
                            sv = _g_lit_val(gsub)
                            if sv is not None:
                                g_or_vals.append((sv, arm_blocks[gi]))
                    if g_or_vals:
                        g_next = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.switch_int(
                                Operand.copy(g_dispatch),
                                SwitchTargets(values=g_or_vals, otherwise=g_next),
                                source_info=span,
                            ),
                        )
                        self.current_block = g_next
                    for gsub in (gpat.data or []):
                        if gsub is not None and gsub.tag == "Range":
                            sdata = gsub.data or {}
                            _g_emit_range(
                                _g_bound_const(sdata.get("lo")),
                                _g_bound_const(sdata.get("hi")),
                                bool(sdata.get("inclusive")),
                                arm_blocks[gi],
                            )
                else:
                    _g_is_comp = (
                        gpat.tag == "Tuple" or gpat.tag == "Struct"
                        or (gpat.tag == "TupleStruct"
                            and bool(self.type_ctx.struct_fields.get(
                                self._pattern_struct_name(gpat.data or {}))))
                    )
                    g_tag = self._resolve_pattern_variant_tag(gpat)
                    if self._is_refutable_enum_composite(gpat):
                        # B7 D1 -- ENUM-variant tuple-struct with a REFUTABLE inner
                        # sub-pattern (`Outer::X(Inner::A)`). Test the outer discriminant
                        # AND each inner sub-pattern recursively; any mismatch -> g_cnext
                        # (next arm). MUST precede the g_tag branch below, which resolves
                        # ONLY the outer tag and would drop the inner test (first-arm-wins).
                        g_cnext = self.body.new_block()
                        self._emit_pattern_dispatch_test(gpat, scrutinee_place.local, g_cnext, span)
                        self.body.set_terminator(self.current_block,
                            Terminator.goto(arm_blocks[gi], source_info=span))
                        self.current_block = g_cnext
                    elif g_tag is not None:
                        # Same-file enum variant with a compile-time-known tag.
                        g_next = self.body.new_block()
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.switch_int(
                                Operand.copy(g_dispatch),
                                SwitchTargets(values=[(g_tag, arm_blocks[gi])], otherwise=g_next),
                                source_info=span,
                            ),
                        )
                        self.current_block = g_next
                    elif _g_is_comp:
                        # R205 -- REFUTABLE COMPOSITE (a Tuple, a named Struct, or a plain
                        # single-seg tuple-struct) carrying a literal / enum-variant / range
                        # sub-pattern: test each element/field in source order; all match ->
                        # arm_block, any mismatch -> g_cnext (the next arm), preserving
                        # first-match. Bindings applied in the arm-body loop before the guard.
                        g_cnext = self.body.new_block()
                        self._emit_pattern_dispatch_test(gpat, scrutinee_place.local, g_cnext, span)
                        self.body.set_terminator(self.current_block,
                            Terminator.goto(arm_blocks[gi], source_info=span))
                        self.current_block = g_cnext
                    else:
                        # Cross-file enum variant: runtime constructor-call comparison
                        # chain. _extract_pattern_path returns None for irrefutable /
                        # single-seg / non-variant patterns -> nothing emitted (arm
                        # falls through).
                        if gpat.tag == "Or":
                            g_paths = self._extract_or_pattern_paths(gpat)
                        else:
                            _sp = self._extract_pattern_path(gpat)
                            g_paths = [_sp] if _sp is not None else None
                        if g_paths is not None:
                            for g_vpath in g_paths:
                                g_func = Operand.constant(Const.unevaluated(g_vpath))
                                g_vtmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                                g_cont = self.body.new_block()
                                self.body.set_terminator(
                                    self.current_block,
                                    Terminator.call(
                                        func=g_func,
                                        args=[],
                                        destination=Place(local=g_vtmp),
                                        target=g_cont,
                                        source_info=span,
                                    ),
                                )
                                self.current_block = g_cont
                                g_vtag = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                                self.body.push_stmt(
                                    self.current_block,
                                    Statement.assign(
                                        Place(local=g_vtag),
                                        Rvalue.discriminant(Place(local=g_vtmp)),
                                        source_info=span,
                                    ),
                                )
                                g_cmp = self.body.new_temp(Ty.mk_bool(), span)
                                self.body.push_stmt(
                                    self.current_block,
                                    Statement.assign(
                                        Place(local=g_cmp),
                                        Rvalue.binary_op(
                                            MirBinOp.EQ,
                                            Operand.copy(g_dispatch),
                                            Operand.copy(Place(local=g_vtag)),
                                        ),
                                        source_info=span,
                                    ),
                                )
                                g_next = self.body.new_block()
                                self.body.set_terminator(
                                    self.current_block,
                                    Terminator.switch_int(
                                        Operand.copy(Place(local=g_cmp)),
                                        SwitchTargets(values=[(1, arm_blocks[gi])], otherwise=g_next),
                                        source_info=span,
                                    ),
                                )
                                self.current_block = g_next
            # No arm's pattern matched -> merge (non-exhaustive runtime fall-through).
            self.body.set_terminator(
                self.current_block,
                Terminator.goto(merge_block, source_info=span),
            )
        elif scrutinee_place and not needs_runtime_dispatch:
            # What: Fast path -- all tags resolved at compile time. Emit SwitchInt.
            # Why:  For enum types, read the discriminant field. For scalar types
            #       (Int, UInt, Float, Bool, Char), use the value directly -- scalars
            #       are not structs and have no discriminant field to load. Attempting
            #       Rvalue.discriminant on a scalar dereferences a non-struct pointer,
            #       causing SIGSEGV.  (Bug B fix -- Pass 2.24q5)
            scrutinee_ty, _ = infer_expr(data["expr"], self.type_ctx)
            scrutinee_ty = self.type_ctx.resolve(scrutinee_ty)
            _SCALAR_TY_TAGS = {"Int", "UInt", "Float", "Bool", "Char"}
            is_scalar_scrutinee = scrutinee_ty.tag in _SCALAR_TY_TAGS

            if is_scalar_scrutinee:
                # What: Scalar scrutinee -- use value directly as SwitchInt operand.
                # Why:  No discriminant load needed; the value IS the discriminant.
                switch_operand = Operand.copy(scrutinee_place)
            else:
                # What: Enum/ADT scrutinee -- load discriminant field.
                # Why:  Pass 2.24q24 -- if the scrutinee is &struct.field,
                #       the Place's register holds the field SLOT ADDRESS (from
                #       lea_field), not the enum value. Insert a Deref projection
                #       so codegen first loads the enum pointer from the slot,
                #       then reads the discriminant tag from the enum. Without
                #       this, the discriminant load reads the pointer-as-value
                #       which never matches any variant tag.
                discr_scrutinee = scrutinee_place
                if self._scrutinee_is_ref_to_field(data["expr"]):
                    # What: Scrutinee is &struct.field -- behavior depends on
                    #       mutability of the reference.
                    # Why:  Pass 2.24q24/q39 -- for MUTABLE refs, codegen still
                    #       uses LEA_FIELD (slot address), so we need the extra
                    #       Field(0) load to follow the pointer. For IMMUTABLE refs,
                    #       Pass 2.24q39 changed _addr_of_place to emit LOAD_FIELD
                    #       (value), so the register already holds the enum pointer.
                    #       The compensating load would double-deref (reading the
                    #       discriminant as a pointer). Skip it; just set
                    #       pattern_source_local to the scrutinee local directly.
                    scrutinee_ref_is_mut = self._scrutinee_ref_is_mut(data["expr"])
                    if scrutinee_ref_is_mut:
                        # What: Mutable ref -- slot address from LEA_FIELD.
                        # Why:  Load field 0 to get the enum pointer from the slot.
                        deref_tmp = self.body.new_temp(Ty.mk_int(IntTy.I64), span)
                        self.body.push_stmt(
                            self.current_block,
                            Statement.assign(
                                Place(local=deref_tmp),
                                Rvalue.use(Operand.copy(Place(
                                    local=scrutinee_place.local,
                                    projection=scrutinee_place.projection + [
                                        PlaceElem.field(0, Ty.mk_int(IntTy.I64))
                                    ],
                                ))),
                                source_info=span,
                            ),
                        )
                        discr_scrutinee = Place(local=deref_tmp)
                        pattern_source_local = deref_tmp  # Pass 2.24q25
                    else:
                        # What: Immutable ref -- value from LOAD_FIELD (q39).
                        # Why:  Register already holds the enum pointer. Use it
                        #       directly for discriminant read and payload extraction.
                        pattern_source_local = scrutinee_place.local

                discr_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=discr_tmp),
                        Rvalue.discriminant(discr_scrutinee),
                        source_info=span,
                    ),
                )
                switch_operand = Operand.copy(Place(local=discr_tmp))

            values = []
            for i, tag in enumerate(resolved_tags):
                if i in resolved_or_tags:
                    # What: Or-pattern -- emit one (tag, arm_block) per sub-pattern.
                    # Why:  All alternatives in `A | B | C` branch to the same arm.
                    for or_tag in resolved_or_tags[i]:
                        values.append((or_tag, arm_blocks[i]))
                elif tag is not None:
                    values.append((tag, arm_blocks[i]))
            otherwise = merge_block
            if has_wildcard_arm:
                otherwise = arm_blocks[wildcard_arm_idx]
            elif arm_blocks:
                otherwise = arm_blocks[-1]
            targets = SwitchTargets(values=values, otherwise=otherwise)
            self.body.set_terminator(
                self.current_block,
                Terminator.switch_int(
                    switch_operand, targets, source_info=span,
                ),
            )
        elif scrutinee_place and needs_runtime_dispatch:
            # What: Slow path -- some tags unknown. Emit runtime tag comparison.
            # Why:  Cross-file enum variants (e.g. TokenKind::Eof used in lexer.ub
            #       but defined in token.ub) have no compile-time tag. Emit a
            #       chain: for each arm with an enum variant pattern, call the
            #       variant constructor to get a value, read its tag, and compare
            #       against the scrutinee's discriminant. Or-patterns emit one
            #       comparison per sub-pattern, all branching to the same arm block.
            #
            # What: Bug C fix (mirror of mir/lower.ub) -- if the scrutinee is a
            #       DEFINITIVE scalar (Int/UInt/Float/Bool/Char), an enum-variant
            #       pattern can never match it, so the whole constructor-call
            #       comparison chain is dead. Route straight to the wildcard arm
            #       (or merge when none).
            # Why:  This interpreter is memory-safe so it survives Rvalue.discriminant
            #       on a scalar, but the NATIVE self-host codegen lowers that to a
            #       LoadMem [base+0] that dereferences the scalar value as a pointer
            #       -> SIGSEGV (`match 0 { K::A => .. }`, modrm.ub::reg_index). Keep
            #       the two lowerings in lockstep: skip the chain for scalar
            #       scrutinees in both. Observable result is unchanged (the scalar
            #       falls through to the wildcard).
            _scalar_ty_tags_rt = {"Int", "UInt", "Float", "Bool", "Char"}
            _rt_scrutinee_ty, _ = infer_expr(data["expr"], self.type_ctx)
            _rt_scrutinee_ty = self.type_ctx.resolve(_rt_scrutinee_ty)
            _rt_is_scalar = _rt_scrutinee_ty.tag in _scalar_ty_tags_rt
            if _rt_is_scalar:
                # What: Scalar scrutinee -- no variant arm can match. Jump straight
                #       to the wildcard (or merge); skip the constructor-call chain.
                #       The shared arm-lowering loop at the end of _lower_match still
                #       binds/lowers every arm body.
                wildcard_target = (
                    arm_blocks[wildcard_arm_idx] if has_wildcard_arm else merge_block
                )
                self.body.set_terminator(
                    self.current_block,
                    Terminator.goto(wildcard_target, source_info=span),
                )
            else:
                discr_scrutinee = scrutinee_place
                if self._scrutinee_is_ref_to_field(data["expr"]):
                    scrutinee_ref_is_mut = self._scrutinee_ref_is_mut(data["expr"])
                    if scrutinee_ref_is_mut:
                        deref_tmp = self.body.new_temp(Ty.mk_int(IntTy.I64), span)
                        self.body.push_stmt(
                            self.current_block,
                            Statement.assign(
                                Place(local=deref_tmp),
                                Rvalue.use(Operand.copy(Place(
                                    local=scrutinee_place.local,
                                    projection=scrutinee_place.projection + [
                                        PlaceElem.field(0, Ty.mk_int(IntTy.I64))
                                    ],
                                ))),
                                source_info=span,
                            ),
                        )
                        discr_scrutinee = Place(local=deref_tmp)
                        pattern_source_local = deref_tmp  # Pass 2.24q25
                    else:
                        # What: Immutable ref -- value from LOAD_FIELD (q39).
                        pattern_source_local = scrutinee_place.local

                discr_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=discr_tmp),
                        Rvalue.discriminant(discr_scrutinee),
                        source_info=span,
                    ),
                )
                for i, arm in enumerate(arms):
                    pat = arm.pattern
                    _is_bare_ident_catchall = (
                        pat is not None and pat.tag == "Ident"
                        and (not isinstance(pat.data, dict)
                             or pat.data.get("subpat") is None)
                    )
                    if pat is None or pat.tag == "Wildcard" or _is_bare_ident_catchall:
                        # What: Wildcard / bare-Ident catch-all (0.4) -- unconditional
                        #       jump to this arm; its binding copies the scrutinee.
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.goto(arm_blocks[i], source_info=span),
                        )
                        break

                    # What: Collect variant paths for this arm (single or Or-pattern).
                    # Why:  Or-patterns expand to multiple paths, each needing a
                    #       runtime comparison that branches to the same arm block.
                    if pat.tag == "Or":
                        variant_paths = self._extract_or_pattern_paths(pat)
                    else:
                        single_path = self._extract_pattern_path(pat)
                        variant_paths = [single_path] if single_path is not None else None

                    if variant_paths is not None:
                        for vpath in variant_paths:
                            # What: Call the variant constructor to get a runtime value.
                            func_op = Operand.constant(Const.unevaluated(vpath))
                            variant_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                            call_cont = self.body.new_block()
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.call(
                                    func=func_op,
                                    args=[],
                                    destination=Place(local=variant_tmp),
                                    target=call_cont,
                                    source_info=span,
                                ),
                            )
                            self.current_block = call_cont

                            # What: Read the variant's discriminant (field 0).
                            variant_tag = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                            self.body.push_stmt(
                                self.current_block,
                                Statement.assign(
                                    Place(local=variant_tag),
                                    Rvalue.discriminant(Place(local=variant_tmp)),
                                    source_info=span,
                                ),
                            )

                            # What: Compare scrutinee discriminant to this variant's tag.
                            # Why:  Each Or-alternative gets its own comparison; match
                            #       on any one jumps to the shared arm block.
                            cmp_tmp = self.body.new_temp(Ty.mk_bool(), span)
                            self.body.push_stmt(
                                self.current_block,
                                Statement.assign(
                                    Place(local=cmp_tmp),
                                    Rvalue.binary_op(
                                        MirBinOp.EQ,
                                        Operand.copy(Place(local=discr_tmp)),
                                        Operand.copy(Place(local=variant_tag)),
                                    ),
                                    source_info=span,
                                ),
                            )
                            next_check = self.body.new_block()
                            targets = SwitchTargets(
                                values=[(1, arm_blocks[i])],
                                otherwise=next_check,
                            )
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.switch_int(
                                    Operand.copy(Place(local=cmp_tmp)), targets,
                                    source_info=span,
                                ),
                            )
                            self.current_block = next_check
                    elif i in resolved_or_tags:
                        # What: Or-pattern with compile-time-known tags in runtime path.
                        # Why:  Some Or sub-patterns may have resolved tags even when
                        #       other arms forced runtime dispatch.
                        for or_tag in resolved_or_tags[i]:
                            next_check = self.body.new_block()
                            targets = SwitchTargets(
                                values=[(or_tag, arm_blocks[i])],
                                otherwise=next_check,
                            )
                            self.body.set_terminator(
                                self.current_block,
                                Terminator.switch_int(
                                    Operand.copy(Place(local=discr_tmp)), targets,
                                    source_info=span,
                                ),
                            )
                            self.current_block = next_check
                    elif resolved_tags[i] is not None:
                        # What: Compile-time-known tag (literal pattern, same-file enum).
                        next_check = self.body.new_block()
                        targets = SwitchTargets(
                            values=[(resolved_tags[i], arm_blocks[i])],
                            otherwise=next_check,
                        )
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.switch_int(
                                Operand.copy(Place(local=discr_tmp)), targets,
                                source_info=span,
                            ),
                        )
                        self.current_block = next_check
                    else:
                        # What: Unknown pattern -- fall through to next check.
                        pass

                # What: If we didn't hit a wildcard, jump to merge (exhaustive match assumed).
                if not has_wildcard_arm:
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.goto(merge_block, source_info=span),
                    )
        else:
            if arm_blocks:
                self.body.set_terminator(
                    self.current_block, Terminator.goto(arm_blocks[0], source_info=span),
                )

        # What: Lower each arm.
        # Why:  Pass 2.24q25 -- use pattern_source_local (the deref'd enum pointer)
        #       when scrutinee is &struct.field, so payload extraction reads from the
        #       enum allocation rather than from the slot address.
        for i, arm in enumerate(arms):
            self.current_block = arm_blocks[i]
            if arm.pattern and scrutinee_place:
                binding_local = pattern_source_local if pattern_source_local is not None else scrutinee_place.local
                # What: R249 -- DIVERGENT-POSITION OR-PATTERN re-dispatch prologue.
                # Why:  `E::A(x,_,_) | E::B(_,x,_) | E::C(_,_,x)` binds the SAME
                #       name from a DIFFERENT field per alternative, but there is
                #       ONE block per ARM (never per alternative) and the binding
                #       was lowered ONCE from subs[0] -- so every alternative read
                #       alternative 0's slot (measured: A=1 B=4 C=7; rustc: 1/5/9).
                #
                #       The fix is a re-dispatch prologue INSIDE arm_blocks[i]: the
                #       scrutinee place is still live here, so Rvalue::discriminant
                #       is simply RE-EMITTED (no reliance on a discr temp crossing
                #       blocks, which matters under the single-interval regalloc
                #       model). Alternative 0 is declared+assigned in the arm block
                #       exactly as today and reached via `otherwise`; each other
                #       alternative gets a small block that RE-ASSIGNS the same
                #       locals from ITS OWN field, then joins.
                #
                #       Staying inside arm_blocks[i] means ONE implementation
                #       covers all three dispatch paths (fast table, guarded F2,
                #       runtime constructor-compare) and none of arm_blocks'
                #       ~6 consumers, `otherwise`, wildcard_target or arm_fail[]
                #       are touched.
                #
                #       GATED on positional divergence: when every alternative
                #       agrees (today's UNIVERSAL case -- verified zero divergent
                #       or-patterns exist in the compiler's own .ub sources) this
                #       is skipped entirely and the emitted MIR is byte-identical.
                _div = self._or_divergent_positions(arm.pattern)
                if _div and os.environ.get("UBELOER_ORPAT_REPORT"):
                    sys.stderr.write(
                        "ORPAT-DIVERGENT arm=%d names=%s tags=%s\n"
                        % (i, sorted(_div.keys()), resolved_or_tags.get(i))
                    )
                _or_subs = (arm.pattern.data or []) if _div else []
                _or_tags = resolved_or_tags.get(i) if _div else None
                if _div and (not _or_tags or len(_or_tags) != len(_or_subs)):
                    # What: The one genuine gap -- no compile-time tag for some
                    #       alternative (cross-file enum / unresolved variant), so
                    #       the prologue cannot be built by tag compare. REFUSE
                    #       LOUDLY for this NARROW combination only rather than
                    #       silently emitting the known-wrong binding.
                    raise LowerError(
                        "R249: or-pattern alternatives bind %s at DIFFERENT field "
                        "positions but their variant tags are not resolvable at "
                        "compile time (cross-file enum?); cannot emit the "
                        "re-dispatch prologue" % sorted(_div.keys()),
                        span=span,
                    )
                if _div:
                    # R252: ALTERNATIVE 0 IS GUARDED TOO -- one block per
                    # alternative INCLUDING the first, never an unconditional
                    # pre-assignment. See the note above the rebind loop below.
                    _join_blk = self.body.new_block()
                    _alt_blks = []
                    for _k in range(len(_or_subs)):
                        _alt_blks.append(self.body.new_block())
                    _d_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=_d_tmp),
                            Rvalue.discriminant(Place(local=binding_local)),
                            source_info=span,
                        ),
                    )
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(Place(local=_d_tmp)),
                            SwitchTargets(
                                values=[(_or_tags[_k], _alt_blks[_k])
                                        for _k in range(len(_or_subs))],
                                otherwise=_join_blk,
                            ),
                            source_info=span,
                        ),
                    )
                    # What: R252 -- lower EVERY alternative's binding inside its
                    #       OWN tag-guarded block. Alternative 0 runs in NORMAL
                    #       mode (it REGISTERS the locals -- new_local /
                    #       name_to_local / type_ctx bind / StorageLive -- exactly
                    #       once, and before any rebind block is lowered, so the
                    #       rebinds find those locals already present).
                    #       Alternatives 1..n re-ASSIGN the same locals from THEIR
                    #       OWN path.
                    # Why:  R249 emitted alternative 0's binding UNCONDITIONALLY,
                    #       ahead of the SwitchInt, and let `otherwise` fall into
                    #       it. For a FLAT pattern that is a single Field copy:
                    #       reading another alternative's slot yields a wrong i64
                    #       that the rebind then overwrites -- harmless. For a
                    #       NESTED pattern it is a projection CHAIN whose second
                    #       link DEREFERENCES the first. On `E::B(10, W(20))`
                    #       alternative 0's chain reads slot 1 (the i64 10) and
                    #       projects THROUGH it -- a wild deref of address 10,
                    #       executed BEFORE dispatch could route anywhere.
                    #       MEASURED: EXIT 139 / SIGSEGV, and it fired even with
                    #       the divergence gate correctly ON, because the crash is
                    #       in the unconditional pre-assignment, not in the gate.
                    #       Guarding alternative 0 removes the only unconditional
                    #       binding, so no alternative's projection chain is ever
                    #       walked against a value of a different variant.
                    #       `otherwise` now reaches join_blk binding NOTHING; it is
                    #       unreachable regardless, since this arm is entered only
                    #       when some alternative's tag matched.
                    for _k in range(len(_or_subs)):
                        self.current_block = _alt_blks[_k]
                        self._lower_pattern_binding(
                            _or_subs[_k], binding_local, span,
                            expected_ty=scrutinee_ty_for_binding,
                            rebind_only=(_k > 0),
                        )
                        self.body.set_terminator(
                            self.current_block,
                            Terminator.goto(_join_blk, source_info=span),
                        )
                    self.current_block = _join_blk
                else:
                    self._lower_pattern_binding(arm.pattern, binding_local, span,
                                                expected_ty=scrutinee_ty_for_binding)
            # What: F2 -- GUARD TEST (mirrors mir/lower.ub). A guarded arm's pattern
            #       matched (control reached arm_blocks[i]) and its bindings are now
            #       applied (the guard may reference them). Lower the guard to a bool
            #       and branch: TRUE -> the arm body (as today); FALSE -> arm_fail[i],
            #       the next-candidate test (source-order first-match fall-through).
            _guard = getattr(arm, "guard", None)
            if _guard is not None:
                g_op = self._lower_expr(_guard)
                if g_op is not None:
                    g_body_blk = self.body.new_block()
                    self.body.set_terminator(
                        self.current_block,
                        Terminator.switch_int(
                            Operand.copy(g_op),
                            SwitchTargets(values=[(1, g_body_blk)], otherwise=arm_fail[i]),
                            source_info=span,
                        ),
                    )
                    self.current_block = g_body_blk
            if arm.body:
                arm_place = self._lower_expr(arm.body)
                if arm_place:
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=result),
                            Rvalue.use(Operand.copy(arm_place)),
                            source_info=span,
                        ),
                    )
            self.body.set_terminator(self.current_block, Terminator.goto(merge_block, source_info=span))

        self.current_block = merge_block
        return Place(local=result)

    def _is_enum_variant_pattern(self, pat: ast.Pattern) -> bool:
        """
        What: Check if a pattern looks like an enum variant (Enum::Variant form).
        Why:  Used to decide whether a match needs runtime tag dispatch.
              For Or-patterns, returns True if ANY sub-pattern is an enum variant,
              because the entire arm needs runtime dispatch if any alternative does.
        """
        if pat.tag == "Or":
            # What: Or-pattern -- check each sub-pattern.
            # Why:  `TokenKind::Ident(_) | TokenKind::Self_` is an Or of enum variants.
            return any(self._is_enum_variant_pattern(sub) for sub in (pat.data or []))
        if pat.tag == "Path":
            path = pat.data
            if path and hasattr(path, "segments") and len(path.segments) >= 2:
                return True
        if pat.tag == "TupleStruct":
            data = pat.data
            if data and "path" in data:
                path = data["path"]
                if path and hasattr(path, "segments") and len(path.segments) >= 2:
                    return True
        return False

    def _pattern_is_irrefutable(self, pat) -> bool:
        """
        What: F2 -- true iff `pat` ALWAYS matches (only destructures + binds), so a
              guarded arm with this pattern can be entered unconditionally and its
              guard decides the fall-through. Mirrors mir/lower.ub::pattern_is_irrefutable.
        Why:  The guarded-match decision list must classify a Tuple / plain single-seg
              tuple-struct / named-struct binding pattern the SAME as Wildcard|Ident --
              an unconditional Goto -- or a guarded `(x,y)`/`S{a,b}` arm falls through to
              merge and returns garbage. An enum-variant pattern (Some(x), E::V(..)) and a
              composite carrying a refutable sub-pattern are REFUTABLE -> False.
        """
        if pat is None:
            return True
        if pat.tag == "Wildcard":
            return True
        if pat.tag == "Ident":
            return (not isinstance(pat.data, dict)) or pat.data.get("subpat") is None
        if pat.tag == "Tuple":
            return all(self._pattern_is_irrefutable(s) for s in (pat.data or []))
        if pat.tag == "TupleStruct":
            data = pat.data or {}
            name = self._pattern_struct_name(data)
            if not name or not self.type_ctx.struct_fields.get(name):
                return False  # enum variant (Some/Ok/E::V) or unknown -> refutable
            return all(self._pattern_is_irrefutable(s) for s in (data.get("pats") or []))
        if pat.tag == "Struct":
            data = pat.data or {}
            name = self._pattern_struct_name(data)
            if not name or not self.type_ctx.struct_fields.get(name):
                return False  # 2-seg enum struct variant or unknown -> refutable
            for fp in (data.get("fields") or []):
                sub = fp.get("pattern") if isinstance(fp, dict) else getattr(fp, "pattern", None)
                if not self._pattern_is_irrefutable(sub):
                    return False
            return True
        if pat.tag == "Ref":
            # What: `&pat` is irrefutable exactly when its INNER pattern is --
            #       `&q` against a `&i64` ALWAYS matches (a destructure, not a
            #       test), which is rustc's rule too.
            # Why:  Ref used to fall to the `return False` below, so a `&q` arm
            #       was REFUTABLE and the match built a separate arm block; the
            #       pre-dispatch binding ran in the ENTRY block while the arm
            #       body read a SECOND registration of `q` whose assignment sits
            #       in the block the entry block jumps PAST. Mirrors
            #       mir/lower.ub::pattern_is_irrefutable.
            data = pat.data
            inner = data.get("pat") if isinstance(data, dict) else None
            return self._pattern_is_irrefutable(inner)
        return False

    def _pattern_reroute_safe(self, pat) -> bool:
        """
        What: R206 (mirror of mir/lower.ub::pattern_reroute_safe) -- True only for patterns
              built from bindings / wildcards / scalar literals / ranges and all-safe
              composites. An ENUM-VARIANT sub-pattern (Path / 2-seg TupleStruct / Some-Ok-Err)
              or an Or returns False, so the guard-free trigger reroutes ONLY literal/range
              composites and leaves enum-bearing composites on the untouched jump table.
        """
        if pat is None:
            return True
        if pat.tag == "Wildcard":
            return True
        if pat.tag == "Ident":
            return (not isinstance(pat.data, dict)) or pat.data.get("subpat") is None
        if pat.tag == "Lit" or pat.tag == "Range":
            return True
        if pat.tag == "Tuple":
            return all(self._pattern_reroute_safe(s) for s in (pat.data or []))
        if pat.tag == "Struct":
            data = pat.data or {}
            name = self._pattern_struct_name(data)
            if not name or not self.type_ctx.struct_fields.get(name):
                return False
            for fp in (data.get("fields") or []):
                sub = fp.get("pattern") if isinstance(fp, dict) else getattr(fp, "pattern", None)
                if not self._pattern_reroute_safe(sub):
                    return False
            return True
        if pat.tag == "TupleStruct":
            data = pat.data or {}
            name = self._pattern_struct_name(data)
            is_plain = bool(name) and bool(self.type_ctx.struct_fields.get(name))
            if not is_plain and self._resolve_pattern_variant_tag(pat) is None:
                return False
            return all(self._pattern_reroute_safe(s) for s in (data.get("pats") or []))
        if pat.tag == "Path":
            return self._resolve_pattern_variant_tag(pat) is not None
        return False

    def _is_refutable_enum_composite(self, pat) -> bool:
        """
        What: B7 D1 -- True iff `pat` is an ENUM-VARIANT tuple-struct pattern
              (`Outer::X(..)`, `Some(..)`) whose OUTER tag resolves at compile time
              AND that carries at least one REFUTABLE inner sub-pattern (a nested
              enum variant, literal, range, or nested tuple-struct), with every inner
              sub-pattern reroute-safe.
        Why:  Such an arm cannot ride the outer-tag jump table -- two arms sharing the
              same outer tag (`Outer::X(Inner::A)` vs `Outer::X(Inner::B)`) collapse to
              one SwitchInt slot so the first wins and the inner sub-pattern is never
              tested. These arms must route to the sequential decision list, where
              _emit_pattern_dispatch_test recursively tests each inner sub-pattern
              (project field(i+1) + read its discriminant / literal). A bare binding
              inner (`Some(x)`, `Outer::X(y)`) is irrefutable -> stays on the fast
              jump table (no inner test needed, no perf regression). Mirrors
              mir/lower.ub::is_refutable_enum_composite.
        """
        if pat is None or pat.tag != "TupleStruct":
            return False
        # Plain (non-variant) tuple structs are handled by _is_refutable_composite.
        name = self._pattern_struct_name(pat.data or {})
        if name and self.type_ctx.struct_fields.get(name):
            return False
        # Must be a resolvable enum variant (outer tag known at compile time).
        if self._resolve_pattern_variant_tag(pat) is None:
            return False
        pats = (pat.data or {}).get("pats") or []
        any_refutable = any(not self._pattern_is_irrefutable(s) for s in pats)
        all_safe = all(self._pattern_reroute_safe(s) for s in pats)
        return any_refutable and all_safe

    def _emit_pattern_dispatch_test(self, pat, source_local, fail_block, span) -> None:
        """
        What: R205 mirror of mir/lower.ub::emit_pattern_dispatch_test. Emit the per-
              element/field match TEST for a (possibly REFUTABLE) pattern against the
              value in source_local, for the GUARDED decision list. On a full match
              self.current_block is advanced; on ANY sub-pattern mismatch control branches
              to fail_block. Bindings are NOT emitted here (the arm-body loop does that).
        """
        if self._pattern_is_irrefutable(pat):
            return
        tag = pat.tag
        if tag == "Lit":
            lit = getattr(pat, "data", None)
            lv = None
            if lit is not None and hasattr(lit, "tag"):
                if lit.tag == "Int":
                    lv = int(lit.value) if lit.value is not None else 0
                elif lit.tag == "Bool":
                    lv = 1 if lit.value else 0
                elif lit.tag == "Char":
                    lv = ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else None
                elif lit.tag == "Byte":
                    lv = int(lit.value) if lit.value is not None else None
            if lv is not None:
                cont = self.body.new_block()
                self.body.set_terminator(self.current_block, Terminator.switch_int(
                    Operand.copy(Place(local=source_local)),
                    SwitchTargets(values=[(lv, cont)], otherwise=fail_block), source_info=span))
                self.current_block = cont
            else:
                self.body.set_terminator(self.current_block, Terminator.goto(fail_block, source_info=span))
                self.current_block = self.body.new_block()
        elif tag == "Range":
            rdata = pat.data or {}
            def _bc(bp):
                if bp is None or not hasattr(bp, "tag"):
                    return None
                lit = bp.data if bp.tag == "Lit" else None
                if lit is None or not hasattr(lit, "tag"):
                    return None
                if lit.tag == "Int":
                    return int(lit.value) if lit.value is not None else 0
                if lit.tag == "Bool":
                    return 1 if lit.value else 0
                if lit.tag == "Char":
                    return ord(lit.value) if isinstance(lit.value, str) and len(lit.value) == 1 else 0
                if lit.tag == "Byte":
                    return int(lit.value) if lit.value is not None else 0
                return None
            lo = _bc(rdata.get("lo"))
            hi = _bc(rdata.get("hi"))
            inc = bool(rdata.get("inclusive"))
            if lo is not None:
                ge = self.body.new_temp(Ty.mk_bool(), span)
                self.body.push_stmt(self.current_block, Statement.assign(Place(local=ge),
                    Rvalue.binary_op(MirBinOp.LE, Operand.constant(Const.scalar(lo, Ty.mk_int(IntTy.I64))),
                                     Operand.copy(Place(local=source_local))), source_info=span))
                cont = self.body.new_block()
                self.body.set_terminator(self.current_block, Terminator.switch_int(Operand.copy(Place(local=ge)),
                    SwitchTargets(values=[(1, cont)], otherwise=fail_block), source_info=span))
                self.current_block = cont
            if hi is not None:
                op = MirBinOp.LE if inc else MirBinOp.LT
                le = self.body.new_temp(Ty.mk_bool(), span)
                self.body.push_stmt(self.current_block, Statement.assign(Place(local=le),
                    Rvalue.binary_op(op, Operand.copy(Place(local=source_local)),
                                     Operand.constant(Const.scalar(hi, Ty.mk_int(IntTy.I64)))), source_info=span))
                cont = self.body.new_block()
                self.body.set_terminator(self.current_block, Terminator.switch_int(Operand.copy(Place(local=le)),
                    SwitchTargets(values=[(1, cont)], otherwise=fail_block), source_info=span))
                self.current_block = cont
        elif tag == "Tuple":
            for i, sub in enumerate(pat.data or []):
                if self._pattern_is_irrefutable(sub):
                    continue
                ft = self.body.new_temp(self.type_ctx.fresh_infer(), span)
                self.body.push_stmt(self.current_block, Statement.assign(Place(local=ft),
                    Rvalue.use(Operand.copy(Place(local=source_local,
                        projection=[PlaceElem.field(i, Ty.mk_unit())]))), source_info=span))
                self._emit_pattern_dispatch_test(sub, ft, fail_block, span)
        elif tag == "Struct":
            data = pat.data or {}
            decl = self.type_ctx.struct_fields.get(self._pattern_struct_name(data)) or []
            name_to_idx = {fn: idx for idx, (fn, _ft) in enumerate(decl)}
            for fp in (data.get("fields") or []):
                fname = fp.get("name") if isinstance(fp, dict) else getattr(fp, "name", None)
                sub = fp.get("pattern") if isinstance(fp, dict) else getattr(fp, "pattern", None)
                if fname is None or sub is None:
                    continue
                if self._pattern_is_irrefutable(sub):
                    continue
                idx = name_to_idx.get(fname)
                if idx is None:
                    continue
                ft = self.body.new_temp(self.type_ctx.fresh_infer(), span)
                self.body.push_stmt(self.current_block, Statement.assign(Place(local=ft),
                    Rvalue.use(Operand.copy(Place(local=source_local,
                        projection=[PlaceElem.field(idx, Ty.mk_unit())]))), source_info=span))
                self._emit_pattern_dispatch_test(sub, ft, fail_block, span)
        elif tag == "TupleStruct":
            data = pat.data or {}
            pats = data.get("pats") or []
            name = self._pattern_struct_name(data)
            is_plain = bool(name) and bool(self.type_ctx.struct_fields.get(name))
            if is_plain:
                for i, sub in enumerate(pats):
                    if self._pattern_is_irrefutable(sub):
                        continue
                    ft = self.body.new_temp(self.type_ctx.fresh_infer(), span)
                    self.body.push_stmt(self.current_block, Statement.assign(Place(local=ft),
                        Rvalue.use(Operand.copy(Place(local=source_local,
                            projection=[PlaceElem.field(i, Ty.mk_unit())]))), source_info=span))
                    self._emit_pattern_dispatch_test(sub, ft, fail_block, span)
            else:
                vtag = self._resolve_pattern_variant_tag(pat)
                if vtag is not None:
                    dt = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                    self.body.push_stmt(self.current_block, Statement.assign(Place(local=dt),
                        Rvalue.discriminant(Place(local=source_local)), source_info=span))
                    cont = self.body.new_block()
                    self.body.set_terminator(self.current_block, Terminator.switch_int(Operand.copy(Place(local=dt)),
                        SwitchTargets(values=[(vtag, cont)], otherwise=fail_block), source_info=span))
                    self.current_block = cont
                    for i, sub in enumerate(pats):
                        if self._pattern_is_irrefutable(sub):
                            continue
                        ft = self.body.new_temp(self.type_ctx.fresh_infer(), span)
                        self.body.push_stmt(self.current_block, Statement.assign(Place(local=ft),
                            Rvalue.use(Operand.copy(Place(local=source_local,
                                projection=[PlaceElem.field(i + 1, Ty.mk_unit())]))), source_info=span))
                        self._emit_pattern_dispatch_test(sub, ft, fail_block, span)
                else:
                    self.body.set_terminator(self.current_block, Terminator.goto(fail_block, source_info=span))
                    self.current_block = self.body.new_block()
        elif tag == "Path":
            vtag = self._resolve_pattern_variant_tag(pat)
            if vtag is not None:
                dt = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
                self.body.push_stmt(self.current_block, Statement.assign(Place(local=dt),
                    Rvalue.discriminant(Place(local=source_local)), source_info=span))
                cont = self.body.new_block()
                self.body.set_terminator(self.current_block, Terminator.switch_int(Operand.copy(Place(local=dt)),
                    SwitchTargets(values=[(vtag, cont)], otherwise=fail_block), source_info=span))
                self.current_block = cont
            else:
                self.body.set_terminator(self.current_block, Terminator.goto(fail_block, source_info=span))
                self.current_block = self.body.new_block()
        else:
            self.body.set_terminator(self.current_block, Terminator.goto(fail_block, source_info=span))
            self.current_block = self.body.new_block()

    def _pattern_struct_name(self, data: dict) -> str:
        """
        What: The type name of a SINGLE-SEGMENT TupleStruct/Struct pattern -- the
              key used to look the struct up in struct_fields. Returns "" for a
              multi-segment path.
        Why:  R197 BUG-G -- a plain tuple/named struct pattern is ALWAYS a single
              segment (`Report(a,b)`, `S{p,q}`); a 2-segment `E::V(..)`/`E::V{..}`
              is ALWAYS an enum variant. The single-segment guard is REQUIRED: an
              enum variant's LAST segment routinely collides with a struct name
              (e.g. `Ty::Path(..)` vs the parser's `struct Path`), so keying on the
              last segment would misclassify every such variant as a plain (tagless)
              struct and read its payload at the wrong offset.
        """
        path = data.get("path") if isinstance(data, dict) else None
        if path is not None and hasattr(path, "segments") and len(path.segments) == 1:
            seg = path.segments[0]
            return seg.ident if hasattr(seg, "ident") else str(seg)
        return ""

    def _tuple_struct_field_tys(self, data: dict) -> List[Ty]:
        """
        What: Positional field types of a PLAIN (non-variant) tuple struct, read
              from the struct_fields registry -- the SAME source `s.0`/`s.p`
              field access uses (_resolve_field_index).
        Why:  R197 BUG-G1 -- a plain tuple struct is NOT in the enum-variant
              registry, so _resolve_tuple_struct_variant_fields returns []. Its
              fields register as `_0`,`_1`,... under the struct's bare name.
        """
        decl = self.type_ctx.struct_fields.get(self._pattern_struct_name(data))
        if not decl:
            return []
        return [fty for (_fname, fty) in decl]

    def _extract_path_name(self, expr: ast.Expr) -> Optional[str]:
        """
        What: Extract the bare name from a single-segment Path expression.
        Why:  Pass 2.24q6 -- used by _lower_assign to detect assignments to static
              mut variables. Returns the ident string for single-segment paths (e.g.,
              "__last_read_len"), None for multi-segment or non-path expressions.
        """
        if expr.tag != "Path":
            return None
        path = expr.data
        if path and hasattr(path, "segments") and path.segments:
            if len(path.segments) == 1:
                return path.segments[0].ident
        return None

    def _extract_pattern_path(self, pat: ast.Pattern) -> Optional[str]:
        """
        What: Extract the qualified path string from an enum variant pattern.
        Why:  Used by runtime tag dispatch to call the variant constructor.
        Returns: "EnumName::VariantName" or None.
        """
        if pat.tag == "Path":
            path = pat.data
            if path and hasattr(path, "segments") and len(path.segments) >= 2:
                return "::".join(seg.ident for seg in path.segments)
        if pat.tag == "TupleStruct":
            data = pat.data
            if data and "path" in data:
                path = data["path"]
                if path and hasattr(path, "segments") and len(path.segments) >= 2:
                    return "::".join(seg.ident for seg in path.segments)
        # What: Or-patterns return None here; caller uses _extract_or_pattern_paths.
        return None

    def _extract_or_pattern_paths(self, pat: ast.Pattern) -> Optional[List[str]]:
        """
        What: Extract qualified path strings from all sub-patterns in an Or-pattern.
        Why:  Runtime dispatch for `A | B | C` needs to call each variant constructor
              separately and compare the scrutinee's discriminant against each.
        Returns: List of paths, or None if any sub-pattern has no extractable path.
        """
        if pat.tag != "Or":
            path = self._extract_pattern_path(pat)
            return [path] if path is not None else None
        sub_pats = pat.data or []
        paths: List[str] = []
        for sub in sub_pats:
            p = self._extract_pattern_path(sub)
            if p is None:
                return None
            paths.append(p)
        return paths if paths else None

    def _lower_break(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """What: Lower break to a goto to the after-loop block."""
        if self.loop_stack:
            _, after = self.loop_stack[-1]
            if data and data.get("expr"):
                self._lower_expr(data["expr"])
            self.body.set_terminator(self.current_block, Terminator.goto(after, source_info=span))
        else:
            self.body.set_terminator(self.current_block, Terminator.unreachable(source_info=span))
        # What: Create a dead block for subsequent unreachable code.
        dead = self.body.new_block()
        self.current_block = dead
        return None

    def _lower_continue(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """What: Lower continue to a goto to the loop header."""
        if self.loop_stack:
            header, _ = self.loop_stack[-1]
            self.body.set_terminator(self.current_block, Terminator.goto(header, source_info=span))
        else:
            self.body.set_terminator(self.current_block, Terminator.unreachable(source_info=span))
        dead = self.body.new_block()
        self.current_block = dead
        return None

    def _lower_return(self, data: dict, span: Optional[Span]) -> Optional[Place]:
        """What: Lower return to assign to _0 + Return terminator."""
        if data and data.get("expr"):
            ret_place = self._lower_expr(data["expr"])
            if ret_place:
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=0),
                        Rvalue.use(Operand.copy(ret_place)),
                        source_info=span,
                    ),
                )
        self.body.set_terminator(self.current_block, Terminator.return_(source_info=span))
        dead = self.body.new_block()
        self.current_block = dead
        return None

    def _lower_ref(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower & / &mut expression to Rvalue::Ref.
        Why:  Pass 2.24q3 fix -- when the inner expression is a field access
              (tag=="Field"), we must use _lower_field_place to preserve the
              field projection in the resulting Place. Previously this called
              generic _lower_expr which routes to _lower_field, which COPIES
              the field value into a temp (losing the projection). The Ref then
              points to the temp, not the original field -- so mutations through
              the reference modify the temp, not the struct field. This caused
              std::mem::replace(&mut self.buckets, new) to receive a pointer to
              a VALUE copy rather than the field address, producing a segfault.
        """
        inner_expr = data["expr"]
        is_mut = data.get("is_mut", False)
        mut = Mutability.MUT if is_mut else Mutability.IMMUT

        # What: Check if the inner expression is a field access.
        # Why:  Pass 2.24q3 -- field accesses need _lower_field_place to
        #       preserve the field projection in the Place. Without this, &mut
        #       self.field produces a ref to a copy of the field value, not to
        #       the field itself. This caused std::mem::replace to segfault.
        #       Both mutable and immutable refs use _lower_field_place so that
        #       codegen emits LEA_FIELD (slot address). The address-vs-value
        #       distinction is handled downstream in _addr_of_place.
        if (hasattr(inner_expr, "tag") and inner_expr.tag == "Field"
                and hasattr(inner_expr, "data")):
            inner_place = self._lower_field_place(inner_expr.data, inner_expr.span)
        else:
            inner_place = self._lower_expr(inner_expr)

        if inner_place is None:
            inner_place = Place(local=self.body.new_temp(Ty.mk_unit(), span))

        inner_ty = self.body.locals[inner_place.local].ty
        ref_ty = Ty.mk_ref(Region(), inner_ty, mut)
        tmp = self.body.new_temp(ref_ty, span)

        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.ref(Region(), mut, inner_place),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_deref(self, inner: Any, span: Optional[Span]) -> Place:
        """What: Lower *expr to a Place with Deref projection.

        Pass 2.24q97: only add Deref projection when the inner type IS actually
        a reference/pointer. For non-reference types (scalars bound from enum
        payloads via match patterns like `IntLit(v) => *v` where MIR creates
        `v: i64` rather than `&i64`), the source-level `*v` is a no-op. Adding
        Deref would emit `LOAD_MEM(_, value, 0)` which derefs the scalar value
        as a pointer -> SIGSEGV at si_addr=value (e.g., 0x2a for `*42`).
        """
        # item K (R219): decide the pointer-value-hashmap deref elision from the source AST
        # BEFORE lowering the inner (mirrors lower.ub lower_deref; kept up front for symmetry).
        _elide_ptr_deref = self._deref_hashmap_ptrval(inner)
        if isinstance(inner, ast.Expr):
            inner_place = self._lower_expr(inner)
        else:
            inner_place = self._lower_expr(inner)

        if inner_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        inner_ty = self.body.locals[inner_place.local].ty
        resolved = self.type_ctx.resolve(inner_ty)
        if (not inner_place.projection
                and resolved.tag != "Ref"
                and resolved.tag != "RawPtr"):
            return inner_place
        # item K (R219): `*<hashmap>.get(&k).unwrap()/.expect()` (or get_mut) on a POINTER-valued
        # map -- the payload already IS a valid &V; return the inner place AS-IS (still typed &V)
        # instead of a fresh owned-V temp, so String/str/Vec consumers read THROUGH the pointer
        # (an owned-String temp is {..,len@8}-shaped and would be misread). A scalar V is boxed
        # and falls through to the real Deref below (unbox). .ub/.py LOCKSTEP with lower.ub.
        if _elide_ptr_deref:
            return inner_place
        target_ty = Ty.mk_unit()
        if resolved.tag in ("Ref", "RawPtr"):
            _, target_ty, _ = resolved.data

        tmp = self.body.new_temp(target_ty, span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.copy(Place(
                    local=inner_place.local,
                    projection=inner_place.projection + [PlaceElem.deref()],
                ))),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _deref_hashmap_ptrval(self, e: Any) -> bool:
        """What: item K (R219) -- true iff `e` (the operand of a deref) is
        `m.get(&k).unwrap()`/`.expect()`/`m.get_mut(&k).unwrap()` whose get/get_mut HashMap
        receiver has a POINTER value type (String/Vec/struct/enum/&T -- NOT a boxable scalar).
        Such a V is stored RAW, so the payload IS a valid &V and the terminal `*` must be
        elided (return the &V place as-is). Structural mirror of lower.ub deref_hashmap_ptrval;
        scoped as tightly as the float sibling (unwrap/expect on get/get_mut on a pointer-valued
        map), never a genuine `*(&String)` of a real reference."""
        if getattr(e, "tag", None) != "MethodCall":
            return False
        d = e.data if isinstance(e.data, dict) else {}
        m = d.get("method", "")
        if m != "unwrap" and m != "expect":
            return False
        grecv = d.get("receiver")
        if grecv is None or getattr(grecv, "tag", None) != "MethodCall":
            return False
        gd = grecv.data if isinstance(grecv.data, dict) else {}
        gm = gd.get("method", "")
        if gm != "get" and gm != "get_mut":
            return False
        return self._path_hashmap_value_is_ptr_k(gd.get("receiver"))

    def _path_hashmap_value_is_ptr_k(self, receiver: Any) -> bool:
        """What: item K (R219) -- true iff `receiver` is a single-segment Path local (or &-ref
        to one) whose DECLARED type is HashMap<K, V> with V a POINTER type. Reads the local's
        declared type (not infer), mirroring lower.ub path_hashmap_value_is_ptr_k. Only a
        DEFINITE pointer V returns true (scalar/unknown -> False), so the boxed-scalar path
        keeps its unboxing deref."""
        if receiver is None or getattr(receiver, "tag", None) != "Path":
            return False
        path = receiver.data
        if not (path and getattr(path, "segments", None) and len(path.segments) == 1):
            return False
        name = path.segments[0].ident
        if name not in self.name_to_local:
            return False
        lid = self.name_to_local[name]
        lty = self._local_type(lid)
        if lty is None:
            return False
        base = self.type_ctx.resolve(lty)
        if getattr(base, "tag", None) == "Ref" and base.data:
            _, base, _ = base.data
            base = self.type_ctx.resolve(base)
        if getattr(base, "tag", None) == "Path" and isinstance(base.data, tuple):
            bname = base.data[0]
            gargs = base.data[1] if len(base.data) >= 2 else None
            if (bname == "HashMap" and gargs is not None
                    and hasattr(gargs, "args") and len(gargs.args) >= 2):
                v = self.type_ctx.resolve(gargs.args[1])
                return self._ty_is_pointer_value_k(v)
        return False

    def _ty_is_pointer_value_k(self, ty: Any) -> bool:
        """What: item K (R219) -- true iff a HashMap VALUE type V is a POINTER type (Path=
        String/Vec/struct/enum, Ref, RawPtr, Str, Tuple, Array, Slice). Complement of the
        boxable-scalar set over CONCRETE types; a scalar V resolves to Int/UInt/Float/Bool/Char
        (never Path), and Infer/Error/Unit -> False (only a DEFINITE pointer elides). The Path
        arm excludes primitive scalar NAMES defensively so a Path('usize')-shaped scalar is
        never mis-elided."""
        tag = getattr(ty, "tag", None)
        if tag in ("Ref", "RawPtr", "Str", "Tuple", "Array", "Slice"):
            return True
        if tag == "Path":
            data = getattr(ty, "data", None)
            name = data[0] if isinstance(data, tuple) and len(data) >= 1 else None
            _scalar_prims = {
                "i8", "i16", "i32", "i64", "i128", "isize",
                "u8", "u16", "u32", "u64", "u128", "usize",
                "f32", "f64", "bool", "char",
            }
            return name not in _scalar_prims
        return False

    def _lower_deref_place(self, inner: Any, span: Optional[Span]) -> Place:
        """
        What: Lower *expr to a Place with Deref projection (lvalue semantics).
        Why:  Pass 2.23c2 -- when *ptr appears on the LHS of an assignment,
              we need a Place that represents "the memory at the address in ptr"
              rather than "a copy of the value at that address". This returns
              Place(local=inner_local, projection=[PlaceElem::Deref]) so that
              _store_to_place emits a memory write through the pointer.
        """
        # What: Lower the inner expression (the pointer) to get its Place.
        # Why:  AST Deref node stores the inner expression directly as data
        #       (not in a dict). _lower_expr gives us the Place holding the pointer.
        inner_place = self._lower_expr(inner)

        if inner_place is None:
            return Place(local=self.body.new_temp(Ty.mk_unit(), span))

        # What: B2 (red-team) -- only append Deref when the inner type IS actually a
        #       reference/pointer, EXACTLY mirroring the read-side guard in
        #       _lower_deref (q97). For a value-inline Box<T> (Box::new is identity at
        #       MOM, so the local holds the VALUE, not a heap pointer) the read of `*b`
        #       returns the base place unchanged; the WRITE `*b = v` must do the same,
        #       i.e. assign to the base local. The old unconditional Deref made the
        #       store go THROUGH the value-as-pointer (e.g. `mov %rdi,(%r9)` with r9=5)
        #       -> SIGSEGV, while the read treated `*b` as identity (asymmetry).
        inner_ty = self.body.locals[inner_place.local].ty
        resolved = self.type_ctx.resolve(inner_ty)
        if (not inner_place.projection
                and resolved.tag != "Ref"
                and resolved.tag != "RawPtr"):
            return inner_place

        # What: Return Place with Deref projection appended.
        # Why:  This tells _store_to_place to emit a memory store THROUGH the
        #       pointer rather than a store TO the pointer's local slot.
        return Place(
            local=inner_place.local,
            projection=inner_place.projection + [PlaceElem.deref()],
        )

    def _try_lower_enum_disc_cast(self, inner, inner_place, resolved_target,
                                  span: Optional[Span]) -> Optional[Place]:
        """What: If `inner` is an enum-variant path cast to an integer, lower it to
              the variant's discriminant -- a compile-time const for the literal
              `E::C as i32`, or Rvalue.discriminant for a `let e:E=..; e as i32`
              (the runtime tag construction now stores as the disc). None
              otherwise, so the caller keeps the generic cast. LOCKSTEP with
              lower.ub try_lower_enum_disc_cast."""
        if resolved_target.tag not in ("Int", "UInt"):
            return None
        eff = inner
        if getattr(eff, "tag", None) == "Paren":
            eff = eff.data
        if getattr(eff, "tag", None) != "Path":
            return None
        path = eff.data
        if not (path and hasattr(path, "segments") and path.segments):
            return None
        segs = path.segments
        # Literal `E::C as int` -> compile-time discriminant constant.
        if len(segs) == 2:
            ename = segs[0].ident
            vname = segs[1].ident
            if ename in self.type_ctx.enum_variants:
                dv = self.type_ctx.lookup_variant_disc(ename, vname)
                if dv is not None:
                    tmp = self.body.new_temp(resolved_target, span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=tmp),
                            Rvalue.use(Operand.constant(
                                Const.scalar(dv, resolved_target))),
                            source_info=span,
                        ),
                    )
                    return Place(local=tmp)
        # Variable `e as int` -> read the runtime discriminant tag.
        if len(segs) == 1 and inner_place is not None:
            name = segs[0].ident
            if name in self.name_to_local:
                inner_ty, _ = infer_expr(inner, self.type_ctx)
                inner_ty = self.type_ctx.resolve(inner_ty)
                if (inner_ty.tag == "Path"
                        and _extract_type_name(inner_ty) in self.type_ctx.enum_variants):
                    tmp = self.body.new_temp(resolved_target, span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=tmp),
                            Rvalue.discriminant(inner_place),
                            source_info=span,
                        ),
                    )
                    return Place(local=tmp)
        return None

    def _lower_as(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower type cast expression."""
        inner_place = self._lower_expr(data["expr"])
        target_ty = ast_type_to_mir_ty(data["ty"], self.type_ctx)
        resolved_target = self.type_ctx.resolve(target_ty)

        # enum-explicit-discriminants: honor an `enum E{A=1,..}` explicit disc for
        # both the direct literal cast `E::C as i32` (compile-time const) and the
        # variable cast `e as i32` (Rvalue.discriminant reads the runtime tag that
        # construction now stores as the disc). LOCKSTEP with lower.ub
        # try_lower_enum_disc_cast; None -> generic cast path below unchanged.
        _enum_cast = self._try_lower_enum_disc_cast(
            data["expr"], inner_place, resolved_target, span)
        if _enum_cast is not None:
            return _enum_cast

        # R149 -- float-aware CastKind so codegen emits CVTSI2SD / CVTTSD2SI rather than
        #   a plain Mov. CPython infer is reliable here.
        # item BB (R233) FACET 2 site B is .ub-ONLY (provenance-scoped there): the .py builds
        #   canon by compiling the COMPILER source, which has NO scalar-f64-map get-binds, so
        #   .ub's site B is a no-op under self-compile and this producer must stay BASELINE --
        #   a .py deref-cast reclassification would miscompile the compiler's own float casts
        #   (to_int `*f as i64`, the float-const path) into canon (canon != stage2). User
        #   `(*sv) as int` progs are compiled by canon/stage2 (native .ub logic), never here.
        # item CC (R234) is likewise .ub-ONLY: .ub's cast_inner_deref_is_float now ALSO fires
        #   for an INLINE `(*<f64-map>.get(&k).unwrap()) as int` via the structural F4/R204
        #   predicate. The compiler source has NO inline `*<f64-map-get> as` cast, so this too is
        #   a no-op under self-compile; the construct only appears in USER progs (canon/stage2
        #   native .ub logic). Adding it here would reclassify nothing real yet risks divergence,
        #   so this producer stays baseline (src_is_float via infer alone). Verified by 1:1 parity.
        inner_ty, _ = infer_expr(data["expr"], self.type_ctx)
        inner_ty = self.type_ctx.resolve(inner_ty)
        src_is_float = inner_ty.tag == "Float"
        # item JJ (R240) LOCKSTEP with .ub lower_as's MethodCall src_is_float arm
        #   (@mir/lower.ub, str_eq_ub(mname,"sqrt")). A direct (unbound)
        #   `(<f64-method>()) as <int>` cast -- `(16.0.sqrt()) as i32` parses to
        #   Cast(Paren(MethodCall(..sqrt..)), i32). infer of a MethodCall inner resolves
        #   NON-float, so src_is_float stayed false -> CastKind.MISC -> Mov -> the f64 bits
        #   truncate to 0 (sqrt itself works, returns 4.0; only cast-detection was missing).
        #   CALL-FREE structural method-name check; `.sqrt()` is the ONLY float-returning
        #   method in the supported surface (mirrors the .ub narrow arm). Strip a Paren
        #   wrapper first (Paren.data is the inner Expr, same as .ub eff_inner). Unlike
        #   items BB/CC (deref-casts, .ub-ONLY), this construct does NOT occur in the
        #   compiler's OWN source, so under self-compile it is a strict no-op -- but the
        #   mirror keeps 1:1 .ub/.py parity for any user prog compiled by this producer.
        if not src_is_float:
            eff = data["expr"]
            if getattr(eff, "tag", None) == "Paren":
                eff = eff.data
            if getattr(eff, "tag", None) == "MethodCall" and eff.data.get("method", "") == "sqrt":
                src_is_float = True
        # item KK (R243) MANDATORY LOCKSTEP with .ub lower_as's Unary(Deref) src_is_float arm.
        #   Unlike items BB/CC (deref-casts that are NO-OPS on the compiler's own source, so
        #   this producer stays baseline), KK's .ub arm DOES reclassify the compiler's OWN
        #   `Value::Float(f) => *f as i64` in codegen/interpreter.ub (to_int) -- a match-bound
        #   enum-payload &f64 deref-cast -- from Mov to cvttsd2si. If this .py stayed baseline,
        #   canon (built here, Mov) would DIVERGE from stage2 (built by canon which HAS the .ub
        #   arm, cvttsd2si) -> canon != stage2. So mirror it: a Unary(Deref) inner whose deref
        #   operand resolves float (a &f64 payload/local) selects the float source. The compiler
        #   source construct is match-bound so CPython infer resolves it NON-float here too; use
        #   the same native-safe expr_resolves_float net the .ub arm routes through (its
        #   Unary(Deref) -> Path -> local_is_float_or_ref_float peels the leading & of &f64).
        if not src_is_float:
            eff = data["expr"]
            if getattr(eff, "tag", None) == "Paren":
                eff = eff.data
            if getattr(eff, "tag", None) == "Unary":
                _uop = eff.data.get("op")
                _uop_tag = _uop.tag if hasattr(_uop, "tag") else str(_uop)
                # FLOAT-CONST-PATH GUARD (crucible-forced) -- LOCKSTEP with the .ub arm. The
                #   compiler stores a float literal's raw IEEE bits via `LitKind::Float(val) =>
                #   Const::Scalar(*val as u128, ..)` (lower.ub:1155 / const_eval.ub:139); `val`
                #   is a LitKind::Float &f64 payload, so an UNGUARDED deref reclassification made
                #   THIS producer miscompile the float-literal path INTO CANON (every float
                #   literal stored its truncated value, not its bits) -> 58 float progs collapsed
                #   to 0. u128 is the Const::Scalar BIT-CARRIER; a deref-cast to u128 is always a
                #   bit-reinterpret, never a value truncation. Skip it (target u128), exactly as
                #   the .ub arm does, so canon preserves the float-const path and matches stage2.
                # Compare the enum member NAME (not `== UIntTy.U128`): Python may load
                # UIntTy from distinct module paths, so identity comparison is unreliable
                # (the documented gotcha at _prim_type_name / line ~259).
                _tgt_u128 = (resolved_target.tag == "UInt"
                             and hasattr(resolved_target.data, "name")
                             and resolved_target.data.name == "U128")
                if _uop_tag == "Deref" and not _tgt_u128 and self._expr_resolves_float(eff):
                    src_is_float = True
        tgt_is_float = resolved_target.tag == "Float"
        if src_is_float and not tgt_is_float:
            cast_kind = CastKind.FLOAT_TO_INT
        elif (not src_is_float) and tgt_is_float:
            cast_kind = CastKind.INT_TO_FLOAT
        elif src_is_float and tgt_is_float:
            cast_kind = CastKind.FLOAT_TO_FLOAT
        else:
            cast_kind = CastKind.MISC

        tmp = self.body.new_temp(resolved_target, span)
        inner_op = Operand.copy(inner_place) if inner_place else Operand.constant(Const.scalar(0, resolved_target))
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.cast(cast_kind, inner_op, resolved_target),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _expr_resolves_float(self, e: ast.Expr) -> bool:
        """item KK (R243) -- minimal .py mirror of .ub lower.ub's expr_resolves_float, JUST the
        arms the compiler source's deref-casts exercise. This producer (.py) ONLY compiles the
        COMPILER source (user progs run on canon/stage2 = native .ub), whose sole float deref-cast
        is to_int's `Value::Float(f) => *f as i64` (codegen/interpreter.ub) -- a match-bound &f64
        payload -- so a Paren/Unary(Deref)/Path(peel-&-Float) reduction suffices; every other
        deref-cast in the source is on an &i64/&usize payload and correctly resolves NON-float.
        Mirrors the .ub Path arm's local_is_float_or_ref_float: read the local's declared MIR type
        from body.locals (native-reliable channel, NOT infer), peel exactly one leading Ref, and
        test Float. Kept faithful (Deref recurses to operand) so canon's reclassification of to_int
        matches stage2's byte-for-byte (canon == stage2)."""
        tag = getattr(e, "tag", None)
        if tag == "Paren":
            return self._expr_resolves_float(e.data)
        if tag == "Unary":
            op = e.data.get("op")
            op_tag = op.tag if hasattr(op, "tag") else str(op)
            # Deref (and any unary) recurses to the operand, exactly like the .ub arm.
            return self._expr_resolves_float(e.data.get("expr"))
        if tag == "Path":
            path = e.data
            if path and hasattr(path, "segments") and len(path.segments) == 1:
                name = path.segments[0].ident
                if name in self.name_to_local:
                    lty = self._local_type(self.name_to_local[name])
                    if lty is not None:
                        resolved = self.type_ctx.resolve(lty)
                        base = resolved
                        if base.tag == "Ref" and base.data:
                            _region, inner, _mut = base.data
                            base = self.type_ctx.resolve(inner)
                        return base.tag == "Float"
            return False
        return False

    def _closure_name_resolvable(self, nm: str) -> bool:
        """A free name is NOT a capture iff it names a module fn, a registered const,
        or a builtin value-ctor (None/Some/Ok/Err/true/false). Mirrors the .ub
        cl_name_resolvable."""
        if self.type_ctx.is_known_fn(nm):
            return True
        cv = getattr(self.type_ctx, 'const_values', None)
        if cv is not None and nm in cv:
            return True
        if nm in ("None", "Some", "Ok", "Err", "true", "false"):
            return True
        return False

    def _closure_scan(self, node: Any, free: list, ctrl: list) -> None:
        """
        What: Robust generic scan of a closure body: collect every single-segment Path
              ident into `free`, and set ctrl[0]=True the moment a control/scope form
              appears (Block/Match/For/While/Loop/Closure/Return/Break/Continue/Assign/
              Try/Await/AsyncBlock). Tolerant of the dict-AST's key variations.
        Why:  Mirrors the .ub cl_walk_expr's verdict WITHOUT depending on each expr's
              exact data keys: a control form -> conservatively CAPTURING (ctrl set); a
              body of pure value forms is scanned in full for its free names. This over-
              approximates captures (SOUND: never a silent miscompile), matching the .ub
              on every realistic non-capturing predicate/callback body.
        """
        if node is None:
            return
        if isinstance(node, (list, tuple)):
            for it in node:
                self._closure_scan(it, free, ctrl)
            return
        if isinstance(node, dict):
            for v in node.values():
                self._closure_scan(v, free, ctrl)
            return
        tag = getattr(node, 'tag', None)
        if tag is None:
            return
        if tag == "Path":
            # What: A Path expr's .data is the Path object (with .segments) directly --
            #       same shape _lower_call reads for fn_name. (The prior `data.get("path")`
            #       always missed, so free-var collection silently returned []; a capturing
            #       closure was then mis-classified NON-capturing. Tolerate the dict shape
            #       too for robustness.)
            data = getattr(node, 'data', None)
            if isinstance(data, dict):
                path = data.get("path")
                segs = getattr(path, 'segments', None) if path is not None else data.get("segments")
            else:
                segs = getattr(data, 'segments', None)
            if segs and len(segs) == 1:
                nm = getattr(segs[0], 'ident', None)
                if nm and nm not in free:
                    free.append(nm)
            return
        if tag in ("Block", "Match", "For", "While", "Loop", "Closure",
                   "Return", "Break", "Continue", "Assign", "AssignOp",
                   "Try", "Await", "AsyncBlock"):
            ctrl[0] = True
        self._closure_scan(getattr(node, 'data', None), free, ctrl)

    def _closure_is_noncapturing(self, params: Any, body: Any) -> bool:
        """NON-CAPTURING iff the body is a pure value expression (no control/scope form)
        AND every free name is a closure PARAM or resolves to a module fn / const /
        builtin ctor. Any control form, or any unrecognized free name -> CAPTURING
        (Stage 3). Mirrors the .ub closure_is_noncapturing."""
        free: list = []
        ctrl: list = [False]
        self._closure_scan(body, free, ctrl)
        if ctrl[0]:
            return False
        param_names: set = set()
        for p in (params or []):
            pn = self._closure_param_name(p)
            if pn:
                param_names.add(pn)
        for nm in free:
            if nm not in param_names and not self._closure_name_resolvable(nm):
                return False
        return True

    def _cap_ty_is_copy_scalar(self, ty: Any) -> bool:
        """A capturable Phase-1 value: an i*/u*/f*/bool/char scalar (Copy).
        Mirrors mir/lower.ub cap_ty_is_copy_scalar."""
        if ty is None:
            return False
        return getattr(ty, 'tag', None) in ("Int", "UInt", "Float", "Bool", "Char")

    def _cap_collect_captures(self, closure_params: Any, closure_body: Any):
        """Collect the closure body's captured enclosing-frame Copy-scalar locals.
        Returns (caps, ok): `caps` is the dedup'd capture-name list; `ok` is False when
        the closure has a shape Phase 1 does not support (control-form body, an
        unresolved free name, or a non-Copy-scalar / non-local capture) -> LOUD-ABORT.
        Mirrors mir/lower.ub cap_collect_captures."""
        free: list = []
        ctrl: list = [False]
        self._closure_scan(closure_body, free, ctrl)
        if ctrl[0]:
            return [], False
        param_names: set = set()
        for p in (closure_params or []):
            pn = self._closure_param_name(p)
            if pn:
                param_names.add(pn)
        caps: list = []
        for nm in free:
            if nm in param_names:
                continue
            if self._closure_name_resolvable(nm):
                continue
            if nm not in self.name_to_local:
                return [], False
            lty = self._local_type(self.name_to_local[nm])
            if not self._cap_ty_is_copy_scalar(lty):
                return [], False
            if nm not in caps:
                caps.append(nm)
        return caps, True

    def _cap_find_closure(self, local_id: int) -> int:
        """Index into the cap_var_* lists for a closure-value local, or -1."""
        result = -1
        for i in range(len(self._cap_var_locals)):
            if self._cap_var_locals[i] == local_id:
                result = i
        return result

    def _cap_arg_is_capturing(self, expr) -> int:
        """Phase 2 (closure escape): >= 0 (route to the LOUD trap) when `expr` is a
        CAPTURING closure escaping by value into a fn-typed arg, else -1. Two forms:
        (a) a bare single-segment Path naming a registered CAPTURING-closure local
        (returns its cap_var_* index), and (b) a capturing closure LITERAL argument
        (returns 0). Both carry only an ENV POINTER, not a code pointer, at runtime;
        the callee invokes it as a code pointer (SIGSEGV). The call-arg lowering uses
        this to substitute the __panic_oob code pointer so that indirect call lands on
        a LOUD, deterministic panic (exit 101) rather than a silent crash. A
        NON-capturing closure literal returns -1 and lowers normally to a real fn
        pointer. Mirrors cap_arg_is_capturing."""
        if (expr is not None and getattr(expr, "tag", None) == "Path"
                and getattr(expr, "data", None) is not None
                and getattr(expr.data, "segments", None)):
            segs = expr.data.segments
            if len(segs) == 1:
                nm = segs[0].ident
                if nm in self.name_to_local:
                    return self._cap_find_closure(self.name_to_local[nm])
        if (expr is not None and getattr(expr, "tag", None) == "Closure"
                and isinstance(getattr(expr, "data", None), dict)):
            cl_params = expr.data.get("params") or []
            cl_body = expr.data.get("body")
            if self._closure_is_noncapturing(cl_params, cl_body):
                return -1
            return 0
        return -1

    def _cap_propagate_binding(self, src_local: int, dst_local: int) -> None:
        """`let f = <closure temp>` copies the env pointer into f; carry the closure
        record from the source temp onto f's local. Mirrors cap_propagate_binding."""
        ci = self._cap_find_closure(src_local)
        if ci >= 0:
            self._cap_var_locals.append(dst_local)
            self._cap_var_names.append(self._cap_var_names[ci])
            self._cap_var_ncaps.append(self._cap_var_ncaps[ci])

    def _bytepacked_propagate_binding(self, src_local: int, dst_local: int) -> None:
        """`let v = vec![..u8]` copies the byte-packed vec temp into v; carry the
        byte-packed storage mark from the source temp onto v's local so iterators
        stride by 1. Mirrors bytepacked_propagate_binding. Conservative: only marks
        dst when src is already marked; unmarked (word-stored) sources unchanged."""
        if src_local in self._bytepacked_vec_locals:
            self._bytepacked_vec_locals.append(dst_local)

    def _cap_lower_capturing_closure(self, closure_params: Any, closure_ret_ty: Any,
                                     closure_body: Any, span: Optional[Span]) -> Place:
        """Lower a CAPTURING closure (Phase 1: by-value Copy-scalar capture).
        Mirrors mir/lower.ub cap_lower_capturing_closure."""
        caps, cap_ok = self._cap_collect_captures(closure_params, closure_body)
        if not cap_ok:
            # LOUD-ABORT: unsupported shape -> the closure value is a bare code
            # pointer to __panic_oob, so calling it traps loudly (never silent).
            ptmp = self.body.new_temp(Ty.mk_path("usize"), span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=ptmp),
                    Rvalue.use(Operand.constant(Const.unevaluated("__panic_oob"))),
                    source_info=span,
                ),
            )
            return Place(local=ptmp)

        closure_id = self._closure_counter
        self._closure_counter += 1
        enclosing = self.fn_qualified_name or "_anon"
        synthetic_name = f"__closure_{enclosing}_{closure_id}"

        # What: Synthetic fn params = capture params (untyped -> inferred) ++ the
        #       closure's own params; body unchanged (captures resolve to the leading
        #       params). The call site threads the env fields as the leading args.
        syn_params = [ast.Param(pattern=ast.Pattern.IdentPat(nm), ty=None)
                      for nm in caps]
        syn_params += list(closure_params)
        synthetic_item_fn = ast.ItemFn(
            name=synthetic_name,
            params=syn_params,
            ret_type=closure_ret_ty,
            body=closure_body,
            span=span,
        )
        synthetic_mir_fn = _lower_fn_item(synthetic_item_fn, self.type_ctx)
        param_tys = [pty for _, pty in synthetic_mir_fn.params]
        self.type_ctx.register_fn(
            synthetic_name, param_tys, synthetic_mir_fn.return_type)
        if not hasattr(self.type_ctx, '_synthetic_closure_fns'):
            self.type_ctx._synthetic_closure_fns = []
        self.type_ctx._synthetic_closure_fns.append(synthetic_mir_fn)

        # What: Build the heap env aggregate {cap0, cap1, ...} snapshotting the
        #       captured values at CREATION time (by-value Copy semantics).
        env_ops = [Operand.copy(Place(local=self.name_to_local[nm])) for nm in caps]
        env_tmp = self.body.new_temp(Ty.mk_path("usize"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=env_tmp),
                Rvalue.aggregate(AggregateKind.CLOSURE, None, env_ops),
                source_info=span,
            ),
        )
        self._cap_var_locals.append(env_tmp)
        self._cap_var_names.append(synthetic_name)
        self._cap_var_ncaps.append(len(caps))
        return Place(local=env_tmp)

    def _cap_lower_capturing_call(self, func_expr: Any, f_local: int, cci: int,
                                  data: dict, span: Optional[Span]) -> Place:
        """Dispatch `f(args)` for a capturing closure: DIRECT-call the lifted
        __closure fn with the env fields threaded as leading args, then the user
        args. Mirrors mir/lower.ub cap_lower_capturing_call."""
        cname = self._cap_var_names[cci]
        ncap = self._cap_var_ncaps[cci]
        call_ops = []
        for k in range(ncap):
            call_ops.append(Operand.copy(
                Place(local=f_local, projection=[PlaceElem.field(k)])))
        raw_args = data.get("args") or []
        for a in raw_args:
            ap = self._lower_expr(a)
            if ap:
                call_ops.append(Operand.copy(ap))
            else:
                call_ops.append(Operand.constant(Const.scalar(0, Ty.mk_unit())))
        ty, _ = infer_expr(ast.Expr("Call", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)
        cont_block = self.body.new_block()
        self.body.set_terminator(
            self.current_block,
            Terminator.call(
                func=Operand.constant(Const.unevaluated(cname)),
                args=call_ops,
                destination=Place(local=result),
                target=cont_block,
                source_info=span,
            ),
        )
        self.current_block = cont_block
        return Place(local=result)

    def _lower_closure(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower a closure expression to a synthetic top-level fn + CLOSURE aggregate.
        Why:  Closures are desugared into: (1) a synthetic anonymous function containing the
              closure body, registered in type_ctx so codegen can resolve it by name, and
              (2) a CLOSURE aggregate whose name field carries the synthetic fn name so
              downstream call-site lowering (method calls like .map(), .filter(), .sort_by())
              can look up the fn-ptr.  Captures are not yet implemented -- all current .ub
              closure usage in the self-compiler bootstrap is either (a) pure (no captures)
              or (b) handled by interpreter semantic workarounds (map_or, map_err).  Capture
              support is deferred to the task that introduces FnMut/FnOnce trait-based dispatch.
        """
        closure_params = data.get("params") or []
        closure_body = data.get("body")
        closure_ret_ty = data.get("ret_ty")

        # What: Closures Stage 2 -- a NON-CAPTURING closure literal reifies to a bare
        #       64-bit fn-pointer (LeaSym), exactly like `let f = named_fn`. A CAPTURING
        #       closure (a free name not resolving to a fn/const/builtin) is left as the
        #       inert empty CLOSURE aggregate stub -- NEVER silently miscompiled; real
        #       captures are Stage 3 (defunctionalization), deferred.
        if not self._closure_is_noncapturing(closure_params, closure_body):
            return self._cap_lower_capturing_closure(
                closure_params, closure_ret_ty, closure_body, span)

        # What: Generate a deterministic synthetic fn name.
        # Why:  Name encodes enclosing fn + counter for uniqueness. Determinism is
        #       required for bit-identical bootstrap verification (Stage 2 == Stage 3).
        closure_id = self._closure_counter
        self._closure_counter += 1
        enclosing = self.fn_qualified_name or "_anon"
        synthetic_name = f"__closure_{enclosing}_{closure_id}"

        # What: Build a synthetic ast.ItemFn from the closure's params + body and lower
        #       it as a standalone top-level fn.
        # Why:  Re-uses _lower_fn_item (param binding, body lowering, return-local, type
        #       inference), producing a MirFn codegen compiles independently. The same
        #       type_ctx keeps enclosing struct/enum/fn info visible in the body.
        synthetic_item_fn = ast.ItemFn(
            name=synthetic_name,
            params=list(closure_params),
            ret_type=closure_ret_ty,
            body=closure_body,
            span=span,
        )

        try:
            synthetic_mir_fn = _lower_fn_item(synthetic_item_fn, self.type_ctx)
            # Register the signature so is_known_fn(synthetic_name) is true at the LeaSym
            # arm / call sites (else the name is a dangling symbol).
            param_tys = [pty for _, pty in synthetic_mir_fn.params]
            self.type_ctx.register_fn(
                synthetic_name, param_tys, synthetic_mir_fn.return_type
            )
            # Stash on type_ctx for collection by lower_crate (FnLowerer has no handle on
            # the crate item list; TypeContext is the crate-wide side-channel).
            if not hasattr(self.type_ctx, '_synthetic_closure_fns'):
                self.type_ctx._synthetic_closure_fns = []
            self.type_ctx._synthetic_closure_fns.append(synthetic_mir_fn)
        except Exception:
            # What: Lift failed for a shape the body lowerer can't handle -- fall back to
            #       the inert aggregate stub (NO fn-ptr to a missing symbol). Preserves
            #       the pre-Stage-2 behavior; never emits a dangling LeaSym reloc.
            ty, _ = infer_expr(ast.Expr("Closure", data, span), self.type_ctx)
            result_ty = self.type_ctx.resolve(ty)
            tmp = self.body.new_temp(result_ty, span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=tmp),
                    Rvalue.aggregate(AggregateKind.CLOSURE, None, []),
                    source_info=span,
                ),
            )
            return Place(local=tmp)

        # What: Reify to a bare 64-bit fn-pointer (usize) via the Stage-0 LeaSym path --
        #       Const.unevaluated(name) -> codegen _lower_const -> lea reg,[rip+disp32] +
        #       R_X86_64_PC32 reloc against the __closure_N symbol. Callable directly and
        #       passable as a fn(..) argument through the existing CallIndirect route.
        tmp = self.body.new_temp(Ty.mk_path("usize"), span)
        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.use(Operand.constant(Const.unevaluated(synthetic_name))),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    # What: B7 D2 -- Option/Result FnOnce combinators handled by inline desugar.
    _CMB_METHODS = frozenset((
        "map", "and_then", "map_err", "or_else", "unwrap_or_else", "filter",
    ))

    def _cmb_recv_kind(self, recv_expr: Any) -> Optional[str]:
        """What: B7 D2 -- 'Option' / 'Result' / None for the receiver's type."""
        if recv_expr is None:
            return None
        try:
            rty, _ = infer_expr(recv_expr, self.type_ctx)
            name = _extract_type_name(self.type_ctx.resolve(rty))
        except Exception:
            return None
        return name if name in ("Option", "Result") else None

    def _cmb_arm(self, arg_expr: Any, payload_expr: Any, wrap) -> Any:
        """
        What: B7 D2 -- build an arm body that applies the FnOnce `arg_expr` to
              `payload_expr` and feeds the result through `wrap`. A closure literal
              is INLINED with its param bound at the ARM level -- `{ let <param> =
              payload; wrap(<body>) }` -- so `wrap` (e.g. `Some(_)` / an `if`) sits
              OUTSIDE the block and the closure body is never placed in a fragile
              value/condition position. This also dodges the closure-return-aggregate
              ABI bug and needs no fn-ptr reification. A named-fn / path becomes
              `wrap(arg(payload))`.
        """
        if arg_expr is not None and getattr(arg_expr, "tag", None) == "Closure":
            cdata = arg_expr.data if isinstance(arg_expr.data, dict) else {}
            params = cdata.get("params") or []
            body = cdata.get("body")
            if params:
                pname = self._closure_param_name(params[0]) or "__cmb_arg"
                let_stmt = ast.Stmt.LetStmt(ast.Pattern.IdentPat(pname), None, payload_expr)
                return ast.Expr.Block([let_stmt], wrap(body))
            return wrap(body)
        # What: block-wrap the named-fn arm body (lockstep with mir/lower.ub cmb_apply,
        #       which wraps every named-fn result in a block).
        return ast.Expr.Block([], wrap(ast.Expr.Call(arg_expr, [payload_expr])))

    def _cmb_arm0(self, arg_expr: Any, wrap) -> Any:
        """What: B7 D2 -- nullary FnOnce arm (Option or_else / unwrap_or_else)."""
        if arg_expr is not None and getattr(arg_expr, "tag", None) == "Closure":
            cdata = arg_expr.data if isinstance(arg_expr.data, dict) else {}
            return wrap(cdata.get("body"))
        return wrap(ast.Expr.Call(arg_expr, []))

    def _try_lower_option_result_combinator(self, data: dict,
                                            span: Optional[Span]) -> Optional[Place]:
        """
        What: B7 D2 -- desugar `recv.<combinator>(f)` for Option/Result into an
              inline `match` and lower it, so map/and_then/map_err/or_else/
              unwrap_or_else/filter work with BOTH closure literals and named fns
              (the generic path routed to an unwired `map`/`__ubeloer_identity`
              stub -> SIGSEGV / silent-wrong). STRICTLY gated on the receiver's
              resolved type being Option/Result, so same-named iterator/other
              methods are untouched. Mirrors mir/lower.ub::try_lower_combinator.
        """
        method = data.get("method", "")
        if method not in self._CMB_METHODS:
            return None
        args = data.get("args") or []
        if len(args) != 1:
            return None
        recv = data.get("receiver")
        kind = self._cmb_recv_kind(recv)
        if kind is None:
            return None
        f = args[0]
        P, E = "__cmb_p", "__cmb_e"

        def path(n):
            return ast.Expr.PathExpr(_mk_single_path(n))

        def ctor(n, inner):
            return ast.Expr.Call(path(n), [inner])

        def bind_pat(cn, nm):
            return ast.Pattern.TupleStructPat(_mk_single_path(cn),
                                              [ast.Pattern.IdentPat(nm)])

        def arm(pat, body):
            return ast.Arm(pattern=pat, guard=None, body=body, span=span)

        def block(e):
            # What: wrap in a Block the way the parser wraps if/else branch bodies;
            #       lower_if expects Block then/else, and a bare branch expr derails
            #       the if's (and its condition's) type inference (B7 D2 filter).
            return ast.Expr.Block([], e)

        _ident = lambda r: r
        _some = lambda r: ctor("Some", r)
        _ok = lambda r: ctor("Ok", r)
        _err = lambda r: ctor("Err", r)
        _filt = lambda r: ast.Expr.IfExpr(r, block(ctor("Some", path(P))), block(path("None")))

        arms = None
        if kind == "Option":
            if method == "map":
                arms = [arm(bind_pat("Some", P), self._cmb_arm(f, path(P), _some)),
                        arm(ast.Pattern.Wildcard(), path("None"))]
            elif method == "and_then":
                arms = [arm(bind_pat("Some", P), self._cmb_arm(f, path(P), _ident)),
                        arm(ast.Pattern.Wildcard(), path("None"))]
            elif method == "filter":
                arms = [arm(bind_pat("Some", P),
                            self._cmb_arm(f, ast.Expr.RefExpr(path(P), False), _filt)),
                        arm(ast.Pattern.Wildcard(), path("None"))]
            elif method == "unwrap_or_else":
                arms = [arm(bind_pat("Some", P), path(P)),
                        arm(ast.Pattern.Wildcard(), self._cmb_arm0(f, _ident))]
            elif method == "or_else":
                arms = [arm(bind_pat("Some", P), ctor("Some", path(P))),
                        arm(ast.Pattern.Wildcard(), self._cmb_arm0(f, _ident))]
        else:  # Result
            if method == "map":
                arms = [arm(bind_pat("Ok", P), self._cmb_arm(f, path(P), _ok)),
                        arm(bind_pat("Err", E), ctor("Err", path(E)))]
            elif method == "map_err":
                arms = [arm(bind_pat("Ok", P), ctor("Ok", path(P))),
                        arm(bind_pat("Err", E), self._cmb_arm(f, path(E), _err))]
            elif method == "and_then":
                arms = [arm(bind_pat("Ok", P), self._cmb_arm(f, path(P), _ident)),
                        arm(bind_pat("Err", E), ctor("Err", path(E)))]
            elif method == "or_else":
                arms = [arm(bind_pat("Ok", P), ctor("Ok", path(P))),
                        arm(bind_pat("Err", E), self._cmb_arm(f, path(E), _ident))]
            elif method == "unwrap_or_else":
                arms = [arm(bind_pat("Ok", P), path(P)),
                        arm(bind_pat("Err", E), self._cmb_arm(f, path(E), _ident))]

        if arms is None:
            return None
        return self._lower_expr(ast.Expr.MatchExpr(recv, arms, span))

    def _result_err_type(self, ty: Ty) -> Tuple[Optional[Ty], str]:
        """
        What: B7 D3 -- from a `Result<T, E>` Ty, return (E_ty, E_name); ("", "")
              for anything that is not a resolvable 2-arg Result (Option / unresolved
              / non-Result). Mirrors mir/lower.ub::result_err_type.
        Why:  The `?` operator only needs From::from conversion for Result whose Err
              type differs from the enclosing fn's Err type. Option (None) never
              converts. Extracting the Err type also gives the payload projection type.
        """
        r = self.type_ctx.resolve(ty)
        if r.tag == "Path" and isinstance(r.data, tuple) and len(r.data) >= 2:
            name, gargs = r.data
            if (name == "Result" and gargs is not None
                    and hasattr(gargs, "args") and len(gargs.args) >= 2):
                err_ty = self.type_ctx.resolve(gargs.args[1])
                return err_ty, _extract_type_name(err_ty)
        return None, ""

    def _lower_try(self, data: Any, span: Optional[Span]) -> Place:
        """
        What: Lower ? operator to match + early return.
        Why:  `expr?` desugars to:
              match expr {
                  Ok(v) | Some(v) => v,
                  Err(e) => return Err(From::from(e)),
                  None => return None,
              }
        """
        # What: B7 D3 -- capture the inner Result's Err type BEFORE lowering, so the
        #       Err arm can decide raw-copy (same Err type) vs From::from (differing).
        inner_err_ty, inner_err_name = self._result_err_type(
            infer_expr(data, self.type_ctx)[0])
        ret_err_ty, ret_err_name = (
            self._result_err_type(self.return_ty) if self.return_ty is not None
            else (None, ""))

        inner_place = self._lower_expr(data)

        ty, _ = infer_expr(ast.Expr("Try", data, span), self.type_ctx)
        result_ty = self.type_ctx.resolve(ty)
        result = self.body.new_temp(result_ty, span)

        ok_block = self.body.new_block()
        err_block = self.body.new_block()
        cont_block = self.body.new_block()

        if inner_place:
            discr_tmp = self.body.new_temp(Ty.mk_int(IntTy.I32), span)
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=discr_tmp),
                    Rvalue.discriminant(inner_place),
                    source_info=span,
                ),
            )
            targets = SwitchTargets(values=[(0, ok_block)], otherwise=err_block)
            self.body.set_terminator(
                self.current_block,
                Terminator.switch_int(Operand.copy(Place(local=discr_tmp)), targets, source_info=span),
            )
        else:
            self.body.set_terminator(self.current_block, Terminator.goto(ok_block, source_info=span))

        # What: Ok/Some arm: extract the payload value from the enum variant.
        # Why:  Bug fix: previously copied the entire Result/Option aggregate
        #       (including the discriminant tag) instead of extracting just the
        #       payload field. The `?` operator needs to produce the unwrapped
        #       value, not the tagged enum. We project through Downcast(0)
        #       then Field(0) to get the Ok/Some variant's payload.
        self.current_block = ok_block
        if inner_place:
            ok_payload = Place(
                local=inner_place.local,
                projection=[
                    PlaceElem.downcast(0),   # Downcast to Ok/Some variant
                    PlaceElem.field(0, result_ty),  # codegen after_downcast adds +1 → field(1) = payload
                ],
            )
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.copy(ok_payload)),
                    source_info=span,
                ),
            )
        else:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=result),
                    Rvalue.use(Operand.constant(Const.scalar(0, result_ty))),
                    source_info=span,
                ),
            )
        self.body.set_terminator(self.current_block, Terminator.goto(cont_block, source_info=span))

        # What: Err/None arm: return early.
        self.current_block = err_block
        # What: B7 D3 -- if the inner Result's Err type DIFFERS from the enclosing
        #       fn's Err type, the `?` must convert via `<RetErr>::from(e)` (the user
        #       From impl) rather than raw-copying the inner aggregate (which stores a
        #       value of the WRONG error type into the return slot -- silent-wrong for
        #       same-layout error types, memory corruption for differing layouts).
        #       Same Err type (or Option/None, or unresolved) keeps the fast raw-copy
        #       path (preserves cresult.ub == 93).
        _need_from = (
            inner_place is not None
            and inner_err_ty is not None and inner_err_name
            and ret_err_ty is not None and ret_err_name
            and inner_err_name != ret_err_name
        )
        if _need_from:
            from_sym = f"{ret_err_name}::from"
            # What: NO silent sink -- a missing user `From` impl is a real compile error.
            if (not self.type_ctx.fn_registry.get(from_sym)
                    and not self.type_ctx.fn_registry.get("from")):
                raise LowerError(
                    f"`?` needs `impl From<{inner_err_name}> for {ret_err_name}` "
                    f"to convert the error, but no `{from_sym}` is defined",
                    span=span,
                )
            # What: Project the Err payload (Downcast(1)+Field(0) -> field(1) after the
            #       codegen +1), convert it, wrap in Err(), store to the return slot.
            err_payload = Place(
                local=inner_place.local,
                projection=[
                    PlaceElem.downcast(1),
                    PlaceElem.field(0, inner_err_ty),
                ],
            )
            conv = self.body.new_temp(ret_err_ty, span)
            call_cont = self.body.new_block()
            self.body.set_terminator(
                self.current_block,
                Terminator.call(
                    func=Operand.constant(Const.unevaluated(from_sym)),
                    args=[Operand.copy(err_payload)],
                    destination=Place(local=conv),
                    target=call_cont,
                    source_info=span,
                ),
            )
            self.current_block = call_cont
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=0),
                    Rvalue.aggregate(
                        AggregateKind.ENUM, "Err",
                        [
                            Operand.constant(Const.scalar(1, Ty.mk_int(IntTy.I64))),
                            Operand.copy(Place(local=conv)),
                        ],
                    ),
                    source_info=span,
                ),
            )
        else:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=0),
                    Rvalue.use(Operand.copy(inner_place or Place(local=0))),
                    source_info=span,
                ),
            )
        self.body.set_terminator(self.current_block, Terminator.return_(source_info=span))

        self.current_block = cont_block
        return Place(local=result)

    def _lower_assign(self, expr: ast.Expr, span: Optional[Span]) -> Place:
        """
        What: Lower assignment expression (=) or compound assignment (+=, etc.).
        Why:  Pass 2.15 fix: when the LHS is a field access (e.g., `self.pos = value`),
              use _lower_field_place to get an assignable Place with the field projection.
              Previously, _lower_expr was used for the LHS which copies the field into a
              temp -- writing to that temp has no effect on the actual struct field.

              Pass 2.24q6: when the LHS is a bare path naming a static mut variable,
              emit Statement.set_static instead of a local assignment (which would be
              a no-op since the register is function-local).
        """
        data = expr.data
        lhs_expr = data["lhs"]

        # What: Pass 2.24q6 -- detect assignment to static mut variable.
        # Why:  Same-file `static mut` vars are registered in extern_statics.
        #       Assigning to them must emit SetStatic (which codegen translates
        #       to STORE_EXTERN), not a local register write.
        if isinstance(lhs_expr, ast.Expr) and lhs_expr.tag == "Path":
            lhs_name = self._extract_path_name(lhs_expr)
            if (lhs_name and hasattr(self.type_ctx, 'extern_statics')
                    and lhs_name in self.type_ctx.extern_statics):
                rhs_place = self._lower_expr(data["rhs"])
                rvalue = Rvalue.use(Operand.copy(rhs_place)) if rhs_place else Rvalue.use(
                    Operand.constant(Const.scalar(0, Ty.mk_int(IntTy.I64))))
                self.body.push_stmt(
                    self.current_block,
                    Statement.set_static(lhs_name, rvalue, source_info=span),
                )
                tmp = self.body.new_temp(Ty.mk_unit(), span)
                return Place(local=tmp)

        # What: For field-access LHS, produce an assignable Place with projection.
        # Why:  _lower_expr(field) copies the field value into a temp (rvalue semantics).
        #       For assignment LHS we need lvalue semantics: the Place must point TO
        #       the field, not to a copy of its value.
        if isinstance(lhs_expr, ast.Expr) and lhs_expr.tag == "Field":
            lhs_place = self._lower_field_place(lhs_expr.data, lhs_expr.span)
        elif isinstance(lhs_expr, ast.Expr) and lhs_expr.tag == "Deref":
            # What: Pass 2.23c2 -- deref-assign LHS (*ptr = val) via Expr::Deref node.
            lhs_place = self._lower_deref_place(lhs_expr.data, lhs_expr.span)
        elif (isinstance(lhs_expr, ast.Expr) and lhs_expr.tag == "Unary"
              and isinstance(lhs_expr.data, dict)
              and hasattr(lhs_expr.data.get("op", None), "tag")
              and lhs_expr.data["op"].tag == "Deref"):
            # What: Pass 2.23c2 -- deref-assign LHS (*ptr = val) via Unary(Deref, expr).
            # Why:  _lower_expr for Unary(Deref, ...) loads the pointed-to value into a
            #       temp (rvalue semantics). For LHS, we need a Place with Deref
            #       projection so that _store_to_place emits a memory write through
            #       the pointer.
            lhs_place = self._lower_deref_place(lhs_expr.data["expr"], lhs_expr.span)
        elif isinstance(lhs_expr, ast.Expr) and lhs_expr.tag == "Index":
            # What: q169 -- index-assign LHS (`v[i] = val`). _lower_expr would read
            #       the element into a temp (rvalue), making the store a no-op.
            #       _lower_index_place returns the Index-projection Place so codegen
            #       emits VEC_SET. Root fix for the dropped forward-branch backpatch.
            lhs_place = self._lower_index_place(lhs_expr.data, lhs_expr.span)
        else:
            lhs_place = self._lower_expr(lhs_expr)

        # What: Handle compound assignment (AssignOp: +=, -=, etc.).
        if expr.tag == "AssignOp":
            op = data.get("op")
            op_tag = op.tag if hasattr(op, "tag") else str(op)
            mir_op = _BINOP_MAP.get(op_tag.replace("Assign", ""))
            if mir_op and lhs_place:
                # What: Read current LHS value, apply binop with RHS, write back.
                rhs_place = self._lower_expr(data["rhs"])
                lhs_read_ty = Ty.mk_unit()
                if lhs_place.local < len(self.body.locals):
                    lhs_read_ty = self.body.locals[lhs_place.local].ty
                read_tmp = self.body.new_temp(lhs_read_ty, span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=read_tmp),
                        Rvalue.use(Operand.copy(lhs_place)),
                        source_info=span,
                    ),
                )
                result_tmp = self.body.new_temp(lhs_read_ty, span)
                lhs_op = Operand.copy(Place(local=read_tmp))
                rhs_op = Operand.copy(rhs_place) if rhs_place else Operand.constant(Const.scalar(0, lhs_read_ty))
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=result_tmp),
                        Rvalue.binary_op(mir_op, lhs_op, rhs_op),
                        source_info=span,
                    ),
                )
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        lhs_place,
                        Rvalue.use(Operand.copy(Place(local=result_tmp))),
                        source_info=span,
                    ),
                )
                tmp = self.body.new_temp(Ty.mk_unit(), span)
                return Place(local=tmp)

        # What: Simple assignment (=).
        rhs_place = self._lower_expr(data["rhs"])

        if lhs_place and rhs_place:
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    lhs_place,
                    Rvalue.use(Operand.copy(rhs_place)),
                    source_info=span,
                ),
            )

        tmp = self.body.new_temp(Ty.mk_unit(), span)
        return Place(local=tmp)

    def _lower_range(self, data: dict, span: Optional[Span]) -> Place:
        """
        What: Lower range expression to a struct construction with lo/hi fields.
        Why:  Range(start..end) must store both bounds so that codegen can emit
              a proper 2-element aggregate [lo, hi]. Downstream, VEC_GET on a
              string with a list index performs a slice operation using these
              bounds. Previously the operands list was empty, causing ALLOC(reg,0)
              which produced [] and collapsed to index 0 via _to_int([])=0.
        """
        # What: Lower lo and hi expressions, capturing their Places.
        lo_place = self._lower_expr(data["lo"]) if data.get("lo") else None
        hi_place = self._lower_expr(data["hi"]) if data.get("hi") else None

        result_ty = Ty.mk_path("Range")
        tmp = self.body.new_temp(result_ty, span)

        # What: Build operand list with lo and hi fields stored.
        # Why:  The codegen emits ALLOC(reg, n_fields) + STORE per field.
        #       With 2 operands, this produces [lo_val, hi_val] at runtime,
        #       which VEC_GET recognizes as a range-slice request.
        ops = []
        if lo_place is not None:
            ops.append(Operand.copy(lo_place))
        else:
            ops.append(Operand.constant(Const.scalar(0, Ty.mk_path("usize"))))
        if hi_place is not None:
            ops.append(Operand.copy(hi_place))
        else:
            ops.append(Operand.constant(Const.scalar(0, Ty.mk_path("usize"))))

        self.body.push_stmt(
            self.current_block,
            Statement.assign(
                Place(local=tmp),
                Rvalue.aggregate(AggregateKind.STRUCT, "Range", ops),
                source_info=span,
            ),
        )
        return Place(local=tmp)

    def _lower_await(self, data: Any, span: Optional[Span]) -> Place:
        """What: Lower .await to a yield point (placeholder for async state machine)."""
        inner_place = self._lower_expr(data)
        result_ty = self.type_ctx.fresh_infer()
        tmp = self.body.new_temp(self.type_ctx.resolve(result_ty), span)
        return Place(local=tmp)

    def _lower_async_block(self, data: dict, span: Optional[Span]) -> Place:
        """What: Lower async block to a closure-like state machine (placeholder)."""
        if data.get("body"):
            self._lower_expr(data["body"])
        result_ty = Ty.mk_path("Future")
        tmp = self.body.new_temp(result_ty, span)
        return Place(local=tmp)

    # -----------------------------------------------------------------
    # Statement Lowering
    # -----------------------------------------------------------------

    def _lower_stmt(self, stmt: ast.Stmt) -> None:
        """What: Lower a single AST statement to MIR."""
        if stmt is None:
            return

        tag = stmt.tag
        span = stmt.span

        if tag == "Let":
            data = stmt.data
            # What: Determine type.
            if data.get("ty"):
                ty = ast_type_to_mir_ty(data["ty"], self.type_ctx)
            else:
                ty = self.type_ctx.fresh_infer()

            # What: Lower initializer.
            # item FF (R236) is .py-BASELINE: .ub's Z2/BB let-typing correctors have a new
            #   struct-FIELD receiver arm (hashmap_get_value_scalar_ty / _type_name via
            #   field_decl_ty) so `let sv = vm.vars.get(&k).unwrap()` on a HashMap FIELD rebuilds
            #   sv = &V and `*sv` emits the unbox load / sv.len() dispatches to String. Those
            #   correctors are .ub-ONLY workarounds for the .ub Trap-2 infer gap; here CPython
            #   infer_expr already resolves the get->unwrap chain on a field receiver to &V, so
            #   the deref/len type is correct WITHOUT any mirror. The compiler source has no
            #   field-map get-binds, so the .ub arm is dormant under self-compile -- this
            #   producer stays baseline; a redundant mirror would only risk canon != stage2.
            init_place = None
            if data.get("init"):
                init_ty, _ = infer_expr(data["init"], self.type_ctx, expected_ty=ty)
                unify(ty, init_ty, self.type_ctx, span)
                init_place = self._lower_expr(data["init"])

            resolved_ty = self.type_ctx.resolve(ty)

            # What: R239 -- LOCAL slice-binding descriptor synthesis (.py lockstep of
            #   lower.ub's lower_stmt Let synth site + build_slice_descriptor_cell). A
            #   `let xs: &[T] = &arr` whose annotation resolves to `&[T]` (Ref-of-Slice) and
            #   whose init is `&<array>` gets the SAME {data_ptr, len} [i64;2] descriptor the
            #   R224 call-site synth builds, so `xs` is a real slice (else xs[i]/xs.len()/
            #   for-x-in-xs.iter() SIGSEGV / read garbage). A Vec/`&Vec` source yields
            #   _slice_arg_array_len < 0 -> passes through (a Vec already carries {ptr,len,cap}).
            # Why(dormant): the compiler's OWN .ub bundle has NO annotated `let x:&[T]=&arr`
            #   local slice bindings (grep=0), so this NEVER fires when .py builds canon
            #   (canon md5 unchanged) -- it is present for dual-producer fidelity on the
            #   language construct (a future .ub local slice binding is lowered identically by
            #   both producers). The .ub-side per-source stride shadows (slice_qword_locals /
            #   slice_u8_locals) are native-safety workarounds for the .ub Trap-2 .ty-read and
            #   are NOT mirrored: CPython infer resolves the element stride directly in
            #   _lower_index. (A u8 ARRAY-source local -- qword-slotted backing -- would still
            #   need the qword stride override here should one ever enter the bundle; the
            #   crucible parity gate would surface it.)
            if (data.get("init") is not None and init_place is not None
                    and resolved_ty.tag == "Ref"
                    and isinstance(resolved_ty.data, tuple) and len(resolved_ty.data) == 3
                    and getattr(resolved_ty.data[1], "tag", None) == "Slice"):
                _sd_n = self._slice_arg_array_len(data["init"])
                if _sd_n >= 0:
                    _sd_i64 = Ty.mk_int(IntTy.I64)
                    _sd_ops = [Operand.copy(init_place),
                               Operand.constant(Const.scalar(_sd_n, _sd_i64))]
                    _sd_cell = self.body.new_temp(Ty.mk_array(_sd_i64, 2), span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=_sd_cell),
                            Rvalue.aggregate(AggregateKind.ARRAY, None, _sd_ops),
                            source_info=span,
                        ),
                    )
                    init_place = Place(local=_sd_cell)

            # B9-phase1 chained-op typing (lockstep with lower.ub): when the
            # binding's inferred type has no concrete name (canon infer can leave an
            # op-result binding like `let c = a+b` unresolved) but the lowered init
            # place carries a concrete type (the P-typed result of the desugared
            # method call), adopt it so a later `c+c` can resolve c's type.
            if (init_place is not None and not init_place.projection
                    and not _extract_type_name(resolved_ty)):
                _ript = self._local_type(init_place.local)
                if _ript is not None and _extract_type_name(_ript):
                    resolved_ty = _ript

            # What: Bind pattern.
            if data.get("pat"):
                self._lower_let_pattern(data["pat"], resolved_ty, init_place, span)

        elif tag == "Expr" or tag == "Semi":
            self._lower_expr(stmt.data)

        elif tag == "Item":
            # What: Register local struct definitions in type_ctx.struct_fields.
            # Why:  Pass 2.24q68 structural fix -- local structs inside fn bodies
            #       (e.g., SectionEntry inside ElfWriter::build) were not registered,
            #       causing _resolve_field_index to fall through to a global heuristic
            #       that returned wrong indices when field names collided with other
            #       structs (e.g., "info" in SectionEntry vs ElfSection).
            #       Per rustc/mrustc/Go/Zig: every struct definition gets a unique
            #       registration. We use scoped names (<fn_name>::<struct>::<counter>)
            #       analogous to rustc's DefId system.
            item_data = stmt.data
            if item_data is not None:
                item_tag = None
                item_inner = None
                if hasattr(item_data, "tag"):
                    item_tag = item_data.tag
                    item_inner = item_data.data
                elif isinstance(item_data, ast.ItemStruct):
                    item_tag = "Struct"
                    item_inner = item_data

                if item_tag == "Struct" and item_inner is not None:
                    struct_data = item_inner
                    struct_name = ""
                    if hasattr(struct_data, "name"):
                        struct_name = struct_data.name
                    if struct_name:
                        # What: Build scoped name for uniqueness.
                        scoped_name = f"{self.fn_qualified_name}::{struct_name}::{self._local_struct_counter}"
                        self._local_struct_counter += 1

                        # What: Parse and register the struct's fields.
                        fields: List[Tuple[str, Ty]] = []
                        for f in (struct_data.fields or []):
                            fty = ast_type_to_mir_ty(f.ty, self.type_ctx) if f.ty else Ty.mk_unit()
                            fields.append((f.name or f"_{len(fields)}", self.type_ctx.resolve(fty)))

                        # What: Register under scoped name in struct_fields.
                        self.type_ctx.register_struct(scoped_name, fields)
                        # What: Also register under bare name so type lookups from
                        #       Ty.mk_path("SectionEntry") find the local definition.
                        # Why:  _lower_struct_expr produces Ty.mk_path(bare_name);
                        #       _resolve_field_index extracts bare_name from that type
                        #       and looks it up in struct_fields. The bare registration
                        #       ensures the local struct's field layout is found, not
                        #       a same-named struct from another file. This is safe
                        #       because functions are lowered sequentially: by the time
                        #       another function overwrites the bare name, this function's
                        #       MIR already has correct field indices baked in.
                        self.type_ctx.register_struct(struct_name, fields)
                        # What: Record bare->scoped mapping for _lower_struct_expr.
                        self._local_struct_names[struct_name] = scoped_name

    def _lower_let_pattern(self, pat: ast.Pattern, ty: Ty,
                           init_place: Optional[Place],
                           span: Optional[Span]) -> None:
        """What: Bind a let-pattern to a local, optionally initializing from init_place."""
        if pat is None:
            return

        if pat.tag == "Ident":
            data = pat.data
            name = data["name"] if isinstance(data, dict) else str(data)
            is_mut = data.get("is_mut", False) if isinstance(data, dict) else False
            mut = Mutability.MUT if is_mut else Mutability.IMMUT

            local_id = self.body.new_local(ty, mut, name=name, source_info=span)
            self.name_to_local[name] = local_id
            self.type_ctx.bind(name, ty)

            self.body.push_stmt(self.current_block, Statement.storage_live(local_id, span))

            if init_place:
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=local_id),
                        Rvalue.use(Operand.copy(init_place)),
                        source_info=span,
                    ),
                )
                # What: `let f = <capturing closure>` copies the env pointer into f;
                #       carry the closure record onto f so the call site recognizes it.
                if not init_place.projection:
                    self._cap_propagate_binding(init_place.local, local_id)
                    self._bytepacked_propagate_binding(init_place.local, local_id)

        elif pat.tag == "Wildcard":
            pass  # What: Wildcard doesn't bind.

        elif pat.tag == "Tuple":
            pats = pat.data or []
            for i, sub_pat in enumerate(pats):
                sub_ty = self.type_ctx.fresh_infer()
                resolved = self.type_ctx.resolve(ty)
                if resolved.tag == "Tuple" and resolved.data and i < len(resolved.data):
                    sub_ty = resolved.data[i]
                sub_place = None
                if init_place:
                    sub_place = Place(
                        local=init_place.local,
                        projection=init_place.projection + [PlaceElem.field(i, sub_ty)],
                    )
                self._lower_let_pattern(sub_pat, sub_ty, sub_place, span)

        else:
            # What: Other patterns -- create a local for the whole pattern.
            if pat.tag == "Ident":
                pass  # Already handled above
            elif hasattr(pat, "data") and isinstance(pat.data, dict) and "name" in pat.data:
                name = pat.data["name"]
                local_id = self.body.new_local(ty, Mutability.IMMUT, name=name, source_info=span)
                self.name_to_local[name] = local_id
                self.type_ctx.bind(name, ty)

    # R252 -- packed-binding-path constants. Digits are biased by 1 so none is
    # ever 0 and two distinct paths can never pack to the same integer.
    _OR_PATH_BASE = 64
    _OR_PATH_MAX_DIGIT = 63
    _OR_PATH_LIMIT = 100000000000000
    _OR_PATH_NOT_FOUND = -1
    _OR_PATH_OVERFLOW = -2

    def _or_path_push(self, c, off):
        """
        What: Prepend field offset `off` as the next-most-significant digit of
              packed path code `c`. OVERFLOW saturates to -2 and PROPAGATES.
        Why:  R252 -- the one place the packing budget is enforced, so an
              overflow can never leak a code that collides with a real path.
              MIRRORS lower.ub's or_path_push exactly.
        """
        if c < 0 or c >= self._OR_PATH_LIMIT:
            return self._OR_PATH_OVERFLOW
        if off < 0 or off >= self._OR_PATH_MAX_DIGIT:
            return self._OR_PATH_OVERFLOW
        return c * self._OR_PATH_BASE + off + 1

    def _pat_sub_pats(self, pat):
        """Positional sub-patterns of a Tuple / TupleStruct pattern."""
        data = pat.data
        if pat.tag == "Tuple":
            return data if isinstance(data, list) else (data or {}).get("pats") or []
        return (data or {}).get("pats") or []

    def _pat_ident_name(self, pat):
        """The bound name of an Ident pattern."""
        sdata = pat.data
        return sdata["name"] if isinstance(sdata, dict) else str(sdata)

    def _alt_tag_off(self, pat):
        """
        What: The offset a TupleStruct pattern's slot `i` lowers to is
              `i + tag_off`: 0 for a PLAIN tuple struct, 1 for an enum variant
              (whose slot 0 holds the discriminant).
        Why:  R252 -- the detector must compare the offsets _lower_pattern_binding
              EMITS, not bare slot indices; the same name at the same index under
              constructors of different tagged-ness lowers to DIFFERENT
              projections and IS divergent. Reads the SAME predicate the binder
              reads (_tuple_struct_field_tys), so detector and binder cannot drift.
        """
        return 0 if self._tuple_struct_field_tys(pat.data) else 1

    def _collect_binding_names(self, pat, out) -> None:
        """
        What: Every name bound ANYWHERE inside ONE or-pattern alternative, at
              any nesting depth.
        Why:  R249/R252 -- half of the divergence detector. The R249 form was
              DEPTH-1 (direct Ident children of the top-level constructor only),
              and that is exactly where the crash lived: for
              `E::A(Inner::W(x), _) | E::B(_, Inner::W(x))` the top level holds
              no Ident at all, so the name list came back EMPTY, nothing was
              compared, the pattern was reported NOT-divergent, the
              per-alternative prologue was skipped, and the legacy path bound `x`
              from alternative 0 -- reading B's i64 payload slot as an `Inner`
              POINTER and dereferencing it. SIGSEGV on code rustc accepts.
        """
        if pat is None:
            return
        if pat.tag == "Ident":
            out.append(self._pat_ident_name(pat))
        elif pat.tag in ("Tuple", "TupleStruct"):
            for sub in self._pat_sub_pats(pat):
                self._collect_binding_names(sub, out)

    def _binding_path_code(self, pat, name):
        """
        What: The FULL NESTED binding path of `name` inside one alternative,
              packed into a single integer: emitted field offsets, deepest
              first, base 64, biased by 1.
                -1 = this alternative does not bind `name` anywhere.
                -2 = the path is too deep or too wide to pack.
        Why:  R249 compared only the TOP-LEVEL slot index, so a divergence one
              level down was invisible to the gate. Packing to a SCALAR is what
              makes the .ub mirror expressible at all -- .ub has no
              &mut-out-param idiom for a path accumulator, and that missing
              idiom is the entire reason the original was narrowed to depth 1
              instead of being written recursively.

              OVERFLOW IS FAIL-SAFE, NOT FAIL-QUIET: an unpackable path returns
              -2, which _or_divergent_positions treats as DIVERGENT. That routes
              to the per-alternative prologue, which re-binds each alternative
              from ITS OWN path and is therefore correct whether or not the
              paths actually differ. Over-approximating costs at worst the loud
              refusal when variant tags are unresolvable -- never a silent wrong
              value. Budget is ~8 levels of nesting at under 63 fields per level.

              WALKS EXACTLY WHAT THE BINDER WALKS: Tuple and TupleStruct. Struct
              (named-field) and nested Or sub-patterns stay OPAQUE, contributing
              no name, exactly as before -- divergence nested under one of those
              keeps TODAY'S behaviour in BOTH producers. A documented residual,
              strictly no worse than the status quo, and parity-safe.

              MIRRORS lower.ub's alt_binding_path_code EXACTLY. The two
              detectors MUST classify the same patterns or canon and stage2
              emit DIFFERENT MIR -- a self-host parity break.
        """
        if pat is None:
            return self._OR_PATH_NOT_FOUND
        if pat.tag == "Ident":
            return 0 if self._pat_ident_name(pat) == name else self._OR_PATH_NOT_FOUND
        if pat.tag not in ("Tuple", "TupleStruct"):
            return self._OR_PATH_NOT_FOUND
        tag_off = 0 if pat.tag == "Tuple" else self._alt_tag_off(pat)
        found = self._OR_PATH_NOT_FOUND
        for i, sub in enumerate(self._pat_sub_pats(pat)):
            c = self._binding_path_code(sub, name)
            if c != self._OR_PATH_NOT_FOUND:
                found = self._or_path_push(c, i + tag_off)
        return found

    def _or_divergent_positions(self, pat):
        """
        What: Return {name: [path_code_per_alternative]} for an Or-pattern whose
              alternatives bind the same name along DIFFERENT emitted field
              PATHS; {} otherwise.
        Why:  R249/R252 -- gate for the re-dispatch prologue. When every
              alternative agrees (the common case, including every or-pattern in
              the compiler's own .ub sources) this returns {} and the caller
              emits byte-identical MIR to before -- the fix is INERT for existing
              code. That inertness is what keeps the NESTED SAME-POSITION shape
              working: it agrees, so it is never touched. A blanket
              "contains nesting -> refuse" would have regressed exactly that
              shape, which passes today.

              FLAT divergence measured A=1 B=4 C=7 where rustc gives 1/5/9 (a
              silent wrong value); NESTED divergence measured EXIT 139 / SIGSEGV
              where rustc gives 20 (a wild deref, alternative 0's path landing on
              a slot that holds an i64 which is then dereferenced as a pointer).
        """
        if pat is None or pat.tag != "Or":
            return {}
        subs = pat.data or []
        if len(subs) < 2:
            return {}
        names = []
        self._collect_binding_names(subs[0], names)
        divergent = {}
        for name in names:
            p0 = self._binding_path_code(subs[0], name)
            paths = [p0]
            differs = False
            for sub in subs[1:]:
                pn = self._binding_path_code(sub, name)
                paths.append(pn)
                if pn != self._OR_PATH_NOT_FOUND and (
                    pn != p0 or pn == self._OR_PATH_OVERFLOW
                ):
                    differs = True
            if differs:
                divergent[name] = paths
        return divergent

    def _lower_pattern_binding(self, pat: ast.Pattern, source_local: LocalId,
                               span: Optional[Span],
                               expected_ty: Optional[Ty] = None,
                               rebind_only: bool = False) -> None:
        """
        What: Bind pattern variables from a match arm or for-loop iterator.
        Why:  Pass 2.24q73 -- per rustc MIR builder (build/src/matches/mod.rs),
              pattern bindings receive their types from the typeck results table,
              not from fresh inference variables. Without expected_ty propagation,
              the MIR locals for destructured enum payloads (e.g., `place` from
              `Statement::Assign(place, rvalue)`) get Ty::Infer(N) that is never
              bound, causing all downstream field accesses to fail with q68 errors.

              expected_ty mirrors infer_pattern's expected_ty parameter: it flows
              the scrutinee/initializer type through the pattern tree so each
              binding receives the correct concrete type.
        """
        if pat is None:
            return

        # What: Resolve expected_ty to chase any Infer substitutions.
        if expected_ty is not None:
            expected_ty = self.type_ctx.resolve(expected_ty)

        if pat.tag == "Ident":
            data = pat.data
            name = data["name"] if isinstance(data, dict) else str(data)
            # What: Pass 2.24q73 -- use expected_ty for the local's type when available.
            # Why:  Per rustc MIR builder, each pattern binding's local gets its type
            #       from typeck. Previously, fresh_infer() was used unconditionally,
            #       leaving destructured enum payloads as unbound Infer variables.
            #       This was the root cause of 20 Ty::Infer q68 errors across
            #       regalloc.ub, lower.ub, type_inference.ub, borrow_check_bridge.ub.
            if expected_ty is not None and expected_ty.tag != "Infer":
                ty = expected_ty
            else:
                ty = self.type_ctx.fresh_infer()
            # What: R249 -- rebind_only ASSIGNS into the local this name already
            #       owns instead of declaring a new one.
            # Why:  A divergent-position or-pattern (`E::A(x,_,_) | E::B(_,x,_)`)
            #       needs ONE local for `x` written from a DIFFERENT field per
            #       alternative. Registration (new_local / name_to_local /
            #       type_ctx.bind / storage_live) must still happen EXACTLY ONCE,
            #       from alternative 0, so the local, its type and its name are
            #       byte-for-byte what they are today; only the ASSIGNMENT is
            #       re-emitted per alternative. That is a phi-free join through a
            #       pre-allocated slot -- no new SSA machinery.
            if rebind_only:
                local_id = self.name_to_local.get(name)
                if local_id is None:
                    return
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=local_id),
                        Rvalue.use(Operand.copy(Place(local=source_local))),
                        source_info=span,
                    ),
                )
                return
            local_id = self.body.new_local(ty, Mutability.IMMUT, name=name, source_info=span)
            self.name_to_local[name] = local_id
            self.type_ctx.bind(name, ty)

            self.body.push_stmt(self.current_block, Statement.storage_live(local_id, span))
            self.body.push_stmt(
                self.current_block,
                Statement.assign(
                    Place(local=local_id),
                    Rvalue.use(Operand.copy(Place(local=source_local))),
                    source_info=span,
                ),
            )
            # Carry BYTE-PACKED-ness through this bind copy: a Vec<u8> bound from a
            # byte-packed source stays byte-packed (same underlying buffer), so
            # _vec_iter_stride reads it at stride 1. No-op unless source_local is
            # already registered byte-packed (currently only enum-variant Vec<u8>
            # payload temps -- see the TupleStruct arm), so it cannot flip a general
            # declared-Vec<u8> path-local (the documented word-stored hazard).
            # Mirrors lower.ub's bytepacked_propagate_binding at this bind copy.
            self._bytepacked_propagate_binding(source_local, local_id)

        elif pat.tag == "Wildcard":
            pass

        elif pat.tag == "Ref":
            # What: `&q` / `&mut q` against a reference scrutinee -- bind the
            #       inner pattern to the POINTEE by materialising a Deref-
            #       projected read, then recursing on that temp.
            # Why:  There was NO Ref arm here (and none in mir/lower.ub), so a
            #       Ref pattern fell off the end of this if/elif chain and the
            #       name was NEVER registered: `match r { &q => q }` on
            #       `r: &i64 = &11` compiled to exit 0 with the loud-sink
            #       "unresolved path `q` lowered to an uninitialised
            #       placeholder" warning, where rustc gives 11. Only reachable
            #       from the RUST surface -- the sigil surface hard-refuses
            #       `(arm &q q)` with rc=50, and that refusal is CORRECT and
            #       deliberately left alone.
            # WHY NOT PEEL: commit 00e7a36 declined the obvious
            #       `Ref(inner) -> recurse on inner with the SAME source_local`
            #       precisely because peeling registers the name (silencing the
            #       warning) while binding it to the REFERENCE rather than the
            #       pointee -- the gate goes green while `&q` still yields the
            #       wrong value. The binding MUST go THROUGH the reference, so
            #       the Deref projection below is the load-bearing part of this
            #       arm, not an optimisation. Success is the VALUE being 11; the
            #       warning disappearing is necessary but NOT sufficient.
            data = pat.data
            inner = data.get("pat") if isinstance(data, dict) else None
            if inner is not None:
                # What: Prefer the pointee from expected_ty, else from the
                #       source local's own declared type; fall back to Infer.
                # Why:  The Ident arm types its local from what it is handed, so
                #       an untyped temp here would re-open the q68 Infer class
                #       this function already guards against elsewhere.
                pointee_ty = None
                if expected_ty is not None and expected_ty.tag == "Ref":
                    pointee_ty = expected_ty.data[1]
                if pointee_ty is None:
                    locals_list = self.body.locals
                    if source_local < len(locals_list):
                        src_ty = self.type_ctx.resolve(locals_list[source_local].ty)
                        if src_ty is not None and src_ty.tag == "Ref":
                            pointee_ty = src_ty.data[1]
                if pointee_ty is None:
                    pointee_ty = self.type_ctx.fresh_infer()
                # What: SCALAR vs AGGREGATE pointee need OPPOSITE treatment.
                # Why:  scalar (&i64) -- the VALUE lives at [ptr], so the
                #       terminal Deref load is right. AGGREGATE (&(i64,i64),
                #       &Struct) -- the compiler already represents aggregates
                #       BY REFERENCE, so the sub-patterns' own Field projections
                #       read THROUGH the pointer; loading here would hand them
                #       the first WORD as if it were a base address and they
                #       would project off it (MEASURED: SIGSEGV where rustc
                #       gives 7). Passing the reference through for aggregates
                #       LOOKS like the forbidden peel, but it peels for a
                #       pointee whose value representation IS the pointer -- the
                #       binding still goes through the reference. Mirrors
                #       mir/lower.ub.
                pointee_is_scalar = (
                    pointee_ty is not None
                    and pointee_ty.tag in ("Int", "UInt", "Float", "Bool", "Char")
                )
                if not pointee_is_scalar:
                    self._lower_pattern_binding(inner, source_local, span,
                                                expected_ty=pointee_ty,
                                                rebind_only=rebind_only)
                    return
                deref_tmp = self.body.new_temp(pointee_ty, span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=deref_tmp),
                        Rvalue.use(Operand.copy(Place(
                            local=source_local,
                            projection=[PlaceElem.deref()],
                        ))),
                        source_info=span,
                    ),
                )
                self._lower_pattern_binding(inner, deref_tmp, span,
                                            expected_ty=pointee_ty,
                                            rebind_only=rebind_only)

        elif pat.tag == "Or":
            # What: q171 -- bind from the FIRST sub-pattern. Or-patterns CAN
            #       capture (e.g. `Stmt::Expr(expr) | Stmt::Semi(expr)`), and Rust
            #       requires every alternative to bind the same variables at the
            #       same positions/types, so the first alternative's bindings apply
            #       to whichever alternative matched at runtime.
            # Why:  This used to be a no-op assuming all Or-patterns were
            #       capture-free (true for parser.ub's `TokenKind::Fn | ...`). But
            #       mir/lower.ub's own `Stmt::Expr(expr) | Stmt::Semi(expr)` has a
            #       capture; leaving `expr` unbound produced a NULL `&Expr` →
            #       SIGSEGV in compiled Stage-1 when lowering while/re-assignment.
            subs = pat.data or []
            if subs:
                self._lower_pattern_binding(subs[0], source_local, span,
                                            expected_ty=expected_ty,
                                            rebind_only=rebind_only)

        elif pat.tag == "Tuple":
            # What: Destructure tuple patterns by extracting each field.
            # Why:  Pass 2.14n fix -- previously passed the entire source_local
            #       to each sub-pattern without field extraction, so all bindings
            #       (op, prec, right_assoc) pointed to the whole tuple instead of
            #       individual fields. This caused list-vs-int TypeError in
            #       parse_expr_prec when comparing prec (actually the whole tuple)
            #       against min_prec (an int). Field index starts at 0 (no
            #       discriminant tag unlike TupleStruct which starts at i+1).
            # What: Pass 2.24q73 -- extract sub-types from expected_ty when it's a Tuple.
            sub_types = []
            if expected_ty is not None and expected_ty.tag == "Tuple" and expected_ty.data:
                sub_types = list(expected_ty.data)
            for i, sub_pat in enumerate(pat.data or []):
                sub_ty = sub_types[i] if i < len(sub_types) else self.type_ctx.fresh_infer()
                field_tmp = self.body.new_temp(sub_ty, span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=field_tmp),
                        Rvalue.use(Operand.copy(Place(
                            local=source_local,
                            projection=[PlaceElem.field(i, Ty.mk_unit())],
                        ))),
                        source_info=span,
                    ),
                )
                self._lower_pattern_binding(sub_pat, field_tmp, span, expected_ty=sub_ty,
                                            rebind_only=rebind_only)

        elif pat.tag == "TupleStruct":
            data = pat.data
            pats = data.get("pats") or []
            if pats:
                # What: For enum variant patterns like Some(x), Ok(v), Err(e),
                #       the source is the full enum value [tag, payload_0, ...].
                #       Each sub-pattern binds to field (i+1) of the source
                #       (field 0 is the discriminant tag).
                # Why:  Bug H fix addendum -- previously bound sub-patterns to the
                #       full enum value rather than extracting the payload field.
                #       This caused kind.clone() in `Some(kind) => ...` to clone
                #       the entire Option instead of just the inner TokenKind.
                #
                # What: Pass 2.24q73 -- resolve variant field types from enum_variants
                #       registry and pass them to recursive calls as expected_ty.
                # Why:  Per rustc MIR builder (build/src/matches/mod.rs), each variant
                #       payload binding gets its type from the variant definition via
                #       typeck. Without this, payloads of cross-file enum variants
                #       (e.g., Statement::Assign's place/rvalue fields) get Infer types
                #       that are never resolved, causing q68 field-access failures.
                # What: R197 BUG-G1 -- gate the field OFFSET on whether the pattern
                #       names a registered STRUCT. An enum variant value is laid out
                #       [tag, f0, f1, ...] so its payload fields start at index i+1;
                #       a PLAIN tuple struct `Report(a, b)` is a TAGLESS Struct
                #       aggregate (R190 ctor) with fields at 0,1 -- reading at i+1
                #       for it bound slots 1,2 (garbage / OOB read). The gate is
                #       struct_fields membership, NOT segment count: `Some(x)`,
                #       `Ok(v)`, `Err(e)` are 1-segment tuple-struct patterns yet are
                #       ENUM VARIANTS that MUST keep offset i+1 -- only a name that
                #       resolves to a real struct is tagless. Plain-struct field
                #       types come from the struct registry (the same source `.N`
                #       access uses); the concrete ty rides the projection.
                plain_field_tys = self._tuple_struct_field_tys(data)
                variant_float_flags: List[int] = []
                variant_string_flags: List[int] = []
                if plain_field_tys:
                    field_tys = plain_field_tys
                    tag_offset = 0
                else:
                    field_tys = _resolve_tuple_struct_variant_fields(
                        data, self.type_ctx, expected_ty or self.type_ctx.fresh_infer()
                    )
                    tag_offset = 1
                    # What: BUG-D lockstep -- mirror lower.ub's ev_field_float override.
                    #       For a 2+segment named enum variant `E::F(x)`, force an f64
                    #       payload binding to Ty::Float(F64) so a later `x as i64`
                    #       lowers via cvttsd2si (float->int). The native producer needs
                    #       the scalar column because resolve_variant_payload_ty's
                    #       enum_variants HashMap read is Trap-2 in canon (Float dropped
                    #       -> raw IEEE bits); the .py's HashMap resolution above already
                    #       yields Float, so this is a strict no-op that only ever forces
                    #       Float (never regresses) -- present for producer symmetry.
                    _path = data.get("path")
                    _segs = (getattr(_path, "segments", None) or []) if _path else []
                    if len(_segs) >= 2:
                        _en = _segs[-2].ident if hasattr(_segs[-2], "ident") else str(_segs[-2])
                        _vn = _segs[-1].ident if hasattr(_segs[-1], "ident") else str(_segs[-1])
                        variant_float_flags = self.type_ctx.lookup_variant_field_float(_en, _vn)
                        # What: R244 item LL lockstep -- mirror lower.ub's ev_field_string
                        #       override. Force a String payload binding to Ty::Path("String")
                        #       so .len()/.starts_with()/.ends_with() route to String::len
                        #       (5 for "hello"), not the bare "len" -> __ubeloer_vec_len
                        #       ([ptr+8] garbage). The native producer needs the scalar
                        #       column because resolve_variant_payload_ty's HashMap read is
                        #       Trap-2 in canon (String dropped); the .py's HashMap resolution
                        #       already yields String, so this only ever forces String (never
                        #       regresses) -- present for producer symmetry.
                        variant_string_flags = self.type_ctx.lookup_variant_field_string(_en, _vn)
                for i, sub_pat in enumerate(pats):
                    sub_ty = field_tys[i] if i < len(field_tys) else self.type_ctx.fresh_infer()
                    if i < len(variant_float_flags) and variant_float_flags[i] == 1:
                        sub_ty = Ty.mk_float(FloatTy.F64)
                    if i < len(variant_string_flags) and variant_string_flags[i] == 1:
                        sub_ty = Ty.mk_path("String")
                    field_tmp = self.body.new_temp(sub_ty, span)
                    self.body.push_stmt(
                        self.current_block,
                        Statement.assign(
                            Place(local=field_tmp),
                            Rvalue.use(Operand.copy(Place(
                                local=source_local,
                                projection=[PlaceElem.field(i + tag_offset, sub_ty)],
                            ))),
                            source_info=span,
                        ),
                    )
                    # BYTE-PACKED ENUM-VARIANT PAYLOAD: a Vec<u8>/Vec<i8> stored in an
                    # enum variant carries the byte-packed buffer it was built with,
                    # but the per-function byte-packed registry cannot see across the
                    # enum boundary. Mark the payload temp byte-packed (keyed on its
                    # element type u8/i8, as the push_byte site does) so a later
                    # `for x in payload.iter()` reads it at stride 1; the propagate in
                    # the Ident arm carries the flag onto the bound name. Reading a
                    # 1-byte-packed buffer at the default 8-byte stride runs off the
                    # end into adjacent heap whose garbage differs between the two
                    # producers (the canon!=stage2 divergence). Narrow to enum
                    # payloads: does NOT flip general declared-Vec<u8> path-locals
                    # (the documented word-stored hazard). Mirrors lower.ub.
                    # ONLY the enum-variant path (tag_offset==1): lower.ub uses
                    # fresh_infer for a plain (tagless) tuple-struct payload here, so
                    # its byte-pack check never fires for one; gating on tag_offset
                    # keeps canon == stage2 (a plain-struct Vec<u8> payload is a
                    # separate, consistently-unhandled case, not a divergence).
                    if tag_offset == 1:
                        _bp_t = sub_ty
                        if _bp_t.tag == "Ref" and _bp_t.data:
                            _bp_t = _bp_t.data[1]
                        _bp_elem = ""
                        if _bp_t.tag == "Path" and isinstance(_bp_t.data, tuple):
                            _bp_nm, _bp_ga = _bp_t.data
                            if _bp_nm == "Vec" and _bp_ga is not None and getattr(_bp_ga, "args", None):
                                _bp_elem = _extract_type_name(_bp_ga.args[0])
                        if _bp_elem in ("u8", "i8"):
                            self._bytepacked_vec_locals.append(field_tmp)
                    self._lower_pattern_binding(sub_pat, field_tmp, span, expected_ty=sub_ty,
                                            rebind_only=rebind_only)

        elif pat.tag == "Struct":
            # What: R197 BUG-G2 -- named-struct destructure `S { p, q }` had NO
            #       binding arm, so its field bindings fell through unbound and
            #       read garbage. Resolve each field pattern BY NAME to its
            #       declared index in the struct def (the SAME registry
            #       _resolve_field_index uses for `s.p`), then recurse. Layout is
            #       tagless: field `f` sits at its declared index (no discriminant).
            data = pat.data
            field_pats = data.get("fields") or []
            decl = self.type_ctx.struct_fields.get(self._pattern_struct_name(data)) or []
            name_to_idx = {fname: idx for idx, (fname, _fty) in enumerate(decl)}
            name_to_ty = {fname: fty for (fname, fty) in decl}
            for fp in field_pats:
                fname = fp.get("name") if isinstance(fp, dict) else getattr(fp, "name", None)
                sub_pat = fp.get("pattern") if isinstance(fp, dict) else getattr(fp, "pattern", None)
                if fname is None or sub_pat is None:
                    continue
                idx = name_to_idx.get(fname)
                if idx is None:
                    continue
                sub_ty = name_to_ty.get(fname) or self.type_ctx.fresh_infer()
                field_tmp = self.body.new_temp(sub_ty, span)
                self.body.push_stmt(
                    self.current_block,
                    Statement.assign(
                        Place(local=field_tmp),
                        Rvalue.use(Operand.copy(Place(
                            local=source_local,
                            projection=[PlaceElem.field(idx, sub_ty)],
                        ))),
                        source_info=span,
                    ),
                )
                self._lower_pattern_binding(sub_pat, field_tmp, span, expected_ty=sub_ty,
                                            rebind_only=rebind_only)


# =============================================================================
# SECTION 3 -- Item Lowering
# =============================================================================

def _lower_fn_item(item_fn: ast.ItemFn, type_ctx: TypeContext,
                   self_type_name: str = "") -> MirFn:
    """
    What: Lower a function item to MirFn.
    Why:  For impl methods, `self_type_name` is the owning type (e.g. "Counter").
          Self-params are lowered as an explicit first parameter typed to the
          owning type (or &/&mut reference to it). The emitted MirFn.name is
          mangled to `Type::method` when self_type_name is non-empty.
    """
    # What: If this method belongs to an impl, bind "Self" in the type context
    #       so `infer_fn` resolves self-param types correctly.
    if self_type_name:
        type_ctx.type_registry["Self"] = Ty.mk_path(self_type_name)

    # What: Construct the qualified function name for scoped local struct naming.
    # Why:  Pass 2.24q68 -- local structs inside fn bodies need unique scoped names
    #       in struct_fields to avoid field-index collisions with top-level structs
    #       sharing the same field names. E.g., SectionEntry (local to ElfWriter::build)
    #       vs ElfSection (top-level) both have "info" but at different indices.
    fn_qualified_name = item_fn.name or ""
    if self_type_name:
        fn_qualified_name = f"{self_type_name}::{item_fn.name}"

    lowerer = FnLowerer(type_ctx, fn_qualified_name=fn_qualified_name)
    body = lowerer.lower_fn_body(item_fn)

    # What: Extract parameter name-type pairs from the AST Param list.
    # Why:  Param has .pattern (not .name); name lives inside
    #       pattern.data["name"] for Ident patterns. Bug fix from Pass 2.12.
    #       Pass 2.13a: self-params are no longer skipped -- they become an
    #       explicit first parameter with the correct self type.
    params = []
    for p in (item_fn.params or []):
        if p.is_self or p.is_ref_self or p.is_mut_self or p.is_ref_mut_self:
            # What: Emit self as the explicit first parameter.
            # Why:  Bytecode has no implicit receiver; self must be a real local.
            base_ty = Ty.mk_path(self_type_name) if self_type_name else Ty.mk_path("Self")
            if p.is_ref_self:
                self_ty = Ty.mk_ref(Region(), base_ty, Mutability.IMMUT)
            elif p.is_ref_mut_self:
                self_ty = Ty.mk_ref(Region(), base_ty, Mutability.MUT)
            elif p.is_mut_self:
                self_ty = base_ty  # What: `mut self` -- owned, mutable binding.
            else:
                self_ty = base_ty  # What: `self` -- owned, immutable binding.
            params.append(("self", self_ty))
            continue
        ty = lowerer.type_ctx.resolve(
            ast_type_to_mir_ty(p.ty, type_ctx) if p.ty else type_ctx.fresh_infer()
        )
        name = ""
        if p.pattern and p.pattern.tag == "Ident":
            data = p.pattern.data
            name = data["name"] if isinstance(data, dict) else str(data)
        params.append((name, ty))

    ret_ty = ast_type_to_mir_ty(item_fn.ret_type, type_ctx) if item_fn.ret_type else Ty.mk_unit()

    # What: Mangle name if this is an impl method.
    # Why:  Bytecode function table keys are `Type::method` so call-sites
    #       can resolve both `obj.method()` and `Type::method()` forms.
    fn_name = item_fn.name
    if self_type_name:
        fn_name = f"{self_type_name}::{item_fn.name}"

    return MirFn(
        name=fn_name,
        params=params,
        return_type=type_ctx.resolve(ret_ty),
        body=body,
        generics=item_fn.generics,
        is_async=item_fn.is_async,
        span=item_fn.span,
    )


def _lower_struct_item(item_struct: ast.ItemStruct,
                       type_ctx: TypeContext) -> MirStruct:
    """What: Lower a struct item to MirStruct."""
    fields: List[Tuple[Optional[str], Ty]] = []
    for f in (item_struct.fields or []):
        ty = ast_type_to_mir_ty(f.ty, type_ctx) if f.ty else Ty.mk_unit()
        fields.append((f.name, type_ctx.resolve(ty)))

    # What: Register in type context for downstream inference.
    if item_struct.name:
        # What: Build (name, ty) pairs for registration, using the actual field name.
        # Why:  Pass 2.15 fix -- previously used `f.name` which was a stale loop variable
        #       from line 1535, always referring to the LAST field. This caused all
        #       fields to register with the same name, making field index resolution
        #       default to 0 for every named access.
        named_fields = [(name or f"_{i}", ty) for i, (name, ty) in enumerate(fields)]
        type_ctx.register_struct(item_struct.name, [(n, t) for n, t in named_fields if n])

    return MirStruct(
        name=item_struct.name,
        fields=fields,
        kind=item_struct.kind,
        generics=item_struct.generics,
        span=item_struct.span,
    )


def _resolve_enum_discriminants(item_enum) -> List[int]:
    """What: Per-variant discriminant values for an enum item, Rust-style: the
          explicit `= N` when present, else the running counter (last + 1). So
          `enum{A=1,B,C}` -> [1,2,3] and `enum{A,B=5,C}` -> [0,5,6].
    Why:  enum-explicit-discriminants -- mirrors mir/lower.ub
          resolve_enum_discriminants (+ enum_disc_const_eval via the now-wired
          const_eval.eval_enum_discriminant). A non-const-evaluable discriminant
          falls back to the running counter, matching the .ub None arm."""
    out: List[int] = []
    nxt = 0
    for v in (item_enum.variants or []):
        val = nxt
        disc = getattr(v, "discriminant", None)
        if disc is not None:
            try:
                val = eval_enum_discriminant(disc)
            except ConstEvalError:
                val = nxt
        out.append(val)
        nxt = val + 1
    return out


def _lower_enum_item(item_enum: ast.ItemEnum,
                     type_ctx: TypeContext) -> MirEnum:
    """What: Lower an enum item to MirEnum."""
    variants: List[Tuple[str, str, List[Tuple[Optional[str], Ty]]]] = []
    for v in (item_enum.variants or []):
        v_fields: List[Tuple[Optional[str], Ty]] = []
        for f in (v.fields or []):
            ty = ast_type_to_mir_ty(f.ty, type_ctx) if f.ty else Ty.mk_unit()
            v_fields.append((f.name, type_ctx.resolve(ty)))
        variants.append((v.name, v.kind, v_fields))

    if item_enum.name:
        type_ctx.register_enum(item_enum.name, variants,
                               _resolve_enum_discriminants(item_enum))

    return MirEnum(
        name=item_enum.name,
        variants=variants,
        generics=item_enum.generics,
        span=item_enum.span,
    )


def _lower_trait_item(item_trait: ast.ItemTrait,
                      type_ctx: TypeContext) -> MirTrait:
    """What: Lower a trait item to MirTrait."""
    methods: List[MirFn] = []
    for sub_item in (item_trait.items or []):
        if hasattr(sub_item, "tag") and sub_item.tag == "Fn":
            methods.append(_lower_fn_item(sub_item.data, type_ctx))
        elif isinstance(sub_item, ast.ItemFn):
            methods.append(_lower_fn_item(sub_item, type_ctx))

    supertraits = [str(s) for s in (item_trait.supertraits or [])]

    return MirTrait(
        name=item_trait.name,
        methods=methods,
        supertraits=supertraits,
        generics=item_trait.generics,
        span=item_trait.span,
    )


def _lower_impl_item(item_impl: ast.ItemImpl,
                     type_ctx: TypeContext) -> MirImpl:
    """
    What: Lower an impl block to MirImpl with mangled method names.
    Why:  Each method gets its name mangled to `Type::method` so the bytecode
          function table can resolve both `obj.method()` and `Type::method()`
          call forms. Self-params are reified as explicit first parameters.
    """
    # What: Extract self type name first -- needed for method mangling.
    self_type_name = ""
    if item_impl.self_type:
        if item_impl.self_type.tag == "Path" and item_impl.self_type.data:
            if hasattr(item_impl.self_type.data, "segments") and item_impl.self_type.data.segments:
                self_type_name = item_impl.self_type.data.segments[0].ident

    trait_name = None
    if item_impl.trait_path and hasattr(item_impl.trait_path, "segments"):
        if item_impl.trait_path.segments:
            trait_name = item_impl.trait_path.segments[0].ident

    # What: Register Self as an alias for the implementing type.
    # Why:  Pass 2.15 fix: methods use `self.field` which lowers to a field
    #       access on a value of type `Self`. The field index resolver needs
    #       to map `Self` to the concrete struct (e.g., `Lexer`) to look up
    #       field names and their indices. Without this binding, ALL named
    #       field accesses on self default to index 0.
    if self_type_name and self_type_name in type_ctx.struct_fields:
        type_ctx.struct_fields["Self"] = type_ctx.struct_fields[self_type_name]

    # What: Lower each method with the self type name for mangling + self-param.
    # Why:  Per-method try/except so a single method failure doesn't kill the
    #       entire impl block. Pre-q92, one q68 error in any method would
    #       propagate through _lower_impl_item → _lower_item → blanket except,
    #       turning ALL methods into noop stubs. With per-method isolation,
    #       only the failing method is skipped.
    methods: List[MirFn] = []
    for sub_item in (item_impl.items or []):
        # What: R86 -- skip lowering the derived `clone` of generic stdlib containers.
        # Why:  These bodies recurse into Self::clone on a type-erased payload and
        #       crash on scalars (see _is_suppressed_container_clone). The known-good
        #       canon emits none; .clone() routes to the __ubeloer_clone intrinsic.
        #       Also drop any pre-registered fn_registry entry so the qualifier at
        #       _lower_method_call falls back to the bare "clone" symbol.
        _sub_method_name = getattr(
            sub_item.data if hasattr(sub_item, "data") else sub_item, "name", None)
        if _sub_method_name and _is_suppressed_container_clone(item_impl, _sub_method_name):
            _q = f"{self_type_name}::clone" if self_type_name else "clone"
            if _q in type_ctx.fn_registry:
                del type_ctx.fn_registry[_q]
            continue
        # What: R86 cascade -- skip lowering the derived inherent data methods of
        #       generic stdlib containers (e.g. HashMap::insert/get/remove/
        #       contains_key) that the known-good canon routes to intrinsics.
        # Why:  These bodies mis-lower `&mut self.buckets[idx]` to NULL and crash in
        #       __ubeloer_mem_replace (see _is_suppressed_container_method). The
        #       known-good emits none; the call routes to the bare method symbol
        #       (-> smart-dispatch intrinsic). Drop any pre-registered fn_registry
        #       entry so the qualifier in _lower_method_call falls back to bare.
        if _sub_method_name and _is_suppressed_container_method(item_impl, _sub_method_name):
            _q = f"{self_type_name}::{_sub_method_name}" if self_type_name else _sub_method_name
            if _q in type_ctx.fn_registry:
                del type_ctx.fn_registry[_q]
            continue
        try:
            if hasattr(sub_item, "tag") and sub_item.tag == "Fn":
                methods.append(_lower_fn_item(sub_item.data, type_ctx, self_type_name))
            elif isinstance(sub_item, ast.ItemFn):
                methods.append(_lower_fn_item(sub_item, type_ctx, self_type_name))
        except (LowerError, TypeError, Exception) as _e:
            _method_name = getattr(sub_item.data if hasattr(sub_item, "data") else sub_item, "name", "?")
            type_ctx.errors.append(TypeError(
                f"q68: [{self_type_name}::{_method_name}] {_e}"))
            # What: Class F2 — drop the pre-registered fn_registry entries for
            #       this method so downstream resolution doesn't believe the
            #       method exists. Otherwise method calls would route to an
            #       unresolved symbol and silently become a noop stub at link
            #       time, masking the real lowering failure.
            if self_type_name and _method_name != "?":
                _qualified = f"{self_type_name}::{_method_name}"
                if _qualified in type_ctx.fn_registry:
                    del type_ctx.fn_registry[_qualified]
                # What: Bare-name entry may have been registered if no prior
                #       impl claimed it. Only remove if it still maps to this
                #       method's signature (best-effort via key presence —
                #       overwrites from later impls naturally win at registration).
                if _method_name in type_ctx.fn_registry:
                    del type_ctx.fn_registry[_method_name]

    # What: Clean up Self binding to avoid leaking to next impl block.
    if "Self" in type_ctx.struct_fields and self_type_name:
        if type_ctx.struct_fields.get("Self") is type_ctx.struct_fields.get(self_type_name):
            del type_ctx.struct_fields["Self"]

    return MirImpl(
        trait_name=trait_name,
        self_type_name=self_type_name,
        methods=methods,
        generics=item_impl.generics,
        span=item_impl.span,
    )


def _lower_const_item(item_const: ast.ItemConst,
                      type_ctx: TypeContext) -> MirConstItem:
    """What: Lower a const item to MirConst."""
    ty = ast_type_to_mir_ty(item_const.ty, type_ctx) if item_const.ty else Ty.mk_unit()
    return MirConstItem(
        name=item_const.name,
        ty=type_ctx.resolve(ty),
        span=item_const.span,
    )


def _ast_type_is_float(ty: Any) -> bool:
    """
    What: True iff `ty` names f32/f64 directly.
    Why:  Guards the const-fold of `x as T` below, where the fold is bit-identity
          and so only sound for non-float targets. Pointer/reference targets are
          deliberately NOT looked through: `0 as *mut f64` casts an integer ADDRESS
          and is perfectly foldable. Mirror of mir/lower.ub:ast_type_is_float.
    """
    if getattr(ty, "tag", None) != "Path":
        return False
    path = ty.data
    segs = getattr(path, "segments", None) or []
    if len(segs) != 1:
        return False
    return getattr(segs[0], "ident", "") in ("f32", "f64")


def _eval_const_scalar_expr(expr: Any, ctx: TypeContext) -> Optional[int]:
    """
    What: Fold a const expression to an integer scalar, or None if it does not fold.
    Why:  Mirror of mir/lower.ub:eval_const_expr_scalar, which canon-Python never had
          an equivalent of. Needed so `_lower_static_item` can carry a `static mut`
          INITIALIZER into MIR instead of dropping it -- the dropped initializer was
          a silent miscompile (`static mut X: i64 = 9;` read back 0).
          Returns None for anything non-foldable; the caller turns that into a LOUD
          refusal downstream rather than a silent zero.
    """
    tag = getattr(expr, "tag", None)

    if tag == "Lit":
        lit = expr.data
        ltag = getattr(lit, "tag", None)
        val = getattr(lit, "value", None)
        if ltag == "Int" and isinstance(val, int):
            return int(val)
        if ltag == "Bool":
            return 1 if val else 0
        if ltag == "Char" and isinstance(val, str) and len(val) == 1:
            return ord(val)
        if ltag == "Char" and isinstance(val, int):
            return int(val)
        if ltag == "Byte" and isinstance(val, int):
            return int(val)
        return None

    if tag == "Path":
        path = expr.data
        segs = getattr(path, "segments", None) or []
        if len(segs) == 1:
            name = getattr(segs[0], "ident", "")
            cv = ctx.const_values.get(name)
            if isinstance(cv, bool):
                return 1 if cv else 0
            if isinstance(cv, int):
                return int(cv)
        return None

    if tag == "Paren":
        return _eval_const_scalar_expr(expr.data, ctx)

    if tag == "As":
        # See the float guard's rationale in _ast_type_is_float: the fold is on the
        # BITS, so `9 as f64` must not become the integer 9.
        if _ast_type_is_float(expr.data.get("ty")):
            return None
        return _eval_const_scalar_expr(expr.data.get("expr"), ctx)

    if tag == "Unary":
        inner = _eval_const_scalar_expr(expr.data.get("expr"), ctx)
        if inner is None:
            return None
        op = getattr(expr.data.get("op"), "tag", None)
        if op == "Neg":
            return -inner
        if op == "Not":
            return ~inner
        return None

    if tag == "Binary":
        lhs = _eval_const_scalar_expr(expr.data.get("lhs"), ctx)
        rhs = _eval_const_scalar_expr(expr.data.get("rhs"), ctx)
        if lhs is None or rhs is None:
            return None
        op = getattr(expr.data.get("op"), "tag", None)
        if op == "Add":
            return lhs + rhs
        if op == "Sub":
            return lhs - rhs
        if op == "Mul":
            return lhs * rhs
        if op == "Div":
            return lhs // rhs if rhs != 0 else None
        if op == "Rem":
            return lhs % rhs if rhs != 0 else None
        if op == "BitAnd":
            return lhs & rhs
        if op == "BitOr":
            return lhs | rhs
        if op == "BitXor":
            return lhs ^ rhs
        if op == "Shl":
            return lhs << rhs
        if op == "Shr":
            return lhs >> rhs
        return None

    return None


def _lower_static_item(item_static: ast.ItemStatic,
                       type_ctx: TypeContext) -> MirStaticItem:
    """
    What: Lower a static item to MirStatic, CARRYING its initializer.
    Why:  This used to omit `value=` entirely, so a `static mut X: i64 = 9;` reached
          the emitter as a bare name and got an 8-byte ZERO-FILLED slot -- the
          initializer was silently dropped and X read 0 where rustc says 9.
          Mirror of mir/lower.ub:lower_static_item.

          THREE-WAY result, and the three must stay distinguishable downstream:
            None                -> no initializer written; a zero slot is correct.
            Const.scalar(...)   -> folded; codegen writes these bytes into the slot.
            Const("Unevaluated")-> an initializer WAS written but does not fold.
                                   This marker is what makes codegen REFUSE LOUDLY.
                                   Collapsing it to None would silently zero the slot,
                                   which is the very bug being fixed.
    """
    ty = ast_type_to_mir_ty(item_static.ty, type_ctx) if item_static.ty else Ty.mk_unit()
    rty = type_ctx.resolve(ty)

    value: Optional[Const] = None
    if getattr(item_static, "value", None):
        folded = _eval_const_scalar_expr(item_static.value, type_ctx)
        if folded is None:
            value = Const("Unevaluated", item_static.name)
        else:
            value = Const.scalar(folded, rty)

    return MirStaticItem(
        name=item_static.name,
        ty=rty,
        value=value,
        is_mut=item_static.is_mut,
        span=item_static.span,
    )


def _lower_type_item(item_type: ast.ItemType,
                     type_ctx: TypeContext) -> MirTypeAlias:
    """What: Lower a type alias to MirTypeAlias."""
    ty = ast_type_to_mir_ty(item_type.ty, type_ctx) if item_type.ty else Ty.mk_unit()
    return MirTypeAlias(
        name=item_type.name,
        ty=type_ctx.resolve(ty),
        generics=item_type.generics,
        span=item_type.span,
    )


# =============================================================================
# SECTION 4 -- Crate Lowering (Top-Level Entry Point)
# =============================================================================

def lower_crate(ast_crate: ast.Crate,
                cross_file_struct_fields: Optional[Dict[str, List[Tuple[str, Ty]]]] = None,
                cross_file_fn_signatures: Optional[Dict[str, Tuple[List[Ty], Ty]]] = None,
                cross_file_const_values: Optional[Dict[str, Any]] = None,
                cross_file_enum_variants: Optional[Dict[str, List]] = None,
                ) -> Tuple[MirCrate, List[LowerError]]:
    """
    What: Lower an entire AST Crate to a MirCrate.
    Why:  This is the top-level entry point for Pass 2.3. For each item in the
          crate, produce a corresponding MirItem with type-checked, desugared MIR.

    Args:
        ast_crate: The parsed AST crate to lower.
        cross_file_struct_fields: Optional pre-registered struct field info from other
            compilation units (Pass 2.24q31). When provided, these are seeded into the
            TypeContext before lowering so that field access on cross-file struct types
            (e.g., &param.field where param's type is defined elsewhere) can be resolved.
        cross_file_fn_signatures: Optional pre-registered function/method signatures
            from other compilation units (Pass 2.24q37). When provided, seeds the
            fn_registry so that method calls to cross-file impl methods (e.g.,
            ElfWriter::build_executable in writer.ub called from crate_to_elf.ub)
            resolve to qualified names instead of falling through to bare-name stubs.
        cross_file_const_values: Optional pre-registered const values from other
            compilation units (Pass 2.24q62). When provided, seeds const_values so
            that cross-file const references (e.g., ET_EXEC from elf_types.ub used
            in writer.ub) resolve to their literal values instead of zero-init temps.

    Returns:
        (mir_crate, errors) -- errors is empty on success.
    """
    type_ctx = TypeContext()
    errors: List[LowerError] = []
    mir_items: List[MirItem] = []

    # What: Seed cross-file struct definitions into the type context.
    # Why:  Pass 2.24q31 -- per-file compilation loses cross-file struct info.
    #       Without this, `_detect_vec_iter_source` can't resolve field types
    #       for parameters whose struct type is defined in another .ub file
    #       (e.g., `crate_: &MicroopCrate` where MicroopCrate is in microop.ub
    #       but used in crate_to_elf.ub). Pre-seeding makes these types visible.
    if cross_file_struct_fields:
        for struct_name, fields in cross_file_struct_fields.items():
            if struct_name not in type_ctx.struct_fields:
                type_ctx.register_struct(struct_name, fields)

    # What: Seed cross-file function/method signatures into the type context.
    # Why:  Pass 2.24q37 -- per-file compilation can't resolve method calls when
    #       the impl block lives in a different .ub file. Without this, method
    #       resolution falls through to bare name, which is unresolved at link time
    #       and becomes a noop stub. Pre-seeding makes qualified names (Type::method)
    #       visible in fn_registry so _lower_method_call emits the correct symbol.
    if cross_file_fn_signatures:
        for fn_name, (params, ret) in cross_file_fn_signatures.items():
            if fn_name not in type_ctx.fn_registry:
                type_ctx.register_fn(fn_name, params, ret)

    # What: Seed cross-file const values into the type context.
    # Why:  Pass 2.24q62 -- per-file compilation can't resolve module-level pub const
    #       items defined in other .ub files. Without this, references like ET_EXEC,
    #       EM_X86_64, SHF_ALLOC from elf_types.ub used in writer.ub resolve to zero-
    #       init temps (value 0), producing corrupt ELF headers (e_type=0, e_machine=0).
    #       Pre-seeding const_values makes these available to _lower_path_expr.
    if cross_file_const_values:
        for const_name, const_val in cross_file_const_values.items():
            if const_name not in type_ctx.const_values:
                type_ctx.const_values[const_name] = const_val

    # Pass 2.24q105: process use-aliases BEFORE _pre_register_item so module
    # aliases (`ast::BinOp`) resolve during fn signature pre-registration too.
    for item in (ast_crate.items or []):
        if item is not None and getattr(item, "tag", None) == "Use":
            _register_use_aliases(item.data, [], type_ctx)

    # What: First pass -- register all type/fn names for forward references.
    # Why:  Same-file enums/structs/fns are registered here via _pre_register_item,
    #       which calls register_enum (populating both enum_variants AND type_registry).
    #       This MUST run before cross-file enum seeding so same-file definitions
    #       take priority (won't be overwritten since we skip existing entries).
    for item in (ast_crate.items or []):
        _pre_register_item(item, type_ctx)

    # What: Seed cross-file enum variant definitions into the type context.
    # Why:  Pass 2.24q72 -- per-file compilation can't resolve TupleStruct/Struct
    #       pattern variant field types when the enum is defined in another .ub file.
    #       Without this, match arms on cross-file enums (e.g., Statement::Assign in
    #       regalloc.ub where Statement is defined in mir.ub) produce Infer bindings
    #       and downstream field accesses fail with q68 errors. Pre-seeding enum_variants
    #       makes variant field types available to infer_pattern.
    #
    #       q71 disabled seeding because it caused runtime segfault (exit=139). The root
    #       cause was a dual-domain tag mismatch: SwitchInt used positional indices
    #       (0, 1, 2, ...) from enum_variants while stub constructors used 1000+idx
    #       tags. Enabling seeding flipped cross-file match dispatch from runtime
    #       comparison (both sides 1000+idx) to SwitchInt (0..N vs 1000+N -> mismatch
    #       -> otherwise -> segfault). q72 fixes this by unifying the stub builder's
    #       tags with the positional indices from enum_variants.
    #
    #       Seed directly into enum_variants WITHOUT calling register_enum to avoid
    #       the type_registry side effect (Ty.mk_path(name)) which could interfere
    #       with same-file type resolution. Seed AFTER _pre_register_item so same-file
    #       definitions take priority (skip existing entries).
    if cross_file_enum_variants:
        for enum_name, variants in cross_file_enum_variants.items():
            if enum_name not in type_ctx.enum_variants:
                type_ctx.enum_variants[enum_name] = variants

    # What: Seed cross-file enum names into type_registry.
    # Why:  q72 seeded enum_variants directly without calling register_enum to
    #       avoid type_registry side effects during same-file resolution. But this
    #       left cross-file enum names invisible to _infer_path_expr (line 779),
    #       which only checks type_registry. Result: 40 cross-file enums (TokenKind,
    #       Ty, MopOperand, etc.) returned Ty::Error → cascaded into thousands of
    #       q68 field-resolution failures → ~630 noop stubs. Seeding type_registry
    #       AFTER _pre_register_item preserves same-file priority.
    if cross_file_enum_variants:
        for enum_name in cross_file_enum_variants:
            if enum_name not in type_ctx.type_registry:
                type_ctx.type_registry[enum_name] = Ty.mk_path(enum_name)

    # What: Register stdlib types as known path types.
    # Why:  Vec/String/Box/HashMap are not defined in any .ub file — they are
    #       implicit stdlib types. Without type_registry entries, any bare use
    #       (e.g., `Vec::new()`, `let s: String = ...`) returns Ty::Error from
    #       _infer_path_expr, cascading into q68 failures. Registering them as
    #       path types lets downstream field/method resolution proceed.
    for _stdlib_name in ("Vec", "String", "Box", "HashMap", "Option", "Result",
                         "Rc", "Arc", "Cell", "RefCell"):
        if _stdlib_name not in type_ctx.type_registry:
            type_ctx.type_registry[_stdlib_name] = Ty.mk_path(_stdlib_name)

    # What: Seed enum_variants for stdlib Option/Result.
    # Why:  q135 — Option/Result have no .ub source file, so they are never
    #       registered in enum_variants (unlike user enums via _pre_register_item /
    #       cross_file_enum_variants). _resolve_tuple_struct_variant_fields then
    #       cannot find the payload field type for Some/Ok/Err, so a match arm like
    #       `match map.get(&k) { Some(phys) => phys.cls }` falls back to fresh_infer,
    #       leaving `phys` as Ty::Infer -> `phys.cls` is an unresolved field -> the
    #       whole fn (e.g. PhysRegAllocator::allocate) is dropped to a noop stub ->
    #       SIGSEGV at runtime. _build_generic_subst already maps Option->[T] and
    #       Result->[T,E], so seeding the variants lets T/E substitute from the
    #       scrutinee's GenericArgs (Some(phys) vs Option<&PhysReg> -> phys: &PhysReg).
    #       Seeded AFTER _pre_register_item so a same-file def (if any) takes priority.
    _stdlib_enum_variants = {
        "Option": [("Some", "Tuple", [("0", Ty.mk_path("T"))]),
                   ("None", "Unit", [])],
        "Result": [("Ok", "Tuple", [("0", Ty.mk_path("T"))]),
                   ("Err", "Tuple", [("0", Ty.mk_path("E"))])],
    }
    for _enum_name, _variants in _stdlib_enum_variants.items():
        if _enum_name not in type_ctx.enum_variants:
            type_ctx.enum_variants[_enum_name] = _variants

    # Pass 2.24q105: register common stdlib module aliases used as path prefixes
    # so calls like `ptr::read(x)`, `mem::replace(x, y)`, `std::process::exit(0)`
    # resolve through the module-alias strip in _infer_path and _lower_path_expr.
    for _mod_alias in ("ptr", "mem", "std", "core", "stdlib", "fmt", "io",
                       "env", "process", "thread", "sync"):
        type_ctx.module_aliases.add(_mod_alias)
    # Also pre-register common stdlib functions under their qualified names so
    # multi-segment fn_registry lookup hits before falling back to alias strip.
    _u64 = Ty.mk_uint(UIntTy.U64)
    _usize = Ty.mk_uint(UIntTy.USIZE)
    _unit = Ty.mk_unit()
    if "ptr::read" not in type_ctx.fn_registry:
        type_ctx.register_fn("ptr::read", [_usize], _u64)
    if "ptr::write" not in type_ctx.fn_registry:
        type_ctx.register_fn("ptr::write", [_usize, _u64], _unit)
    if "ptr::copy" not in type_ctx.fn_registry:
        type_ctx.register_fn("ptr::copy", [_usize, _usize, _usize], _unit)

    # Pass 2.24q101: register `use X as Y` aliases.
    # Without this, renamed imports (e.g. `use mir::{BinOp as MirBinOp}`) leave
    # the alias unresolved -- any reference to MirBinOp produces an
    # `unresolved name` error and the enclosing function silently noop-stubs.
    for item in (ast_crate.items or []):
        if item is not None and getattr(item, "tag", None) == "Use":
            _register_use_aliases(item.data, [], type_ctx)

    # What: Second pass -- lower each item.
    for item in (ast_crate.items or []):
        item_name = getattr(getattr(item, "data", None), "name", None) or "<unknown>"
        try:
            mir_item = _lower_item(item, type_ctx)
            if mir_item:
                mir_items.append(mir_item)
        except (LowerError, TypeError) as e:
            errors.append(LowerError(f"[{item_name}] {e}", span=getattr(e, "span", None)))
        except Exception as e:
            import traceback as _tb
            errors.append(LowerError(f"[{item_name}] internal error: {e}\n{''.join(_tb.format_exception(type(e), e, e.__traceback__))}"))

    # What: Collect synthetic closure fns produced by _lower_closure.
    # Why:  Closure bodies are lowered as synthetic top-level functions (per rustc's
    #       closure desugaring model). FnLowerer stashes them on type_ctx since it
    #       doesn't have access to the crate item list. We collect them here and
    #       emit them as additional MirItem.fn_item entries so codegen can compile them.
    for syn_fn in getattr(type_ctx, '_synthetic_closure_fns', []):
        mir_items.append(MirItem.fn_item(syn_fn))

    # What: Collect type inference errors.
    for type_err in type_ctx.errors:
        errors.append(LowerError(str(type_err), span=type_err.span))

    return (MirCrate(items=mir_items), errors)


def _register_use_aliases(use_node, prefix_segs, ctx: TypeContext) -> None:
    """Pass 2.24q101: walk a use tree and copy registrations for renamed leaves.

    `use crate::mir::{BinOp as MirBinOp}` binds `MirBinOp` to the same type
    registry slots as `BinOp`. Without alias propagation, type inference can't
    resolve the renamed identifier and the importer's body falls to a noop stub.
    """
    if use_node is None:
        return
    path = getattr(use_node, "path", None)
    group = getattr(use_node, "group", None) or []
    is_glob = getattr(use_node, "is_glob", False)
    alias = getattr(use_node, "alias", None)

    segs = list(prefix_segs)
    if path is not None:
        for seg in (getattr(path, "segments", None) or []):
            ident = getattr(seg, "ident", None)
            if ident:
                segs.append(ident)

    if group:
        for sub in group:
            _register_use_aliases(sub, segs, ctx)
        return

    if is_glob or not segs:
        return

    imported = segs[-1]
    bound = alias if alias else imported

    # Pass 2.24q105: bare module imports (`use crate::parser::ast;`) — bound==imported
    # but `ast` is a multi-segment path tail that names a module, not an item. Skip
    # registry-copy attempts when no rename, but still register the module alias so
    # `ast::BinOp::Add` strips the prefix.
    if bound == imported:
        if imported and imported[0].islower() and len(segs) > 1:
            ctx.module_aliases.add(bound)
        return

    found = False
    if imported in ctx.type_registry and bound not in ctx.type_registry:
        ctx.type_registry[bound] = ctx.type_registry[imported]
        found = True
    if imported in ctx.enum_variants and bound not in ctx.enum_variants:
        ctx.enum_variants[bound] = ctx.enum_variants[imported]
        # Keep the disc column aligned under the alias name (LOCKSTEP with
        # lower.ub's alias evt_disc push) so match/cast on the alias read the
        # same discriminants as the canonical enum.
        if imported in ctx.enum_discs:
            ctx.enum_discs[bound] = ctx.enum_discs[imported]
        found = True
    if imported in ctx.struct_fields and bound not in ctx.struct_fields:
        ctx.struct_fields[bound] = ctx.struct_fields[imported]
        found = True
    if imported in ctx.fn_registry and bound not in ctx.fn_registry:
        ctx.fn_registry[bound] = ctx.fn_registry[imported]
        found = True
    if imported in ctx.const_values and bound not in ctx.const_values:
        ctx.const_values[bound] = ctx.const_values[imported]
        found = True

    # Module-style alias: nothing matched in the item registries, AND the imported name
    # starts with lowercase (rustc convention for modules). Treat as a path prefix that
    # should be stripped at lookup time so `I::foo` resolves to top-level `foo`.
    if not found and imported and imported[0].islower():
        ctx.module_aliases.add(bound)


def _pre_register_item(item: ast.Item, ctx: TypeContext) -> None:
    """What: Pre-register item names for forward reference resolution."""
    if item is None:
        return

    tag = item.tag
    data = item.data

    if tag == "Fn" and hasattr(data, "name") and data.name:
        params = []
        for p in (data.params or []):
            if p.ty:
                params.append(ast_type_to_mir_ty(p.ty, ctx))
            elif not (p.is_self or p.is_ref_self or p.is_mut_self or p.is_ref_mut_self):
                params.append(ctx.fresh_infer())
        ret = ast_type_to_mir_ty(data.ret_type, ctx) if data.ret_type else Ty.mk_unit()
        ctx.register_fn(data.name, params, ctx.resolve(ret))

    elif tag == "Struct" and hasattr(data, "name") and data.name:
        fields = []
        for f in (data.fields or []):
            ty = ast_type_to_mir_ty(f.ty, ctx) if f.ty else Ty.mk_unit()
            fields.append((f.name or f"_{len(fields)}", ctx.resolve(ty)))
        ctx.register_struct(data.name, fields)

    elif tag == "Enum" and hasattr(data, "name") and data.name:
        variants = []
        for v in (data.variants or []):
            v_fields = []
            for f in (v.fields or []):
                ty = ast_type_to_mir_ty(f.ty, ctx) if f.ty else Ty.mk_unit()
                v_fields.append((f.name, ctx.resolve(ty)))
            variants.append((v.name, v.kind, v_fields))
        ctx.register_enum(data.name, variants,
                          _resolve_enum_discriminants(data))

    elif tag == "Type" and hasattr(data, "name") and data.name:
        ty = ast_type_to_mir_ty(data.ty, ctx) if data.ty else Ty.mk_unit()
        ctx.type_registry[data.name] = ctx.resolve(ty)

    elif tag == "Const" and hasattr(data, "name") and data.name:
        # What: Pre-register const item scalar values for inlining.
        # Why:  Pass 2.14n fix -- module-level const items (e.g. `const PREC_ADD: u8 = 10;`)
        #       must have their values available to FnBodyLowerer._lower_path_expr so that
        #       single-segment references resolve to the correct constant value instead of
        #       a zero-initialized placeholder. Only handles literal initializers; complex
        #       const expressions would need full const_eval (deferred to a later pass).
        if hasattr(data, "value") and data.value:
            val_expr = data.value
            if hasattr(val_expr, "tag") and val_expr.tag == "Lit" and hasattr(val_expr, "data"):
                lit = val_expr.data
                if hasattr(lit, "tag") and hasattr(lit, "value"):
                    if lit.tag in ("Int", "Float", "Bool"):
                        ctx.const_values[data.name] = lit.value
            # What: Store array/struct literal const expressions for inline lowering.
            # Why:  Pass 2.24q61 -- array consts like ELF_IDENT: [u8; 16] = [0x7F, ...]
            #       are not scalar (bool/int/float). Without this, they fall through to
            #       the "unresolved path" handler which produces a zero placeholder,
            #       silently losing the constant value. Store the entire AST expression
            #       so _lower_path_expr can re-lower it at each use site.
            elif hasattr(val_expr, "tag") and val_expr.tag == "Array":
                ctx.const_values[data.name] = val_expr
            else:
                # What: Fold any remaining const-foldable initializer (cast, unary,
                #       binary, parenthesised) into a scalar value.
                # Why:  Brings this side up to what mir/lower.ub's pre_register_item
                #       has always done, which folds through eval_const_expr_scalar.
                #       Concretely: NULL_PTR is spelled `(cast 0 *mut u8)`, an `As`
                #       expression that matched NEITHER branch above, so it never
                #       reached const_values at all. Every static initialised to
                #       NULL_PTR -- which is most of the allocator's -- therefore
                #       failed to fold and took the new loud-refusal path, breaking
                #       the build of the compiler's own emit/runtime/alloc.ub.
                #       Strictly additive: this branch only runs for consts that
                #       previously had NOTHING stored.
                _folded = _eval_const_scalar_expr(val_expr, ctx)
                if _folded is not None:
                    ctx.const_values[data.name] = _folded

    elif tag == "Static" and hasattr(data, "name") and data.name:
        # What: Pre-register same-file static (including static mut) for name resolution.
        # Why:  Pass 2.24q6 -- without this, references to same-file statics fall through
        #       to the unresolved-path handler which emits a zero-initialized local temp.
        #       By registering them in extern_statics (same as extern statics), the MIR
        #       lowerer produces Const.extern_static reads and Statement.set_static writes,
        #       which codegen translates to LOAD_EXTERN / STORE_EXTERN instructions.
        ty = ast_type_to_mir_ty(data.ty, ctx) if data.ty else Ty.mk_int(IntTy.I64)
        ctx.register_static(data.name, ctx.resolve(ty), is_extern=True)

    elif tag == "ExternFn" and hasattr(data, "name") and data.name:
        # What: Pre-register extern function signature for call-site type checking.
        # Why:  Calls to extern "C" fn __ubeloer_syscallN(...) need resolved signatures
        #       for argument count validation and return type inference.
        params = []
        for p in (data.params or []):
            if p.ty:
                params.append(ast_type_to_mir_ty(p.ty, ctx))
            else:
                params.append(ctx.fresh_infer())
        ret = ast_type_to_mir_ty(data.ret_type, ctx) if data.ret_type else Ty.mk_unit()
        ctx.register_fn(data.name, params, ctx.resolve(ret))

    elif tag == "ExternStatic" and hasattr(data, "name") and data.name:
        # What: Pre-register extern static as a known constant/global for reads.
        # Why:  When code references __ubeloer_argc by name, the MIR lowerer must
        #       find it in scope. We register it as a global read target.
        ty = ast_type_to_mir_ty(data.ty, ctx) if data.ty else Ty.mk_i32()
        ctx.register_static(data.name, ctx.resolve(ty), is_extern=True)

    elif tag == "Impl":
        # What: Pre-register impl methods under mangled names (Type::method).
        # Why:  Without this, calls to impl methods (both `obj.method()` and
        #       `Type::method()`) cannot be resolved during type inference.
        #       Pass 2.13a addition.
        self_type_name = ""
        if data.self_type:
            if data.self_type.tag == "Path" and data.self_type.data:
                if hasattr(data.self_type.data, "segments") and data.self_type.data.segments:
                    self_type_name = data.self_type.data.segments[0].ident
        for sub in (data.items or []):
            # What: Register associated const items under qualified name (Type::CONST).
            # Why:  Pass 2.24q62 -- impl-block consts like `pub const SIZE: usize = 64;`
            #       inside `impl Elf64Ehdr { ... }` must be resolvable as `Elf64Ehdr::SIZE`.
            #       Without this, two-segment paths like `Elf64Ehdr::SIZE` fall through to
            #       Terminator.call(func="Elf64Ehdr::SIZE") which resolves to a noop stub
            #       returning a data-segment address (~0x4FB040). That makes offset
            #       computations (data_start = SIZE + n_phdr * SIZE) evaluate to ~10MB,
            #       inflating the output file to 15+ MB of garbage.
            if hasattr(sub, "tag") and sub.tag == "Const":
                const_data = sub.data
                if hasattr(const_data, "name") and const_data.name and hasattr(const_data, "value") and const_data.value:
                    val_expr = const_data.value
                    if hasattr(val_expr, "tag") and val_expr.tag == "Lit" and hasattr(val_expr, "data"):
                        lit = val_expr.data
                        if hasattr(lit, "tag") and hasattr(lit, "value"):
                            if lit.tag in ("Int", "Float", "Bool"):
                                qualified_const = f"{self_type_name}::{const_data.name}" if self_type_name else const_data.name
                                ctx.const_values[qualified_const] = lit.value

            method_data = None
            if hasattr(sub, "tag") and sub.tag == "Fn":
                method_data = sub.data
            elif isinstance(sub, ast.ItemFn):
                method_data = sub
            # What: R86 -- do NOT pre-register the derived `clone` of generic stdlib
            #       containers (Option/Result/Box/Vec/String/HashMap/HashSet/BTreeMap).
            # Why:  Registering Type::clone makes _lower_method_call's qualifier bind to
            #       the recursive derived method (which crashes on scalar payloads).
            #       The known-good canon has no such symbol -- .clone() must fall through
            #       to the bare "clone" intrinsic (__ubeloer_clone, with its scalar
            #       guard). _lower_impl_item also skips emitting the body. Mirrors the
            #       suppression set used there.
            if (method_data and getattr(method_data, "name", None) == "clone"
                    and _is_suppressed_container_clone(data, "clone")):
                continue
            # What: R86 cascade -- do NOT pre-register the derived inherent data
            #       methods of generic stdlib containers (HashMap::insert/get/
            #       remove/contains_key) that route to intrinsics.
            # Why:  Registering HashMap::insert makes _lower_method_call's qualifier
            #       bind to the recursive derived method (which mis-lowers
            #       `&mut self.buckets` to NULL -> __ubeloer_mem_replace SIGSEGV).
            #       The known-good canon has no such symbol -- the call must fall
            #       through to the bare method symbol (-> smart-dispatch intrinsic).
            #       _lower_impl_item also skips emitting the body. Mirrors the clone
            #       suppression directly above.
            if (method_data and getattr(method_data, "name", None)
                    and _is_suppressed_container_method(data, method_data.name)):
                continue
            if method_data and hasattr(method_data, "name") and method_data.name:
                m_params = []
                has_self = False
                for p in (method_data.params or []):
                    if p.is_self or p.is_ref_self or p.is_mut_self or p.is_ref_mut_self:
                        # What: Register self as explicit param with concrete type.
                        base_ty = Ty.mk_path(self_type_name) if self_type_name else Ty.mk_path("Self")
                        if p.is_ref_self:
                            m_params.append(Ty.mk_ref(Region(), base_ty, Mutability.IMMUT))
                        elif p.is_ref_mut_self:
                            m_params.append(Ty.mk_ref(Region(), base_ty, Mutability.MUT))
                        else:
                            m_params.append(base_ty)
                        has_self = True
                    elif p.ty:
                        m_params.append(ast_type_to_mir_ty(p.ty, ctx))
                    else:
                        m_params.append(ctx.fresh_infer())
                m_ret = ast_type_to_mir_ty(method_data.ret_type, ctx) if method_data.ret_type else Ty.mk_unit()
                qualified = f"{self_type_name}::{method_data.name}" if self_type_name else method_data.name
                # What: Register under mangled name for Type::method() calls.
                ctx.register_fn(qualified, m_params, ctx.resolve(m_ret))
                # What: Also register under bare name for obj.method() fallback.
                # Why:  _lower_method_call tries qualified first, bare second.
                if not ctx.fn_registry.get(method_data.name):
                    ctx.register_fn(method_data.name, m_params, ctx.resolve(m_ret))


def _lower_item(item: ast.Item, ctx: TypeContext) -> Optional[MirItem]:
    """What: Lower a single AST Item to a MirItem."""
    if item is None:
        return None

    tag = item.tag
    data = item.data

    if tag == "Fn":
        return MirItem.fn_item(_lower_fn_item(data, ctx))
    if tag == "Struct":
        return MirItem.struct_item(_lower_struct_item(data, ctx))
    if tag == "Enum":
        return MirItem.enum_item(_lower_enum_item(data, ctx))
    if tag == "Trait":
        return MirItem.trait_item(_lower_trait_item(data, ctx))
    if tag == "Impl":
        return MirItem.impl_item(_lower_impl_item(data, ctx))
    if tag == "Const":
        return MirItem.const_item(_lower_const_item(data, ctx))
    if tag == "Static":
        return MirItem.static_item(_lower_static_item(data, ctx))
    if tag == "Type":
        return MirItem.type_alias_item(_lower_type_item(data, ctx))
    if tag == "Use":
        return None  # What: Use items don't produce MIR items.
    if tag == "Mod":
        return None  # What: Module items are expanded at resolution time.
    if tag == "ExternFn":
        # What: Extern function declarations produce a lightweight MIR item.
        # Why:  No MIR body (symbol is link-time resolved), but the codegen
        #       needs to see these items to register them with negative fn_ids
        #       for linker-relocation-based call dispatch.
        return MirItem.extern_fn_item(data.name)
    if tag == "ExternStatic":
        # What: Extern static declarations produce no MIR body.
        # Why:  Their symbol is resolved at link time. The codegen layer
        #       emits LOAD relocations when reading these globals.
        return None

    return None


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/lower.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
# exports: lower_crate, FnLowerer
# version: 0.5.0 (Pass 2.24q68 -- structural field resolution fix: local struct registration, fallback removal, typed-slice iteration)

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
# Lines:      12757
