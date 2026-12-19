"""
UBELoER v4.0.0 Phase 2.3 -- MIR Types (Stage 0 Runtime)
==========================================================
What: All Mid-level IR node types for the UBELoER self-compiler. Semantically
      mirrors mir.ub. Every basic block, statement, terminator, place, rvalue,
      operand, and type has a Python counterpart here.
Why:  The MIR is the typed, borrow-checked IR that sits between the parser AST
      and bytecode emission. It desugars control flow into basic blocks with
      explicit temporaries, making codegen straightforward. This is the
      architectural contract for Pass 2.4 (bytecode) and Pass 2.5 (MOM).

Design:
    - MirItem variants mirror Item variants from the AST but are fully typed.
    - MirBody holds the CFG (basic blocks + terminators) for a function.
    - Ty is the post-inference resolved type -- no Infer variants remain after
      type inference completes.
    - Place + PlaceElem model memory locations with projections (field, index,
      deref, downcast).
    - Statement/Terminator split: statements never branch; terminators always end
      a basic block.
    - All identifiers are integer IDs (LocalId, BasicBlockId) for fast lookup.

Owns: IntTy, UIntTy, FloatTy, Mutability, Region, FnSig, GenericArgs, Ty, Const, PlaceElem, Place, Operand, … (+21 more)
Depends on: __future__, dataclasses, typing, enum, json, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from enum import Enum, auto
import json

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
# SECTION 1 -- Integer Type Classifications
# =============================================================================

class IntTy(Enum):
    """
    What: Signed integer width classification.
    Why:  MIR needs concrete integer widths for codegen -- no more unsuffixed
          integer literals. Matched from AST type paths like `i32`, `isize`.
    """
    I8 = auto()
    I16 = auto()
    I32 = auto()
    I64 = auto()
    I128 = auto()
    ISIZE = auto()


class UIntTy(Enum):
    """
    What: Unsigned integer width classification.
    Why:  Same as IntTy but unsigned. Matched from `u32`, `usize`, etc.
    """
    U8 = auto()
    U16 = auto()
    U32 = auto()
    U64 = auto()
    U128 = auto()
    USIZE = auto()


class FloatTy(Enum):
    """
    What: Floating-point width classification.
    Why:  Matched from `f32`, `f64`.
    """
    F32 = auto()
    F64 = auto()


# =============================================================================
# SECTION 2 -- Ty (MIR Type)
# =============================================================================

class Mutability(Enum):
    """What: Mutable vs immutable qualifier for references and locals."""
    MUT = auto()
    IMMUT = auto()


@dataclass(frozen=True)
class Region:
    """
    What: A lifetime region identifier (e.g., 'a, 'static, or an inferred region).
    Why:  References carry a region that the borrow checker tracks. After lifetime
          inference, all regions are resolved to concrete region variables.
    """
    name: str = "'_"

    @staticmethod
    def static_region() -> Region:
        """What: The 'static lifetime -- lives for the entire program."""
        return Region("'static")

    @staticmethod
    def erased() -> Region:
        """What: An erased region -- used when lifetimes are not relevant."""
        return Region("'erased")


@dataclass(frozen=True)
class FnSig:
    """
    What: Function signature in the MIR type system.
    Why:  Function pointer types and fn item types need a concrete signature.
    """
    inputs: Tuple[Any, ...] = ()  # Tuple[Ty, ...]
    output: Optional[Any] = None  # Ty
    is_unsafe: bool = False


@dataclass(frozen=True)
class GenericArgs:
    """
    What: Resolved generic arguments for a path type.
    Why:  After monomorphization, generic types carry their concrete type arguments.
    """
    args: Tuple[Any, ...] = ()  # Tuple[Ty, ...]


class Ty:
    """
    What: Post-inference resolved type in the MIR.
    Why:  After type inference, all types are concrete. No Infer variants should
          remain (Infer is only used during inference as a placeholder). The MIR
          Ty is the ground truth for codegen.

    Variants:
        Int(IntTy), UInt(UIntTy), Float(FloatTy), Bool, Char, Str, Unit,
        Tuple(tys), Array(ty, count), Slice(ty), Ref(region, ty, mutability),
        Fn(FnSig), Path(path_name, GenericArgs), Param(idx),
        Infer(infer_id), Never, Error, RawPtr(ty, mutability)
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Ty):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __hash__(self) -> int:
        # What: Hashing for use in dicts/sets during inference.
        try:
            return hash((self.tag, self.data))
        except TypeError:
            return hash((self.tag, id(self.data)))

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Ty::{self.tag}({self.data!r})"
        return f"Ty::{self.tag}"

    # -- Constructors for each variant --

    @staticmethod
    def mk_int(int_ty: IntTy) -> Ty:
        """What: Signed integer type."""
        return Ty("Int", int_ty)

    @staticmethod
    def mk_uint(uint_ty: UIntTy) -> Ty:
        """What: Unsigned integer type."""
        return Ty("UInt", uint_ty)

    @staticmethod
    def mk_float(float_ty: FloatTy) -> Ty:
        """What: Floating-point type."""
        return Ty("Float", float_ty)

    @staticmethod
    def mk_bool() -> Ty:
        """What: Boolean type."""
        return Ty("Bool")

    @staticmethod
    def mk_char() -> Ty:
        """What: Character type."""
        return Ty("Char")

    @staticmethod
    def mk_str() -> Ty:
        """What: String slice type (&str)."""
        return Ty("Str")

    @staticmethod
    def mk_unit() -> Ty:
        """What: Unit type ()."""
        return Ty("Unit")

    @staticmethod
    def mk_tuple(tys: List[Ty]) -> Ty:
        """What: Tuple type (A, B, C)."""
        return Ty("Tuple", tuple(tys))

    @staticmethod
    def mk_array(ty: Ty, count: int) -> Ty:
        """What: Fixed-size array type [T; N]."""
        return Ty("Array", (ty, count))

    @staticmethod
    def mk_slice(ty: Ty) -> Ty:
        """What: Slice type [T]."""
        return Ty("Slice", ty)

    @staticmethod
    def mk_ref(region: Region, ty: Ty, mutability: Mutability) -> Ty:
        """What: Reference type &'a T or &'a mut T."""
        return Ty("Ref", (region, ty, mutability))

    @staticmethod
    def mk_raw_ptr(ty: Ty, mutability: Mutability) -> Ty:
        """What: Raw pointer type *const T or *mut T."""
        return Ty("RawPtr", (ty, mutability))

    @staticmethod
    def mk_fn(sig: FnSig) -> Ty:
        """What: Function pointer type fn(A, B) -> C."""
        return Ty("Fn", sig)

    @staticmethod
    def mk_path(path_name: str, generic_args: Optional[GenericArgs] = None) -> Ty:
        """What: Named type path like Vec<T>, HashMap<K, V>, or user types."""
        return Ty("Path", (path_name, generic_args or GenericArgs()))

    @staticmethod
    def mk_param(idx: int) -> Ty:
        """What: Type parameter by index (for generic function templates)."""
        return Ty("Param", idx)

    @staticmethod
    def mk_infer(infer_id: int) -> Ty:
        """What: Inference variable -- replaced during unification."""
        return Ty("Infer", infer_id)

    @staticmethod
    def mk_never() -> Ty:
        """What: Never type ! (diverging expressions)."""
        return Ty("Never")

    @staticmethod
    def mk_error() -> Ty:
        """What: Error type -- used when type checking fails to produce a sentinel."""
        return Ty("Error")

    def is_numeric(self) -> bool:
        """What: Check if this type is a numeric type (int, uint, float)."""
        return self.tag in ("Int", "UInt", "Float")

    def is_integer(self) -> bool:
        """What: Check if this type is an integer type."""
        return self.tag in ("Int", "UInt")

    def is_error(self) -> bool:
        """What: Check if this is the error sentinel type."""
        return self.tag == "Error"

    def is_unit(self) -> bool:
        """What: Check if this is the unit type."""
        return self.tag == "Unit"

    def is_never(self) -> bool:
        """What: Check if this is the never type."""
        return self.tag == "Never"

    def is_ref(self) -> bool:
        """What: Check if this is a reference type."""
        return self.tag == "Ref"

    def to_dict(self) -> dict:
        """What: Serialize to a JSON-compatible dict for round-trip testing."""
        if self.data is None:
            return {"tag": self.tag}
        if isinstance(self.data, (IntTy, UIntTy, FloatTy, Mutability)):
            return {"tag": self.tag, "data": self.data.name}
        if isinstance(self.data, tuple):
            return {"tag": self.tag, "data": str(self.data)}
        return {"tag": self.tag, "data": repr(self.data)}

    @staticmethod
    def from_dict(d: dict) -> Ty:
        """What: Deserialize from a JSON-compatible dict."""
        tag = d["tag"]
        if tag in ("Bool", "Char", "Str", "Unit", "Never", "Error"):
            return Ty(tag)
        # What: Complex types need more context; this is a best-effort deserializer
        # for round-trip sanity checks.
        return Ty(tag, d.get("data"))


# =============================================================================
# SECTION 3 -- Const (compile-time constant values)
# =============================================================================

class Const:
    """
    What: Compile-time constant value in the MIR.
    Why:  Literal expressions, const items, and enum discriminants are all
          represented as Const values after const evaluation.

    Variants:
        Scalar(val, ty) -- integer, float, bool, char scalar
        ZeroSized(ty) -- zero-sized type value (unit, empty struct)
        Aggregate(fields, ty) -- struct/tuple/array constant
        Unevaluated(name) -- refers to a const item not yet evaluated
        ExternStatic(name, ty) -- load from linker-resolved extern global
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Const):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Const::{self.tag}({self.data!r})"
        return f"Const::{self.tag}"

    @staticmethod
    def scalar(val: Union[int, float, bool], ty: Ty) -> Const:
        """What: A scalar constant (integer, float, bool)."""
        return Const("Scalar", (val, ty))

    @staticmethod
    def zero_sized(ty: Ty) -> Const:
        """What: A zero-sized type value."""
        return Const("ZeroSized", ty)

    @staticmethod
    def aggregate(fields: List[Const], ty: Ty) -> Const:
        """What: A compound constant (struct, tuple, array literal)."""
        return Const("Aggregate", (tuple(fields), ty))

    @staticmethod
    def unevaluated(name: str) -> Const:
        """What: Reference to a const item not yet evaluated."""
        return Const("Unevaluated", name)

    @staticmethod
    def extern_static(name: str, ty: Ty) -> Const:
        """
        What: A reference to an extern static variable loaded at runtime.
        Why:  Extern statics (e.g., __ubeloer_argc) are resolved by the linker.
              The codegen emits a RIP-relative load with a relocation for the symbol.
              This is NOT a compile-time constant -- it's a runtime-loaded value
              whose address is fixed at link time.
        """
        return Const("ExternStatic", (name, ty))


# =============================================================================
# SECTION 4 -- LocalId, BasicBlockId, Place, PlaceElem
# =============================================================================

# What: Type aliases for integer IDs.
# Why:  Keeps the code self-documenting. A LocalId is always an int.
LocalId = int
BasicBlockId = int


class PlaceElem:
    """
    What: A projection element applied to a Place (field access, index, deref, downcast).
    Why:  Places are local + chain-of-projections. `x.field.0` is
          Place(local=x, projection=[Field(field_idx), Field(0)]).

    Variants:
        Field(idx, ty) -- field access by index
        Index(local) -- array/slice indexing by a local variable
        Deref -- pointer/reference dereference
        Downcast(variant_idx) -- enum variant downcast for pattern matching
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, PlaceElem):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"PlaceElem::{self.tag}({self.data!r})"
        return f"PlaceElem::{self.tag}"

    @staticmethod
    def field(idx: int, ty: Optional[Ty] = None) -> PlaceElem:
        """What: Field access by index."""
        return PlaceElem("Field", (idx, ty))

    @staticmethod
    def index(local: LocalId, elem_size: int = 8, trusted: bool = False) -> PlaceElem:
        """
        What: Array/slice index by local variable with element byte width.
        Why:  elem_size defaults to 8 (qword). For u8 byte arrays, pass 1 so
              codegen emits byte-width load (VEC_GET_BYTE) instead of qword
              (VEC_GET).  (Bug A.2 fix -- Pass 2.24q5)
        Stage 2 bounds-check (docs/BOUNDS_CHECK_DESIGN.md): trusted=True ONLY for the
        EXACT Index emitted by the lower_for_vec / _rev / _enumerate counted loops
        against the same vec whose len seeded the loop header (`counter < len(vec)`):
        that Lt dominates the access -> provably in-bounds -> MOM emits the UNCHECKED
        VEC_GET (the elision lever). Every other Index defaults to False -> CHECKED.
        """
        return PlaceElem("Index", (local, elem_size, trusted))

    @staticmethod
    def deref() -> PlaceElem:
        """What: Dereference a pointer or reference."""
        return PlaceElem("Deref")

    @staticmethod
    def subslice(lo_local: LocalId, hi_local: LocalId) -> PlaceElem:
        """
        What: Range sub-slice projection carrying explicit lo/hi bound locals.
        Why:  str[start..end] cannot use PlaceElem.index (which emits VEC_GET with
              a single scalar idx). Subslice carries both bounds so codegen emits
              STR_SLICE(dest, str, lo, hi) instead. (Pass 2.24q11 SIGSEGV fix.)
        """
        return PlaceElem("Subslice", (lo_local, hi_local))

    @staticmethod
    def downcast(variant_idx: int) -> PlaceElem:
        """What: Downcast enum to a specific variant."""
        return PlaceElem("Downcast", variant_idx)


@dataclass
class Place:
    """
    What: A memory location in the MIR -- a local variable plus zero or more
          projections.
    Why:  Every assignment target and borrow source is a Place. The borrow checker
          tracks borrows per-Place (not just per-local) for field-level precision.
    """
    local: LocalId
    projection: List[PlaceElem] = field(default_factory=list)

    def __repr__(self) -> str:
        if self.projection:
            proj = ".".join(repr(p) for p in self.projection)
            return f"_{{${self.local}}}.{proj}"
        return f"_{{${self.local}}}"


# =============================================================================
# SECTION 5 -- Operand, BinOp, UnOp, CastKind, AggregateKind
# =============================================================================

class Operand:
    """
    What: An operand in an Rvalue -- either a copy, move, or constant.
    Why:  The MIR distinguishes Copy (value is duplicated, original remains valid)
          from Move (value is transferred, original becomes invalid) at every use.

    Variants:
        Copy(place) -- duplicate the value at place (T: Copy required)
        Move(place) -- transfer ownership from place
        Constant(const) -- an inline constant value
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Operand):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Operand::{self.tag}({self.data!r})"
        return f"Operand::{self.tag}"

    @staticmethod
    def copy(place: Place) -> Operand:
        """What: Copy the value at place."""
        return Operand("Copy", place)

    @staticmethod
    def move(place: Place) -> Operand:
        """What: Move the value from place."""
        return Operand("Move", place)

    @staticmethod
    def constant(const: Const) -> Operand:
        """What: Inline constant."""
        return Operand("Constant", const)


class BinOp(Enum):
    """
    What: Binary operation in the MIR.
    Why:  Desugared from AST BinOp -- only pure value operations remain
          (no assignment ops, no short-circuiting logical ops which are
          desugared to control flow).
    """
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    REM = auto()
    BIT_AND = auto()
    BIT_OR = auto()
    BIT_XOR = auto()
    SHL = auto()
    SHR = auto()
    EQ = auto()
    NE = auto()
    LT = auto()
    GT = auto()
    LE = auto()
    GE = auto()


class UnOp(Enum):
    """
    What: Unary operation in the MIR.
    Why:  Prefix operations that produce a new value.
    """
    NEG = auto()
    NOT = auto()


class CastKind(Enum):
    """
    What: Classification of type casts in the MIR.
    Why:  Different casts have different codegen: numeric widening, pointer
          reinterpretation, enum-to-int, etc.
    """
    INT_TO_INT = auto()
    FLOAT_TO_FLOAT = auto()
    INT_TO_FLOAT = auto()
    FLOAT_TO_INT = auto()
    PTR_TO_INT = auto()
    INT_TO_PTR = auto()
    MISC = auto()


class AggregateKind(Enum):
    """
    What: Classification of aggregate construction in Rvalue::Aggregate.
    Why:  Codegen needs to know if we are building a tuple, struct, enum variant,
          array, or closure environment.
    """
    TUPLE = auto()
    STRUCT = auto()
    ENUM = auto()
    ARRAY = auto()
    CLOSURE = auto()


# =============================================================================
# SECTION 6 -- Rvalue
# =============================================================================

class Rvalue:
    """
    What: A value-producing expression in the MIR (right-hand side of an assignment).
    Why:  Every expression in the AST is decomposed into a sequence of
          Statement::Assign(place, rvalue) in the MIR.

    Variants:
        Use(operand) -- simple value use
        BinaryOp(op, lhs, rhs) -- binary arithmetic/comparison
        UnaryOp(op, operand) -- unary negation/not
        Ref(region, mutability, place) -- create a reference
        AddressOf(mutability, place) -- create a raw pointer
        Cast(kind, operand, target_ty) -- type cast
        Aggregate(kind, name, operands) -- construct tuple/struct/enum/array
        Discriminant(place) -- read enum discriminant
        Repeat(operand, count) -- [expr; N] array repeat
        Len(place) -- slice/array length
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Rvalue):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Rvalue::{self.tag}({self.data!r})"
        return f"Rvalue::{self.tag}"

    @staticmethod
    def use(operand: Operand) -> Rvalue:
        """What: Simple value use."""
        return Rvalue("Use", operand)

    @staticmethod
    def binary_op(op: BinOp, lhs: Operand, rhs: Operand) -> Rvalue:
        """What: Binary operation."""
        return Rvalue("BinaryOp", (op, lhs, rhs))

    @staticmethod
    def unary_op(op: UnOp, operand: Operand) -> Rvalue:
        """What: Unary operation."""
        return Rvalue("UnaryOp", (op, operand))

    @staticmethod
    def ref(region: Region, mutability: Mutability, place: Place) -> Rvalue:
        """What: Create a reference to a place."""
        return Rvalue("Ref", (region, mutability, place))

    @staticmethod
    def address_of(mutability: Mutability, place: Place) -> Rvalue:
        """What: Create a raw pointer to a place."""
        return Rvalue("AddressOf", (mutability, place))

    @staticmethod
    def cast(kind: CastKind, operand: Operand, target_ty: Ty) -> Rvalue:
        """What: Type cast."""
        return Rvalue("Cast", (kind, operand, target_ty))

    @staticmethod
    def aggregate(kind: AggregateKind, name: Optional[str],
                  operands: List[Operand]) -> Rvalue:
        """What: Construct a composite value."""
        return Rvalue("Aggregate", (kind, name, operands))

    @staticmethod
    def discriminant(place: Place) -> Rvalue:
        """What: Read the discriminant of an enum."""
        return Rvalue("Discriminant", place)

    @staticmethod
    def repeat(operand: Operand, count: int) -> Rvalue:
        """What: Array repeat expression [x; N]."""
        return Rvalue("Repeat", (operand, count))

    @staticmethod
    def len(place: Place) -> Rvalue:
        """What: Slice or array length."""
        return Rvalue("Len", place)


# =============================================================================
# SECTION 7 -- Statement
# =============================================================================

class Statement:
    """
    What: A non-branching instruction in a basic block.
    Why:  Statements execute sequentially within a block. Only terminators
          can branch.

    Variants:
        Assign(place, rvalue) -- assign an rvalue to a place
        StorageLive(local_id) -- mark local's storage as active
        StorageDead(local_id) -- mark local's storage as inactive
        Nop -- no operation (placeholder)
    """

    __slots__ = ("tag", "data", "source_info")

    def __init__(self, tag: str, data: Any = None,
                 source_info: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.source_info = source_info

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Statement):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Statement::{self.tag}({self.data!r})"
        return f"Statement::{self.tag}"

    @staticmethod
    def assign(place: Place, rvalue: Rvalue,
               source_info: Optional[Span] = None) -> Statement:
        """What: Assign an rvalue to a place."""
        return Statement("Assign", (place, rvalue), source_info)

    @staticmethod
    def storage_live(local_id: LocalId,
                     source_info: Optional[Span] = None) -> Statement:
        """What: Mark local storage as active."""
        return Statement("StorageLive", local_id, source_info)

    @staticmethod
    def storage_dead(local_id: LocalId,
                     source_info: Optional[Span] = None) -> Statement:
        """What: Mark local storage as inactive."""
        return Statement("StorageDead", local_id, source_info)

    @staticmethod
    def set_static(name: str, rvalue: Rvalue,
                   source_info: Optional[Span] = None) -> Statement:
        """
        What: Store a value to a module-level static mut variable.
        Why:  Pass 2.24q6 -- same-file `static mut` variables are global symbols
              that persist across function calls. Unlike local assignments (which
              write to a function-scoped register), SetStatic emits a STORE_EXTERN
              instruction that writes to the symbol's .bss/.data address at runtime.
              This is the write-side counterpart of Const.extern_static (read-side).
        """
        return Statement("SetStatic", (name, rvalue), source_info)

    @staticmethod
    def nop(source_info: Optional[Span] = None) -> Statement:
        """What: No-op placeholder."""
        return Statement("Nop", None, source_info)


# =============================================================================
# SECTION 8 -- SwitchTargets, Terminator
# =============================================================================

@dataclass
class SwitchTargets:
    """
    What: Mapping from discriminant values to target basic blocks for SwitchInt.
    Why:  Match expressions and if-else chains lower to SwitchInt terminators.
          Each discriminant value maps to a target block, with a fallback otherwise.
    """
    values: List[Tuple[int, BasicBlockId]] = field(default_factory=list)
    otherwise: BasicBlockId = 0

    def target_for(self, val: int) -> BasicBlockId:
        """What: Look up the target block for a discriminant value."""
        for v, target in self.values:
            if v == val:
                return target
        return self.otherwise


class Terminator:
    """
    What: The control-flow instruction that ends a basic block.
    Why:  Every basic block ends with exactly one terminator. Terminators
          determine successors for CFG edges.

    Variants:
        Goto(target) -- unconditional jump
        SwitchInt(discr, targets) -- multi-way branch on integer discriminant
        Return -- return from function (value is in _0)
        Unreachable -- provably unreachable (after diverging expressions)
        Drop(place, target, unwind) -- drop a value, then goto target
        Call(func, args, destination, target) -- function call
        Assert(cond, expected, target, msg) -- runtime assertion
    """

    __slots__ = ("tag", "data", "source_info")

    def __init__(self, tag: str, data: Any = None,
                 source_info: Optional[Span] = None) -> None:
        self.tag = tag
        self.data = data
        self.source_info = source_info

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Terminator):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        if self.data is not None:
            return f"Terminator::{self.tag}({self.data!r})"
        return f"Terminator::{self.tag}"

    def successors(self) -> List[BasicBlockId]:
        """What: Return all possible successor block IDs."""
        if self.tag == "Goto":
            return [self.data]
        if self.tag == "SwitchInt":
            _, targets = self.data
            result = [t for _, t in targets.values]
            result.append(targets.otherwise)
            return result
        if self.tag == "Return":
            return []
        if self.tag == "Unreachable":
            return []
        if self.tag == "Drop":
            place, target, unwind = self.data
            result = [target]
            if unwind is not None:
                result.append(unwind)
            return result
        if self.tag == "Call":
            _, _, _, target = self.data
            if target is not None:
                return [target]
            return []
        if self.tag == "Assert":
            _, _, target, _ = self.data
            return [target]
        return []

    @staticmethod
    def goto(target: BasicBlockId,
             source_info: Optional[Span] = None) -> Terminator:
        """What: Unconditional jump."""
        return Terminator("Goto", target, source_info)

    @staticmethod
    def switch_int(discr: Operand, targets: SwitchTargets,
                   source_info: Optional[Span] = None) -> Terminator:
        """What: Multi-way branch on integer discriminant."""
        return Terminator("SwitchInt", (discr, targets), source_info)

    @staticmethod
    def return_(source_info: Optional[Span] = None) -> Terminator:
        """What: Return from function."""
        return Terminator("Return", None, source_info)

    @staticmethod
    def unreachable(source_info: Optional[Span] = None) -> Terminator:
        """What: Provably unreachable code path."""
        return Terminator("Unreachable", None, source_info)

    @staticmethod
    def drop(place: Place, target: BasicBlockId,
             unwind: Optional[BasicBlockId] = None,
             source_info: Optional[Span] = None) -> Terminator:
        """What: Drop a value, then jump to target."""
        return Terminator("Drop", (place, target, unwind), source_info)

    @staticmethod
    def call(func: Operand, args: List[Operand],
             destination: Optional[Place] = None,
             target: Optional[BasicBlockId] = None,
             source_info: Optional[Span] = None) -> Terminator:
        """What: Function call with optional destination and continuation."""
        return Terminator("Call", (func, args, destination, target), source_info)

    @staticmethod
    def assert_(cond: Operand, expected: bool, target: BasicBlockId,
                msg: str = "",
                source_info: Optional[Span] = None) -> Terminator:
        """What: Runtime assertion -- panic if cond != expected."""
        return Terminator("Assert", (cond, expected, target, msg), source_info)


# =============================================================================
# SECTION 9 -- Local, BasicBlock, MirBody
# =============================================================================

@dataclass
class Local:
    """
    What: A local variable declaration in a MIR function body.
    Why:  Every named variable, temporary, and function argument gets a Local.
          _0 is always the return place. _1 through _N are arguments.
          The rest are compiler-generated temporaries.
    """
    id: LocalId
    ty: Ty
    mutability: Mutability = Mutability.IMMUT
    name: Optional[str] = None  # What: None for compiler temporaries
    source_info: Optional[Span] = None

    def __repr__(self) -> str:
        name_part = f" ({self.name})" if self.name else ""
        return f"_${self.id}: {self.ty}{name_part}"


@dataclass
class BasicBlock:
    """
    What: A basic block in the MIR CFG.
    Why:  A maximal sequence of non-branching statements followed by exactly
          one terminator. Blocks are the unit of control-flow analysis.
    """
    id: BasicBlockId
    statements: List[Statement] = field(default_factory=list)
    terminator: Optional[Terminator] = None
    is_cleanup: bool = False  # What: True for unwind/cleanup blocks

    def __repr__(self) -> str:
        cleanup = " [cleanup]" if self.is_cleanup else ""
        return (
            f"bb{self.id}{cleanup}: "
            f"{len(self.statements)} stmts, "
            f"terminator={self.terminator}"
        )


@dataclass
class MirBody:
    """
    What: The body of a MIR function -- locals + basic blocks forming a CFG.
    Why:  This is the complete lowered representation of a function, ready for
          borrow checking and codegen.
    """
    locals: List[Local] = field(default_factory=list)
    basic_blocks: List[BasicBlock] = field(default_factory=list)
    arg_count: int = 0
    return_local: LocalId = 0  # What: Always _0

    def new_local(self, ty: Ty, mutability: Mutability = Mutability.IMMUT,
                  name: Optional[str] = None,
                  source_info: Optional[Span] = None) -> LocalId:
        """
        What: Allocate a new local variable and return its ID.
        Why:  The lowering pass calls this for every named variable and temporary.
        """
        local_id = len(self.locals)
        self.locals.append(Local(
            id=local_id, ty=ty, mutability=mutability,
            name=name, source_info=source_info,
        ))
        return local_id

    def new_temp(self, ty: Ty, source_info: Optional[Span] = None) -> LocalId:
        """
        What: Allocate an unnamed temporary local.
        Why:  Sub-expressions get decomposed into temps during lowering.
        """
        return self.new_local(ty, Mutability.IMMUT, name=None,
                              source_info=source_info)

    def new_block(self, is_cleanup: bool = False) -> BasicBlockId:
        """
        What: Allocate a new basic block and return its ID.
        Why:  Control-flow desugaring (if/else, match, loops) creates new blocks.
        """
        block_id = len(self.basic_blocks)
        self.basic_blocks.append(BasicBlock(id=block_id, is_cleanup=is_cleanup))
        return block_id

    def push_stmt(self, block_id: BasicBlockId, stmt: Statement) -> None:
        """What: Append a statement to a basic block."""
        self.basic_blocks[block_id].statements.append(stmt)

    def set_terminator(self, block_id: BasicBlockId, term: Terminator) -> None:
        """What: Set the terminator for a basic block."""
        self.basic_blocks[block_id].terminator = term

    def local_count(self) -> int:
        """What: Number of locals (including return local and args)."""
        return len(self.locals)

    def block_count(self) -> int:
        """What: Number of basic blocks."""
        return len(self.basic_blocks)


# =============================================================================
# SECTION 10 -- MirItem Variants
# =============================================================================

@dataclass
class MirFn:
    """What: A fully-typed, lowered function."""
    name: str
    params: List[Tuple[str, Ty]] = field(default_factory=list)  # (name, type) pairs
    return_type: Ty = field(default_factory=Ty.mk_unit)
    body: Optional[MirBody] = None
    generics: Optional[Any] = None  # ast.Generic (kept for monomorphization)
    where_clauses: List[Any] = field(default_factory=list)
    is_async: bool = False
    span: Optional[Span] = None


@dataclass
class MirStruct:
    """What: A fully-typed struct definition."""
    name: str
    fields: List[Tuple[Optional[str], Ty]] = field(default_factory=list)
    kind: str = "unit"  # "unit", "tuple", "named"
    generics: Optional[Any] = None
    span: Optional[Span] = None


@dataclass
class MirEnum:
    """What: A fully-typed enum definition."""
    name: str
    variants: List[Tuple[str, str, List[Tuple[Optional[str], Ty]]]] = field(
        default_factory=list)  # (name, kind, fields)
    generics: Optional[Any] = None
    span: Optional[Span] = None


@dataclass
class MirTrait:
    """What: A trait definition in the MIR."""
    name: str
    methods: List[MirFn] = field(default_factory=list)
    associated_types: List[str] = field(default_factory=list)
    supertraits: List[str] = field(default_factory=list)
    generics: Optional[Any] = None
    span: Optional[Span] = None


@dataclass
class MirImpl:
    """What: An impl block in the MIR."""
    trait_name: Optional[str] = None
    self_type_name: str = ""
    methods: List[MirFn] = field(default_factory=list)
    associated_types: Dict[str, Ty] = field(default_factory=dict)
    generics: Optional[Any] = None
    span: Optional[Span] = None


@dataclass
class MirConst:
    """What: A const item definition."""
    name: str = ""
    ty: Ty = field(default_factory=Ty.mk_unit)
    value: Optional[Const] = None
    span: Optional[Span] = None


@dataclass
class MirStatic:
    """What: A static item definition."""
    name: str = ""
    ty: Ty = field(default_factory=Ty.mk_unit)
    value: Optional[Const] = None
    is_mut: bool = False
    span: Optional[Span] = None


@dataclass
class MirTypeAlias:
    """What: A type alias definition."""
    name: str = ""
    ty: Ty = field(default_factory=Ty.mk_unit)
    generics: Optional[Any] = None
    span: Optional[Span] = None


# =============================================================================
# SECTION 11 -- MirItem Tagged Union, MirCrate
# =============================================================================

class MirItem:
    """
    What: Top-level item in the MIR.
    Why:  Wraps the concrete MIR item types with a tag for dispatch.
          Mirrors the AST Item enum but with resolved types.

    Variants:
        Fn, Struct, Enum, Trait, Impl, Const, Static, TypeAlias
    """

    __slots__ = ("tag", "data")

    def __init__(self, tag: str, data: Any = None) -> None:
        self.tag = tag
        self.data = data

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, MirItem):
            return NotImplemented
        return self.tag == other.tag and self.data == other.data

    def __repr__(self) -> str:
        name = ""
        if hasattr(self.data, "name"):
            name = f" ({self.data.name})"
        return f"MirItem::{self.tag}{name}"

    @staticmethod
    def fn_item(mir_fn: MirFn) -> MirItem:
        return MirItem("Fn", mir_fn)

    @staticmethod
    def struct_item(mir_struct: MirStruct) -> MirItem:
        return MirItem("Struct", mir_struct)

    @staticmethod
    def enum_item(mir_enum: MirEnum) -> MirItem:
        return MirItem("Enum", mir_enum)

    @staticmethod
    def trait_item(mir_trait: MirTrait) -> MirItem:
        return MirItem("Trait", mir_trait)

    @staticmethod
    def impl_item(mir_impl: MirImpl) -> MirItem:
        return MirItem("Impl", mir_impl)

    @staticmethod
    def const_item(mir_const: MirConst) -> MirItem:
        return MirItem("Const", mir_const)

    @staticmethod
    def static_item(mir_static: MirStatic) -> MirItem:
        return MirItem("Static", mir_static)

    @staticmethod
    def type_alias_item(mir_type_alias: MirTypeAlias) -> MirItem:
        return MirItem("TypeAlias", mir_type_alias)

    @staticmethod
    def extern_fn_item(name: str) -> MirItem:
        """
        What: Extern function declaration (no body -- link-time resolved).
        Why:  Pass 2.23a4 -- extern fn items carry the function name through
              to codegen so it can register them with negative fn_ids for
              linker-relocation-based call dispatch.
        """
        return MirItem("ExternFn", type("_ExternFn", (), {"name": name})())


@dataclass
class MirCrate:
    """
    What: The top-level MIR compilation unit.
    Why:  Contains all lowered items from a single crate. This is the input
          to Pass 2.4 (bytecode codegen) and the output of Pass 2.3.
    """
    items: List[MirItem] = field(default_factory=list)
    name: str = ""

    def fn_items(self) -> List[MirFn]:
        """What: Return all function items."""
        return [item.data for item in self.items if item.tag == "Fn"]

    def struct_items(self) -> List[MirStruct]:
        """What: Return all struct items."""
        return [item.data for item in self.items if item.tag == "Struct"]

    def enum_items(self) -> List[MirEnum]:
        """What: Return all enum items."""
        return [item.data for item in self.items if item.tag == "Enum"]

    def item_count(self) -> int:
        """What: Total number of items."""
        return len(self.items)

    def item_count_by_tag(self) -> Dict[str, int]:
        """What: Count of items grouped by tag."""
        counts: Dict[str, int] = {}
        for item in self.items:
            counts[item.tag] = counts.get(item.tag, 0) + 1
        return counts

    def to_dict(self) -> dict:
        """What: Serialize to dict for round-trip testing."""
        return {
            "name": self.name,
            "item_count": len(self.items),
            "items": [
                {"tag": item.tag, "name": getattr(item.data, "name", "")}
                for item in self.items
            ],
        }

    @staticmethod
    def from_dict(d: dict) -> MirCrate:
        """What: Minimal deserialization for round-trip sanity."""
        crate = MirCrate(name=d.get("name", ""))
        # What: Items are not fully reconstructed -- this is a sanity check only.
        return crate


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/mir/mir.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.3 (AST -> MIR)
# exports: MirCrate, MirItem, MirFn, MirStruct, MirEnum, MirTrait, MirImpl,
#          MirConst, MirStatic, MirTypeAlias, MirBody, Local, LocalId,
#          BasicBlock, BasicBlockId, Statement, Terminator, Place, PlaceElem,
#          Rvalue, Operand, Ty, IntTy, UIntTy, FloatTy, FnSig, GenericArgs,
#          Region, Const, BinOp, UnOp, CastKind, AggregateKind, Mutability,
#          SwitchTargets
# variant_counts: Statement=4, Terminator=7, Rvalue=10, Ty=16, MirItem=8,
#                 Operand=3, Const=4, PlaceElem=4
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
# Lines:      1206
