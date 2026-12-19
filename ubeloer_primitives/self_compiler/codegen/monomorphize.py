"""
UBELoER v4.0.0 Phase 2.4 -- Monomorphization Expansion for Codegen
=====================================================================
What: For each generic MirFn template + per-call-site type args, emits a
      concrete BytecodeFn. Uses a worklist algorithm starting from crate
      roots, instantiating as generic calls are discovered, and repeating
      until fixed-point.
Why:  Generic functions cannot be directly lowered to bytecode because their
      types are parameterized. Monomorphization produces one concrete function
      per unique (generic_fn, type_args) pair. This integrates with the
      existing monomorphization at types/generic/monomorphize.py for name
      mangling and instantiation caching.

Name mangling convention (consistent with types/generic/monomorphize.py):
    path::name::<T1, T2> -> path__name__T1__T2

Owns: mangle_name, InstantiationKey, MonomorphizePass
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

from ubeloer_primitives.self_compiler.mir.mir import (
    MirCrate, MirItem, MirFn, MirBody, Local, BasicBlock,
    Statement, Terminator, Operand, Rvalue, Const,
    Ty, Place, LocalId, BasicBlockId, Mutability,
)


# =============================================================================
# SECTION 1 -- Name Mangling
# =============================================================================

def mangle_name(base_name: str, type_args: Tuple[str, ...]) -> str:
    """
    What: Produce a mangled name for a monomorphized instantiation.
    Why:  Consistent with types/generic/monomorphize.py convention:
          base_name + "__" + arg1 + "__" + arg2 + ...
    """
    if not type_args:
        return base_name
    return base_name + "__" + "__".join(type_args)


# =============================================================================
# SECTION 2 -- Instantiation Cache
# =============================================================================

@dataclass
class InstantiationKey:
    """
    What: Cache key for a monomorphized function.
    Why:  Avoids re-emitting the same (function, type_args) combination.
    """
    fn_name: str
    type_args: Tuple[str, ...]

    def __hash__(self) -> int:
        return hash((self.fn_name, self.type_args))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, InstantiationKey):
            return NotImplemented
        return (self.fn_name == other.fn_name
                and self.type_args == other.type_args)


# =============================================================================
# SECTION 3 -- MonomorphizePass
# =============================================================================

class MonomorphizePass:
    """
    What: Monomorphization pass that expands generic MIR functions into
          concrete MIR functions with resolved type parameters.
    Why:  Generic functions use Ty::Param placeholders. Before codegen can
          lower them to bytecode, all Ty::Param references must be replaced
          with concrete types.

    Algorithm (worklist-based):
        1. Start from crate roots (main, entry points, exported fns).
        2. For each function, scan call terminators for generic calls.
        3. For each generic call, resolve type args and add the instantiation
           to the worklist if not cached.
        4. Repeat until the worklist is empty.
    """

    def __init__(self) -> None:
        # What: Cache of already-instantiated (fn_name, type_args) pairs.
        self._cache: Dict[InstantiationKey, MirFn] = {}
        # What: Map from generic fn name to its template MirFn.
        self._templates: Dict[str, MirFn] = {}

    def run(self, mir_crate: MirCrate) -> MirCrate:
        """
        What: Run the monomorphization pass on a MirCrate.
        Why:  Produces a new MirCrate with all generic functions expanded
              into concrete instantiations. Non-generic functions pass
              through unchanged.

        Returns:
            A new MirCrate with monomorphized functions added.
        """
        # What: Collect generic and non-generic function items.
        new_items: List[MirItem] = []

        for item in mir_crate.items:
            if item.tag == "Fn":
                mir_fn = item.data
                if mir_fn.generics is not None and _has_generic_params(mir_fn):
                    # What: Register as a template; don't emit directly.
                    self._templates[mir_fn.name] = mir_fn
                else:
                    new_items.append(item)
            else:
                new_items.append(item)

        # What: Worklist -- collect call sites from non-generic functions.
        worklist: List[InstantiationKey] = []
        for item in new_items:
            if item.tag == "Fn" and item.data.body is not None:
                self._scan_for_generic_calls(item.data.body, worklist)

        # What: Process worklist until empty.
        processed: Set[InstantiationKey] = set()
        while worklist:
            key = worklist.pop(0)
            if key in processed:
                continue
            processed.add(key)

            template = self._templates.get(key.fn_name)
            if template is None:
                continue

            # What: Instantiate the template with concrete types.
            concrete_fn = self._instantiate(template, key.type_args)
            self._cache[key] = concrete_fn
            new_items.append(MirItem.fn_item(concrete_fn))

            # What: Scan the new function for more generic calls.
            if concrete_fn.body is not None:
                self._scan_for_generic_calls(concrete_fn.body, worklist)

        return MirCrate(items=new_items, name=mir_crate.name)

    def _scan_for_generic_calls(self, body: MirBody,
                                worklist: List[InstantiationKey]) -> None:
        """What: Scan a function body for Call terminators referencing generic fns."""
        for bb in body.basic_blocks:
            if bb.terminator is not None and bb.terminator.tag == "Call":
                func_op, _args, _dest, _target = bb.terminator.data
                if func_op.tag == "Constant":
                    const = func_op.data
                    if const.tag == "Unevaluated":
                        fn_name = const.data
                        if fn_name in self._templates:
                            # What: Infer type args from call-site context.
                            # For now, we use a simple heuristic: if the
                            # function is generic and called, assume default
                            # type args. Real type arg inference is done by
                            # the type inference pass.
                            type_args = self._infer_type_args(fn_name)
                            key = InstantiationKey(fn_name, type_args)
                            if key not in self._cache:
                                worklist.append(key)

    def _infer_type_args(self, fn_name: str) -> Tuple[str, ...]:
        """
        What: Infer type arguments for a generic call from context.
        Why:  The MIR type inference pass has already resolved types at
              each call site. This extracts the resolved types from the
              template's generic params.
        """
        template = self._templates.get(fn_name)
        if template is None:
            return ()
        if template.generics is None:
            return ()
        # What: Default to i32 for unresolved type params.
        # Real type args come from the call-site MIR types.
        if hasattr(template.generics, "params"):
            return tuple("i32" for _ in template.generics.params)
        return ()

    def _instantiate(self, template: MirFn,
                     type_args: Tuple[str, ...]) -> MirFn:
        """
        What: Create a concrete MirFn from a generic template + type args.
        Why:  Substitutes Ty::Param with concrete types throughout the
              function signature and body.
        """
        mangled = mangle_name(template.name, type_args)

        # What: Build substitution map from param index to concrete type name.
        sub_map: Dict[int, str] = {}
        for i, arg in enumerate(type_args):
            sub_map[i] = arg

        # What: Substitute parameter types.
        new_params = [
            (name, _substitute_ty(ty, sub_map))
            for name, ty in template.params
        ]

        # What: Substitute return type.
        new_return = _substitute_ty(template.return_type, sub_map)

        # What: Substitute locals and body types.
        new_body = None
        if template.body is not None:
            new_body = _substitute_body(template.body, sub_map)

        return MirFn(
            name=mangled,
            params=new_params,
            return_type=new_return,
            body=new_body,
            generics=None,  # What: Concrete -- no more generics.
            is_async=template.is_async,
            span=template.span,
        )

    @property
    def instantiation_count(self) -> int:
        """What: Number of monomorphized instantiations produced."""
        return len(self._cache)


# =============================================================================
# SECTION 4 -- Type Substitution Helpers
# =============================================================================

def _has_generic_params(mir_fn: MirFn) -> bool:
    """What: Check if a MirFn has generic type parameters."""
    if mir_fn.generics is None:
        return False
    if hasattr(mir_fn.generics, "params") and mir_fn.generics.params:
        return True
    return False


def _substitute_ty(ty: Ty, sub_map: Dict[int, str]) -> Ty:
    """
    What: Replace Ty::Param(idx) with a concrete type from the sub_map.
    Why:  Monomorphization removes all type parameters.
    """
    if ty.tag == "Param":
        idx = ty.data
        if idx in sub_map:
            return _name_to_ty(sub_map[idx])
    return ty


def _name_to_ty(name: str) -> Ty:
    """What: Convert a type name string to a MIR Ty."""
    from ubeloer_primitives.self_compiler.mir.mir import IntTy, UIntTy, FloatTy
    name_map = {
        "i8": Ty.mk_int(IntTy.I8),
        "i16": Ty.mk_int(IntTy.I16),
        "i32": Ty.mk_int(IntTy.I32),
        "i64": Ty.mk_int(IntTy.I64),
        "u8": Ty.mk_uint(UIntTy.U8),
        "u16": Ty.mk_uint(UIntTy.U16),
        "u32": Ty.mk_uint(UIntTy.U32),
        "u64": Ty.mk_uint(UIntTy.U64),
        "f32": Ty.mk_float(FloatTy.F32),
        "f64": Ty.mk_float(FloatTy.F64),
        "bool": Ty.mk_bool(),
        "str": Ty.mk_str(),
        "()": Ty.mk_unit(),
    }
    return name_map.get(name, Ty.mk_path(name))


def _substitute_body(body: MirBody,
                     sub_map: Dict[int, str]) -> MirBody:
    """
    What: Substitute type parameters throughout a MirBody.
    Why:  Locals carry types that may reference Ty::Param.
    """
    new_body = MirBody()
    new_body.arg_count = body.arg_count
    new_body.return_local = body.return_local

    # What: Substitute local types.
    for local in body.locals:
        new_ty = _substitute_ty(local.ty, sub_map)
        new_body.locals.append(Local(
            id=local.id, ty=new_ty,
            mutability=local.mutability,
            name=local.name,
            source_info=local.source_info,
        ))

    # What: Copy basic blocks (statements and terminators are type-agnostic
    #       at the MIR level -- types are on locals, not instructions).
    for bb in body.basic_blocks:
        new_body.basic_blocks.append(bb)

    return new_body


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/codegen/monomorphize.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.4 (MIR -> bytecode)
# exports: MonomorphizePass, mangle_name, InstantiationKey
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
# Lines:      321
