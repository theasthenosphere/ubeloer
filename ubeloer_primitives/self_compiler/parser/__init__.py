"""
UBELoER v4.0.0 Phase 2.2 -- Parser Package
===========================================
What: Recursive-descent parser for UBELoER source (.ub files).
Why:  Second stage of the self-compiler bootstrap. Consumes the token stream
      produced by the Phase 2.1 lexer and emits a typed AST. Hand-written
      recursive descent with Pratt-style precedence climbing for expressions.

Owns: (no exported top-level definitions)
Depends on: (none)
"""

from .ast import (
    Crate, Item, Stmt, Expr, Type, Pattern, Path, PathSegment,
    Param, Field, Variant, Arm, Generic, TypeParam, LifetimeParam,
    ConstParam, WherePredicate, Visibility, BinOp, UnaryOp, LitKind,
    ItemFn, ItemStruct, ItemEnum, ItemTrait, ItemImpl, ItemMod,
    ItemUse, ItemConst, ItemStatic, ItemType,
)
from .parser import Parser
from .error import ParseError, ParseErrorKind

__all__ = [
    "Crate", "Item", "Stmt", "Expr", "Type", "Pattern", "Path",
    "PathSegment", "Param", "Field", "Variant", "Arm", "Generic",
    "TypeParam", "LifetimeParam", "ConstParam", "WherePredicate",
    "Visibility", "BinOp", "UnaryOp", "LitKind",
    "ItemFn", "ItemStruct", "ItemEnum", "ItemTrait", "ItemImpl",
    "ItemMod", "ItemUse", "ItemConst", "ItemStatic", "ItemType",
    "Parser", "ParseError", "ParseErrorKind",
]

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
# Lines:      29
