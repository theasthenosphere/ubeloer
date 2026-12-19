"""
UBELoER v4.0.0 Phase 2.2 -- Parser Stage 0 Runtime
=====================================================
What: Python-backed recursive-descent parser for UBELoER source (.ub files).
      Semantically mirrors parser.ub -- every parsing method and dispatch path
      has a corresponding UBELoER implementation.
Why:  Stage 0 bootstrap. This Python parser is the working oracle against which
      the Stage 1 self-compiled parser will be validated. Consumes Vec<Token>
      from the Phase 2.1 lexer; emits a typed AST. Hand-written recursive
      descent with Pratt-style precedence climbing for expressions.

Design:
    - Parser holds the token stream, current position.
    - parse_crate() is the entry point, producing a Crate AST node.
    - Item parsing dispatches on keyword (fn, struct, enum, trait, impl, etc.).
    - Expression parsing uses Pratt-style precedence climbing (parse_expr_prec).
    - Error recovery synchronizes on `;`, `}`, or top-level keywords.
    - Every AST node carries a Span from the source tokens.

Owns: Parser
Depends on: __future__, typing, sys, os, ubeloer_primitives
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Tuple

import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SELF_COMPILER_DIR = os.path.dirname(_THIS_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Token, TokenKind, Span
from ubeloer_primitives.self_compiler.parser.error import ParseError, ParseErrorKind
from ubeloer_primitives.self_compiler.parser.ast import (
    Crate, Item, Stmt, Expr, Type, Pattern, Path, PathSegment,
    Param, Field, Variant, Arm, Generic, TypeParam, LifetimeParam,
    ConstParam, WherePredicate, Visibility, BinOp, UnaryOp, LitKind,
    ItemFn, ItemStruct, ItemEnum, ItemTrait, ItemImpl, ItemMod,
    ItemUse, ItemConst, ItemStatic, ItemType,
    ItemExternFn, ItemExternStatic,
)


# =============================================================================
# SECTION 1 -- Precedence Table
# =============================================================================

# What: Operator precedence levels for Pratt parsing.
# Why:  Higher number = tighter binding. Matches Rust's precedence table.
#       Assignments are right-associative (handled specially).

PREC_ASSIGN = 1       # = += -= *= /= %= &= |= ^= <<= >>=
PREC_RANGE = 2        # .. ..=
PREC_OR = 3           # ||
PREC_AND = 4          # &&
PREC_COMPARISON = 5   # == != < > <= >=
PREC_BITOR = 6        # |
PREC_BITXOR = 7       # ^
PREC_BITAND = 8       # &
PREC_SHIFT = 9        # << >>
PREC_ADD = 10         # + -
PREC_MUL = 11         # * / %
PREC_AS = 12          # as
PREC_UNARY = 13       # - ! & * (prefix)
PREC_CALL = 14        # fn() [] . (postfix)
PREC_PATH = 15        # ::

# What: Block-like expression tags that cannot appear as callees.
# Why:  Pass 2.24q28 -- `for x in y { ... }(args)` must NOT be parsed as a
#       function call. These expressions produce values but are not callable.
#       A `(` following them starts a new expression (tuple/grouped), not args.
_BLOCK_LIKE_TAGS = frozenset((
    "For", "While", "Loop", "If", "Match", "Block",
    "AsyncBlock", "Unsafe",
))


def _token_to_binop_and_prec(tag: str) -> Optional[Tuple[str, int, bool]]:
    """
    What: Map a token tag to (BinOp tag, precedence, is_right_assoc).
    Why:  Central dispatch table for the Pratt parser infix step.
    """
    table = {
        # What: Assignment operators (right-associative).
        "Eq":        ("Assign",       PREC_ASSIGN, True),
        "PlusEq":    ("AddAssign",    PREC_ASSIGN, True),
        "MinusEq":   ("SubAssign",    PREC_ASSIGN, True),
        "StarEq":    ("MulAssign",    PREC_ASSIGN, True),
        "SlashEq":   ("DivAssign",    PREC_ASSIGN, True),
        "PercentEq": ("RemAssign",    PREC_ASSIGN, True),
        "AmpEq":     ("BitAndAssign", PREC_ASSIGN, True),
        "PipeEq":    ("BitOrAssign",  PREC_ASSIGN, True),
        "CaretEq":   ("BitXorAssign", PREC_ASSIGN, True),
        "ShlEq":     ("ShlAssign",    PREC_ASSIGN, True),
        "ShrEq":     ("ShrAssign",    PREC_ASSIGN, True),
        # What: Range operators.
        "DotDot":    ("Range",         PREC_RANGE, False),
        "DotDotEq":  ("RangeInclusive", PREC_RANGE, False),
        # What: Logical operators.
        "PipePipe":  ("Or",           PREC_OR,     False),
        "AmpAmp":    ("And",          PREC_AND,    False),
        # What: Comparison operators.
        "EqEq":      ("Eq",           PREC_COMPARISON, False),
        "Ne":        ("Ne",           PREC_COMPARISON, False),
        "Lt":        ("Lt",           PREC_COMPARISON, False),
        "Gt":        ("Gt",           PREC_COMPARISON, False),
        "Le":        ("Le",           PREC_COMPARISON, False),
        "Ge":        ("Ge",           PREC_COMPARISON, False),
        # What: Bitwise operators.
        "Pipe":      ("BitOr",        PREC_BITOR,  False),
        "Caret":     ("BitXor",       PREC_BITXOR, False),
        "Amp":       ("BitAnd",       PREC_BITAND, False),
        "Shl":       ("Shl",          PREC_SHIFT,  False),
        "Shr":       ("Shr",          PREC_SHIFT,  False),
        # What: Arithmetic operators.
        "Plus":      ("Add",          PREC_ADD,    False),
        "Minus":     ("Sub",          PREC_ADD,    False),
        "Star":      ("Mul",          PREC_MUL,    False),
        "Slash":     ("Div",          PREC_MUL,    False),
        "Percent":   ("Rem",          PREC_MUL,    False),
        # What: Type cast.
        "As":        ("As",           PREC_AS,     False),
    }
    return table.get(tag)


# =============================================================================
# SECTION 1b -- SIGIL (Block-31 flat-SSA) helpers
# =============================================================================
# What: Port of parser.ub's sigil front-end helpers. The Python stage-0 must be
#       able to PARSE sigil source so a canon built from sigil-converted .ub
#       modules is byte-identical to one built from the Rust-surface source.
#       These are the module-level (non-method) helpers; the Parser methods live
#       in the SIGIL section at the end of the class.


def _sigil_op_to_binop(name: str) -> Optional[BinOp]:
    """
    What: Map a Block-31 sigil OP-slot identifier to its BinOp. In a sigil op-line
          RHS an ident in the OP slot (`add 5 2`) denotes a Binary node; a non-op
          ident is a plain leaf operand. Returns None when the ident is not an op.
    Why:  Mirrors parser.ub::sigil_op_to_binop. The BinOp tag is what matters for
          the AST (span is ignored), so `(shr x 8)` == Rust `x >> 8` structurally.
    """
    table = {
        "add": "Add", "sub": "Sub", "mul": "Mul", "div": "Div", "rem": "Rem",
        "shl": "Shl", "shr": "Shr", "bitand": "BitAnd", "bitor": "BitOr",
        "bitxor": "BitXor",
        "eq": "Eq", "ne": "Ne", "lt": "Lt", "gt": "Gt", "le": "Le", "ge": "Ge",
        "and": "And", "or": "Or",
    }
    tag = table.get(name)
    if tag is None:
        return None
    return BinOp(tag)


def _ident_is_pascal_case(name: str) -> bool:
    """
    What: True iff the first byte of `name` is an uppercase ASCII letter (A-Z).
    Why:  Mirrors parser.ub::ident_is_pascal_case. A bare PascalCase ident in
          pattern position is a unit-variant path; a lowercase one is a binding.
    """
    if len(name) == 0:
        return False
    b0 = ord(name[0])
    return 65 <= b0 <= 90


# What: Token tags that can begin a sigil OPERAND (leaf / paren-form / `{body}` block).
# Why:  An op-line head like `lt`/`gt`/`and` takes exactly TWO operands; if the token
#       after the op-name cannot start an operand, the "op-name" is actually a bare
#       variable named like an operator (e.g. a local `lt`), so it is a leaf, not a
#       Binary. `LBrace` is handled specially (only `{body}` opens an operand block).
_SIGIL_OPERAND_START_TAGS = frozenset((
    "IntLit", "FloatLit", "StringLit", "CharLit", "ByteLit", "ByteStringLit",
    "True", "False", "LParen", "Underscore",
    "Ident", "Self_", "SelfType", "Super", "Crate", "DoubleColon",
))


# What: Tags that can start an item.
# Why:  Used for error recovery sync and item-start detection.
_ITEM_KEYWORDS = frozenset({
    "Fn", "Struct", "Enum", "Trait", "Impl", "Mod", "Use",
    "Const", "Static", "Type", "Pub", "Async", "Extern",
})

# What: Tags that can start an expression.
# Why:  Used for disambiguation in statement parsing.
_EXPR_START_TAGS = frozenset({
    "Ident", "IntLit", "FloatLit", "StringLit", "CharLit", "ByteLit",
    "ByteStringLit", "RawStringLit", "True", "False",
    "LParen", "LBracket", "LBrace", "Pipe", "PipePipe",
    "Amp", "Star", "Minus", "Bang",
    "If", "While", "For", "Loop", "Match", "Return", "Break", "Continue",
    "Async", "Move", "Underscore", "Self_", "SelfType", "Super", "Crate",
    "DoubleColon", "DotDot", "DotDotEq",
})


# =============================================================================
# SECTION 2 -- Parser
# =============================================================================

class Parser:
    """
    What: Recursive-descent parser for UBELoER source.
    Why:  Consumes the token stream produced by the lexer and emits a typed AST.
          Hand-written recursive descent with Pratt-style precedence climbing
          for expressions.
    """

    __slots__ = ("_tokens", "_pos", "_errors", "_no_struct_literal", "_generic_depth")

    def __init__(self, tokens: List[Token]) -> None:
        """
        What: Create a new Parser for the given token stream.
        Why:  The parser consumes tokens sequentially. Position starts at 0.
              Errors are accumulated for multi-error reporting.
        """
        self._tokens: List[Token] = tokens
        self._pos: int = 0
        self._errors: List[ParseError] = []
        self._no_struct_literal: bool = False
        self._generic_depth: int = 0

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_crate(self) -> Crate:
        """
        What: Parse the entire token stream as a crate (top-level module).
        Why:  Entry point for parsing. Returns a Crate with all top-level items.
              Raises ParseError on the first unrecoverable error.
        """
        start_span = self._current_span()
        items: List[Item] = []
        first_err: Optional[ParseError] = None
        while not self._at_eof():
            try:
                item = self._parse_item()
                if item is not None:
                    items.append(item)
            except ParseError as e:
                # What: Error recovery -- record the first failure, then skip to
                #       the next sync point so we can collect further diagnostics.
                if first_err is None:
                    first_err = e
                self._synchronize()
        # What: If ANY item failed to parse, surface the first such error -- even
        #       when other items parsed fine.
        # Why:  This guard used to be `if not items`, i.e. one successful item
        #       suppressed every subsequent failure and the recorded error was
        #       discarded. That silently deleted real code while reporting success:
        #       it once dropped a whole {impl:} block (writer.ub 14 -> 5 functions,
        #       ElfWriter::build gone) and canon then emitted 1516 zero-byte files
        #       at exit 0, and separately dropped 486 -> 204 functions at rc=0.
        #       A partially-parsed crate is never safe to compile, so fail loudly.
        # Note: this deliberately uses a local `first_err`, NOT `self._errors`.
        #       `_error()` records unconditionally and the generic-args backtrack
        #       leaks speculative errors that are never cleaned up, so 101 of 1608
        #       cleanly-parsing files carry a non-empty `self._errors` with zero
        #       dropped items -- keying off it would reject all of them.
        if first_err is not None:
            raise first_err
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        return Crate(items=items, span=span)

    # -----------------------------------------------------------------
    # Token-level helpers
    # -----------------------------------------------------------------

    def _current(self) -> Token:
        """What: Return the current token without advancing."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        # What: Past end -- return last token (should be EOF).
        return self._tokens[-1]

    def _current_tag(self) -> str:
        """What: Return the tag of the current token."""
        return self._current().kind.tag

    def _current_span(self) -> Span:
        """What: Return the span of the current token."""
        return self._current().span

    def _at_eof(self) -> bool:
        """What: Check if we've reached EOF."""
        return self._current_tag() == "Eof"

    def _peek(self) -> Token:
        """What: Return the current token (alias for _current for clarity)."""
        return self._current()

    def _peek_tag(self) -> str:
        """What: Return the tag of the current token."""
        return self._current_tag()

    def _peek_at(self, offset: int) -> Token:
        """What: Return the token at pos + offset."""
        idx = self._pos + offset
        if idx < len(self._tokens):
            return self._tokens[idx]
        return self._tokens[-1]

    def _advance(self) -> Token:
        """What: Consume the current token and return it."""
        tok = self._current()
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, tag: str, context: str = "") -> Token:
        """
        What: Consume the current token if it matches the expected tag.
        Why:  Raises ParseError with a clear message if the token doesn't match.
        """
        if self._current_tag() == tag:
            return self._advance()
        raise self._error(
            ParseErrorKind.ExpectedToken(tag, self._current_tag()),
            context,
        )

    def _expect_ident(self, context: str = "") -> str:
        """
        What: Consume an identifier token and return its name string.
        Why:  Many productions require an identifier (fn names, field names, etc.).
        """
        tok = self._current()
        if tok.kind.tag == "Ident":
            self._advance()
            return tok.kind.value
        raise self._error(
            ParseErrorKind.ExpectedIdent(tok.kind.tag),
            context,
        )

    def _eat(self, tag: str) -> Optional[Token]:
        """
        What: If the current token matches, consume and return it; else None.
        Why:  For optional tokens (like trailing commas, optional semicolons).
        """
        if self._current_tag() == tag:
            return self._advance()
        return None

    def _check(self, tag: str) -> bool:
        """What: Check if the current token has the given tag without consuming."""
        return self._current_tag() == tag

    def _check_any(self, tags: frozenset) -> bool:
        """What: Check if the current token is one of the given tags."""
        return self._current_tag() in tags

    def _merge_spans(self, start: Span, end: Span) -> Span:
        """
        What: Create a span that covers from start to end.
        Why:  AST nodes span multiple tokens -- we need a combined span.
        """
        return Span(
            start_offset=start.start_offset,
            end_offset=end.end_offset,
            line=start.line,
            col=start.col,
        )

    def _error(self, kind: ParseErrorKind, context: str = "") -> ParseError:
        """What: Create and record a parse error."""
        err = ParseError(kind, self._current_span(), context)
        self._errors.append(err)
        return err

    def _synchronize(self) -> None:
        """
        What: Skip tokens until we reach a sync point for error recovery.
        Why:  After a parse error, we skip to `;`, `}`, or a top-level keyword
              so we can attempt parsing the next item/statement.
        """
        while not self._at_eof():
            tag = self._current_tag()
            if tag == "Semicolon":
                self._advance()
                return
            if tag == "RBrace":
                self._advance()
                return
            if tag in _ITEM_KEYWORDS:
                if self._pos >= len(self._tokens) - 1:
                    return
                return
            self._advance()

    # -----------------------------------------------------------------
    # Visibility
    # -----------------------------------------------------------------

    def _parse_visibility(self) -> Visibility:
        """What: Parse optional `pub` visibility modifier."""
        if self._check("Pub"):
            tok = self._advance()
            return Visibility(is_pub=True, span=tok.span)
        return Visibility(is_pub=False)

    # -----------------------------------------------------------------
    # Items
    # -----------------------------------------------------------------

    def _parse_item(self) -> Optional[Item]:
        """
        What: Parse a top-level or nested item.
        Why:  Dispatch on keyword after optional visibility.
        """
        start_span = self._current_span()
        vis = self._parse_visibility()

        tag = self._current_tag()

        # SIGIL: a top-level `{`-led item is a FULLY-SIGIL-BLOCK declaration. Peek
        # the tag token right after `{` -- `{fn:`/`{struct:`/... lex the keyword as
        # a KEYWORD token (not an Ident), so the dispatch is a pure tag check. The
        # Rust-dialect item arms below are untouched (both dialects parse during the
        # transition). Mirrors parser.ub::parse_item's TokenKind::LBrace arm.
        if tag == "LBrace":
            p1_tag = self._peek_at(1).kind.tag
            if p1_tag == "Fn":
                return self._parse_fn_block(vis, start_span, allow_decl=False)
            elif p1_tag == "Struct":
                return self._parse_struct_block(vis, start_span)
            elif p1_tag == "Enum":
                return self._parse_enum_block(vis, start_span)
            elif p1_tag == "Impl":
                return self._parse_impl_block(start_span)
            elif p1_tag == "Trait":
                return self._parse_trait_block(vis, start_span)
            elif p1_tag == "Type":
                return self._parse_type_block(vis, start_span)
            elif p1_tag == "Use":
                return self._parse_use_block(vis, start_span)
            elif p1_tag == "Const":
                return self._parse_const_block(vis, start_span)
            elif p1_tag == "Static":
                return self._parse_static_block(vis, start_span)
            elif p1_tag == "Extern":
                return self._parse_extern_block(vis, start_span)
            else:
                raise self._error(
                    ParseErrorKind.ExpectedItem(p1_tag),
                    "sigil-block item",
                )

        if tag == "Fn":
            return self._parse_fn(vis, start_span, is_async=False)
        elif tag == "Async" and self._peek_at(1).kind.tag == "Fn":
            self._advance()  # consume 'async'
            return self._parse_fn(vis, start_span, is_async=True)
        elif tag == "Struct":
            return self._parse_struct(vis, start_span)
        elif tag == "Enum":
            return self._parse_enum(vis, start_span)
        elif tag == "Trait":
            return self._parse_trait(vis, start_span)
        elif tag == "Impl":
            return self._parse_impl(start_span)
        elif tag == "Mod":
            return self._parse_mod(vis, start_span)
        elif tag == "Use":
            return self._parse_use(vis, start_span)
        elif tag == "Const":
            return self._parse_const(vis, start_span)
        elif tag == "Static":
            return self._parse_static(vis, start_span)
        elif tag == "Type":
            return self._parse_type_alias(vis, start_span)
        elif tag == "Extern":
            return self._parse_extern(vis, start_span)
        else:
            raise self._error(
                ParseErrorKind.ExpectedItem(tag),
                "item",
            )

    def _parse_fn(self, vis: Visibility, start_span: Span,
                  is_async: bool = False) -> Item:
        """
        What: Parse a function declaration.
        Why:  fn name<generics>(params) -> RetType where ... { body }
        """
        self._expect("Fn", "function")
        name = self._expect_ident("function name")
        generics = self._parse_generics()

        self._expect("LParen", "function parameters")
        params = self._parse_fn_params()
        self._expect("RParen", "function parameters")

        ret_type = None
        if self._eat("Arrow"):
            ret_type = self._parse_type()

        if generics is not None:
            where_preds = self._parse_where_clause()
            if where_preds:
                if generics is None:
                    generics = Generic()
                generics.where_predicates = where_preds

        body = None
        if self._check("LBrace"):
            body = self._parse_block_expr()
        else:
            self._expect("Semicolon", "function declaration")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_fn = ItemFn(
            name=name, generics=generics, params=params,
            ret_type=ret_type, body=body, vis=vis,
            is_async=is_async, span=span,
        )
        return Item.FnItem(item_fn, span)

    def _parse_fn_params(self) -> List[Param]:
        """
        What: Parse function parameter list (inside parentheses).
        Why:  Handles self params, typed params, and trailing commas.
        """
        params: List[Param] = []
        if self._check("RParen"):
            return params

        # What: Check for self parameter first.
        first_param = self._try_parse_self_param()
        if first_param is not None:
            params.append(first_param)
            if self._eat("Comma") is None:
                return params
            if self._check("RParen"):
                return params

        while not self._check("RParen") and not self._at_eof():
            param = self._parse_param()
            params.append(param)
            if self._eat("Comma") is None:
                break
        return params

    def _try_parse_self_param(self) -> Optional[Param]:
        """
        What: Try to parse a self parameter (&self, &mut self, self, mut self).
        Why:  Self params have special syntax and must be the first parameter.
        """
        start_span = self._current_span()

        if self._check("Amp"):
            # What: &self or &mut self
            self._advance()
            if self._check("Mut"):
                self._advance()
                if self._current_tag() == "Self_":
                    self._advance()
                    return Param(is_ref_mut_self=True, span=start_span)
                else:
                    # What: Not a self param, backtrack.
                    self._pos -= 2
                    return None
            elif self._current_tag() == "Self_":
                self._advance()
                return Param(is_ref_self=True, span=start_span)
            else:
                # What: Not a self param, backtrack.
                self._pos -= 1
                return None

        if self._check("Mut") and self._peek_at(1).kind.tag == "Self_":
            self._advance()  # mut
            self._advance()  # self
            return Param(is_mut_self=True, span=start_span)

        if self._check("Self_"):
            # What: Check if this is bare `self` (no colon after = self param).
            if self._peek_at(1).kind.tag != "Colon":
                self._advance()
                return Param(is_self=True, span=start_span)

        return None

    def _parse_param(self) -> Param:
        """
        What: Parse a regular function parameter (pat: Type).
        Why:  Each parameter has a pattern and a type annotation.
        """
        start_span = self._current_span()
        pat = self._parse_pattern()
        self._expect("Colon", "parameter type")
        ty = self._parse_type()
        span = self._merge_spans(start_span, self._current_span())
        return Param(pattern=pat, ty=ty, span=span)

    def _parse_struct(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse a struct declaration.
        Why:  struct Name<generics> { fields } or struct Name(fields); or struct Name;
        """
        self._expect("Struct", "struct")
        name = self._expect_ident("struct name")
        generics = self._parse_generics()

        where_preds = self._parse_where_clause()
        if where_preds and generics is not None:
            generics.where_predicates = where_preds

        if self._check("LBrace"):
            # What: Named fields struct.
            self._advance()
            fields = self._parse_struct_fields()
            self._expect("RBrace", "struct body")
            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item = ItemStruct(name=name, generics=generics, fields=fields,
                              kind="named", vis=vis, span=span)
            return Item.StructItem(item, span)
        elif self._check("LParen"):
            # What: Tuple struct.
            self._advance()
            fields = self._parse_tuple_struct_fields()
            self._expect("RParen", "tuple struct")
            self._expect("Semicolon", "tuple struct")
            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item = ItemStruct(name=name, generics=generics, fields=fields,
                              kind="tuple", vis=vis, span=span)
            return Item.StructItem(item, span)
        else:
            # What: Unit struct.
            self._expect("Semicolon", "unit struct")
            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item = ItemStruct(name=name, generics=generics, fields=[],
                              kind="unit", vis=vis, span=span)
            return Item.StructItem(item, span)

    def _parse_struct_fields(self) -> List[Field]:
        """What: Parse named struct fields (inside braces)."""
        fields: List[Field] = []
        while not self._check("RBrace") and not self._at_eof():
            field_vis = self._parse_visibility()
            name = self._expect_ident("field name")
            self._expect("Colon", "field type")
            ty = self._parse_type()
            fields.append(Field(name=name, ty=ty, vis=field_vis,
                                span=self._current_span()))
            if self._eat("Comma") is None:
                break
        return fields

    def _parse_tuple_struct_fields(self) -> List[Field]:
        """What: Parse tuple struct fields (inside parentheses)."""
        fields: List[Field] = []
        while not self._check("RParen") and not self._at_eof():
            field_vis = self._parse_visibility()
            ty = self._parse_type()
            fields.append(Field(name=None, ty=ty, vis=field_vis,
                                span=self._current_span()))
            if self._eat("Comma") is None:
                break
        return fields

    def _parse_enum(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse an enum declaration.
        Why:  enum Name<generics> { Variant1, Variant2(T), Variant3 { f: T } }
        """
        self._expect("Enum", "enum")
        name = self._expect_ident("enum name")
        generics = self._parse_generics()

        where_preds = self._parse_where_clause()
        if where_preds and generics is not None:
            generics.where_predicates = where_preds

        self._expect("LBrace", "enum body")
        variants: List[Variant] = []
        while not self._check("RBrace") and not self._at_eof():
            variant = self._parse_variant()
            variants.append(variant)
            if self._eat("Comma") is None:
                break
        self._expect("RBrace", "enum body")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemEnum(name=name, generics=generics, variants=variants,
                        vis=vis, span=span)
        return Item.EnumItem(item, span)

    def _parse_variant(self) -> Variant:
        """What: Parse a single enum variant."""
        start_span = self._current_span()
        name = self._expect_ident("variant name")

        if self._check("LParen"):
            # What: Tuple variant.
            self._advance()
            fields: List[Field] = []
            while not self._check("RParen") and not self._at_eof():
                ty = self._parse_type()
                fields.append(Field(name=None, ty=ty, span=self._current_span()))
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "tuple variant")
            return Variant(name=name, fields=fields, kind="tuple",
                           span=start_span)
        elif self._check("LBrace"):
            # What: Struct variant.
            self._advance()
            fields = self._parse_struct_fields()
            self._expect("RBrace", "struct variant")
            return Variant(name=name, fields=fields, kind="struct",
                           span=start_span)
        elif self._check("Eq"):
            # What: Discriminant variant.
            self._advance()
            disc = self._parse_expr()
            return Variant(name=name, discriminant=disc, kind="unit",
                           span=start_span)
        else:
            # What: Unit variant.
            return Variant(name=name, kind="unit", span=start_span)

    def _parse_trait(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse a trait declaration.
        Why:  trait Name<generics>: Supertrait1 + Supertrait2 where ... { items }
        """
        self._expect("Trait", "trait")
        name = self._expect_ident("trait name")
        generics = self._parse_generics()

        supertraits: List[Path] = []
        if self._eat("Colon"):
            supertraits = self._parse_trait_bounds()

        where_preds = self._parse_where_clause()
        if where_preds and generics is not None:
            generics.where_predicates = where_preds

        self._expect("LBrace", "trait body")
        items: List[Item] = []
        while not self._check("RBrace") and not self._at_eof():
            item = self._parse_trait_item()
            if item is not None:
                items.append(item)
        self._expect("RBrace", "trait body")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_trait = ItemTrait(name=name, generics=generics,
                               supertraits=supertraits, items=items,
                               vis=vis, span=span)
        return Item.TraitItem(item_trait, span)

    def _parse_trait_item(self) -> Optional[Item]:
        """What: Parse an item inside a trait (fn, const, type)."""
        start_span = self._current_span()
        tag = self._current_tag()

        if tag == "Fn":
            vis = Visibility(is_pub=False)
            return self._parse_fn(vis, start_span, is_async=False)
        elif tag == "Async" and self._peek_at(1).kind.tag == "Fn":
            vis = Visibility(is_pub=False)
            self._advance()
            return self._parse_fn(vis, start_span, is_async=True)
        elif tag == "Const":
            vis = Visibility(is_pub=False)
            return self._parse_const(vis, start_span)
        elif tag == "Type":
            vis = Visibility(is_pub=False)
            return self._parse_type_alias(vis, start_span)
        else:
            raise self._error(
                ParseErrorKind.ExpectedItem(tag),
                "trait item",
            )

    def _parse_impl(self, start_span: Span) -> Item:
        """
        What: Parse an impl block.
        Why:  impl<generics> Type { items } or impl<generics> Trait for Type { items }
        """
        self._expect("Impl", "impl")
        generics = self._parse_generics()

        # What: Parse the type/trait path. We need to lookahead to determine
        #       whether this is `impl Trait for Type` or `impl Type`.
        first_type = self._parse_type()

        trait_path: Optional[Path] = None
        self_type: Type

        if self._eat("For"):
            # What: impl Trait for Type -- first_type was the trait path.
            if first_type.tag == "Path":
                trait_path = first_type.data
            else:
                # What: Complex type can be a trait in rare cases; wrap in path.
                trait_path = Path(segments=[PathSegment(ident="<complex>")],
                                  span=first_type.span)
            self_type = self._parse_type()
        else:
            self_type = first_type

        where_preds = self._parse_where_clause()
        if where_preds and generics is not None:
            generics.where_predicates = where_preds

        self._expect("LBrace", "impl body")
        items: List[Item] = []
        while not self._check("RBrace") and not self._at_eof():
            vis = self._parse_visibility()
            tag = self._current_tag()
            item_start = self._current_span()
            if tag == "Fn":
                items.append(self._parse_fn(vis, item_start, is_async=False))
            elif tag == "Async" and self._peek_at(1).kind.tag == "Fn":
                self._advance()
                items.append(self._parse_fn(vis, item_start, is_async=True))
            elif tag == "Const":
                items.append(self._parse_const(vis, item_start))
            elif tag == "Type":
                items.append(self._parse_type_alias(vis, item_start))
            else:
                raise self._error(
                    ParseErrorKind.ExpectedItem(tag),
                    "impl item",
                )
        self._expect("RBrace", "impl body")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_impl = ItemImpl(generics=generics, trait_path=trait_path,
                             self_type=self_type, items=items, span=span)
        return Item.ImplItem(item_impl, span)

    def _parse_mod(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse a module declaration.
        Why:  `mod name;` (external) or `mod name { items }` (inline).
        """
        self._expect("Mod", "mod")
        name = self._expect_ident("module name")

        if self._check("LBrace"):
            self._advance()
            items: List[Item] = []
            while not self._check("RBrace") and not self._at_eof():
                item = self._parse_item()
                if item is not None:
                    items.append(item)
            self._expect("RBrace", "module body")
            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item_mod = ItemMod(name=name, items=items, vis=vis, span=span)
            return Item.ModItem(item_mod, span)
        else:
            self._expect("Semicolon", "module declaration")
            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item_mod = ItemMod(name=name, items=None, vis=vis, span=span)
            return Item.ModItem(item_mod, span)

    def _parse_use(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse a use declaration.
        Why:  use path::to::thing; or use path::{a, b}; or use path::*;
        """
        self._expect("Use", "use")
        item_use = self._parse_use_tree()
        item_use.vis = vis
        self._expect("Semicolon", "use declaration")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_use.span = span
        return Item.UseItem(item_use, span)

    def _parse_use_tree(self) -> ItemUse:
        """What: Parse a use tree (path with optional glob, group, or rename)."""
        path = self._parse_use_path()

        if self._eat("DoubleColon"):
            if self._check("Star"):
                # What: Glob import.
                self._advance()
                return ItemUse(path=path, is_glob=True)
            elif self._check("LBrace"):
                # What: Grouped import.
                self._advance()
                group: List[ItemUse] = []
                while not self._check("RBrace") and not self._at_eof():
                    sub = self._parse_use_tree()
                    group.append(sub)
                    if self._eat("Comma") is None:
                        break
                self._expect("RBrace", "use group")
                return ItemUse(path=path, group=group)
            else:
                # What: Continue path.
                rest = self._parse_use_tree()
                if rest.path is not None and path is not None:
                    rest.path.segments = path.segments + rest.path.segments
                    rest.path.is_global = path.is_global
                return rest

        # What: Check for rename.
        alias = None
        if self._eat("As"):
            alias = self._expect_ident("use alias")

        return ItemUse(path=path, alias=alias)

    def _parse_use_path(self) -> Path:
        """What: Parse the path portion of a use tree."""
        segments: List[PathSegment] = []
        is_global = False

        if self._check("DoubleColon"):
            is_global = True
            # What: Don't consume here -- handled by _parse_use_tree.

        # What: Parse first segment.
        tag = self._current_tag()
        if tag == "Ident":
            segments.append(PathSegment(ident=self._advance().kind.value,
                                         span=self._current_span()))
        elif tag == "Self_":
            self._advance()
            segments.append(PathSegment(ident="self",
                                         span=self._current_span()))
        elif tag == "Super":
            self._advance()
            segments.append(PathSegment(ident="super",
                                         span=self._current_span()))
        elif tag == "Crate":
            self._advance()
            segments.append(PathSegment(ident="crate",
                                         span=self._current_span()))
        else:
            # What: Empty path segment -- return minimal path for use-tree combiner.
            return Path(segments=segments, is_global=is_global)

        return Path(segments=segments, is_global=is_global,
                    span=self._current_span())

    def _parse_const(self, vis: Visibility, start_span: Span) -> Item:
        """What: Parse a const item: const NAME: Type = expr;"""
        self._expect("Const", "const")
        name = self._expect_ident("const name")
        self._expect("Colon", "const type")
        ty = self._parse_type()

        value = None
        if self._eat("Eq"):
            value = self._parse_expr()

        self._expect("Semicolon", "const declaration")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemConst(name=name, ty=ty, value=value, vis=vis, span=span)
        return Item.ConstItem(item, span)

    def _parse_static(self, vis: Visibility, start_span: Span) -> Item:
        """What: Parse a static item: static [mut] NAME: Type = expr;"""
        self._expect("Static", "static")
        is_mut = self._eat("Mut") is not None
        name = self._expect_ident("static name")
        self._expect("Colon", "static type")
        ty = self._parse_type()

        value = None
        if self._eat("Eq"):
            value = self._parse_expr()

        self._expect("Semicolon", "static declaration")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemStatic(name=name, ty=ty, value=value, is_mut=is_mut,
                          vis=vis, span=span)
        return Item.StaticItem(item, span)

    def _parse_type_alias(self, vis: Visibility, start_span: Span) -> Item:
        """What: Parse a type alias: type Name<generics> = Type;"""
        self._expect("Type", "type alias")
        name = self._expect_ident("type alias name")
        generics = self._parse_generics()

        ty = None
        if self._eat("Eq"):
            ty = self._parse_type()

        self._expect("Semicolon", "type alias")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemType(name=name, generics=generics, ty=ty, vis=vis, span=span)
        return Item.TypeItem(item, span)

    def _parse_extern(self, vis: Visibility, start_span: Span) -> Item:
        """
        What: Parse an extern item: extern "ABI" fn ... or extern "ABI" static ...
        Why:  Extern declarations introduce FFI function stubs (implemented in
              assembly) and extern static variables (globals set by CRT0 or
              linked object files). Only "C" ABI is supported.
        """
        self._expect("Extern", "extern")

        # What: Expect the ABI string literal (only "C" supported).
        abi_tok = self._current()
        if abi_tok.kind.tag == "StringLit":
            abi = abi_tok.kind.value
            self._advance()
        else:
            raise self._error(
                ParseErrorKind.ExpectedToken("StringLit", abi_tok.kind.tag),
                "extern ABI string",
            )

        tag = self._current_tag()

        if tag == "Fn":
            # What: extern "C" fn name(params) -> RetType { body } or ;
            return self._parse_extern_fn(vis, start_span, abi)
        elif tag == "Static":
            # What: extern "C" static name: Type;
            return self._parse_extern_static(vis, start_span, abi)
        else:
            raise self._error(
                ParseErrorKind.ExpectedToken("Fn or Static", tag),
                "extern item kind",
            )

    def _parse_extern_fn(self, vis: Visibility, start_span: Span,
                         abi: str) -> Item:
        """
        What: Parse extern "C" fn declaration or definition.
        Why:  FFI function declarations end with `;` (no body) -- the symbol
              is resolved at link time. Extern definitions have a body `{ ... }`.
        """
        self._expect("Fn", "extern function")
        name = self._expect_ident("extern function name")

        self._expect("LParen", "extern function parameters")
        params = self._parse_fn_params()
        self._expect("RParen", "extern function parameters")

        ret_type = None
        if self._eat("Arrow"):
            ret_type = self._parse_type()

        body = None
        if self._check("LBrace"):
            body = self._parse_block_expr()
        else:
            self._expect("Semicolon", "extern function declaration")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemExternFn(
            name=name, abi=abi, params=params, ret_type=ret_type,
            body=body, vis=vis, span=span,
        )
        return Item.ExternFnItem(item, span)

    def _parse_extern_static(self, vis: Visibility, start_span: Span,
                             abi: str) -> Item:
        """
        What: Parse extern "C" static name: Type;
        Why:  Declares a global variable whose storage is provided by the linker
              (e.g., __ubeloer_argc). Used to read CRT0-initialized globals.
        """
        self._expect("Static", "extern static")
        is_mut = self._eat("Mut") is not None
        name = self._expect_ident("extern static name")
        self._expect("Colon", "extern static type")
        ty = self._parse_type()
        self._expect("Semicolon", "extern static declaration")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemExternStatic(
            name=name, abi=abi, ty=ty, is_mut=is_mut, vis=vis, span=span,
        )
        return Item.ExternStaticItem(item, span)

    # -----------------------------------------------------------------
    # Generics
    # -----------------------------------------------------------------

    def _parse_generics(self) -> Optional[Generic]:
        """
        What: Parse generic parameters (<T, U: Trait, 'a, const N: usize>).
        Why:  Returns None if no `<` is present. Participates in generic_depth
              tracking so nested generic arg lists (e.g., `I: Iter<Item = T>`)
              correctly handle `>>` (Shr) token splitting.
        """
        if not self._check("Lt"):
            return Generic()

        self._advance()  # consume '<'
        self._generic_depth += 1
        start_span = self._current_span()
        type_params: List[TypeParam] = []
        lifetime_params: List[LifetimeParam] = []
        const_params: List[ConstParam] = []

        while not self._check("Gt") and not self._check("Shr") and not self._at_eof():
            if self._check("Lifetime"):
                # What: Lifetime parameter.
                lt_name = self._advance().kind.value
                bounds: List[str] = []
                if self._eat("Colon"):
                    while self._check("Lifetime"):
                        bounds.append(self._advance().kind.value)
                        if self._eat("Plus") is None:
                            break
                lifetime_params.append(LifetimeParam(
                    name=lt_name, bounds=bounds, span=self._current_span()))
            elif self._check("Const"):
                # What: Const generic parameter.
                self._advance()  # consume 'const'
                name = self._expect_ident("const generic name")
                self._expect("Colon", "const generic type")
                ty = self._parse_type()
                const_params.append(ConstParam(
                    name=name, ty=ty, span=self._current_span()))
            else:
                # What: Type parameter.
                name = self._expect_ident("type parameter")
                bounds: List[Path] = []
                if self._eat("Colon"):
                    bounds = self._parse_trait_bounds()
                default = None
                if self._eat("Eq"):
                    default = self._parse_type()
                type_params.append(TypeParam(
                    name=name, bounds=bounds, default=default,
                    span=self._current_span()))

            if self._eat("Comma") is None:
                break

        # What: Handle `>>` (Shr) as closing `>` when at outermost generic depth.
        # Why:  `<I: Trait<Item = T>>` lexes `>>` as a single Shr token. Inner
        #       _try_parse_generic_args leaves Shr unconsumed when depth > 1.
        #       We consume it here as the closing angle bracket.
        if self._check("Shr"):
            # What: Shr represents two `>`. Consume the token; the first `>`
            #       closes this generic list. If generic_depth > 1, the outer
            #       level will see no extra `>` (already consumed).
            self._advance()
        elif self._check("Gt"):
            self._advance()
        else:
            self._generic_depth -= 1
            raise self._error(
                ParseErrorKind.ExpectedToken("Gt", self._current_tag()),
                "generic parameters",
            )

        self._generic_depth -= 1
        return Generic(
            type_params=type_params,
            lifetime_params=lifetime_params,
            const_params=const_params,
            span=start_span,
        )

    def _parse_trait_bounds(self) -> List[Path]:
        """
        What: Parse trait bounds (Trait1 + Trait2 + Trait3).
        Why:  Used in generic declarations and where-clauses. Handles Fn-family
              trait bounds with parenthesized syntax: `FnOnce(T) -> U`.
        """
        bounds: List[Path] = []
        bound = self._parse_path()
        # What: Handle Fn-family parenthesized bounds (Fn(T) -> U, FnMut(T), FnOnce(T) -> U).
        # Why:  These traits use `(Args) -> Ret` syntax instead of `<Args>` generics.
        #       We parse the parens and arrow as synthetic generic args on the path's
        #       last segment, so downstream sees a uniform generic representation.
        bound = self._try_parse_fn_trait_args(bound)
        bounds.append(bound)
        while self._eat("Plus"):
            if self._check("LBrace") or self._check("Gt") or self._check("Comma"):
                # What: Trailing `+` before block/end of generics.
                break
            bound = self._parse_path()
            bound = self._try_parse_fn_trait_args(bound)
            bounds.append(bound)
        return bounds

    def _try_parse_fn_trait_args(self, path: Path) -> Path:
        """
        What: If path ends with Fn/FnMut/FnOnce and next token is `(`, parse
              parenthesized arg types and optional `-> RetType`.
        Why:  Fn-family traits use `Fn(A, B) -> C` syntax. We attach the parsed
              types as generic_args on the last segment for uniform representation.
        """
        if not self._check("LParen"):
            return path
        if not path.segments:
            return path
        last_seg = path.segments[-1]
        if last_seg.ident not in ("Fn", "FnMut", "FnOnce"):
            return path

        # What: Parse `(T1, T2, ...)`.
        self._advance()  # consume '('
        arg_types: List[Type] = []
        while not self._check("RParen") and not self._at_eof():
            arg_types.append(self._parse_type())
            if self._eat("Comma") is None:
                break
        self._expect("RParen", "Fn trait arguments")

        # What: Parse optional `-> RetType`.
        ret_type: Optional[Type] = None
        if self._eat("Arrow"):
            ret_type = self._parse_type()

        # What: Attach as generic_args on the segment (arg types + optional ret).
        all_types = arg_types[:]
        if ret_type is not None:
            all_types.append(ret_type)
        last_seg.generic_args = all_types
        return path

    def _parse_where_clause(self) -> List[WherePredicate]:
        """
        What: Parse an optional where clause.
        Why:  where T: Trait, U: Debug, 'a: 'b
        """
        if not self._eat("Where"):
            return []

        predicates: List[WherePredicate] = []
        while True:
            if self._check("LBrace") or self._check("Semicolon") or self._at_eof():
                break

            if self._check("Lifetime"):
                # What: Lifetime bound.
                lt_name = self._advance().kind.value
                self._expect("Colon", "where lifetime bound")
                lt_bounds: List[str] = []
                while self._check("Lifetime"):
                    lt_bounds.append(self._advance().kind.value)
                    if self._eat("Plus") is None:
                        break
                predicates.append(WherePredicate(
                    lifetime=lt_name, lifetime_bounds=lt_bounds,
                    span=self._current_span()))
            else:
                # What: Type bound.
                ty = self._parse_type()
                self._expect("Colon", "where type bound")
                bounds = self._parse_trait_bounds()
                predicates.append(WherePredicate(
                    ty=ty, bounds=bounds, span=self._current_span()))

            if self._eat("Comma") is None:
                break

        return predicates

    # -----------------------------------------------------------------
    # Statements
    # -----------------------------------------------------------------

    def _parse_stmt(self) -> Stmt:
        """
        What: Parse a statement inside a block.
        Why:  Dispatches to let, item, or expression statement.
        """
        tag = self._current_tag()

        if tag == "Let":
            return self._parse_let()

        # What: Check for nested item.
        if tag in _ITEM_KEYWORDS:
            item = self._parse_item()
            return Stmt.ItemStmt(item, span=item.span if item else None)

        # What: Expression statement.
        return self._parse_expr_stmt()

    def _parse_let(self) -> Stmt:
        """
        What: Parse a let binding: let [mut] pattern [: type] [= expr];
        """
        start_span = self._current_span()
        self._expect("Let", "let binding")
        pat = self._parse_pattern()

        ty = None
        if self._eat("Colon"):
            ty = self._parse_type()

        init = None
        if self._eat("Eq"):
            init = self._parse_expr()

        # What: Reject an integer literal that overflows a signed 64-bit target.
        # Why:  i128/i64/isize alias 64-bit SIGNED storage, so a literal whose
        #       magnitude exceeds i64::MAX (e.g. 10_000_000_000_000_000_000 in a
        #       `let a: i128 = ...`) would silently wrap negative. Make it a loud
        #       parse error. Mirrors plit_ty_is_signed / plit_int_is_negative in
        #       parser.ub. In the .ub-compiled lexer the value wraps negative;
        #       in this Python reference it is an unbounded int, so guard both
        #       representations (value < 0 OR value > i64::MAX).
        if ty is not None and init is not None:
            if (ty.tag == "Path" and len(ty.data.segments) == 1
                    and ty.data.segments[0].ident in (
                        "i8", "i16", "i32", "i64", "i128", "isize")
                    and init.tag == "Lit" and init.data.tag == "Int"
                    and (init.data.value < 0
                         or init.data.value > 0x7FFFFFFFFFFFFFFF)):
                raise self._error(
                    ParseErrorKind.UnexpectedToken(
                        "integer literal out of range for signed type "
                        "(exceeds 64-bit signed maximum)"),
                    "let binding")

        self._expect("Semicolon", "let binding")
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        return Stmt.LetStmt(pat=pat, ty=ty, init=init, span=span)

    def _parse_expr_stmt(self) -> Stmt:
        """
        What: Parse an expression statement.
        Why:  If the expression is followed by `;`, it's a Semi statement.
              Otherwise it's the tail expression of a block (Expr statement).
              Block-like expressions (if, match, loop, etc.) don't need `;`.
        """
        expr = self._parse_expr()
        if self._eat("Semicolon"):
            return Stmt.SemiStmt(expr=expr, span=expr.span)
        return Stmt.ExprStmt(expr=expr, span=expr.span)

    # -----------------------------------------------------------------
    # Expressions -- Entry point
    # -----------------------------------------------------------------

    def _parse_expr(self) -> Expr:
        """
        What: Parse an expression.
        Why:  Entry point to the Pratt precedence parser. Starts at the lowest
              precedence.
        """
        return self._parse_expr_prec(PREC_ASSIGN)

    def _parse_expr_prec(self, min_prec: int) -> Expr:
        """
        What: Pratt-style precedence climbing parser.
        Why:  Handles binary operators at the correct precedence. Left-recursive
              operators consume the right-hand side at min_prec+1; right-recursive
              (assignments) consume at min_prec.
        """
        left = self._parse_unary()

        while True:
            tag = self._current_tag()

            # What: Postfix operators (call, method call, field, index, ?, .await).
            # Why:  Pass 2.24q28 -- block-like expressions are not callable.
            if (tag == "LParen" and min_prec <= PREC_CALL
                    and left.tag not in _BLOCK_LIKE_TAGS):
                left = self._parse_call_expr(left)
                continue
            if tag == "LBracket" and min_prec <= PREC_CALL:
                left = self._parse_index_expr(left)
                continue
            if tag == "Dot" and min_prec <= PREC_CALL:
                left = self._parse_dot_expr(left)
                continue
            if tag == "Question" and min_prec <= PREC_CALL:
                span_tok = self._advance()
                left = Expr.TryExpr(left,
                    span=self._merge_spans(left.span, span_tok.span))
                continue

            if tag == "Bang" and min_prec <= PREC_CALL:
                next_tag = self._peek_at(1).kind.tag
                if next_tag in ("LParen", "LBracket", "LBrace"):
                    left = self._parse_macro_call(left)
                    continue

            # What: `as` type cast.
            if tag == "As" and min_prec <= PREC_AS:
                self._advance()
                ty = self._parse_type()
                left = Expr.AsExpr(left, ty,
                    span=self._merge_spans(left.span, self._current_span()))
                continue

            # What: Binary and assignment operators.
            info = _token_to_binop_and_prec(tag)
            if info is None:
                break

            op_tag, prec, right_assoc = info
            if prec < min_prec:
                break

            op_tok = self._advance()

            # What: Range operators can have no right-hand side (e.g., `x..`).
            if op_tag in ("Range", "RangeInclusive"):
                # What: Check if there's a right operand.
                if (self._at_eof()
                    or self._current_tag() in ("Semicolon", "Comma", "RParen",
                                                "RBracket", "RBrace")):
                    inclusive = op_tag == "RangeInclusive"
                    left = Expr.RangeExpr(lo=left, hi=None,
                        inclusive=inclusive,
                        span=self._merge_spans(left.span, op_tok.span))
                    continue
                right = self._parse_expr_prec(prec + 1)
                inclusive = op_tag == "RangeInclusive"
                left = Expr.RangeExpr(lo=left, hi=right,
                    inclusive=inclusive,
                    span=self._merge_spans(left.span, right.span))
                continue

            # What: Assignment operators.
            if op_tag == "Assign":
                right = self._parse_expr_prec(prec)  # right-assoc
                left = Expr.AssignExpr(lhs=left, rhs=right,
                    span=self._merge_spans(left.span, right.span))
                continue

            if op_tag.endswith("Assign") and op_tag != "Assign":
                right = self._parse_expr_prec(prec)  # right-assoc
                # What: Map compound assign tag to base BinOp tag.
                base_op_tag = op_tag.replace("Assign", "")
                if base_op_tag == "Add": op = BinOp.Add(op_tok.span)
                elif base_op_tag == "Sub": op = BinOp.Sub(op_tok.span)
                elif base_op_tag == "Mul": op = BinOp.Mul(op_tok.span)
                elif base_op_tag == "Div": op = BinOp.Div(op_tok.span)
                elif base_op_tag == "Rem": op = BinOp.Rem(op_tok.span)
                elif base_op_tag == "BitAnd": op = BinOp.BitAnd(op_tok.span)
                elif base_op_tag == "BitOr": op = BinOp.BitOr(op_tok.span)
                elif base_op_tag == "BitXor": op = BinOp.BitXor(op_tok.span)
                elif base_op_tag == "Shl": op = BinOp.Shl(op_tok.span)
                elif base_op_tag == "Shr": op = BinOp.Shr(op_tok.span)
                else: op = BinOp(base_op_tag, op_tok.span)
                left = Expr.AssignOpExpr(op=op, lhs=left, rhs=right,
                    span=self._merge_spans(left.span, right.span))
                continue

            # What: Standard binary operator.
            next_prec = prec + 1 if not right_assoc else prec
            right = self._parse_expr_prec(next_prec)

            # What: Construct the BinOp.
            op = BinOp(op_tag, op_tok.span)
            left = Expr.Binary(op=op, lhs=left, rhs=right,
                span=self._merge_spans(left.span, right.span))

        return left

    # -----------------------------------------------------------------
    # Expressions -- Unary
    # -----------------------------------------------------------------

    def _parse_unary(self) -> Expr:
        """
        What: Parse unary prefix expressions.
        Why:  Handles &, &mut, *, -, !, return, break, continue as prefix ops.
        """
        tag = self._current_tag()
        start_span = self._current_span()

        if tag == "Minus":
            self._advance()
            expr = self._parse_unary()
            return Expr.Unary(op=UnaryOp.Neg(start_span), expr=expr,
                span=self._merge_spans(start_span, expr.span))

        if tag == "Bang":
            self._advance()
            expr = self._parse_unary()
            return Expr.Unary(op=UnaryOp.Not(start_span), expr=expr,
                span=self._merge_spans(start_span, expr.span))

        if tag == "Star":
            self._advance()
            expr = self._parse_unary()
            return Expr.Unary(op=UnaryOp.Deref(start_span), expr=expr,
                span=self._merge_spans(start_span, expr.span))

        if tag == "Amp":
            self._advance()
            if self._eat("Mut"):
                expr = self._parse_unary()
                return Expr.RefExpr(expr=expr, is_mut=True,
                    span=self._merge_spans(start_span, expr.span))
            expr = self._parse_unary()
            return Expr.RefExpr(expr=expr, is_mut=False,
                span=self._merge_spans(start_span, expr.span))

        if tag == "Return":
            self._advance()
            expr = None
            if (not self._at_eof()
                and self._current_tag() not in ("Semicolon", "Comma",
                                                 "RParen", "RBrace", "RBracket")):
                expr = self._parse_expr()
            return Expr.ReturnExpr(expr=expr,
                span=self._merge_spans(start_span, self._current_span()))

        if tag == "Break":
            self._advance()
            label = None
            if self._check("Lifetime"):
                label = self._advance().kind.value
            expr = None
            if (not self._at_eof()
                and self._current_tag() not in ("Semicolon", "Comma",
                                                 "RParen", "RBrace", "RBracket")):
                expr = self._parse_expr()
            return Expr.BreakExpr(expr=expr, label=label,
                span=self._merge_spans(start_span, self._current_span()))

        if tag == "Continue":
            self._advance()
            label = None
            if self._check("Lifetime"):
                label = self._advance().kind.value
            return Expr.ContinueExpr(label=label,
                span=self._merge_spans(start_span, self._current_span()))

        # What: Range prefix (e.g., `..expr`, `..=expr`, `..`).
        if tag in ("DotDot", "DotDotEq"):
            inclusive = tag == "DotDotEq"
            self._advance()
            hi = None
            if (not self._at_eof()
                and self._current_tag() not in ("Semicolon", "Comma",
                                                 "RParen", "RBracket", "RBrace")):
                hi = self._parse_expr_prec(PREC_RANGE + 1)
            return Expr.RangeExpr(lo=None, hi=hi, inclusive=inclusive,
                span=self._merge_spans(start_span, self._current_span()))

        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        """
        What: Parse a primary expression followed by zero or more postfix operators.
        Why:  Pass 2.15 fix -- postfix operators (`.method()`, `()`, `[]`, `?`) bind
              tighter than prefix operators (`!`, `-`, `*`, `&`). Previously, prefix
              operators consumed only the primary atom, so `!self.is_at_end()` parsed
              as `(!self).is_at_end()` instead of `!(self.is_at_end())`. This helper
              ensures postfix operators are consumed before returning to the prefix
              parser.
        """
        left = self._parse_primary()

        while True:
            tag = self._current_tag()

            # What: Function call -- f(args).
            # Why:  Only parse as call if left is NOT a block-like expression.
            #       Block-like expressions cannot be callees in Rust.
            if tag == "LParen" and left.tag not in _BLOCK_LIKE_TAGS:
                left = self._parse_call_expr(left)
                continue
            # What: Index -- expr[index].
            if tag == "LBracket":
                left = self._parse_index_expr(left)
                continue
            # What: Dot (method call or field access) -- expr.method(args) / expr.field.
            if tag == "Dot":
                left = self._parse_dot_expr(left)
                continue
            # What: Try operator -- expr?.
            if tag == "Question":
                span_tok = self._advance()
                left = Expr.TryExpr(left,
                    span=self._merge_spans(left.span, span_tok.span))
                continue
            # What: Macro invocation -- ident!(args).
            if tag == "Bang":
                next_tag = self._peek_at(1).kind.tag
                if next_tag in ("LParen", "LBracket", "LBrace"):
                    left = self._parse_macro_call(left)
                    continue

            break

        return left

    # -----------------------------------------------------------------
    # Expressions -- Primary
    # -----------------------------------------------------------------

    def _parse_primary(self) -> Expr:
        """
        What: Parse primary expressions (atoms).
        Why:  Literals, paths, parenthesized, blocks, control flow, closures.
        """
        tag = self._current_tag()
        start_span = self._current_span()

        # What: Integer literal.
        if tag == "IntLit":
            tok = self._advance()
            return Expr.Lit(LitKind.Int(tok.kind.value, tok.kind.suffix), span=tok.span)

        # What: Float literal.
        if tag == "FloatLit":
            tok = self._advance()
            return Expr.Lit(LitKind.Float(tok.kind.value), span=tok.span)

        # What: String literal.
        if tag == "StringLit":
            tok = self._advance()
            return Expr.Lit(LitKind.String_(tok.kind.value), span=tok.span)

        # What: Raw string literal.
        if tag == "RawStringLit":
            tok = self._advance()
            return Expr.Lit(LitKind.RawString(tok.kind.value), span=tok.span)

        # What: Char literal.
        if tag == "CharLit":
            tok = self._advance()
            return Expr.Lit(LitKind.Char(tok.kind.value), span=tok.span)

        # What: Byte literal.
        if tag == "ByteLit":
            tok = self._advance()
            return Expr.Lit(LitKind.Byte(tok.kind.value), span=tok.span)

        # What: Byte string literal.
        if tag == "ByteStringLit":
            tok = self._advance()
            return Expr.Lit(LitKind.ByteString(tok.kind.value), span=tok.span)

        # What: Bool literals.
        if tag == "True":
            tok = self._advance()
            return Expr.Lit(LitKind.Bool(True), span=tok.span)
        if tag == "False":
            tok = self._advance()
            return Expr.Lit(LitKind.Bool(False), span=tok.span)

        # What: Block expression.
        if tag == "LBrace":
            return self._parse_block_expr()

        # What: Parenthesized expression or tuple.
        if tag == "LParen":
            return self._parse_paren_or_tuple()

        # What: Array expression.
        if tag == "LBracket":
            return self._parse_array_expr()

        # What: If expression.
        if tag == "If":
            return self._parse_if_expr()

        # What: While expression.
        if tag == "While":
            return self._parse_while_expr()

        # What: For expression.
        if tag == "For":
            return self._parse_for_expr()

        # What: Loop expression.
        if tag == "Loop":
            return self._parse_loop_expr()

        # What: Match expression.
        if tag == "Match":
            return self._parse_match_expr()

        # What: Closure expression.
        if tag == "Pipe" or tag == "PipePipe":
            return self._parse_closure_expr(is_move=False, is_async=False,
                                             start_span=start_span)

        # What: Move closure.
        if tag == "Move":
            self._advance()
            return self._parse_closure_expr(is_move=True, is_async=False,
                                             start_span=start_span)

        # What: Async block or async closure.
        if tag == "Async":
            self._advance()
            if self._check("LBrace"):
                body = self._parse_block_expr()
                return Expr.AsyncBlockExpr(body=body, is_move=False,
                    span=self._merge_spans(start_span, body.span))
            elif self._check("Move"):
                self._advance()
                if self._check("LBrace"):
                    body = self._parse_block_expr()
                    return Expr.AsyncBlockExpr(body=body, is_move=True,
                        span=self._merge_spans(start_span, body.span))
                else:
                    return self._parse_closure_expr(is_move=True, is_async=True,
                                                     start_span=start_span)
            elif self._check("Pipe") or self._check("PipePipe"):
                return self._parse_closure_expr(is_move=False, is_async=True,
                                                 start_span=start_span)
            else:
                # What: Bare `async` treated as identifier.
                path = Path(segments=[PathSegment(ident="async",
                            span=start_span)], span=start_span)
                return Expr.PathExpr(path, span=start_span)

        # What: Unsafe block expression (`unsafe { ... }`).
        # Why:  `unsafe` is lexed as Ident (not a keyword token). When followed
        #       by `{`, it forms an unsafe block expression. Must be checked
        #       before generic path/struct-literal dispatch. We parse the body
        #       as a regular block and return it directly -- the `unsafe` qualifier
        #       is semantically meaningful but structurally identical to a block.
        if tag == "Ident" and self._current().kind.value == "unsafe":
            if self._peek_at(1).kind.tag == "LBrace":
                self._advance()  # consume 'unsafe'
                return self._parse_block_expr()

        # What: Path expression (identifier, Self, self, super, crate, ::).
        if tag in ("Ident", "Self_", "SelfType", "Super", "Crate", "DoubleColon"):
            return self._parse_path_or_struct_expr()

        # What: Underscore (placeholder).
        if tag == "Underscore":
            tok = self._advance()
            path = Path(segments=[PathSegment(ident="_", span=tok.span)],
                        span=tok.span)
            return Expr.PathExpr(path, span=tok.span)

        # What: Ellipsis placeholder (`...`) as unimplemented stub body.
        # Why:  Used in stdlib .ub files to denote method bodies that are not
        #       shown. Semantically equivalent to `unimplemented!()`. Represented
        #       as a synthetic path expression to avoid blocking further parsing.
        if tag == "DotDotDot":
            tok = self._advance()
            path = Path(segments=[PathSegment(ident="...", span=tok.span)],
                        span=tok.span)
            return Expr.PathExpr(path, span=tok.span)

        raise self._error(
            ParseErrorKind.ExpectedExpression(tag),
            "expression",
        )

    def _parse_path_or_struct_expr(self) -> Expr:
        """
        What: Parse a path expression, possibly followed by struct literal braces.
        Why:  `Foo { x: 1, y: 2 }` is a struct literal; `Foo::bar` is a path.
              The lookahead to distinguish them checks for `{ ident :` after the path.
        """
        path = self._parse_path()
        start_span = path.span or self._current_span()

        # What: Check for struct literal.
        if (self._check("LBrace") and not self._no_struct_literal
                and self._is_struct_literal_start()):
            return self._parse_struct_literal(path, start_span)

        return Expr.PathExpr(path, span=start_span)

    def _is_struct_literal_start(self) -> bool:
        """
        What: Lookahead to determine if `{` starts a struct literal.
        Why:  `{ ident : ...}` is a struct literal; `{ stmt; ... }` is a block.
              We look for `{ IDENT :` or `{ .. }` or `{ }` patterns.
        """
        # What: Save position for lookahead.
        if self._pos + 1 >= len(self._tokens):
            return False
        next_tag = self._peek_at(1).kind.tag
        if next_tag == "RBrace":
            return True
        if next_tag == "DotDot":
            return True
        if next_tag == "Ident" and self._pos + 2 < len(self._tokens):
            after_ident = self._peek_at(2).kind.tag
            # What: `{ ident : ...}` is explicit field, `{ ident , ...}` and
            #       `{ ident }` are shorthand field init.
            if after_ident in ("Colon", "Comma", "RBrace"):
                return True
        return False

    def _parse_struct_literal(self, path: Path, start_span: Span) -> Expr:
        """What: Parse a struct literal expression `Path { field: expr, .. }`."""
        self._expect("LBrace", "struct literal")
        fields: List[Tuple[str, Expr]] = []
        base: Optional[Expr] = None

        while not self._check("RBrace") and not self._at_eof():
            if self._check("DotDot"):
                # What: Base expression (.. expr).
                self._advance()
                base = self._parse_expr()
                break

            name = self._expect_ident("struct field name")
            if self._eat("Colon"):
                value = self._parse_expr()
            else:
                # What: Shorthand field init (name without value = name).
                value = Expr.PathExpr(
                    Path(segments=[PathSegment(ident=name)],
                         span=self._current_span()),
                    span=self._current_span())
            fields.append((name, value))

            if self._eat("Comma") is None:
                break

        self._expect("RBrace", "struct literal")
        end_span = self._current_span()
        return Expr.StructExpr(path=path, fields=fields, base=base,
            span=self._merge_spans(start_span, end_span))

    def _parse_call_expr(self, func: Expr) -> Expr:
        """What: Parse a function call expression `func(args...)`."""
        self._expect("LParen", "function call")
        args: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            args.append(self._parse_expr())
            if self._eat("Comma") is None:
                break
        self._expect("RParen", "function call")
        return Expr.Call(func=func, args=args,
            span=self._merge_spans(func.span, self._current_span()))

    def _parse_index_expr(self, expr: Expr) -> Expr:
        """What: Parse an index expression `expr[index]`."""
        self._expect("LBracket", "index")
        index = self._parse_expr()
        self._expect("RBracket", "index")
        return Expr.Index(expr=expr, index=index,
            span=self._merge_spans(expr.span, self._current_span()))

    def _parse_macro_call(self, macro_path: Expr) -> Expr:
        """What: Parse a macro call `path!(args)` / `path![args]` / `path!{args}`."""
        self._advance()  # consume '!'
        start_span = macro_path.span
        tag = self._current_tag()
        if tag == "LParen":
            open_tag, close_tag = "LParen", "RParen"
        elif tag == "LBracket":
            open_tag, close_tag = "LBracket", "RBracket"
        else:
            open_tag, close_tag = "LBrace", "RBrace"
        self._advance()  # consume opening delimiter
        args: List[Expr] = []
        if self._macro_simple_name(macro_path) == "vec":
            if self._check(close_tag):
                pass  # vec![] empty form
            else:
                first = self._parse_expr()
                if self._eat("Semicolon") is not None:
                    n = self._parse_expr()
                    self._expect(close_tag, "vec repeat")
                    span = self._merge_spans(macro_path.span, self._current_span())
                    return Expr.Call(func=macro_path,
                                     args=[Expr.RepeatExpr(elem=first, count=n)],
                                     span=span)
                args.append(first)
                while not self._check(close_tag) and not self._at_eof():
                    self._expect("Comma", "vec comma")
                    if self._check(close_tag):  # trailing comma
                        break
                    args.append(self._parse_expr())
            self._expect(close_tag, "macro call")
            span = self._merge_spans(macro_path.span, self._current_span())
            desugared = self._desugar_assert_macro(macro_path, args, span)
            if desugared is not None:
                return desugared
            desugared = self._desugar_panic_macro(macro_path, args, span)
            if desugared is not None:
                return desugared
            return Expr.Call(func=macro_path, args=args, span=span)
        while not self._check(close_tag) and not self._at_eof():
            args.append(self._parse_expr())
            if self._eat("Comma") is None:
                break
        self._expect(close_tag, "macro call")
        span = self._merge_spans(start_span, self._current_span())
        desugared = self._desugar_assert_macro(macro_path, args, span)
        if desugared is not None:
            return desugared
        desugared = self._desugar_panic_macro(macro_path, args, span)
        if desugared is not None:
            return desugared
        return Expr.Call(func=macro_path, args=args, span=span)

    def _macro_simple_name(self, macro_path: Expr):
        """What: The single-segment ident of a macro path, else None."""
        if macro_path is None or macro_path.tag != "Path":
            return None
        segs = macro_path.data.segments
        if len(segs) != 1:
            return None
        return segs[0].ident

    def _desugar_assert_macro(self, macro_path: Expr, args: List[Expr], span):
        """
        What: Desugar `assert!(cond)` / `assert!(cond, "msg")` /
              `assert!(cond, "fmt {}", a)` -- and the sigil twin
              `(mac assert cond ...)` -- into
                  if !cond { eprintln!("assertion failed: <msg>", args..);
                             __panic_assert(); }
              Returns None for every macro that is not `assert`.
        Why:  `assert` was lowered by NEITHER mirror: it survived as a plain
              Call("assert") and crate_to_elf.ub's is_selfhost_noop_allowed bound
              it to __ubeloer_loud_sink_noop (xor eax,eax; ret). Every assert in
              the tree -- including the six x86 ModRM/SIB bit-width guards and the
              two ELF writer layout guards -- was DECORATION. Desugaring at the
              single point both surface forms converge on makes the check real for
              canon and stage2 alike, and routes the message through the EXISTING
              eprintln/fmt_render machinery rather than adding a second formatter.
              The failure path is __panic_assert (stderr line + exit_group(101)),
              a sibling of __panic_oob emitted by crate_to_elf.ub.
        """
        if self._macro_simple_name(macro_path) != "assert":
            return None
        if not args:
            raise self._error(ParseErrorKind.ExpectedExpression("assert!()"),
                              "assert macro requires a condition")
        cond = args[0]
        rest = args[1:]
        if rest:
            head = rest[0]
            # Why: a non-literal first message arg is a malformed assert. REFUSE
            #      loudly -- silently dropping it would recreate the exact silence
            #      this desugar exists to remove.
            if head.tag != "Lit" or head.data.tag not in ("String", "RawString"):
                raise self._error(
                    ParseErrorKind.ExpectedExpression("assert message"),
                    "assert macro message must be a string literal")
            msg = "assertion failed: " + head.data.value
            fmt_args = rest[1:]
        else:
            msg = "assertion failed"
            fmt_args = []
        eprint_args = [Expr.Lit(LitKind.String_(msg), span=span)] + list(fmt_args)
        eprint_call = Expr.Call(
            func=Expr.PathExpr(
                Path(segments=[PathSegment(ident="eprintln", span=span)], span=span),
                span=span),
            args=eprint_args, span=span)
        abort_call = Expr.Call(
            func=Expr.PathExpr(
                Path(segments=[PathSegment(ident="__panic_assert", span=span)],
                     span=span),
                span=span),
            args=[], span=span)
        body = Expr.Block(
            stmts=[Stmt.SemiStmt(eprint_call, span=span),
                   Stmt.SemiStmt(abort_call, span=span)],
            expr=None, span=span)
        not_cond = Expr.Unary(op=UnaryOp.Not(span), expr=cond, span=span)
        return Expr.IfExpr(cond=not_cond, then_block=body, else_block=None,
                           span=span)

    def _desugar_panic_macro(self, macro_path: Expr, args: List[Expr], span):
        """
        What: Desugar `panic!()` / `panic!("msg")` / `panic!("fmt {}", a)` -- and
              the sigil twin `(mac panic "msg")` -- into
                  { eprintln!("msg", args..); __panic_abort(); }
              Returns None for every macro that is not `panic`.
        Why:  Same root cause as assert, one line away on the same allowlist:
              `panic` was lowered by NEITHER mirror, survived as a plain
              Call("panic"), and crate_to_elf.ub's is_selfhost_noop_allowed bound
              it to __ubeloer_loud_sink_noop (xor eax,eax; ret). All 11 `mac panic`
              sites were DECORATION. Desugaring at the single convergence point
              makes it real for canon and stage2 alike and reuses the existing
              eprintln/fmt_render machinery rather than adding a second formatter.
              The abort is __panic_abort (stderr line + exit_group(101)), a sibling
              of __panic_oob/__panic_assert emitted by crate_to_elf.ub.
        Note: panic DIVERGES and every in-tree site sits in VALUE position (the `_`
              arm of a match whose siblings yield usize/&PhysReg/(&PhysReg,i64)/
              &str). Hence a TAIL-LESS block rather than assert's Expr.IfExpr: the
              last statement never returns, so no value of the arm type is ever
              needed. A fabricated poison tail was rejected -- the parser does not
              know the arm's expected type, and a real value there could silently
              start being returned if the call ever stopped diverging.
        """
        if self._macro_simple_name(macro_path) != "panic":
            return None
        if args:
            head = args[0]
            # Why: a non-literal message is a malformed panic. REFUSE loudly --
            #      silently dropping it would recreate the exact silence this
            #      desugar exists to remove.
            if head.tag != "Lit" or head.data.tag not in ("String", "RawString"):
                raise self._error(
                    ParseErrorKind.ExpectedExpression("panic message"),
                    "panic macro message must be a string literal")
            msg = head.data.value
            fmt_args = args[1:]
        else:
            msg = "explicit panic"
            fmt_args = []
        eprint_args = [Expr.Lit(LitKind.String_(msg), span=span)] + list(fmt_args)
        eprint_call = Expr.Call(
            func=Expr.PathExpr(
                Path(segments=[PathSegment(ident="eprintln", span=span)], span=span),
                span=span),
            args=eprint_args, span=span)
        abort_call = Expr.Call(
            func=Expr.PathExpr(
                Path(segments=[PathSegment(ident="__panic_abort", span=span)],
                     span=span),
                span=span),
            args=[], span=span)
        return Expr.Block(
            stmts=[Stmt.SemiStmt(eprint_call, span=span),
                   Stmt.SemiStmt(abort_call, span=span)],
            expr=None, span=span)

    def _parse_dot_expr(self, left: Expr) -> Expr:
        """
        What: Parse dot expressions (field access, method call, .await, tuple index).
        Why:  `.ident(args)` is a method call; `.ident` is field access;
              `.await` is await; `.0` is tuple index.
        """
        self._advance()  # consume '.'

        # What: .await
        if self._check("Await"):
            tok = self._advance()
            return Expr.AwaitExpr(left,
                span=self._merge_spans(left.span, tok.span))

        # What: Tuple index (e.g., `.0`, `.1`).
        if self._current_tag() == "IntLit":
            tok = self._advance()
            name = str(tok.kind.value)
            return Expr.FieldAccess(expr=left, name=name,
                span=self._merge_spans(left.span, tok.span))

        # What: Method call or field access.
        name = self._expect_ident("field or method name")

        if self._check("LParen"):
            # What: Method call.
            self._advance()
            args: List[Expr] = []
            while not self._check("RParen") and not self._at_eof():
                args.append(self._parse_expr())
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "method call")
            return Expr.MethodCall(receiver=left, method=name, args=args,
                span=self._merge_spans(left.span, self._current_span()))

        # What: Turbofish method call `obj.method::<T>(args)`.
        if self._check("DoubleColon") and self._peek_at(1).kind.tag == "Lt":
            self._advance()  # consume '::'
            # What: Skip generic args for now (just consume the `<...>`).
            self._advance()  # consume '<'
            depth = 1
            while depth > 0 and not self._at_eof():
                if self._current_tag() == "Lt":
                    depth += 1
                elif self._current_tag() == "Gt":
                    depth -= 1
                elif self._current_tag() == "Shr":
                    # What: `>>` (Shr) represents two closing `>` due to maximal-munch.
                    # Why:  Nested generics like `Vec<&str>>` lex the trailing `>>`
                    #       as one Shr token. Decrement depth by 2 so both closing
                    #       angle brackets are accounted for (canonical rustc fix).
                    depth -= 2
                self._advance()
            if self._check("LParen"):
                self._advance()
                args: List[Expr] = []
                while not self._check("RParen") and not self._at_eof():
                    args.append(self._parse_expr())
                    if self._eat("Comma") is None:
                        break
                self._expect("RParen", "method call")
                return Expr.MethodCall(receiver=left, method=name, args=args,
                    span=self._merge_spans(left.span, self._current_span()))

        return Expr.FieldAccess(expr=left, name=name,
            span=self._merge_spans(left.span, self._current_span()))

    def _parse_block_expr(self) -> Expr:
        """
        What: Parse a block expression `{ stmts... expr? }`.
        Why:  Block is the last statement's value, or unit if the block ends with `;`.
        """
        start_span = self._current_span()
        self._expect("LBrace", "block")
        stmts: List[Stmt] = []
        tail_expr: Optional[Expr] = None

        while not self._check("RBrace") and not self._at_eof():
            tag = self._current_tag()

            # What: Let statement always needs semicolon.
            if tag == "Let":
                stmts.append(self._parse_let())
                continue

            # What: Nested item.
            if tag in _ITEM_KEYWORDS:
                if tag == "Async" and self._peek_at(1).kind.tag != "Fn":
                    pass
                else:
                    item = self._parse_item()
                    stmts.append(Stmt.ItemStmt(item, span=item.span if item else None))
                    continue

            # What: R212b (round-6 class B) -- Rust ExprWithBlock statement rule
            #       (mirrors parser.ub's block-starter arm). A block-like expr
            #       (if/match/loop/while/for/`{`) in STATEMENT position is
            #       self-terminating: parse it DIRECTLY (no precedence climb) so a
            #       following `* / - & ( [ .` starts a NEW statement instead of binding
            #       as an infix/postfix continuation. The old `expr.tag in (...)` guard
            #       below ran TOO LATE -- _parse_expr() had already climbed into the
            #       operator (e.g. `match x {..}\n*sp = p+1` -> Binary(Mul, Match, sp),
            #       the deref-store swallowed).
            if tag in ("If", "Match", "Loop", "While", "For", "LBrace"):
                expr = self._parse_block_stmt_expr()
                if self._eat("Semicolon"):
                    stmts.append(Stmt.SemiStmt(expr=expr, span=expr.span))
                elif self._check("RBrace"):
                    # What: Tail expression (block value).
                    tail_expr = expr
                else:
                    # What: Complete block-statement; a fresh statement starts next.
                    stmts.append(Stmt.ExprStmt(expr=expr, span=expr.span))
                continue

            # What: Expression -- could be tail or statement.
            expr = self._parse_expr()

            if self._eat("Semicolon"):
                stmts.append(Stmt.SemiStmt(expr=expr, span=expr.span))
            elif self._check("RBrace"):
                # What: Tail expression (no semicolon before closing brace).
                tail_expr = expr
            else:
                # What: Expression in block-position (if, match, loop, block).
                # These don't need semicolons.
                if expr.tag in ("If", "Match", "Loop", "While", "For",
                                "Block", "AsyncBlock"):
                    stmts.append(Stmt.ExprStmt(expr=expr, span=expr.span))
                else:
                    # What: Missing semicolon -- treat as semi statement.
                    stmts.append(Stmt.SemiStmt(expr=expr, span=expr.span))

        self._expect("RBrace", "block")
        end_span = self._current_span()
        return Expr.Block(stmts=stmts, expr=tail_expr,
            span=self._merge_spans(start_span, end_span))

    def _parse_block_stmt_expr(self) -> Expr:
        """
        What: Parse a block-like expression (if/match/loop/while/for/`{`) DIRECTLY
              for STATEMENT position, WITHOUT the precedence climber, so it
              self-terminates (Rust's ExprWithBlock rule; see the block-starter
              branch in _parse_block_expr). Mirrors parser.ub::parse_block_stmt_expr.
        Why:  Callers invoke this only when the current token is one of those six
              starters; the fall-through keeps it total.
        """
        tag = self._current_tag()
        if tag == "If":
            return self._parse_if_expr()
        if tag == "Match":
            return self._parse_match_expr()
        if tag == "Loop":
            return self._parse_loop_expr()
        if tag == "While":
            return self._parse_while_expr()
        if tag == "For":
            return self._parse_for_expr()
        return self._parse_block_expr()

    def _parse_paren_or_tuple(self) -> Expr:
        """
        What: Parse parenthesized expression `(expr)` or tuple `(a, b, c)`.
        Why:  Empty `()` is unit; `(expr,)` is a 1-tuple; `(expr)` is parens.
        """
        start_span = self._current_span()
        self._expect("LParen", "parenthesized expression")

        if self._check("RParen"):
            # What: Unit tuple.
            self._advance()
            return Expr.TupleExpr([],
                span=self._merge_spans(start_span, self._current_span()))

        first = self._parse_expr()

        if self._eat("Comma"):
            # What: Tuple.
            exprs = [first]
            while not self._check("RParen") and not self._at_eof():
                exprs.append(self._parse_expr())
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "tuple")
            return Expr.TupleExpr(exprs,
                span=self._merge_spans(start_span, self._current_span()))

        self._expect("RParen", "parenthesized expression")
        return Expr.ParenExpr(first,
            span=self._merge_spans(start_span, self._current_span()))

    def _parse_array_expr(self) -> Expr:
        """What: Parse an array expression `[a, b, c]` or `[expr; count]`."""
        start_span = self._current_span()
        self._expect("LBracket", "array")

        if self._check("RBracket"):
            self._advance()
            return Expr.ArrayExpr([],
                span=self._merge_spans(start_span, self._current_span()))

        first = self._parse_expr()

        # What: Check for repeat syntax [expr; count].
        if self._eat("Semicolon"):
            count = self._parse_expr()
            self._expect("RBracket", "array repeat")
            return Expr.RepeatExpr(first, count,
                span=self._merge_spans(start_span, self._current_span()))

        exprs = [first]
        while self._eat("Comma"):
            if self._check("RBracket"):
                break
            exprs.append(self._parse_expr())
        self._expect("RBracket", "array")
        return Expr.ArrayExpr(exprs,
            span=self._merge_spans(start_span, self._current_span()))

    def _parse_expr_no_struct(self) -> Expr:
        old = self._no_struct_literal
        self._no_struct_literal = True
        try:
            return self._parse_expr_prec(PREC_ASSIGN)
        finally:
            self._no_struct_literal = old

    def _parse_if_expr(self) -> Expr:
        """What: Parse an if expression: if [let pat =] cond { block } [else { block }]."""
        start_span = self._current_span()
        self._expect("If", "if expression")
        if self._check("Let"):
            self._advance()
            pat = self._parse_pattern()
            self._expect("Eq", "if let")
            cond = self._parse_expr_no_struct()
            cond = Expr.LetExpr(pat=pat, expr=cond,
                span=self._merge_spans(start_span, cond.span))
        else:
            cond = self._parse_expr_no_struct()
        then_block = self._parse_block_expr()

        else_block: Optional[Expr] = None
        if self._eat("Else"):
            if self._check("If"):
                else_block = self._parse_if_expr()
            else:
                else_block = self._parse_block_expr()

        end_span = self._current_span()
        return Expr.IfExpr(cond=cond, then_block=then_block,
            else_block=else_block,
            span=self._merge_spans(start_span, end_span))

    def _parse_while_expr(self) -> Expr:
        """What: Parse a while expression: while [let pat =] cond { block }."""
        start_span = self._current_span()
        self._expect("While", "while expression")
        if self._check("Let"):
            self._advance()
            pat = self._parse_pattern()
            self._expect("Eq", "while let")
            cond = self._parse_expr_no_struct()
            cond = Expr.LetExpr(pat=pat, expr=cond,
                span=self._merge_spans(start_span, cond.span))
        else:
            cond = self._parse_expr_no_struct()
        body = self._parse_block_expr()
        end_span = self._current_span()
        return Expr.WhileExpr(cond=cond, body=body,
            span=self._merge_spans(start_span, end_span))

    def _parse_for_expr(self) -> Expr:
        """What: Parse a for expression: for pat in expr { block }."""
        start_span = self._current_span()
        self._expect("For", "for expression")
        pat = self._parse_pattern()
        self._expect("In", "for expression")
        iter_expr = self._parse_expr_no_struct()
        body = self._parse_block_expr()
        end_span = self._current_span()
        return Expr.ForExpr(pat=pat, iter_expr=iter_expr, body=body,
            span=self._merge_spans(start_span, end_span))

    def _parse_loop_expr(self) -> Expr:
        """What: Parse a loop expression: loop { block }."""
        start_span = self._current_span()
        self._expect("Loop", "loop expression")
        body = self._parse_block_expr()
        end_span = self._current_span()
        return Expr.LoopExpr(body=body,
            span=self._merge_spans(start_span, end_span))

    def _parse_match_expr(self) -> Expr:
        """What: Parse a match expression: match expr { arms... }."""
        start_span = self._current_span()
        self._expect("Match", "match expression")
        expr = self._parse_expr_no_struct()
        self._expect("LBrace", "match body")

        arms: List[Arm] = []
        while not self._check("RBrace") and not self._at_eof():
            arm = self._parse_match_arm()
            arms.append(arm)

        self._expect("RBrace", "match body")
        end_span = self._current_span()
        return Expr.MatchExpr(expr=expr, arms=arms,
            span=self._merge_spans(start_span, end_span))

    def _parse_match_arm(self) -> Arm:
        """What: Parse a single match arm: pattern [if guard] => expr [,]."""
        start_span = self._current_span()
        pat = self._parse_pattern()

        # What: Or-patterns at the arm level.
        pats = [pat]
        while self._eat("Pipe"):
            pats.append(self._parse_pattern())
        if len(pats) > 1:
            pat = Pattern.OrPat(pats, span=self._merge_spans(
                pats[0].span or start_span,
                pats[-1].span or self._current_span()))

        guard = None
        if self._eat("If"):
            guard = self._parse_expr()

        self._expect("FatArrow", "match arm")
        body = self._parse_expr()
        self._eat("Comma")  # trailing comma is optional

        return Arm(pattern=pat, guard=guard, body=body,
            span=self._merge_spans(start_span, self._current_span()))

    def _parse_closure_expr(self, is_move: bool, is_async: bool,
                             start_span: Span) -> Expr:
        """What: Parse a closure expression `|params| body` or `|| body`."""
        params: List[Param] = []

        if self._eat("PipePipe"):
            # What: Empty parameter list `||`.
            pass
        else:
            self._expect("Pipe", "closure parameters")
            while not self._check("Pipe") and not self._at_eof():
                param_span = self._current_span()
                pat = self._parse_single_pattern()
                ty = None
                if self._eat("Colon"):
                    ty = self._parse_type()
                params.append(Param(pattern=pat, ty=ty, span=param_span))
                if self._eat("Comma") is None:
                    break
            self._expect("Pipe", "closure parameters")

        ret_ty = None
        if self._eat("Arrow"):
            ret_ty = self._parse_type()

        body = self._parse_expr()

        return Expr.ClosureExpr(params=params, ret_ty=ret_ty, body=body,
            is_move=is_move, is_async=is_async,
            span=self._merge_spans(start_span, body.span))

    # -----------------------------------------------------------------
    # Types
    # -----------------------------------------------------------------

    def _parse_type(self) -> Type:
        """
        What: Parse a type expression.
        Why:  Dispatches on the current token to determine the type form.
        """
        tag = self._current_tag()
        start_span = self._current_span()

        # What: Reference type (&T, &mut T, &'a T, &'a mut T).
        if tag == "Amp":
            self._advance()
            lifetime = None
            if self._check("Lifetime"):
                lifetime = self._advance().kind.value
            is_mut = self._eat("Mut") is not None
            ty = self._parse_type()
            return Type.RefType(ty=ty, is_mut=is_mut, lifetime=lifetime,
                span=self._merge_spans(start_span, ty.span or start_span))

        # What: Raw pointer type (*u8, *const T, *mut T).
        # Why:  FFI syscall wrappers and allocator routines use raw buffer pointers.
        #       `*` alone or `*const`/`*mut` followed by the pointee type.
        if tag == "Star":
            self._advance()
            is_mut = False
            if self._eat("Mut") is not None:
                is_mut = True
            elif self._eat("Const") is not None:
                is_mut = False
            # What: No qualifier means immutable raw pointer (same as *const).
            ty = self._parse_type()
            return Type.RawPtrType(ty=ty, is_mut=is_mut,
                span=self._merge_spans(start_span, ty.span or start_span))

        # What: Tuple type `(A, B, C)` or unit `()`.
        if tag == "LParen":
            self._advance()
            if self._check("RParen"):
                self._advance()
                return Type.TupleType([],
                    span=self._merge_spans(start_span, self._current_span()))
            first = self._parse_type()
            if self._eat("Comma"):
                types = [first]
                while not self._check("RParen") and not self._at_eof():
                    types.append(self._parse_type())
                    if self._eat("Comma") is None:
                        break
                self._expect("RParen", "tuple type")
                return Type.TupleType(types,
                    span=self._merge_spans(start_span, self._current_span()))
            self._expect("RParen", "parenthesized type")
            # What: Single-element parens is just the inner type.
            return first

        # What: Array or slice type `[T]` or `[T; N]`.
        if tag == "LBracket":
            self._advance()
            ty = self._parse_type()
            if self._eat("Semicolon"):
                size = self._parse_expr()
                self._expect("RBracket", "array type")
                return Type.ArrayType(ty=ty, size=size,
                    span=self._merge_spans(start_span, self._current_span()))
            self._expect("RBracket", "slice type")
            return Type.SliceType(ty=ty,
                span=self._merge_spans(start_span, self._current_span()))

        # What: Function pointer type `fn(A, B) -> C`.
        if tag == "Fn":
            self._advance()
            self._expect("LParen", "fn type parameters")
            param_types: List[Type] = []
            while not self._check("RParen") and not self._at_eof():
                param_types.append(self._parse_type())
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "fn type parameters")
            ret = None
            if self._eat("Arrow"):
                ret = self._parse_type()
            return Type.FnType(params=param_types, ret=ret,
                span=self._merge_spans(start_span, self._current_span()))

        # What: dyn Trait type.
        if tag == "Dyn":
            self._advance()
            path = self._parse_path()
            return Type.TraitObjType(path=path,
                span=self._merge_spans(start_span, path.span or start_span))

        # What: impl Trait type (return-position opaque type).
        # Why:  `impl Iterator<Item = T>` denotes an existential type satisfying
        #       the given trait bounds. Parsed identically to dyn Trait but tagged
        #       differently for codegen (static dispatch, monomorphized).
        if tag == "Impl":
            self._advance()
            path = self._parse_path()
            return Type.ImplTraitType(path=path,
                span=self._merge_spans(start_span, path.span or start_span))

        # What: Never type `!`.
        if tag == "Bang":
            self._advance()
            return Type.NeverType(
                span=self._merge_spans(start_span, self._current_span()))

        # What: Infer type `_`.
        if tag == "Underscore":
            self._advance()
            return Type.InferType(
                span=self._merge_spans(start_span, self._current_span()))

        # What: Named type (path with optional generic arguments).
        if tag in ("Ident", "Self_", "SelfType", "Super", "Crate", "DoubleColon"):
            path = self._parse_path()
            return Type.PathType(path=path,
                span=self._merge_spans(start_span, path.span or start_span))

        raise self._error(
            ParseErrorKind.ExpectedType(tag),
            "type",
        )

    # -----------------------------------------------------------------
    # Paths
    # -----------------------------------------------------------------

    def _parse_path(self) -> Path:
        """
        What: Parse a path (e.g., `std::collections::HashMap<K, V>`).
        Why:  Handles leading `::`, segments separated by `::`, and optional
              generic arguments on the last segment (or turbofish `::< >`).
        """
        start_span = self._current_span()
        segments: List[PathSegment] = []
        is_global = False

        if self._eat("DoubleColon"):
            is_global = True

        # What: Parse first segment.
        seg = self._parse_path_segment()
        segments.append(seg)

        # What: Parse remaining segments separated by `::`.
        while self._check("DoubleColon"):
            # What: Lookahead to avoid consuming `::` that starts a turbofish
            #       followed by non-path content.
            if self._peek_at(1).kind.tag in ("Lt",):
                # What: Could be turbofish generics on last segment.
                self._advance()  # consume '::'
                if self._check("Lt"):
                    generic_args = self._try_parse_generic_args()
                    if generic_args is not None:
                        segments[-1].generic_args = generic_args
                    # What: If generic args failed, we already consumed `::`.
                    #       Check if there's another segment.
                    if self._check("DoubleColon"):
                        continue
                    break
                seg = self._parse_path_segment()
                segments.append(seg)
                continue

            if self._peek_at(1).kind.tag in ("Ident", "Self_", "SelfType",
                                              "Super", "Crate"):
                self._advance()  # consume '::'
                seg = self._parse_path_segment()
                segments.append(seg)
            else:
                break

        # What: Check for generic arguments on last segment (non-turbofish).
        if self._check("Lt") and not is_global and len(segments) > 0:
            generic_args = self._try_parse_generic_args()
            if generic_args is not None:
                segments[-1].generic_args = generic_args

        end_span = self._current_span()
        return Path(segments=segments, is_global=is_global,
            span=self._merge_spans(start_span, end_span))

    def _parse_path_segment(self) -> PathSegment:
        """What: Parse a single path segment (identifier or keyword)."""
        span = self._current_span()
        tag = self._current_tag()

        if tag == "Ident":
            name = self._advance().kind.value
            return PathSegment(ident=name, span=span)
        elif tag == "Self_":
            self._advance()
            return PathSegment(ident="self", span=span)
        elif tag == "SelfType":
            self._advance()
            return PathSegment(ident="Self", span=span)
        elif tag == "Super":
            self._advance()
            return PathSegment(ident="super", span=span)
        elif tag == "Crate":
            self._advance()
            return PathSegment(ident="crate", span=span)
        else:
            raise self._error(
                ParseErrorKind.ExpectedIdent(tag),
                "path segment",
            )

    def _try_parse_generic_args(self) -> Optional[List[Type]]:
        """
        What: Try to parse generic arguments `<T, U, V>`.
        Why:  Ambiguity with comparison operators means we need to speculatively
              parse and backtrack on failure. `>>` (Shr) is treated as two `>`:
              innermost call returns WITHOUT advancing past Shr; outermost advances.
        """
        if not self._check("Lt"):
            return None

        saved_pos = self._pos
        saved_no_struct = self._no_struct_literal
        self._no_struct_literal = True
        self._generic_depth += 1
        self._advance()  # consume '<'

        args: List[Type] = []

        def _restore():
            self._generic_depth -= 1
            self._no_struct_literal = saved_no_struct

        try:
            while not self._at_eof():
                if self._check("Gt"):
                    self._advance()
                    _restore()
                    return args
                if self._check("Shr"):
                    if self._generic_depth <= 1:
                        self._advance()
                    _restore()
                    return args
                if self._check("Ge"):
                    # E50 fix: the context-free lexer fuses a generic-close `>` with a
                    #   following `=` into `Ge` (`>=`), so `let v: Vec<i32>=..` lexes
                    #   `Vec < i32 Ge`. Split it: close this level, replace the current
                    #   token with the residual `=` (Eq) for the caller.
                    if self._pos < len(self._tokens):
                        self._tokens[self._pos].kind = TokenKind.Eq()
                    _restore()
                    return args
                if self._check("ShrEq"):
                    # E50 fix: `>>=` -- close this nested level, leave residual `>=` (Ge).
                    if self._pos < len(self._tokens):
                        self._tokens[self._pos].kind = TokenKind.Ge()
                    _restore()
                    return args

                # What: Handle lifetime arguments (e.g., `'a`, `'_`).
                # Why:  Generic argument lists can contain lifetime arguments
                #       in addition to type arguments. These appear as Lifetime
                #       tokens which are not valid type starts.
                if self._check("Lifetime"):
                    lt_tok = self._advance()
                    # What: Represent lifetime as a synthetic PathType for uniformity.
                    lt_path = Path(
                        segments=[PathSegment(ident=lt_tok.kind.value)],
                        span=lt_tok.span,
                    )
                    args.append(Type.PathType(lt_path, span=lt_tok.span))
                # What: Detect associated type bindings (e.g., `Item = &K`).
                # Why:  In generic argument lists, `Ident = Type` denotes an
                #       associated type binding, not a type argument. We parse
                #       the binding as a PathType whose path carries the binding
                #       value. This avoids backtrack failure on `Iterator<Item = T>`.
                elif (self._check("Ident") and
                        self._peek_at(1).kind.tag == "Eq" and
                        self._peek_at(2).kind.tag != "Eq"):
                    # What: Parse as associated type binding: Name = Type.
                    binding_name = self._advance().kind.value  # consume ident
                    self._advance()  # consume '='
                    bound_ty = self._parse_type()
                    # What: Represent binding as a synthetic PathType with the
                    #       binding attached. MIR/codegen treats these as opaque.
                    binding_path = Path(
                        segments=[PathSegment(ident=binding_name,
                                             generic_args=[bound_ty])],
                        span=bound_ty.span,
                    )
                    args.append(Type.PathType(binding_path, span=bound_ty.span))
                else:
                    ty = self._parse_type()
                    args.append(ty)

                if self._eat("Comma") is None:
                    if self._check("Gt"):
                        self._advance()
                        _restore()
                        return args
                    if self._check("Shr"):
                        if self._generic_depth <= 1:
                            self._advance()
                        _restore()
                        return args
                    if self._check("Ge"):
                        # E50 fix: `>=` -- close this level, leave residual `=` (Eq).
                        if self._pos < len(self._tokens):
                            self._tokens[self._pos].kind = TokenKind.Eq()
                        _restore()
                        return args
                    if self._check("ShrEq"):
                        # E50 fix: `>>=` -- close this level, leave residual `>=` (Ge).
                        if self._pos < len(self._tokens):
                            self._tokens[self._pos].kind = TokenKind.Ge()
                        _restore()
                        return args
                    self._pos = saved_pos
                    _restore()
                    return None
        except ParseError:
            self._pos = saved_pos
            _restore()
            return None

        self._pos = saved_pos
        _restore()
        return None

    # -----------------------------------------------------------------
    # Patterns
    # -----------------------------------------------------------------

    def _parse_pattern(self) -> Pattern:
        """
        What: Parse a pattern (for let, match, function params).
        Why:  Dispatches on the current token to determine the pattern form.
        """
        start_span = self._current_span()
        pat = self._parse_single_pattern()

        # What: Check for or-pattern at this level.
        if self._check("Pipe"):
            pats = [pat]
            while self._eat("Pipe"):
                pats.append(self._parse_single_pattern())
            return Pattern.OrPat(pats,
                span=self._merge_spans(start_span, self._current_span()))

        return pat

    def _parse_single_pattern(self) -> Pattern:
        """What: Parse a single (non-or) pattern."""
        tag = self._current_tag()
        start_span = self._current_span()

        # What: Wildcard pattern.
        if tag == "Underscore":
            self._advance()
            return Pattern.Wildcard(span=start_span)

        # What: Rest pattern `..`.
        if tag == "DotDot":
            self._advance()
            return Pattern.RestPat(span=start_span)

        # What: Literal patterns (numbers, strings, chars, bools).
        lit_pat: Optional[Pattern] = None
        if tag == "IntLit":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Int(tok.kind.value, tok.kind.suffix), span=tok.span)
        elif tag == "FloatLit":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Float(tok.kind.value), span=tok.span)
        elif tag == "StringLit":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.String_(tok.kind.value), span=tok.span)
        elif tag == "CharLit":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Char(tok.kind.value), span=tok.span)
        elif tag == "ByteLit":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Byte(tok.kind.value), span=tok.span)
        elif tag == "True":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Bool(True), span=tok.span)
        elif tag == "False":
            tok = self._advance()
            lit_pat = Pattern.LitPat(LitKind.Bool(False), span=tok.span)
        elif tag == "Minus" and self._peek_at(1).kind.tag in ("IntLit", "FloatLit"):
            self._advance()  # consume '-'
            tok = self._advance()
            if tok.kind.tag == "IntLit":
                lit_pat = Pattern.LitPat(LitKind.Int(-tok.kind.value, tok.kind.suffix), span=start_span)
            else:
                lit_pat = Pattern.LitPat(LitKind.Float(-tok.kind.value), span=start_span)

        if lit_pat is not None:
            if self._check("DotDot") or self._check("DotDotEq"):
                inclusive = self._current_tag() == "DotDotEq"
                self._advance()
                hi = self._parse_single_pattern()
                return Pattern.RangePat(lo=lit_pat, hi=hi, inclusive=inclusive,
                    span=self._merge_spans(start_span, self._current_span()))
            return lit_pat

        # What: Reference pattern (&pat, &mut pat).
        if tag == "Amp":
            self._advance()
            is_mut = self._eat("Mut") is not None
            inner = self._parse_single_pattern()
            return Pattern.RefPat(pat=inner, is_mut=is_mut,
                span=self._merge_spans(start_span, inner.span or start_span))

        # What: Tuple pattern `(a, b, c)`.
        if tag == "LParen":
            self._advance()
            pats: List[Pattern] = []
            while not self._check("RParen") and not self._at_eof():
                pats.append(self._parse_pattern())
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "tuple pattern")
            return Pattern.TuplePat(pats,
                span=self._merge_spans(start_span, self._current_span()))

        # What: Ref/mut binding pattern.
        if tag == "Ref":
            self._advance()
            is_mut = self._eat("Mut") is not None
            name = self._expect_ident("ref binding name")
            subpat = None
            if self._eat("At"):
                subpat = self._parse_single_pattern()
            return Pattern.IdentPat(name=name, is_mut=is_mut, is_ref=True,
                                     subpat=subpat, span=start_span)

        # What: Mut binding pattern.
        if tag == "Mut":
            self._advance()
            name = self._expect_ident("mut binding name")
            subpat = None
            if self._eat("At"):
                subpat = self._parse_single_pattern()
            return Pattern.IdentPat(name=name, is_mut=True, is_ref=False,
                                     subpat=subpat, span=start_span)

        # What: Identifier or path pattern.
        if tag in ("Ident", "Self_", "SelfType", "Super", "Crate", "DoubleColon"):
            return self._parse_ident_or_path_pattern(start_span)

        raise self._error(
            ParseErrorKind.ExpectedPattern(tag),
            "pattern",
        )

    def _parse_ident_or_path_pattern(self, start_span: Span) -> Pattern:
        """
        What: Parse an identifier binding, path pattern, tuple struct, or struct.
        Why:  `x`, `Some(v)`, `Struct { field }`, `Enum::Variant` all start with
              an identifier or path.
        """
        # What: Simple ident check -- if next token is not `::` or `(` or `{`,
        #       and the ident is lowercase, it's a binding.
        if (self._current_tag() == "Ident"
            and self._peek_at(1).kind.tag not in ("DoubleColon", "LParen", "LBrace")
            and not self._current().kind.value[0].isupper()):
            name = self._advance().kind.value

            # What: Check for `@` subpattern binding.
            subpat = None
            if self._eat("At"):
                subpat = self._parse_single_pattern()

            # What: Check for range pattern (ident..ident or ident..=ident).
            if self._check("DotDot") or self._check("DotDotEq"):
                inclusive = self._current_tag() == "DotDotEq"
                self._advance()
                hi = self._parse_single_pattern()
                lo = Pattern.IdentPat(name=name, span=start_span)
                return Pattern.RangePat(lo=lo, hi=hi, inclusive=inclusive,
                    span=self._merge_spans(start_span, self._current_span()))

            return Pattern.IdentPat(name=name, is_mut=False, is_ref=False,
                                     subpat=subpat, span=start_span)

        # What: Path pattern (possibly with tuple or struct destructuring).
        path = self._parse_path()

        if self._check("LParen"):
            # What: Tuple struct pattern `Path(a, b)`.
            self._advance()
            pats: List[Pattern] = []
            while not self._check("RParen") and not self._at_eof():
                pats.append(self._parse_pattern())
                if self._eat("Comma") is None:
                    break
            self._expect("RParen", "tuple struct pattern")
            return Pattern.TupleStructPat(path=path, pats=pats,
                span=self._merge_spans(start_span, self._current_span()))

        if self._check("LBrace"):
            # What: Struct pattern `Path { field: pat, .. }`.
            self._advance()
            fields: List[Any] = []
            has_rest = False
            while not self._check("RBrace") and not self._at_eof():
                if self._check("DotDot"):
                    self._advance()
                    has_rest = True
                    break
                fname = self._expect_ident("struct pattern field")
                if self._eat("Colon"):
                    fpat = self._parse_pattern()
                else:
                    fpat = Pattern.IdentPat(name=fname, span=self._current_span())
                fields.append({"name": fname, "pattern": fpat})
                if self._eat("Comma") is None:
                    break
            self._expect("RBrace", "struct pattern")
            return Pattern.StructPat(path=path, fields=fields,
                has_rest=has_rest,
                span=self._merge_spans(start_span, self._current_span()))

        # What: Check for range pattern (Path..Path or Path..=Path).
        if self._check("DotDot") or self._check("DotDotEq"):
            inclusive = self._current_tag() == "DotDotEq"
            self._advance()
            hi = self._parse_single_pattern()
            lo = Pattern.PathPat(path=path, span=start_span)
            return Pattern.RangePat(lo=lo, hi=hi, inclusive=inclusive,
                span=self._merge_spans(start_span, self._current_span()))

        return Pattern.PathPat(path=path,
            span=self._merge_spans(start_span, path.span or start_span))

    # -----------------------------------------------------------------
    # SIGIL front-end (Block-31 flat-SSA) -- port of parser.ub's sigil
    # parsers so the Python stage-0 can PARSE sigil source.
    #
    # CORRECTNESS GATE = canon == stage2 (self-host), NOT twin_ast_eq. canon is
    # built by parser.py but SELF-COMPILES the sigil source via parser.ub (baked
    # into canon), so parser.py's SIGIL output MUST be byte-identical to
    # parser.ub's SIGIL output -- else canon != stage2. Therefore each sigil
    # method MIRRORS parser.ub::parse_sigil_*'s AST EXACTLY, even where that
    # differs from parser.py's rust-surface idiom:
    #   * if-let  -> parse-time DESUGAR to Expr.Match(scrut, [Arm{pat, then},
    #                Arm{Wildcard, else}])  (parser.ub has no Let-cond variant;
    #                NOT parser.py's rust-surface IfExpr(LetExpr)).
    #   * while-let -> parse-time DESUGAR to Expr.Loop(Block([Semi(Match(scrut,
    #                [Arm{pat, body}, Arm{Wildcard, Break}]))]))  (NOT WhileExpr(LetExpr)).
    #   * range PATTERN bounds are Expr.Lit (parse_sigil_pattern_lit_expr), matching
    #                parser.ub's Pattern::Range(Some(Expr::Lit),..)  (NOT Pattern.LitPat).
    #   * flow DEST 'stmt' -> Stmt.SemiStmt(flow_expr)  (parser.ub; NOT ExprStmt).
    #   * enum TUPLE-variant fields carry vis=Visibility(is_pub=False)  (parser.ub's
    #                exact Field value; NOT None).
    #   * the op-line tail sentinel is `~result` only (a `@result` is a
    #                `let result` binding); op-name variables, string patterns,
    #                nested items, `crate::`/`_` leaves, etc. are handled so the
    #                whole compiler source round-trips (see the per-method notes).
    # -----------------------------------------------------------------

    def _parse_sigil_body_block(self) -> Expr:
        """
        What: The shared flat-SSA op-line loop -> Expr.Block. Consumes op-lines
              while the current token is a weight sigil (@ ~ !); stops at the
              caller's closer (`}` / `{/...`). Mirrors parser.ub::parse_sigil_body_block.
        """
        stmts: List[Stmt] = []
        tail_expr: Optional[Expr] = None
        while True:
            # Nested {flow: DEST} / bare {body} / nested {struct:}... item, vs closer.
            if self._check("LBrace"):
                p1 = self._peek_at(1).kind
                is_flow = p1.tag == "Ident" and p1.value == "flow"
                if not is_flow:
                    # bare {body}..{/body} scoping block in statement position.
                    is_body_block = p1.tag == "Ident" and p1.value == "body"
                    if is_body_block:
                        blk = self._parse_sigil_flow_body()
                        stmts.append(Stmt.ExprStmt(expr=blk))
                        continue
                    # nested LOCAL item inside a fn body -> Stmt.ItemStmt. parser.py's
                    # rust-surface block parser admits ANY item keyword in a block, so the
                    # sigil body must too (parser.ub only wired struct/fn/enum/impl/trait/
                    # type; a `use crate::..::X;` local import inside a method body -- e.g.
                    # regalloc_lower's `{use: ..::Opcode}` -- broke the fn-body loop).
                    item_tag = 0
                    if p1.tag == "Struct":
                        item_tag = 1
                    elif p1.tag == "Fn":
                        item_tag = 2
                    elif p1.tag == "Enum":
                        item_tag = 3
                    elif p1.tag == "Impl":
                        item_tag = 4
                    elif p1.tag == "Trait":
                        item_tag = 5
                    elif p1.tag == "Type":
                        item_tag = 6
                    elif p1.tag == "Use":
                        item_tag = 7
                    elif p1.tag == "Const":
                        item_tag = 8
                    elif p1.tag == "Static":
                        item_tag = 9
                    elif p1.tag == "Extern":
                        item_tag = 10
                    if item_tag == 0:
                        break  # caller's closer: {/fn} / {/then} / {/else} / {/body}
                    ivis = Visibility(is_pub=False)
                    ispan = self._current_span()
                    if item_tag == 1:
                        nested_item = self._parse_struct_block(ivis, ispan)
                    elif item_tag == 2:
                        nested_item = self._parse_fn_block(ivis, ispan, allow_decl=False)
                    elif item_tag == 3:
                        nested_item = self._parse_enum_block(ivis, ispan)
                    elif item_tag == 4:
                        nested_item = self._parse_impl_block(ispan)
                    elif item_tag == 5:
                        nested_item = self._parse_trait_block(ivis, ispan)
                    elif item_tag == 6:
                        nested_item = self._parse_type_block(ivis, ispan)
                    elif item_tag == 7:
                        nested_item = self._parse_use_block(ivis, ispan)
                    elif item_tag == 8:
                        nested_item = self._parse_const_block(ivis, ispan)
                    elif item_tag == 9:
                        nested_item = self._parse_static_block(ivis, ispan)
                    else:
                        nested_item = self._parse_extern_block(ivis, ispan)
                    stmts.append(Stmt.ItemStmt(nested_item))
                    continue
                # {flow: DEST} -- route by DEST peeked at token index 3.
                p3 = self._peek_at(3).kind
                dest_name = p3.value if p3.tag == "Ident" else ""
                flow_expr = self._parse_sigil_flow()
                if dest_name == "result":
                    tail_expr = flow_expr
                    break
                if dest_name == "stmt":
                    # parser.ub routes DEST 'stmt' to Stmt::Semi(flow_expr); parser.py's
                    # sigil MUST match (canon self-compiled by parser.ub -> canon==stage2).
                    # (Diverges from parser.py's rust-surface block parser, which makes a
                    # block-like statement an ExprStmt.)
                    stmts.append(Stmt.SemiStmt(expr=flow_expr))
                    continue
                pat = Pattern.IdentPat(name=dest_name)
                stmts.append(Stmt.LetStmt(pat=pat, ty=None, init=flow_expr))
                continue

            # !set / !break / !continue / !return / !do statement forms.
            if self._check("Bang"):
                p1 = self._peek_at(1).kind
                is_set = p1.tag == "Ident" and p1.value == "set"
                if is_set:
                    self._advance()  # '!'
                    self._advance()  # Ident("set")
                    place = self._parse_sigil_operand()
                    self._expect("Colon", "sigil set separator")
                    val = self._parse_sigil_rhs()
                    stmts.append(Stmt.SemiStmt(
                        expr=Expr.AssignExpr(lhs=place, rhs=val)))
                    continue
                if p1.tag == "Break":
                    self._advance()  # '!'
                    self._advance()  # Break
                    blbl = self._parse_sigil_opt_label_name()
                    bval: Optional[Expr] = None
                    if self._check("Colon"):
                        self._advance()  # ':'
                        bval = self._parse_sigil_rhs()
                    stmts.append(Stmt.SemiStmt(
                        expr=Expr.BreakExpr(expr=bval, label=blbl)))
                    continue
                if p1.tag == "Continue":
                    self._advance()  # '!'
                    self._advance()  # Continue
                    clbl = self._parse_sigil_opt_label_name()
                    stmts.append(Stmt.SemiStmt(
                        expr=Expr.ContinueExpr(label=clbl)))
                    continue
                if p1.tag == "Return":
                    self._advance()  # '!'
                    self._advance()  # Return
                    rval: Optional[Expr] = None
                    if self._check("Colon"):
                        self._advance()  # ':'
                        rval = self._parse_sigil_rhs()
                    stmts.append(Stmt.SemiStmt(expr=Expr.ReturnExpr(expr=rval)))
                    continue
                is_do = p1.tag == "Ident" and p1.value == "do"
                if is_do:
                    self._advance()  # '!'
                    self._advance()  # Ident("do")
                    self._expect("Colon", "sigil do separator")
                    dval = self._parse_sigil_rhs()
                    stmts.append(Stmt.SemiStmt(expr=dval))
                    continue

            # WEIGHT := At | Tilde | Bang. A non-weight token ends the run.
            weight_tag = self._current_tag()
            has_weight = weight_tag in ("At", "Tilde", "Bang")
            if not has_weight or self._at_eof():
                break
            self._advance()

            # destructuring pattern-let `@( a b ) [:: T :] rhs`.
            if self._check("LParen"):
                pat = self._parse_sigil_pattern()
                pty: Optional[Type] = None
                if self._eat("DoubleColon") is not None:
                    pty = self._parse_type()
                    self._expect("Colon", "sigil pattern-let type separator")
                prhs = self._parse_sigil_rhs()
                stmts.append(Stmt.LetStmt(pat=pat, ty=pty, init=prhs))
                continue

            # wildcard-dest op-line `@_ [:: T :] rhs` == `let _ [: T] = rhs;` (a
            # discarded binding). `_` is TokenKind::Underscore, not an Ident, so
            # _expect_ident (like parser.ub) cannot read it -- handle it explicitly with
            # Pattern.Wildcard (parser.py's rust-surface let-pattern for `_`). "_" is never
            # the tail sentinel, so the has_type/has_init logic mirrors the ident dest.
            if self._check("Underscore"):
                self._advance()  # '_'
                u_has_type = self._eat("DoubleColon") is not None
                u_ty = self._parse_type() if u_has_type else None
                u_has_init = (self._eat("Colon") is not None) if u_has_type else True
                if u_has_init:
                    u_rhs = self._parse_sigil_rhs()
                    stmts.append(Stmt.LetStmt(pat=Pattern.Wildcard(), ty=u_ty,
                                              init=u_rhs))
                else:
                    stmts.append(Stmt.LetStmt(pat=Pattern.Wildcard(), ty=u_ty,
                                              init=None))
                continue

            dest = self._expect_ident("sigil op-line dest")
            has_type = self._eat("DoubleColon") is not None
            ty: Optional[Type] = None
            if has_type:
                ty = self._parse_type()
            if has_type:
                has_init = self._eat("Colon") is not None
            else:
                has_init = True

            # The op-line tail sentinel is `~result` (TILDE weight). A `@result`
            # (AT weight) is a REGULAR `let result = ..` binding whose variable is
            # literally named "result" -- the emitter emits the tail ONLY as
            # `~result`/`{flow: result}`/a `!`-form, and a "result" binding ONLY as
            # `@result`, so the weight is the discriminator. (parser.ub over-reserves
            # "result" for ANY weight, which desyncs a body with a `let result` mid-
            # line; this narrows the sentinel to `~` so the full compiler source parses.)
            if dest == "result" and weight_tag == "Tilde":
                rhs = self._parse_sigil_rhs()
                tail_expr = rhs
                break
            elif has_init:
                rhs = self._parse_sigil_rhs()
                pat = Pattern.IdentPat(name=dest)
                stmts.append(Stmt.LetStmt(pat=pat, ty=ty, init=rhs))
            else:
                pat = Pattern.IdentPat(name=dest)
                stmts.append(Stmt.LetStmt(pat=pat, ty=ty, init=None))
        return Expr.Block(stmts=stmts, expr=tail_expr)

    def _parse_sigil_flow(self) -> Expr:
        """What: Parse a {flow: DEST} ... {/flow: DEST} control block -> control Expr."""
        self._expect("LBrace", "flow block open")
        flow_tag = self._expect_ident("flow block tag")
        if flow_tag != "flow":
            raise self._error(ParseErrorKind.ExpectedToken("flow", flow_tag),
                              "flow block tag")
        self._expect("Colon", "flow block tag separator")
        dest = self._expect_ident("flow block dest")
        self._expect("RBrace", "flow block tag close")

        self._expect("Bang", "flow kind weight")
        kind_field = self._expect_ident("flow kind field")
        if kind_field != "kind":
            raise self._error(ParseErrorKind.ExpectedToken("kind", kind_field),
                              "flow kind field")
        self._expect("Colon", "flow kind separator")

        cur = self._current().kind
        is_iflet = cur.tag == "Ident" and cur.value == "iflet"
        is_whilelet = cur.tag == "Ident" and cur.value == "whilelet"
        if is_iflet:
            flow_expr = self._parse_sigil_iflet_tail()
        elif is_whilelet:
            flow_expr = self._parse_sigil_whilelet_tail()
        else:
            flow_expr = self._parse_sigil_kw_flow_tail()

        self._expect("LBrace", "flow closer open")
        self._expect("Slash", "flow closer slash")
        fclose_tag = self._expect_ident("flow closer tag")
        if fclose_tag != "flow":
            raise self._error(ParseErrorKind.ExpectedToken("flow", fclose_tag),
                              "flow closer tag")
        self._expect("Colon", "flow closer separator")
        fclose_name = self._expect_ident("flow closer name")
        if fclose_name != dest:
            raise self._error(ParseErrorKind.ExpectedToken(dest, fclose_name),
                              "flow closer name")
        self._expect("RBrace", "flow closer close")
        return flow_expr

    def _parse_sigil_kw_flow_tail(self) -> Expr:
        """What: Dispatch a KEYWORD flow kind (if/while/for/loop/match) to its tail."""
        tag = self._current_tag()
        if tag == "If":
            return self._parse_sigil_if_tail()
        elif tag == "While":
            return self._parse_sigil_while_tail()
        elif tag == "For":
            return self._parse_sigil_for_tail()
        elif tag == "Loop":
            return self._parse_sigil_loop_tail()
        elif tag == "Match":
            return self._parse_sigil_match_tail()
        else:
            raise self._error(
                ParseErrorKind.ExpectedExpression(tag),
                "flow kind value (if/while/for/loop/match/iflet/whilelet)")

    def _parse_sigil_if_tail(self) -> Expr:
        """What: `!kind : if` tail -> Expr.IfExpr (parse_if_expr twin)."""
        self._expect("If", "flow kind value if")
        self._expect("Bang", "flow cond weight")
        cond_field = self._expect_ident("flow cond field")
        if cond_field != "cond":
            raise self._error(ParseErrorKind.ExpectedToken("cond", cond_field),
                              "flow cond field")
        self._expect("Colon", "flow cond separator")
        cond = self._parse_sigil_rhs()

        self._expect("LBrace", "then open")
        then_tag = self._expect_ident("then tag")
        if then_tag != "then":
            raise self._error(ParseErrorKind.ExpectedToken("then", then_tag),
                              "then tag")
        self._expect("RBrace", "then tag close")
        then_block = self._parse_sigil_body_block()
        self._expect("LBrace", "then closer open")
        self._expect("Slash", "then closer slash")
        then_close = self._expect_ident("then closer tag")
        if then_close != "then":
            raise self._error(ParseErrorKind.ExpectedToken("then", then_close),
                              "then closer tag")
        self._expect("RBrace", "then closer close")

        else_block: Optional[Expr] = None
        if self._check("LBrace"):
            is_else = self._peek_at(1).kind.tag == "Else"
            if is_else:
                self._advance()  # '{'
                self._advance()  # Else
                self._expect("RBrace", "else tag close")
                else_block = self._parse_sigil_body_block()
                self._expect("LBrace", "else closer open")
                self._expect("Slash", "else closer slash")
                self._expect("Else", "else closer tag")
                self._expect("RBrace", "else closer close")
        return Expr.IfExpr(cond=cond, then_block=then_block, else_block=else_block)

    def _parse_sigil_opt_loop_label(self) -> Optional[str]:
        """What: optional `!label : name` head on a sigil loop.
        Why:  TRI-REPRESENTATIONAL PARITY -- see the twin in parser.ub for the
              full rationale. Labelled loops worked in Rust-like syntax and could
              not be expressed in sigil at all; the three sigil loop tails each
              hardcoded label=None. `!label : outer` is the spelling
              LANGUAGE_REFERENCE already documents but nothing implemented.
              The label string carries NO apostrophe, matching the Lifetime token,
              so sigil and Rust-like produce the IDENTICAL AST.
        Two-token lookahead is required because `!` also introduces `!cond`/`!pat`.
        """
        nxt = self._peek_at(1).kind
        if self._check("Bang") and nxt.tag == "Ident" and nxt.value == "label":
            self._advance()  # '!'
            self._advance()  # 'label'
            self._expect("Colon", "flow label separator")
            return self._expect_ident("flow label name")
        return None

    def _parse_sigil_opt_label_name(self) -> Optional[str]:
        """What: optional bare label name after a sigil `!break` / `!continue`.
        Why:  a label on the loop head is useless without a way to TARGET it.
              Sigil statements always begin with `!`, `@`, `~` or `{`, so a bare
              Ident here is unambiguous.
        """
        cur = self._current().kind
        if cur.tag == "Ident":
            self._advance()
            return cur.value
        return None

    def _parse_sigil_while_tail(self) -> Expr:
        """What: `!kind : while` tail -> Expr.WhileExpr (parse_while_expr twin)."""
        self._expect("While", "flow kind value while")
        label = self._parse_sigil_opt_loop_label()
        self._expect("Bang", "flow cond weight")
        cond_field = self._expect_ident("flow cond field")
        if cond_field != "cond":
            raise self._error(ParseErrorKind.ExpectedToken("cond", cond_field),
                              "flow cond field")
        self._expect("Colon", "flow cond separator")
        cond = self._parse_sigil_rhs()
        body = self._parse_sigil_flow_body()
        return Expr.WhileExpr(cond=cond, body=body, label=label)

    def _parse_sigil_for_tail(self) -> Expr:
        """What: `!kind : for` tail -> Expr.ForExpr (parse_for_expr twin)."""
        self._expect("For", "flow kind value for")
        label = self._parse_sigil_opt_loop_label()
        self._expect("Bang", "flow pat weight")
        pat_field = self._expect_ident("flow pat field")
        if pat_field != "pat":
            raise self._error(ParseErrorKind.ExpectedToken("pat", pat_field),
                              "flow pat field")
        self._expect("Colon", "flow pat separator")
        pat = self._parse_sigil_pattern()

        self._expect("Bang", "flow iter weight")
        iter_field = self._expect_ident("flow iter field")
        if iter_field != "iter":
            raise self._error(ParseErrorKind.ExpectedToken("iter", iter_field),
                              "flow iter field")
        self._expect("Colon", "flow iter separator")
        cur = self._current().kind
        head_is_range = cur.tag == "Ident" and cur.value == "range"
        if head_is_range:
            self._advance()  # "range"
            lo = self._parse_sigil_operand()
            hi = self._parse_sigil_operand()
            iter_expr = Expr.RangeExpr(lo=lo, hi=hi, inclusive=False)
        else:
            iter_expr = self._parse_sigil_rhs()
        body = self._parse_sigil_flow_body()
        return Expr.ForExpr(pat=pat, iter_expr=iter_expr, body=body, label=label)

    def _parse_sigil_loop_tail(self) -> Expr:
        """What: `!kind : loop` tail -> Expr.LoopExpr (parse_loop_expr twin)."""
        self._expect("Loop", "flow kind value loop")
        label = self._parse_sigil_opt_loop_label()
        body = self._parse_sigil_flow_body()
        return Expr.LoopExpr(body=body, label=label)

    def _parse_sigil_match_tail(self) -> Expr:
        """What: `!kind : match` tail -> Expr.MatchExpr (parse_match_expr twin)."""
        self._expect("Match", "flow kind value match")
        self._expect("Bang", "flow scrut weight")
        scrut_field = self._expect_ident("flow scrut field")
        if scrut_field != "scrut":
            raise self._error(ParseErrorKind.ExpectedToken("scrut", scrut_field),
                              "flow scrut field")
        self._expect("Colon", "flow scrut separator")
        scrut = self._parse_sigil_rhs()

        arms: List[Arm] = []
        while self._check("LBrace"):
            p1 = self._peek_at(1).kind
            is_arm = p1.tag == "Ident" and p1.value == "arm"
            if not is_arm:
                break
            self._advance()  # '{'
            self._advance()  # Ident("arm")
            self._expect("RBrace", "arm tag close")

            self._expect("Bang", "arm pat weight")
            pat_field = self._expect_ident("arm pat field")
            if pat_field != "pat":
                raise self._error(ParseErrorKind.ExpectedToken("pat", pat_field),
                                  "arm pat field")
            self._expect("Colon", "arm pat separator")
            or_pats: List[Pattern] = []
            or_pats.append(self._parse_sigil_pattern())
            or_count = 1
            while self._eat("Pipe") is not None:
                or_pats.append(self._parse_sigil_pattern())
                or_count += 1
            if or_count > 1:
                pat = Pattern.OrPat(or_pats)
            else:
                pat = or_pats.pop()

            guard: Optional[Expr] = None
            if self._check("Bang"):
                self._advance()  # '!'
                guard_field = self._expect_ident("arm guard field")
                if guard_field != "guard":
                    raise self._error(ParseErrorKind.ExpectedToken("guard", guard_field),
                                      "arm guard field")
                self._expect("Colon", "arm guard separator")
                guard = self._parse_sigil_rhs()

            if self._check("Tilde"):
                self._advance()  # '~'
                body_field = self._expect_ident("arm body field")
                if body_field != "body":
                    raise self._error(ParseErrorKind.ExpectedToken("body", body_field),
                                      "arm body field")
                self._expect("Colon", "arm body separator")
                body = self._parse_sigil_rhs()
            else:
                body = self._parse_sigil_flow_body()

            self._expect("LBrace", "arm closer open")
            self._expect("Slash", "arm closer slash")
            aclose_tag = self._expect_ident("arm closer tag")
            if aclose_tag != "arm":
                raise self._error(ParseErrorKind.ExpectedToken("arm", aclose_tag),
                                  "arm closer tag")
            self._expect("RBrace", "arm closer close")

            arms.append(Arm(pattern=pat, guard=guard, body=body, span=None))

        return Expr.MatchExpr(expr=scrut, arms=arms)

    def _parse_sigil_iflet_tail(self) -> Expr:
        """
        What: `!kind : iflet` tail -> the parse-time DESUGAR to Expr.Match(scrut,
              [Arm{pat, then_block}, Arm{Wildcard, else_body}]).
        Why:  MIRRORS parser.ub::parse_sigil_iflet_tail EXACTLY (parser.ub's AST has no
              Let-cond variant, so it desugars if-let to a Match at parse time). canon is
              self-compiled by parser.ub, so parser.py's sigil MUST emit the SAME Match
              node -> canon==stage2. (Diverges from parser.py's rust-surface if-let.)
        """
        self._expect_ident("flow kind value iflet")  # consume 'iflet'
        self._expect("Bang", "iflet pat weight")
        pat_field = self._expect_ident("iflet pat field")
        if pat_field != "pat":
            raise self._error(ParseErrorKind.ExpectedToken("pat", pat_field),
                              "iflet pat field")
        self._expect("Colon", "iflet pat separator")
        pat = self._parse_sigil_pattern()

        self._expect("Bang", "iflet scrut weight")
        scrut_field = self._expect_ident("iflet scrut field")
        if scrut_field != "scrut":
            raise self._error(ParseErrorKind.ExpectedToken("scrut", scrut_field),
                              "iflet scrut field")
        self._expect("Colon", "iflet scrut separator")
        scrutinee = self._parse_sigil_rhs()

        self._expect("LBrace", "iflet then open")
        then_tag = self._expect_ident("iflet then tag")
        if then_tag != "then":
            raise self._error(ParseErrorKind.ExpectedToken("then", then_tag),
                              "iflet then tag")
        self._expect("RBrace", "iflet then tag close")
        then_block = self._parse_sigil_body_block()
        self._expect("LBrace", "iflet then closer open")
        self._expect("Slash", "iflet then closer slash")
        then_close = self._expect_ident("iflet then closer tag")
        if then_close != "then":
            raise self._error(ParseErrorKind.ExpectedToken("then", then_close),
                              "iflet then closer tag")
        self._expect("RBrace", "iflet then closer close")

        # Absent {else} -> an empty unit block Expr.Block([], None) as the `_` arm body
        # (parser.ub's parse_if_expr no-else semantics), NOT None.
        else_body: Expr = Expr.Block(stmts=[], expr=None)
        if self._check("LBrace"):
            is_else = self._peek_at(1).kind.tag == "Else"
            if is_else:
                self._advance()  # '{'
                self._advance()  # Else
                self._expect("RBrace", "iflet else tag close")
                else_body = self._parse_sigil_body_block()
                self._expect("LBrace", "iflet else closer open")
                self._expect("Slash", "iflet else closer slash")
                self._expect("Else", "iflet else closer tag")
                self._expect("RBrace", "iflet else closer close")

        # Desugar to `match scrut { pat => then, _ => else }` -- EXACT parser.ub if-let.
        arms: List[Arm] = []
        arms.append(Arm(pattern=pat, guard=None, body=then_block, span=None))
        arms.append(Arm(pattern=Pattern.Wildcard(), guard=None, body=else_body,
                        span=None))
        return Expr.MatchExpr(expr=scrutinee, arms=arms)

    def _parse_sigil_whilelet_tail(self) -> Expr:
        """
        What: `!kind : whilelet` tail -> the parse-time DESUGAR to
              Expr.Loop(Block([Semi(Match(scrut, [Arm{pat, body}, Arm{Wildcard, Break}]))])).
        Why:  MIRRORS parser.ub::parse_sigil_whilelet_tail EXACTLY (parser.ub desugars
              while-let to a loop+match at parse time). canon is self-compiled by
              parser.ub -> parser.py's sigil MUST emit the SAME Loop+Match node so
              canon==stage2. (Diverges from parser.py's rust-surface while-let.)
        """
        self._expect_ident("flow kind value whilelet")  # consume 'whilelet'
        self._expect("Bang", "whilelet pat weight")
        pat_field = self._expect_ident("whilelet pat field")
        if pat_field != "pat":
            raise self._error(ParseErrorKind.ExpectedToken("pat", pat_field),
                              "whilelet pat field")
        self._expect("Colon", "whilelet pat separator")
        pat = self._parse_sigil_pattern()

        self._expect("Bang", "whilelet scrut weight")
        scrut_field = self._expect_ident("whilelet scrut field")
        if scrut_field != "scrut":
            raise self._error(ParseErrorKind.ExpectedToken("scrut", scrut_field),
                              "whilelet scrut field")
        self._expect("Colon", "whilelet scrut separator")
        scrutinee = self._parse_sigil_rhs()

        body = self._parse_sigil_flow_body()
        # Desugar to `loop { match scrut { pat => body, _ => break } }` -- EXACT parser.ub.
        arms: List[Arm] = []
        arms.append(Arm(pattern=pat, guard=None, body=body, span=None))
        arms.append(Arm(pattern=Pattern.Wildcard(), guard=None,
                        body=Expr.BreakExpr(expr=None, label=None), span=None))
        match_expr = Expr.MatchExpr(expr=scrutinee, arms=arms)
        loop_body = Expr.Block(stmts=[Stmt.SemiStmt(expr=match_expr)], expr=None)
        return Expr.LoopExpr(body=loop_body, label=None)

    def _sigil_brace_opens_body_block(self) -> bool:
        """What: True iff the current `{` opens a `{body}` block (LBrace Ident"body" RBrace)."""
        p1 = self._peek_at(1).kind
        p1_body = p1.tag == "Ident" and p1.value == "body"
        p2_rbrace = self._peek_at(2).kind.tag == "RBrace"
        return p1_body and p2_rbrace

    def _parse_sigil_pattern(self) -> Pattern:
        """What: Parse a sigil match-arm PATTERN -- the common kinds (parse_pattern twin)."""
        cur = self._current().kind
        tag = cur.tag
        if tag == "Underscore":
            self._advance()
            return Pattern.Wildcard()
        if tag == "DotDot":
            self._advance()
            return Pattern.RestPat()
        if tag == "LParen":
            self._advance()  # '('
            pats: List[Pattern] = []
            while not self._check("RParen") and not self._at_eof():
                pats.append(self._parse_sigil_pattern())
            self._expect("RParen", "sigil tuple pattern")
            return Pattern.TuplePat(pats)
        if tag == "Ref":
            self._advance()  # consume the `ref` keyword
            inner = self._parse_sigil_pattern()
            return Pattern.RefPat(pat=inner, is_mut=False)
        if tag == "IntLit":
            val = cur.value
            suffix = cur.suffix
            self._advance()
            return Pattern.LitPat(LitKind.Int(val, suffix))
        if tag == "FloatLit":
            val = cur.value
            self._advance()
            return Pattern.LitPat(LitKind.Float(val))
        if tag == "CharLit":
            val = cur.value
            self._advance()
            return Pattern.LitPat(LitKind.Char(val))
        if tag == "ByteLit":
            val = cur.value
            self._advance()
            return Pattern.LitPat(LitKind.Byte(val))
        if tag == "StringLit":
            # A string-literal match pattern (`match s { "i8" => .. }`). parser.py's
            # rust-surface _parse_single_pattern builds LitPat(String_) for these, so
            # the sigil `!pat : "i8"` must too. (parser.ub's parse_sigil_pattern lacks
            # this arm; adding it lets string-dispatch match bodies parse.)
            val = cur.value
            self._advance()
            return Pattern.LitPat(LitKind.String_(val))
        if tag == "True":
            self._advance()
            return Pattern.LitPat(LitKind.Bool(True))
        if tag == "False":
            self._advance()
            return Pattern.LitPat(LitKind.Bool(False))
        if tag == "Ident":
            bind_name = cur.value
            if bind_name == "range":
                self._advance()  # "range"
                return self._parse_sigil_range_pattern(False)
            elif bind_name == "rangeinc":
                self._advance()  # "rangeinc"
                return self._parse_sigil_range_pattern(True)
            elif bind_name == "refmut":
                self._advance()  # "refmut"
                inner = self._parse_sigil_pattern()
                return Pattern.RefPat(pat=inner, is_mut=True)
            elif bind_name == "refbind":
                self._advance()  # "refbind"
                name = self._expect_ident("refbind name")
                return Pattern.IdentPat(name=name, is_mut=False, is_ref=True)
            elif bind_name == "refbindmut":
                self._advance()  # "refbindmut"
                name = self._expect_ident("refbindmut name")
                return Pattern.IdentPat(name=name, is_mut=True, is_ref=True)
            else:
                path = self._parse_path()
                # Only a PascalCase or qualified (multi-segment) path is a tuple-struct /
                # struct variant; a LOWERCASE single-segment ident is a BINDING and cannot
                # take a `(...)`/`{...}` payload. In a space-separated sigil tuple pattern
                # `(idx (vname _ _))` the `(` after `idx` is the NEXT element, not a payload
                # (the rust twin `(idx, (vname, _, _))` binds `idx`); without this guard the
                # `(` is greedily mis-read as a tuple-struct payload of `idx` and desyncs.
                is_variant_path = (len(path.segments) > 1
                                   or _ident_is_pascal_case(bind_name))
                if is_variant_path and self._check("LParen"):
                    self._advance()  # '('
                    tpats: List[Pattern] = []
                    while not self._check("RParen") and not self._at_eof():
                        tpats.append(self._parse_sigil_pattern())
                        if self._eat("Comma") is None:
                            break
                    self._expect("RParen", "sigil tuple-struct pattern")
                    return Pattern.TupleStructPat(path=path, pats=tpats)
                elif (is_variant_path and self._check("LBrace")
                      and not self._sigil_brace_opens_body_block()):
                    self._advance()  # '{'
                    fields: List[Any] = []
                    has_rest = False
                    while not self._check("RBrace") and not self._at_eof():
                        if self._check("DotDot"):
                            self._advance()
                            has_rest = True
                            break
                        fname = self._expect_ident("sigil struct-pattern field")
                        if self._eat("Colon"):
                            fpat = self._parse_sigil_pattern()
                        else:
                            fpat = Pattern.IdentPat(name=fname)
                        fields.append({"name": fname, "pattern": fpat})
                    self._expect("RBrace", "sigil struct pattern")
                    return Pattern.StructPat(path=path, fields=fields,
                                             has_rest=has_rest)
                elif len(path.segments) > 1:
                    return Pattern.PathPat(path)
                elif _ident_is_pascal_case(bind_name):
                    return Pattern.PathPat(path)
                else:
                    return Pattern.IdentPat(name=bind_name)
        raise self._error(ParseErrorKind.ExpectedPattern(tag),
                          "sigil match-arm pattern")

    def _parse_sigil_pattern_lit_expr(self) -> Expr:
        """
        What: Read a literal token as an Expr.Lit (range-pattern bound).
        Why:  MIRRORS parser.ub::parse_pattern_lit_expr, which returns Expr::Lit -- so a
              sigil range pattern's bounds are Expr.Lit (canon self-compiled by parser.ub
              -> canon==stage2 needs the SAME node; NOT parser.py's rust-surface LitPat).
        """
        cur = self._current().kind
        if cur.tag == "Minus":
            self._advance()  # '-'
            nxt = self._current().kind
            if nxt.tag == "IntLit":
                val = -nxt.value
                suffix = nxt.suffix
                self._advance()
                return Expr.Lit(LitKind.Int(val, suffix))
            raise self._error(ParseErrorKind.ExpectedPattern(self._current_tag()),
                              "negative range bound literal")
        if cur.tag == "IntLit":
            val = cur.value
            suffix = cur.suffix
            self._advance()
            return Expr.Lit(LitKind.Int(val, suffix))
        if cur.tag == "CharLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.Char(val))
        if cur.tag == "ByteLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.Byte(val))
        raise self._error(ParseErrorKind.ExpectedPattern(self._current_tag()),
                          "range bound literal")

    def _parse_sigil_range_pattern(self, inclusive: bool) -> Pattern:
        """What: `range(lo hi)` / `rangeinc(lo hi)` -> Pattern.RangePat (Expr.Lit bounds,
        matching parser.ub's Pattern::Range(Some(Expr::Lit), Some(Expr::Lit), inclusive))."""
        self._expect("LParen", "sigil range pattern open")
        lo = self._parse_sigil_pattern_lit_expr()
        hi = self._parse_sigil_pattern_lit_expr()
        self._expect("RParen", "sigil range pattern close")
        return Pattern.RangePat(lo=lo, hi=hi, inclusive=inclusive)

    def _parse_sigil_flow_body(self) -> Expr:
        """What: `{body} op-line* {/body}` -> Expr.Block."""
        self._expect("LBrace", "body open")
        body_tag = self._expect_ident("body tag")
        if body_tag != "body":
            raise self._error(ParseErrorKind.ExpectedToken("body", body_tag),
                              "body tag")
        self._expect("RBrace", "body tag close")
        block = self._parse_sigil_body_block()
        self._expect("LBrace", "body closer open")
        self._expect("Slash", "body closer slash")
        body_close = self._expect_ident("body closer tag")
        if body_close != "body":
            raise self._error(ParseErrorKind.ExpectedToken("body", body_close),
                              "body closer tag")
        self._expect("RBrace", "body closer close")
        return block

    def _parse_sigil_body(self) -> Expr:
        """What: Brace-delimited sigil body `{ op-line* }` -> Expr.Block."""
        self._expect("LBrace", "sigil body")
        block = self._parse_sigil_body_block()
        self._expect("RBrace", "sigil body")
        return block

    # -----------------------------------------------------------------
    # SIGIL declaration blocks: {fn:}/{struct:}/{enum:}/{impl:}/{trait:}/
    # {const:}/{static:}/{type:}/{use:}/{extern:}
    # -----------------------------------------------------------------

    def _parse_fn_block(self, vis: Visibility, start_span: Span,
                        allow_decl: bool = False) -> Item:
        """What: `{fn: NAME} ... {/fn: NAME}` -> Item.FnItem (parse_fn twin)."""
        self._expect("LBrace", "fn block open")
        self._expect("Fn", "fn block tag")
        self._expect("Colon", "fn block tag separator")
        name = self._expect_ident("fn block name")
        generics = self._parse_generics()
        self._expect("RBrace", "fn block tag close")

        params: List[Param] = []
        if self._check("LBrace"):
            p1 = self._peek_at(1).kind
            is_params = p1.tag == "Ident" and p1.value == "params"
            if is_params:
                self._advance()  # '{'
                self._advance()  # Ident("params")
                self._expect("RBrace", "params tag close")
                while self._check("At"):
                    is_self_recv = self._peek_at(1).kind.tag == "Self_"
                    if is_self_recv:
                        self._advance()  # '@'
                        self._advance()  # Self_ ('self')
                        self._expect("DoubleColon", "self receiver separator")
                        rkind = self._expect_ident("self receiver kind")
                        self._expect("Colon", "self receiver terminator")
                        if rkind == "refself":
                            params.append(Param(is_ref_self=True))
                        elif rkind == "refmutself":
                            params.append(Param(is_ref_mut_self=True))
                        elif rkind == "selfval":
                            params.append(Param(is_self=True))
                        elif rkind == "mutself":
                            params.append(Param(is_mut_self=True))
                        else:
                            raise self._error(ParseErrorKind.ExpectedToken(
                                "refself|refmutself|selfval|mutself", rkind),
                                "self receiver kind")
                        continue
                    self._advance()  # '@'
                    # What: optional `mut` marker on a by-value sigil parameter --
                    #       `@mut n :: i32 :`, mirroring Rust's `mut n: i32`.
                    # Why:  TRI-REPRESENTATIONAL PARITY -- see the twin in
                    #       parser.ub for the full rationale. Sigil could not SPELL a
                    #       by-value mut param at all; this closes that gap.
                    # NOTE: the flags are passed EXPLICITLY here rather than left to
                    #       IdentPat's defaults. The twins previously differed in FORM
                    #       at exactly this line (.ub passed `false false`, .py relied
                    #       on defaults), and an implicit default is precisely how the
                    #       param_count zero-vs-absent defect hid.
                    pmut = self._eat("Mut") is not None
                    pname = self._expect_ident("param name")
                    self._expect("DoubleColon", "param type separator")
                    pty = self._parse_type()
                    self._expect("Colon", "param field terminator")
                    ppat = Pattern.IdentPat(name=pname, is_mut=pmut, is_ref=False)
                    params.append(Param(pattern=ppat, ty=pty))
                self._expect("LBrace", "params closer open")
                self._expect("Slash", "params closer slash")
                pclose = self._expect_ident("params closer tag")
                if pclose != "params":
                    raise self._error(ParseErrorKind.ExpectedToken("params", pclose),
                                      "params closer tag")
                self._expect("RBrace", "params closer close")

        ret_type: Optional[Type] = None
        if self._check("At"):
            p1 = self._peek_at(1).kind
            is_ret = p1.tag == "Ident" and p1.value == "ret"
            if is_ret:
                self._advance()  # '@'
                self._advance()  # Ident("ret")
                self._expect("DoubleColon", "ret type separator")
                ret_type = self._parse_type()
                self._expect("Colon", "ret field terminator")

        # A body-LESS `{fn:}` (signature immediately followed by the `{/fn}` closer:
        # LBrace + Slash peek) is a DECLARATION -> body None. This holds for a trait
        # method decl, a `builtin fn f();`, and a bare `fn f();` alike. The compiler
        # source has 17 body=None fns and ZERO empty-body `fn f() {}` (Block([])) fns,
        # so a body-less block never needs an empty-Block body. A fn WITH a body has a
        # weight (@/~/!) or a `{flow`/nested-item `{` (peek Ident, not Slash) next, so
        # is_decl is False for it. (parser.ub gates this on allow_decl, forcing free/
        # impl body-less blocks to Block([]) -- which mis-parses `builtin fn` decls;
        # the gate is dropped here so the whole source round-trips.)
        # `allow_decl` is retained in the signature for caller compatibility.
        at_brace = self._check("LBrace")
        slash_next = self._peek_at(1).kind.tag == "Slash"
        is_decl = at_brace and slash_next
        if is_decl:
            body: Optional[Expr] = None
        else:
            body = self._parse_sigil_body_block()

        self._expect("LBrace", "fn block closer open")
        self._expect("Slash", "fn block closer slash")
        self._expect("Fn", "fn block closer tag")
        self._expect("Colon", "fn block closer separator")
        close_name = self._expect_ident("fn block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "fn block closer name")
        self._expect("RBrace", "fn block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_fn = ItemFn(name=name, generics=generics, params=params,
                         ret_type=ret_type, body=body, vis=vis,
                         is_async=False, span=span)
        return Item.FnItem(item_fn, span)

    def _parse_struct_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{struct: NAME} ... {/struct: NAME}` -> Item.StructItem (parse_struct twin)."""
        self._expect("LBrace", "struct block open")
        self._expect("Struct", "struct block tag")
        self._expect("Colon", "struct block tag separator")
        name = self._expect_ident("struct block name")
        generics = self._parse_generics()
        self._expect("RBrace", "struct block tag close")

        fields: List[Field] = []
        is_tuple = False
        if self._check("At"):
            is_tuple = self._peek_at(1).kind.tag == "LParen"
        if is_tuple:
            while self._check("At"):
                self._advance()  # '@'
                self._expect("LParen", "tuple struct field open")
                fty = self._parse_type()
                self._expect("RParen", "tuple struct field close")
                fields.append(Field(name=None, ty=fty,
                                    vis=Visibility(is_pub=False)))
        else:
            while self._check("At"):
                self._advance()  # '@'
                fname = self._expect_ident("struct field name")
                self._expect("DoubleColon", "struct field type separator")
                fty = self._parse_type()
                self._expect("Colon", "struct field terminator")
                fields.append(Field(name=fname, ty=fty,
                                    vis=Visibility(is_pub=False)))

        self._expect("LBrace", "struct block closer open")
        self._expect("Slash", "struct block closer slash")
        self._expect("Struct", "struct block closer tag")
        self._expect("Colon", "struct block closer separator")
        close_name = self._expect_ident("struct block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "struct block closer name")
        self._expect("RBrace", "struct block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        # A `@( T )`-field block is a tuple struct; a `@f :: T :`-field block is named;
        # a FIELDLESS block is a UNIT struct (`struct S;`) -- parser.py's rust-surface
        # builds kind="unit" for it. The compiler source has 5 unit structs and ZERO
        # empty-named structs, and the emitter renders both alike, so a fieldless block
        # is unambiguously a unit struct. (parser.ub builds Named-empty here, which is
        # ELF-equal but AST-different; "unit" matches the rust-surface AST for the gate.)
        if is_tuple:
            kind = "tuple"
        elif fields:
            kind = "named"
        else:
            kind = "unit"
        item = ItemStruct(name=name, generics=generics, fields=fields,
                          kind=kind, vis=vis, span=span)
        return Item.StructItem(item, span)

    def _parse_const_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{const: NAME} @ :: TYPE : VALUE {/const: NAME}` -> Item.ConstItem."""
        self._expect("LBrace", "const block open")
        self._expect("Const", "const block tag")
        self._expect("Colon", "const block tag separator")
        name = self._expect_ident("const block name")
        self._expect("RBrace", "const block tag close")

        self._expect("At", "const block value weight")
        self._expect("DoubleColon", "const block type separator")
        ty = self._parse_type()
        self._expect("Colon", "const block value separator")
        value = self._parse_sigil_rhs()

        self._expect("LBrace", "const block closer open")
        self._expect("Slash", "const block closer slash")
        self._expect("Const", "const block closer tag")
        self._expect("Colon", "const block closer separator")
        close_name = self._expect_ident("const block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "const block closer name")
        self._expect("RBrace", "const block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemConst(name=name, ty=ty, value=value, vis=vis, span=span)
        return Item.ConstItem(item, span)

    def _parse_static_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{static [mut]: NAME} @ :: TYPE : VALUE {/static: NAME}` -> Item.StaticItem."""
        self._expect("LBrace", "static block open")
        self._expect("Static", "static block tag")
        is_mut = self._eat("Mut") is not None
        self._expect("Colon", "static block tag separator")
        name = self._expect_ident("static block name")
        self._expect("RBrace", "static block tag close")

        self._expect("At", "static block value weight")
        self._expect("DoubleColon", "static block type separator")
        ty = self._parse_type()
        self._expect("Colon", "static block value separator")
        value = self._parse_sigil_rhs()

        self._expect("LBrace", "static block closer open")
        self._expect("Slash", "static block closer slash")
        self._expect("Static", "static block closer tag")
        self._expect("Colon", "static block closer separator")
        close_name = self._expect_ident("static block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "static block closer name")
        self._expect("RBrace", "static block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemStatic(name=name, ty=ty, value=value, is_mut=is_mut,
                          vis=vis, span=span)
        return Item.StaticItem(item, span)

    def _parse_enum_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{enum: NAME} ... {/enum: NAME}` -> Item.EnumItem (parse_enum twin)."""
        self._expect("LBrace", "enum block open")
        self._expect("Enum", "enum block tag")
        self._expect("Colon", "enum block tag separator")
        name = self._expect_ident("enum block name")
        generics = self._parse_generics()
        self._expect("RBrace", "enum block tag close")

        variants: List[Variant] = []
        while self._check("At"):
            vstart = self._current_span()
            self._advance()  # '@'
            vname = self._expect_ident("variant name")
            if self._check("LParen"):
                self._advance()  # '('
                vfields: List[Field] = []
                while not self._check("RParen") and not self._at_eof():
                    fty = self._parse_type()
                    # parser.ub sets vis=Visibility(is_pub=False) on tuple-variant fields;
                    # match its exact Field value (canon self-compiled by parser.ub ->
                    # canon==stage2). (Diverges from parser.py's rust-surface, vis=None.)
                    vfields.append(Field(name=None, ty=fty,
                                        vis=Visibility(is_pub=False)))
                    if self._eat("Comma") is None:
                        break
                self._expect("RParen", "tuple variant")
                self._expect("Colon", "variant terminator")
                variants.append(Variant(name=vname, fields=vfields,
                                        discriminant=None, kind="tuple",
                                        span=vstart))
            elif self._check("LBrace"):
                self._advance()  # '{'
                vfields = []
                while self._check("At"):
                    self._advance()  # '@'
                    fname = self._expect_ident("struct variant field name")
                    self._expect("DoubleColon", "struct variant field type separator")
                    fty = self._parse_type()
                    self._expect("Colon", "struct variant field terminator")
                    vfields.append(Field(name=fname, ty=fty,
                                        vis=Visibility(is_pub=False)))
                self._expect("RBrace", "struct variant close")
                self._expect("Colon", "variant terminator")
                variants.append(Variant(name=vname, fields=vfields,
                                        discriminant=None, kind="struct",
                                        span=vstart))
            elif self._check("Eq"):
                self._advance()  # '='
                disc = self._parse_sigil_operand()
                self._expect("Colon", "variant terminator")
                variants.append(Variant(name=vname, fields=[],
                                        discriminant=disc, kind="unit",
                                        span=vstart))
            else:
                self._expect("Colon", "variant terminator")
                variants.append(Variant(name=vname, fields=[],
                                        discriminant=None, kind="unit",
                                        span=vstart))

        self._expect("LBrace", "enum block closer open")
        self._expect("Slash", "enum block closer slash")
        self._expect("Enum", "enum block closer tag")
        self._expect("Colon", "enum block closer separator")
        close_name = self._expect_ident("enum block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "enum block closer name")
        self._expect("RBrace", "enum block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemEnum(name=name, generics=generics, variants=variants,
                        vis=vis, span=span)
        return Item.EnumItem(item, span)

    def _parse_impl_block(self, start_span: Span) -> Item:
        """What: `{impl: TYPE} ... {/impl: TYPE}` -> Item.ImplItem (parse_impl twin)."""
        self._expect("LBrace", "impl block open")
        self._expect("Impl", "impl block tag")
        self._expect("Colon", "impl block tag separator")
        generics = self._parse_generics()
        cur = self._current().kind
        tag_name = cur.value if cur.tag == "Ident" else ""
        first_type = self._parse_type()
        if self._eat("For"):
            trait_path = first_type.data if first_type.tag == "Path" else None
            self_type = self._parse_type()
        else:
            trait_path = None
            self_type = first_type
        self._expect("RBrace", "impl block tag close")

        items: List[Item] = []
        while True:
            ivis = self._parse_visibility()
            if not self._check("LBrace"):
                break
            istart = self._current_span()
            p1_tag = self._peek_at(1).kind.tag
            if p1_tag == "Fn":
                items.append(self._parse_fn_block(ivis, istart, allow_decl=False))
            elif p1_tag == "Const":
                items.append(self._parse_const_block(ivis, istart))
            else:
                break

        self._expect("LBrace", "impl block closer open")
        self._expect("Slash", "impl block closer slash")
        self._expect("Impl", "impl block closer tag")
        self._expect("Colon", "impl block closer separator")
        cur2 = self._current().kind
        close_name = cur2.value if cur2.tag == "Ident" else ""
        self._parse_type()  # closer type (re-parsed; leading ident matched)
        if close_name != tag_name:
            raise self._error(ParseErrorKind.ExpectedToken(tag_name, close_name),
                              "impl block closer type")
        self._expect("RBrace", "impl block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemImpl(generics=generics, trait_path=trait_path,
                        self_type=self_type, items=items, span=span)
        return Item.ImplItem(item, span)

    def _parse_trait_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{trait: NAME} ... {/trait: NAME}` -> Item.TraitItem (parse_trait twin)."""
        self._expect("LBrace", "trait block open")
        self._expect("Trait", "trait block tag")
        self._expect("Colon", "trait block tag separator")
        name = self._expect_ident("trait block name")
        generics = self._parse_generics()
        self._expect("RBrace", "trait block tag close")

        supertraits: List[Path] = []
        items: List[Item] = []
        while self._check("LBrace"):
            is_method = self._peek_at(1).kind.tag == "Fn"
            if not is_method:
                break
            mstart = self._current_span()
            mvis = Visibility(is_pub=False)
            items.append(self._parse_fn_block(mvis, mstart, allow_decl=True))

        self._expect("LBrace", "trait block closer open")
        self._expect("Slash", "trait block closer slash")
        self._expect("Trait", "trait block closer tag")
        self._expect("Colon", "trait block closer separator")
        close_name = self._expect_ident("trait block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "trait block closer name")
        self._expect("RBrace", "trait block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemTrait(name=name, generics=generics, supertraits=supertraits,
                         items=items, vis=vis, span=span)
        return Item.TraitItem(item, span)

    def _parse_type_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{type: NAME} [@alias :: TYPE :] {/type: NAME}` -> Item.TypeItem."""
        self._expect("LBrace", "type block open")
        self._expect("Type", "type block tag")
        self._expect("Colon", "type block tag separator")
        name = self._expect_ident("type block name")
        generics = self._parse_generics()
        self._expect("RBrace", "type block tag close")

        ty: Optional[Type] = None
        if self._check("At"):
            self._advance()  # '@'
            self._expect_ident("type alias marker")
            self._expect("DoubleColon", "type alias type separator")
            ty = self._parse_type()
            self._expect("Colon", "type alias terminator")

        self._expect("LBrace", "type block closer open")
        self._expect("Slash", "type block closer slash")
        self._expect("Type", "type block closer tag")
        self._expect("Colon", "type block closer separator")
        close_name = self._expect_ident("type block closer name")
        if close_name != name:
            raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                              "type block closer name")
        self._expect("RBrace", "type block closer close")

        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item = ItemType(name=name, generics=generics, ty=ty, vis=vis, span=span)
        return Item.TypeItem(item, span)

    def _parse_use_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{use: <use-tree>}` -> Item.UseItem (reuses the Rust-surface _parse_use_tree)."""
        self._expect("LBrace", "use block open")
        self._expect("Use", "use block tag")
        self._expect("Colon", "use block tag separator")
        item_use = self._parse_use_tree()
        self._expect("RBrace", "use block close")
        item_use.vis = vis
        end_span = self._current_span()
        span = self._merge_spans(start_span, end_span)
        item_use.span = span
        return Item.UseItem(item_use, span)

    def _parse_extern_block(self, vis: Visibility, start_span: Span) -> Item:
        """What: `{extern: fn|static ...}` -> Item.ExternFnItem / Item.ExternStaticItem."""
        self._expect("LBrace", "extern block open")
        self._expect("Extern", "extern block tag")
        self._expect("Colon", "extern block tag separator")
        is_fn = self._check("Fn")
        if is_fn:
            self._advance()  # Fn keyword
            name = self._expect_ident("extern fn name")
            self._expect("RBrace", "extern block tag close")

            params: List[Param] = []
            if self._check("LBrace"):
                p1 = self._peek_at(1).kind
                is_params = p1.tag == "Ident" and p1.value == "params"
                if is_params:
                    self._advance()  # '{'
                    self._advance()  # Ident("params")
                    self._expect("RBrace", "extern params tag close")
                    while self._check("At"):
                        self._advance()  # '@'
                        pname = self._expect_ident("extern param name")
                        self._expect("DoubleColon", "extern param type separator")
                        pty = self._parse_type()
                        self._expect("Colon", "extern param field terminator")
                        ppat = Pattern.IdentPat(name=pname)
                        params.append(Param(pattern=ppat, ty=pty))
                    self._expect("LBrace", "extern params closer open")
                    self._expect("Slash", "extern params closer slash")
                    pclose = self._expect_ident("extern params closer tag")
                    if pclose != "params":
                        raise self._error(ParseErrorKind.ExpectedToken("params", pclose),
                                          "extern params closer tag")
                    self._expect("RBrace", "extern params closer close")

            ret_type: Optional[Type] = None
            if self._check("At"):
                p1 = self._peek_at(1).kind
                is_ret = p1.tag == "Ident" and p1.value == "ret"
                if is_ret:
                    self._advance()  # '@'
                    self._advance()  # Ident("ret")
                    self._expect("DoubleColon", "extern ret type separator")
                    ret_type = self._parse_type()
                    self._expect("Colon", "extern ret field terminator")

            self._expect("LBrace", "extern block closer open")
            self._expect("Slash", "extern block closer slash")
            self._expect("Extern", "extern block closer tag")
            self._expect("Colon", "extern block closer separator")
            close_name = self._expect_ident("extern block closer name")
            if close_name != name:
                raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                                  "extern block closer name")
            self._expect("RBrace", "extern block closer close")

            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item = ItemExternFn(name=name, abi="C", params=params,
                                ret_type=ret_type, body=None, vis=vis, span=span)
            return Item.ExternFnItem(item, span)
        else:
            self._expect("Static", "extern block static tag")
            is_mut = self._eat("Mut") is not None
            name = self._expect_ident("extern static name")
            self._expect("RBrace", "extern block tag close")

            self._expect("At", "extern static value weight")
            self._expect("DoubleColon", "extern static type separator")
            ty = self._parse_type()
            self._expect("Colon", "extern static field terminator")

            self._expect("LBrace", "extern block closer open")
            self._expect("Slash", "extern block closer slash")
            self._expect("Extern", "extern block closer tag")
            self._expect("Colon", "extern block closer separator")
            close_name = self._expect_ident("extern block closer name")
            if close_name != name:
                raise self._error(ParseErrorKind.ExpectedToken(name, close_name),
                                  "extern block closer name")
            self._expect("RBrace", "extern block closer close")

            end_span = self._current_span()
            span = self._merge_spans(start_span, end_span)
            item = ItemExternStatic(name=name, abi="C", ty=ty, is_mut=is_mut,
                                    vis=vis, span=span)
            return Item.ExternStaticItem(item, span)

    # -----------------------------------------------------------------
    # SIGIL op-line RHS / operand forms
    # -----------------------------------------------------------------

    def _parse_sigil_rhs(self) -> Expr:
        """What: `(OP)? operand*` -> Binary(op, l, r) or a single operand."""
        cur = self._current().kind
        op = _sigil_op_to_binop(cur.value) if cur.tag == "Ident" else None
        if op is not None:
            # An op-head consumes TWO operands. If the token AFTER the op-name cannot
            # start an operand, the "op-name" is a bare VARIABLE named like an operator
            # (e.g. a local `lt`/`gt`) -> parse it as a leaf, not a Binary. (parser.ub
            # over-eagerly treats any leading op-name as an operator, which mis-parses a
            # `return lt;`-style bare reference; the lookahead disambiguates.)
            p1 = self._peek_at(1).kind
            if p1.tag == "LBrace":
                p2 = self._peek_at(2).kind
                starts = p2.tag == "Ident" and p2.value == "body"
            else:
                starts = p1.tag in _SIGIL_OPERAND_START_TAGS
            if starts:
                self._advance()  # consume the OP ident
                lhs = self._parse_sigil_operand()
                rhs = self._parse_sigil_operand()
                return Expr.Binary(op=op, lhs=lhs, rhs=rhs)
        return self._parse_sigil_operand()

    def _parse_sigil_operand(self) -> Expr:
        """What: A LEAF, a `{body}` block value, or a parenthesized prefix form."""
        if self._check("LBrace"):
            return self._parse_sigil_flow_body()
        if self._check("LParen"):
            self._expect("LParen", "sigil nested op-expr open")
            cur = self._current().kind
            head = cur.value if cur.tag == "Ident" else ""
            op = _sigil_op_to_binop(head)
            if op is not None:
                self._advance()  # consume the OP ident
                lhs = self._parse_sigil_operand()
                rhs = self._parse_sigil_operand()
                self._expect("RParen", "sigil nested op-expr close")
                return Expr.Binary(op=op, lhs=lhs, rhs=rhs)
            # `ref`/`if`/`match`/`return`/`continue`/`break` are KEYWORDS (empty head).
            if self._check("Ref"):
                self._advance()  # `ref` keyword
                return self._parse_sigil_ref(False)
            elif self._check("If"):
                self._advance()  # `if` keyword
                return self._parse_sigil_if_operand()
            elif self._check("Match"):
                self._advance()  # `match` keyword
                return self._parse_sigil_match_operand()
            elif self._check("Return"):
                self._advance()  # `return` keyword
                return self._parse_sigil_return_operand()
            elif self._check("Continue"):
                self._advance()  # `continue` keyword
                return self._parse_sigil_continue_operand()
            elif self._check("Break"):
                self._advance()  # `break` keyword
                return self._parse_sigil_break_operand()
            elif head == "field":
                self._advance()
                return self._parse_sigil_field()
            elif head == "call":
                self._advance()
                return self._parse_sigil_method()
            elif head == "fcall":
                self._advance()
                return self._parse_sigil_fcall()
            elif head == "new":
                self._advance()
                return self._parse_sigil_structlit()
            elif head == "index":
                self._advance()
                return self._parse_sigil_index()
            elif head == "cast":
                self._advance()
                return self._parse_sigil_cast()
            elif head == "arr":
                self._advance()
                return self._parse_sigil_array()
            elif head == "tuple":
                self._advance()
                return self._parse_sigil_tuple()
            elif head == "neg":
                self._advance()
                return self._parse_sigil_unary(UnaryOp.Neg())
            elif head == "not":
                self._advance()
                return self._parse_sigil_unary(UnaryOp.Not())
            elif head == "deref":
                self._advance()
                return self._parse_sigil_unary(UnaryOp.Deref())
            elif head == "refmut":
                self._advance()
                return self._parse_sigil_ref(True)
            elif head == "range":
                self._advance()
                return self._parse_sigil_range(False)
            elif head == "rangeinc":
                self._advance()
                return self._parse_sigil_range(True)
            elif head == "try":
                self._advance()
                return self._parse_sigil_try()
            elif head == "mac":
                self._advance()
                return self._parse_sigil_mac()
            elif head == "closure":
                self._advance()
                return self._parse_sigil_closure()
            elif head == "assign":
                self._advance()
                return self._parse_sigil_assign()
            else:
                raise self._error(
                    ParseErrorKind.ExpectedExpression(self._current_tag()),
                    "sigil nested op-expr operator")
        else:
            return self._parse_sigil_leaf()

    def _parse_sigil_field(self) -> Expr:
        """What: `(field base name)` -> Expr.FieldAccess (parse_dot_expr twin)."""
        base = self._parse_sigil_operand()
        cur = self._current().kind
        if cur.tag == "IntLit":
            name = str(cur.value)  # tuple index .0/.1/... (matches str(tok.value))
            self._advance()
        elif cur.tag == "Ident":
            name = self._expect_ident("sigil field name")
        else:
            raise self._error(ParseErrorKind.ExpectedIdent(self._current_tag()),
                              "sigil field name")
        self._expect("RParen", "sigil field close")
        return Expr.FieldAccess(expr=base, name=name)

    def _parse_sigil_method(self) -> Expr:
        """What: `(call recv method arg*)` -> Expr.MethodCall."""
        recv = self._parse_sigil_operand()
        method = self._expect_ident("sigil method name")
        args: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            args.append(self._parse_sigil_operand())
        self._expect("RParen", "sigil method close")
        return Expr.MethodCall(receiver=recv, method=method, args=args)

    def _parse_sigil_fcall(self) -> Expr:
        """What: `(fcall fn arg*)` -> Expr.Call."""
        callee = self._parse_sigil_leaf()
        args: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            args.append(self._parse_sigil_operand())
        self._expect("RParen", "sigil fcall close")
        return Expr.Call(func=callee, args=args)

    def _parse_sigil_mac(self) -> Expr:
        """What: `(mac name arg*)` -> Expr.Call (parse_macro_call twin)."""
        macro_path = self._parse_sigil_leaf()
        args: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            args.append(self._parse_sigil_operand())
        self._expect("RParen", "sigil mac close")
        desugared = self._desugar_assert_macro(macro_path, args, None)
        if desugared is not None:
            return desugared
        desugared = self._desugar_panic_macro(macro_path, args, None)
        if desugared is not None:
            return desugared
        return Expr.Call(func=macro_path, args=args)

    def _parse_sigil_closure(self) -> Expr:
        """What: `(closure param* : body)` -> Expr.ClosureExpr."""
        params: List[Param] = []
        while not self._check("Colon") and not self._at_eof():
            if self._check("Underscore"):
                self._advance()  # '_'
                wpty: Optional[Type] = None
                if self._eat("DoubleColon") is not None:
                    wpty = self._parse_type()
                params.append(Param(pattern=Pattern.Wildcard(), ty=wpty))
                continue
            pname = self._expect_ident("sigil closure param name")
            pty: Optional[Type] = None
            if self._eat("DoubleColon") is not None:
                pty = self._parse_type()
            ppat = Pattern.IdentPat(name=pname)
            params.append(Param(pattern=ppat, ty=pty))
        self._expect("Colon", "sigil closure params-body separator")
        body = self._parse_sigil_operand()
        self._expect("RParen", "sigil closure close")
        return Expr.ClosureExpr(params=params, ret_ty=None, body=body,
                                is_move=False, is_async=False)

    def _parse_sigil_structlit(self) -> Expr:
        """
        What: `(new path (field val)*)` -> Expr.StructExpr.
        Why:  fields are (name, value) TUPLES to match the Rust-surface
              _parse_struct_literal (NOT parser.ub's FieldExpr objects).
        """
        path = self._parse_path()
        fields: List[Tuple[str, Expr]] = []
        while not self._check("RParen") and not self._at_eof():
            name = self._expect_ident("sigil struct-literal field name")
            value = self._parse_sigil_operand()
            fields.append((name, value))
        self._expect("RParen", "sigil struct-literal close")
        return Expr.StructExpr(path=path, fields=fields, base=None)

    def _parse_sigil_index(self) -> Expr:
        """What: `(index base idx)` -> Expr.Index."""
        base = self._parse_sigil_operand()
        index = self._parse_sigil_operand()
        self._expect("RParen", "sigil index close")
        return Expr.Index(expr=base, index=index)

    def _parse_sigil_cast(self) -> Expr:
        """What: `(cast val ty)` -> Expr.AsExpr."""
        val = self._parse_sigil_operand()
        ty = self._parse_type()
        self._expect("RParen", "sigil cast close")
        return Expr.AsExpr(expr=val, ty=ty)

    def _parse_sigil_array(self) -> Expr:
        """What: `(arr elem*)` -> Expr.ArrayExpr."""
        elems: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            elems.append(self._parse_sigil_operand())
        self._expect("RParen", "sigil array close")
        return Expr.ArrayExpr(elems)

    def _parse_sigil_tuple(self) -> Expr:
        """What: `(tuple elem*)` -> Expr.TupleExpr."""
        elems: List[Expr] = []
        while not self._check("RParen") and not self._at_eof():
            elems.append(self._parse_sigil_operand())
        self._expect("RParen", "sigil tuple close")
        return Expr.TupleExpr(elems)

    def _parse_sigil_if_operand(self) -> Expr:
        """What: `(if cond then [else])` -> Expr.IfExpr (inline value form)."""
        cond = self._parse_sigil_operand()
        if self._check("LBrace"):
            then_blk = self._parse_sigil_flow_body()
        else:
            then_op = self._parse_sigil_operand()
            then_blk = Expr.Block(stmts=[], expr=then_op)
        else_blk: Optional[Expr] = None
        if self._check("RParen"):
            else_blk = None
        elif self._check("LBrace"):
            else_blk = self._parse_sigil_flow_body()
        else:
            else_op = self._parse_sigil_operand()
            else_blk = Expr.Block(stmts=[], expr=else_op)
        self._expect("RParen", "sigil if-operand close")
        return Expr.IfExpr(cond=cond, then_block=then_blk, else_block=else_blk)

    def _parse_sigil_match_operand(self) -> Expr:
        """What: `(match scrut (arm pat body)+)` -> Expr.MatchExpr (inline value form)."""
        scrut = self._parse_sigil_operand()
        arms: List[Arm] = []
        while self._check("LParen"):
            self._advance()  # '('
            arm_head = self._expect_ident("sigil match-operand arm head")
            if arm_head != "arm":
                raise self._error(ParseErrorKind.ExpectedToken("arm", arm_head),
                                  "sigil match-operand arm head")
            # PAT ( '|' PAT )* BODY, space-separated with NO delimiter between PAT and BODY.
            # Collect or-pattern alternatives (`A | B | C`, mirroring the block-flow match),
            # then the body. Each alternative uses the payload/body backtrack helper: a
            # unit-variant PAT (`None`) followed by an operand BODY that begins with `(`
            # (`(tuple 0 0)`) would otherwise be greedily mis-read as a tuple-struct payload.
            # (The block-flow match form has `~body :`/`{body}` delimiters, so only this
            # inline operand arm needs the disambiguation.)
            or_pats: List[Pattern] = []
            or_pats.append(self._parse_sigil_arm_pattern_one())
            while self._eat("Pipe") is not None:
                or_pats.append(self._parse_sigil_arm_pattern_one())
            pat = Pattern.OrPat(or_pats) if len(or_pats) > 1 else or_pats[0]
            if self._check("LBrace"):
                body = self._parse_sigil_flow_body()
            else:
                body = self._parse_sigil_operand()
            self._expect("RParen", "sigil match-operand arm close")
            arms.append(Arm(pattern=pat, guard=None, body=body, span=None))
        self._expect("RParen", "sigil match-operand close")
        return Expr.MatchExpr(expr=scrut, arms=arms)

    def _parse_sigil_arm_pattern_one(self) -> Pattern:
        """
        What: One or-alternative of an inline-match-arm pattern. Tries the greedy
              _parse_sigil_pattern; on failure (a unit-variant path whose following `(...)`
              is the arm BODY, not a payload) backtracks and reads a bare path/leaf.
        Why:  greedy-success is always correct (a body `(...)` is space-separated with an
              operand head and never parses as a comma-separated pattern payload).
        """
        saved_pos = self._pos
        saved_errc = len(self._errors)
        try:
            return self._parse_sigil_pattern()
        except ParseError:
            self._pos = saved_pos
            del self._errors[saved_errc:]
            return self._parse_sigil_arm_atom_pattern()

    def _parse_sigil_arm_atom_pattern(self) -> Pattern:
        """
        What: Inline-match-arm fallback -- parse PAT as a bare leaf/path pattern WITHOUT
              consuming a trailing `(...)`/`{...}` (which is the arm BODY, not a payload).
        Why:  Reached only when the greedy _parse_sigil_pattern over-read the body-parens as
              a tuple-struct payload and failed; the pattern is therefore a bare path/leaf.
        """
        cur = self._current().kind
        tag = cur.tag
        if tag == "Underscore":
            self._advance()
            return Pattern.Wildcard()
        if tag == "IntLit":
            v = cur.value; suffix = cur.suffix; self._advance(); return Pattern.LitPat(LitKind.Int(v, suffix))
        if tag == "FloatLit":
            v = cur.value; self._advance(); return Pattern.LitPat(LitKind.Float(v))
        if tag == "CharLit":
            v = cur.value; self._advance(); return Pattern.LitPat(LitKind.Char(v))
        if tag == "ByteLit":
            v = cur.value; self._advance(); return Pattern.LitPat(LitKind.Byte(v))
        if tag == "StringLit":
            v = cur.value; self._advance(); return Pattern.LitPat(LitKind.String_(v))
        if tag == "True":
            self._advance(); return Pattern.LitPat(LitKind.Bool(True))
        if tag == "False":
            self._advance(); return Pattern.LitPat(LitKind.Bool(False))
        if tag == "Ident":
            bn = cur.value
            path = self._parse_path()
            if len(path.segments) > 1:
                return Pattern.PathPat(path)
            elif _ident_is_pascal_case(bn):
                return Pattern.PathPat(path)
            else:
                return Pattern.IdentPat(name=bn)
        raise self._error(ParseErrorKind.ExpectedPattern(tag),
                          "sigil match-operand arm pattern")

    def _parse_sigil_return_operand(self) -> Expr:
        """What: `(return operand?)` -> Expr.ReturnExpr."""
        val: Optional[Expr] = None
        if not self._check("RParen"):
            val = self._parse_sigil_operand()
        self._expect("RParen", "sigil return-operand close")
        return Expr.ReturnExpr(expr=val)

    def _parse_sigil_continue_operand(self) -> Expr:
        """What: `(continue)` -> Expr.ContinueExpr."""
        self._expect("RParen", "sigil continue-operand close")
        return Expr.ContinueExpr(label=None)

    def _parse_sigil_break_operand(self) -> Expr:
        """What: `(break operand?)` -> Expr.BreakExpr."""
        val: Optional[Expr] = None
        if not self._check("RParen"):
            val = self._parse_sigil_operand()
        self._expect("RParen", "sigil break-operand close")
        return Expr.BreakExpr(expr=val, label=None)

    def _parse_sigil_assign(self) -> Expr:
        """What: `(assign place value)` -> Expr.AssignExpr (VALUE form)."""
        place = self._parse_sigil_operand()
        value = self._parse_sigil_operand()
        self._expect("RParen", "sigil assign close")
        return Expr.AssignExpr(lhs=place, rhs=value)

    def _parse_sigil_unary(self, op: UnaryOp) -> Expr:
        """What: `(neg|not|deref operand)` -> Expr.Unary."""
        inner = self._parse_sigil_operand()
        self._expect("RParen", "sigil unary close")
        return Expr.Unary(op=op, expr=inner)

    def _parse_sigil_ref(self, is_mut: bool) -> Expr:
        """What: `(ref|refmut operand)` -> Expr.RefExpr."""
        inner = self._parse_sigil_operand()
        self._expect("RParen", "sigil ref close")
        return Expr.RefExpr(expr=inner, is_mut=is_mut)

    def _parse_sigil_range(self, inclusive: bool) -> Expr:
        """What: `(range|rangeinc lo hi)` -> Expr.RangeExpr (`_` bound -> None)."""
        if self._check("Underscore"):
            self._advance()
            lo: Optional[Expr] = None
        else:
            lo = self._parse_sigil_operand()
        if self._check("Underscore"):
            self._advance()
            hi: Optional[Expr] = None
        else:
            hi = self._parse_sigil_operand()
        self._expect("RParen", "sigil range close")
        return Expr.RangeExpr(lo=lo, hi=hi, inclusive=inclusive)

    def _parse_sigil_try(self) -> Expr:
        """What: `(try operand)` -> Expr.TryExpr (prefix form of postfix `?`)."""
        inner = self._parse_sigil_operand()
        self._expect("RParen", "sigil try close")
        return Expr.TryExpr(inner)

    def _parse_sigil_leaf(self) -> Expr:
        """What: An int/string/float/char/byte/bytestring/bool literal or a path leaf."""
        cur = self._current().kind
        tag = cur.tag
        if tag == "IntLit":
            val = cur.value
            suffix = cur.suffix
            self._advance()
            return Expr.Lit(LitKind.Int(val, suffix))
        if tag == "StringLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.String_(val))
        if tag == "FloatLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.Float(val))
        if tag == "CharLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.Char(val))
        if tag == "ByteLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.Byte(val))
        if tag == "ByteStringLit":
            val = cur.value
            self._advance()
            return Expr.Lit(LitKind.ByteString(val))
        if tag == "True":
            self._advance()
            return Expr.Lit(LitKind.Bool(True))
        if tag == "False":
            self._advance()
            return Expr.Lit(LitKind.Bool(False))
        # A bare `_` placeholder operand (e.g. a `matches!(x, V(_))` arg emitted as
        # `(fcall V _)`). parser.py's rust-surface _parse_primary maps `_` to a synthetic
        # single-segment PathExpr("_"), so the sigil leaf must build the same node.
        if tag == "Underscore":
            tok = self._advance()
            path = Path(segments=[PathSegment(ident="_", span=tok.span)], span=tok.span)
            return Expr.PathExpr(path, span=tok.span)
        # Path-start leaf: `x`, `Foo::Bar`, `self`, `Self`, `super::..`, `crate::..`,
        # or a global `::..`. Matches parser.py's rust-surface _parse_primary path-start
        # set (parser.ub's sigil leaf omitted Super/Crate/`::`, so a `crate::a::b` path in
        # a method body could not parse).
        if tag in ("Ident", "Self_", "SelfType", "Super", "Crate", "DoubleColon"):
            path = self._parse_path()
            return Expr.PathExpr(path)
        raise self._error(ParseErrorKind.ExpectedExpression(tag),
                          "sigil operand leaf")


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/parser/parser.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.2 (Parser Bootstrap)
# exports: Parser
# sub_parsers: 34 (parse_item, parse_fn, parse_struct, parse_enum, parse_trait,
#   parse_impl, parse_mod, parse_use, parse_const, parse_static, parse_type_alias,
#   parse_generics, parse_trait_bounds, parse_where_clause, parse_stmt, parse_let,
#   parse_expr, parse_expr_prec, parse_unary, parse_primary, parse_block_expr,
#   parse_paren_or_tuple, parse_array_expr, parse_if_expr, parse_while_expr,
#   parse_for_expr, parse_loop_expr, parse_match_expr, parse_match_arm,
#   parse_closure_expr, parse_type, parse_path, parse_pattern, parse_single_pattern)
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
# Lines:      4648
