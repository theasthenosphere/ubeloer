"""
UBELoER v4.0.0 Phase 2.1 -- Lexer Stage 0 Runtime
=====================================================
What: Python-backed recursive-descent lexer for UBELoER source (.ub files).
      Semantically mirrors lexer.ub -- every scanning method and dispatch path
      has a corresponding UBELoER implementation.
Why:  Stage 0 bootstrap. This Python lexer is the working oracle against which
      the Stage 1 self-compiled lexer will be validated. The lexer must be able
      to tokenize its own .ub source (self-tokenization proof point).

Design:
    - Lexer holds input string, position, line, column.
    - next_token() dispatches on the current character to scanning methods.
    - Whitespace and comments are skipped (not emitted as tokens).
    - Keywords are identified by scanning an identifier then doing a dict lookup.
    - Maximal-munch for punctuation: try longest match first.
    - Errors carry LexErrorKind + Span for precise diagnostics.

Owns: Lexer
Depends on: __future__, typing
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from .token import Token, TokenKind, Span
from .error import LexError, LexErrorKind


# =============================================================================
# SECTION 1 -- Keyword Table
# =============================================================================

def _build_keyword_table() -> Dict[str, TokenKind]:
    """
    What: Build the keyword lookup table.
    Why:  After scanning an identifier, we check whether it's a reserved keyword.
          Dict gives O(1) amortized lookup instead of a linear chain of ifs.
    """
    return {
        "fn":       TokenKind.Fn(),
        "let":      TokenKind.Let(),
        "mut":      TokenKind.Mut(),
        "if":       TokenKind.If(),
        "else":     TokenKind.Else(),
        "while":    TokenKind.While(),
        "for":      TokenKind.For(),
        "loop":     TokenKind.Loop(),
        "break":    TokenKind.Break(),
        "continue": TokenKind.Continue(),
        "return":   TokenKind.Return(),
        "struct":   TokenKind.Struct(),
        "enum":     TokenKind.Enum(),
        "trait":    TokenKind.Trait(),
        "impl":     TokenKind.Impl(),
        "mod":      TokenKind.Mod(),
        "pub":      TokenKind.Pub(),
        "use":      TokenKind.Use(),
        "crate":    TokenKind.Crate(),
        "self":     TokenKind.Self_(),
        "Self":     TokenKind.SelfType(),
        "super":    TokenKind.Super(),
        "async":    TokenKind.Async(),
        "await":    TokenKind.Await(),
        "move":     TokenKind.Move(),
        "ref":      TokenKind.Ref(),
        "const":    TokenKind.Const(),
        "static":   TokenKind.Static(),
        "type":     TokenKind.Type(),
        "as":       TokenKind.As(),
        "where":    TokenKind.Where(),
        "dyn":      TokenKind.Dyn(),
        "match":    TokenKind.Match(),
        "in":       TokenKind.In(),
        "true":     TokenKind.True_(),
        "false":    TokenKind.False_(),
        "extern":   TokenKind.Extern(),
    }


# What: Module-level keyword table, built once.
# Why:  Shared across all Lexer instances to avoid repeated construction.
_KEYWORDS: Dict[str, TokenKind] = _build_keyword_table()


# =============================================================================
# SECTION 2 -- Lexer
# =============================================================================

class Lexer:
    """
    What: Recursive-descent lexer for UBELoER source.
    Why:  Converts raw source text into a stream of typed tokens with span
          information. Holds input, position, and line/column tracking.
    """

    __slots__ = ("_input", "_pos", "_line", "_col", "_prev_tag")

    def __init__(self, source: str) -> None:
        """
        What: Create a new Lexer for the given source text.
        Why:  Line and column start at 1 (human convention).
        """
        self._input: str = source
        self._pos: int = 0
        self._line: int = 1
        self._col: int = 1
        # What: Tag of the last emitted token (b10). Lets _scan_number tell a
        #       tuple-index chain `t.0.0` (lexes `.` `0.0` -> the number sits
        #       right after a field-access Dot) from a real float literal. After
        #       a Dot the `.` in a number is NEVER a fractional point.
        self._prev_tag: str = ""

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def _is_manifest_sigil_line(self) -> bool:
        """
        What: True iff the cursor sits on a genuine manifest header line:
              `#` + space-or-letter (the title comment), or a key sigil
              (`! @ * ? ~ >`) immediately followed by an ASCII letter.
        Why:  Manifest header lines have a fixed shape -- `# Title`, `!executable`,
              `@version`, `*author`. A key sigil in a manifest is ALWAYS followed
              by a letter, never a space or operator. So real source operators --
              bare (`!`, `>`, `*` at EOF), space-separated (`! =`, `> >=`), or
              compound (`!=`, `>>`, `*=`) -- fall through to tokenization instead
              of being swallowed as a manifest line.
        """
        ch = self._peek()
        nxt = self._peek_at(1)
        if nxt is None:
            return False
        nxt_is_alpha = nxt.isascii() and nxt.isalpha()
        if ch == "#":
            return nxt_is_alpha or nxt == " "
        return nxt_is_alpha

    def _skip_manifest_header(self) -> None:
        """
        What: Skip the UBELoER manifest header (Block 30) at the start of .ub files.
        Why:  .ub files carry a sigil-weighted manifest header (!executable, !name,
              @version, [description]...[/description], etc.) that the LoER runtime
              and Forge Warrior consume but the executable parser ignores. This method
              advances past all manifest lines so tokenize() begins at the source body.
              Per FEAT-2026-05-26-ubeloer-sigil-retrofit-v01 Phase R.
        """
        while not self._is_at_end():
            line_start = self._pos
            ch = self._peek()
            if ch == "\n":
                self._advance()
                continue
            # What: A manifest sigil line is `<sigil><word>` -- a sigil char
            #       immediately followed by an ASCII letter or a space (e.g.
            #       `!executable`, `@version`, `*author`, `# Title`).
            # Why:  Source bodies that begin with an operator (`#`, `!`, `>`,
            #       `*`, `!=`, `>>`, `*=`, ...) must NOT be mistaken for manifest
            #       lines and swallowed. A bare operator at EOF, or one followed
            #       by another operator char, is real code -- fall through to
            #       tokenization. (Distinguishes the two by the trailing char.)
            if ch in ("#", "!", "@", "*", "?", "~", ">") and self._is_manifest_sigil_line():
                while not self._is_at_end() and self._peek() != "\n":
                    self._advance()
                continue
            if ch == "[":
                rest = self._input[self._pos:]
                if rest.startswith("[/"):
                    while not self._is_at_end() and self._peek() != "\n":
                        self._advance()
                    continue
                for tag in ("description", "notes", "changelog", "directive"):
                    if rest.startswith(f"[{tag}]"):
                        while not self._is_at_end() and self._peek() != "\n":
                            self._advance()
                        end_tag = f"[/{tag}]"
                        while not self._is_at_end():
                            if self._input[self._pos:].startswith(end_tag):
                                while not self._is_at_end() and self._peek() != "\n":
                                    self._advance()
                                break
                            self._advance()
                        break
                else:
                    break
                continue
            if ch == " " or ch == "\t":
                probe = self._input[self._pos:].lstrip()
                p1_alpha = len(probe) >= 2 and probe[1].isascii() and probe[1].isalpha()
                if len(probe) >= 2 and (
                    (probe[0] == "#" and (p1_alpha or probe[1] == " "))
                    or (probe[0] in ("!", "@", "*", "?", "~", ">") and p1_alpha)
                ):
                    while not self._is_at_end() and self._peek() != "\n":
                        self._advance()
                    continue
                if not probe or probe[0] == "\n":
                    self._advance()
                    continue
                break
            break

    def tokenize(self) -> List[Token]:
        """
        What: Consume all tokens from input until EOF.
        Why:  Convenience method -- most callers want the full token stream.
              Stops on first error (raises LexError).
        """
        self._skip_manifest_header()
        tokens: List[Token] = []
        while True:
            tok = self.next_token()
            tokens.append(tok)
            if tok.kind.tag == "Eof":
                break
        return tokens

    def next_token(self) -> Token:
        """
        What: Produce the next token, recording its tag for the next call.
        Why:  b10 -- _scan_number consults self._prev_tag to distinguish a
              tuple-index chain (`t.0.0`) from a float literal. Recording the
              tag here keeps that context correct across every entry path
              (tokenize() and direct next_token() callers alike).
        """
        tok = self._next_token_impl()
        self._prev_tag = tok.kind.tag
        return tok

    def _next_token_impl(self) -> Token:
        """
        What: Produce the next token from the input stream.
        Why:  Core lexer loop. Skips whitespace and comments, then dispatches
              on the current character to the appropriate scanning method.
        """
        self._skip_whitespace_and_comments()

        if self._is_at_end():
            return Token(
                kind=TokenKind.Eof(),
                span=Span(self._pos, self._pos, self._line, self._col),
            )

        start = self._pos
        start_line = self._line
        start_col = self._col
        ch = self._peek()

        # What: Byte literal / byte string must be checked before ident scanner
        #       because 'b' is a valid identifier start. For 'br' (raw byte
        #       string), we must also verify the character after 'r' is '"' or
        #       '#' -- otherwise 'break', 'bring', etc. would be misparsed.
        if ch == "b" and self._pos + 1 < len(self._input):
            nxt = self._input[self._pos + 1]
            if nxt in ("'", '"'):
                return self._scan_byte_literal(start, start_line, start_col)
            if nxt == "r" and self._pos + 2 < len(self._input):
                nxt2 = self._input[self._pos + 2]
                if nxt2 in ('"', "#"):
                    return self._scan_byte_literal(start, start_line, start_col)

        # What: Raw string must be checked before ident scanner for same reason.
        if ch == "r" and self._pos + 1 < len(self._input):
            nxt = self._input[self._pos + 1]
            if nxt in ('"', "#"):
                return self._scan_raw_string(start, start_line, start_col)

        # What: Identifier or keyword.
        if ch == "_" or ch.isascii() and ch.isalpha():
            return self._scan_ident_or_keyword(start, start_line, start_col)

        # What: Number literal.
        if ch.isascii() and ch.isdigit():
            return self._scan_number(start, start_line, start_col)

        # What: String literal.
        if ch == '"':
            return self._scan_string(start, start_line, start_col)

        # What: Char literal or lifetime.
        if ch == "'":
            return self._scan_char_or_lifetime(start, start_line, start_col)

        # What: Punctuation and operators.
        return self._scan_punctuation(start, start_line, start_col)

    # -----------------------------------------------------------------
    # Whitespace and comments
    # -----------------------------------------------------------------

    def _skip_whitespace_and_comments(self) -> None:
        """
        What: Skip whitespace, line comments (// ...), and block comments
              (/* ... */) including nested blocks.
        Why:  Whitespace and comments are not tokens. Block comment nesting is
              required for commenting out code that contains comments.
        """
        while True:
            # What: Skip ASCII whitespace.
            while not self._is_at_end() and self._peek().isspace():
                self._advance()

            if self._is_at_end():
                return

            # What: Line comment -- skip to end of line.
            if self._peek() == "/" and self._peek_at(1) == "/":
                while not self._is_at_end() and self._peek() != "\n":
                    self._advance()
                continue

            # What: Block comment -- track nesting depth.
            # Why:  /* /* inner */ outer */ must consume the entire outer block.
            if self._peek() == "/" and self._peek_at(1) == "*":
                comment_start = self._pos
                comment_line = self._line
                comment_col = self._col
                self._advance()  # consume '/'
                self._advance()  # consume '*'
                depth = 1
                while depth > 0:
                    if self._is_at_end():
                        raise LexError(
                            LexErrorKind.UnterminatedBlockComment(),
                            Span(comment_start, self._pos, comment_line, comment_col),
                        )
                    if self._peek() == "/" and self._peek_at(1) == "*":
                        self._advance()
                        self._advance()
                        depth += 1
                    elif self._peek() == "*" and self._peek_at(1) == "/":
                        self._advance()
                        self._advance()
                        depth -= 1
                    else:
                        self._advance()
                continue

            # What: Not whitespace or comment.
            return

    # -----------------------------------------------------------------
    # Identifier / Keyword scanner
    # -----------------------------------------------------------------

    def _scan_ident_or_keyword(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """
        What: Scan an identifier and check the keyword table.
        Why:  Keywords are contextually identical to identifiers at the character
              level. Bare underscore '_' is the wildcard pattern token.
        """
        while not self._is_at_end() and (
            self._peek().isalnum() or self._peek() == "_"
        ):
            self._advance()

        text = self._input[start:self._pos]
        span = Span(start, self._pos, start_line, start_col)

        # What: Bare underscore is the wildcard pattern token.
        if text == "_":
            return Token(kind=TokenKind.Underscore(), span=span)

        # What: Keyword lookup.
        kw = _KEYWORDS.get(text)
        if kw is not None:
            return Token(kind=TokenKind(kw.tag, kw.value), span=span)

        return Token(kind=TokenKind.Ident(text), span=span)

    # -----------------------------------------------------------------
    # Number literal scanner
    # -----------------------------------------------------------------

    def _scan_number(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """
        What: Scan integer or float literal with optional underscore separators
              and optional type suffix.
        Why:  UBELoER numbers follow Rust conventions: 1_000_000, 3.14, 1e10,
              0xFF, 0o77, 0b1010, with suffixes i8/u8/.../i128/u128/f32/f64/
              usize/isize.
        """
        is_float = False

        # What: Check for base prefix (0x, 0o, 0b).
        if self._peek() == "0" and self._pos + 1 < len(self._input):
            prefix = self._input[self._pos + 1]
            if prefix in ("x", "X", "o", "O", "b", "B"):
                self._advance()  # '0'
                self._advance()  # prefix
                while not self._is_at_end() and (
                    self._peek().isalnum() or self._peek() == "_"
                ):
                    self._advance()
                text = self._input[start:self._pos]
                span = Span(start, self._pos, start_line, start_col)
                return self._finish_int_literal(text, span)

        # What: Scan decimal digits and underscores.
        while not self._is_at_end() and (
            self._peek().isdigit() or self._peek() == "_"
        ):
            self._advance()

        # What: Fractional part. Must have digit after dot to distinguish
        #       from method calls (e.g., 1.foo()).
        # Why:  b10 -- when the previous token is a Dot, this number is a tuple
        #       index (`t.0.0` lexes as `t` `.` `0.0`); its `.` is the NEXT
        #       field-access dot, not a fractional point. Leaving it unconsumed
        #       lets the number lex as IntLit(0) and the trailing `.0` re-lex as
        #       Dot + IntLit(0), so the parser sees `(t.0).0`. A real float never
        #       follows a field-access Dot.
        if (not self._is_at_end()
                and self._peek() == "."
                and self._peek_at(1) is not None
                and self._peek_at(1).isdigit()
                and self._prev_tag != "Dot"):
            is_float = True
            self._advance()  # consume '.'
            while not self._is_at_end() and (
                self._peek().isdigit() or self._peek() == "_"
            ):
                self._advance()

        # What: Exponent part (e/E followed by optional +/- and digits).
        if not self._is_at_end() and self._peek() in ("e", "E"):
            is_float = True
            self._advance()
            if not self._is_at_end() and self._peek() in ("+", "-"):
                self._advance()
            while not self._is_at_end() and (
                self._peek().isdigit() or self._peek() == "_"
            ):
                self._advance()

        # What: Type suffix (f32, f64, i8, ..., usize, isize).
        if not self._is_at_end() and self._peek().isalpha():
            suffix_start = self._pos
            while not self._is_at_end() and self._peek().isalnum():
                self._advance()
            suffix = self._input[suffix_start:self._pos]
            if suffix in ("f32", "f64"):
                is_float = True

        text = self._input[start:self._pos]
        span = Span(start, self._pos, start_line, start_col)

        if is_float:
            return self._finish_float_literal(text, span)
        return self._finish_int_literal(text, span)

    def _finish_int_literal(self, text: str, span: Span) -> Token:
        """What: Parse scanned text as an integer literal."""
        clean = text.replace("_", "")
        num_text, suffix = self._strip_number_suffix(clean)
        try:
            if num_text.startswith(("0x", "0X")):
                value = int(num_text[2:], 16)
            elif num_text.startswith(("0o", "0O")):
                value = int(num_text[2:], 8)
            elif num_text.startswith(("0b", "0B")):
                value = int(num_text[2:], 2)
            else:
                value = int(num_text)
        except ValueError:
            raise LexError(LexErrorKind.InvalidNumber(text), span)
        # What: Reject any integer literal whose magnitude exceeds the 64-bit
        #       unsigned range. i128/u128 are aliased to 64-bit storage, so a
        #       literal > u64::MAX cannot be represented and must be a loud lex
        #       error rather than a silent wrap. Mirrors the per-step accumulation
        #       overflow guard in lexer.ub scan_number.
        if value > 0xFFFFFFFFFFFFFFFF:
            raise LexError(LexErrorKind.InvalidNumber(text), span)
        return Token(kind=TokenKind.IntLit(value, suffix), span=span)

    def _finish_float_literal(self, text: str, span: Span) -> Token:
        """What: Parse scanned text as a float literal."""
        clean = text.replace("_", "")
        num_text, _suffix = self._strip_number_suffix(clean)
        try:
            value = float(num_text)
        except ValueError:
            raise LexError(LexErrorKind.InvalidNumber(text), span)
        return Token(kind=TokenKind.FloatLit(value), span=span)

    @staticmethod
    def _strip_number_suffix(text: str) -> Tuple[str, str]:
        """What: Strip a recognized numeric type suffix from the end."""
        # What: Check longest suffixes first to avoid partial matches.
        suffixes = (
            "usize", "isize",
            "i128", "i64", "i32", "i16", "i8",
            "u128", "u64", "u32", "u16", "u8",
            "f64", "f32",
        )
        for suffix in suffixes:
            if text.endswith(suffix):
                return text[:-len(suffix)], suffix
        return text, ""

    # -----------------------------------------------------------------
    # String literal scanner
    # -----------------------------------------------------------------

    def _scan_string(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """
        What: Scan a double-quoted string literal with escape sequences.
        Why:  Supports \\n \\r \\t \\" \\\\ \\0 \\x## \\u{####} escapes.
        """
        self._advance()  # consume opening '"'
        value_parts: List[str] = []

        while not self._is_at_end() and self._peek() != '"':
            if self._peek() == "\\":
                self._advance()  # consume '\'
                escaped = self._scan_escape_sequence(start, start_line, start_col)
                value_parts.append(escaped)
            else:
                value_parts.append(self._peek())
                self._advance()

        if self._is_at_end():
            raise LexError(
                LexErrorKind.UnterminatedString(),
                Span(start, self._pos, start_line, start_col),
            )

        self._advance()  # consume closing '"'
        span = Span(start, self._pos, start_line, start_col)
        return Token(kind=TokenKind.StringLit("".join(value_parts)), span=span)

    def _scan_escape_sequence(
        self, lit_start: int, lit_line: int, lit_col: int,
    ) -> str:
        """What: Scan a single escape sequence after the backslash."""
        if self._is_at_end():
            raise LexError(
                LexErrorKind.UnterminatedString(),
                Span(lit_start, self._pos, lit_line, lit_col),
            )
        ch = self._peek()
        self._advance()

        simple = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\",
                  '"': '"', "'": "'", "0": "\0"}
        if ch in simple:
            return simple[ch]

        if ch == "x":
            # What: \xHH -- two hex digits.
            hi = self._expect_hex_digit(lit_start, lit_line, lit_col)
            lo = self._expect_hex_digit(lit_start, lit_line, lit_col)
            return chr((hi << 4) | lo)

        if ch == "u":
            # What: \u{HHHH} -- 1-6 hex digits in braces.
            return self._scan_unicode_escape(lit_start, lit_line, lit_col)

        raise LexError(
            LexErrorKind.InvalidEscape(ch),
            Span(lit_start, self._pos, lit_line, lit_col),
        )

    def _expect_hex_digit(
        self, lit_start: int, lit_line: int, lit_col: int,
    ) -> int:
        """What: Consume one hex digit, returning its numeric value 0-15."""
        if self._is_at_end():
            raise LexError(
                LexErrorKind.UnterminatedString(),
                Span(lit_start, self._pos, lit_line, lit_col),
            )
        ch = self._peek()
        self._advance()
        if "0" <= ch <= "9":
            return ord(ch) - ord("0")
        if "a" <= ch <= "f":
            return ord(ch) - ord("a") + 10
        if "A" <= ch <= "F":
            return ord(ch) - ord("A") + 10
        raise LexError(
            LexErrorKind.InvalidEscape(ch),
            Span(lit_start, self._pos, lit_line, lit_col),
        )

    def _scan_unicode_escape(
        self, lit_start: int, lit_line: int, lit_col: int,
    ) -> str:
        """What: Scan \\u{HHHH} unicode escape after 'u' has been consumed."""
        if self._is_at_end() or self._peek() != "{":
            raise LexError(
                LexErrorKind.InvalidUnicodeEscape("missing {"),
                Span(lit_start, self._pos, lit_line, lit_col),
            )
        self._advance()  # consume '{'
        hex_chars: List[str] = []
        while not self._is_at_end() and self._peek() != "}":
            hex_chars.append(self._peek())
            self._advance()
        if self._is_at_end():
            raise LexError(
                LexErrorKind.InvalidUnicodeEscape("".join(hex_chars)),
                Span(lit_start, self._pos, lit_line, lit_col),
            )
        self._advance()  # consume '}'
        hex_str = "".join(hex_chars)
        try:
            code_point = int(hex_str, 16)
        except ValueError:
            raise LexError(
                LexErrorKind.InvalidUnicodeEscape(hex_str),
                Span(lit_start, self._pos, lit_line, lit_col),
            )
        try:
            return chr(code_point)
        except (ValueError, OverflowError):
            raise LexError(
                LexErrorKind.InvalidUnicodeEscape(hex_str),
                Span(lit_start, self._pos, lit_line, lit_col),
            )

    # -----------------------------------------------------------------
    # Char literal / Lifetime scanner
    # -----------------------------------------------------------------

    def _scan_char_or_lifetime(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """
        What: Disambiguate char literal ('c') from lifetime ('a).
        Why:  Both start with single quote. Char literal: 'X' where X is one
              character or escape, followed by closing quote. Lifetime: 'ident
              where ident is an identifier NOT followed by closing quote (unless
              ident is a single char, in which case the quote decides).
        """
        self._advance()  # consume opening '

        if self._is_at_end():
            raise LexError(
                LexErrorKind.UnterminatedCharLiteral(),
                Span(start, self._pos, start_line, start_col),
            )

        ch = self._peek()

        # What: If first char after quote is alpha or underscore, it could be
        #       either a char literal or a lifetime. Scan the full ident to decide.
        if ch.isalpha() or ch == "_":
            ident_start = self._pos
            while not self._is_at_end() and (
                self._peek().isalnum() or self._peek() == "_"
            ):
                self._advance()
            ident = self._input[ident_start:self._pos]

            # What: If followed by closing quote AND ident is one char, it's a
            #       char literal. Otherwise it's a lifetime.
            if not self._is_at_end() and self._peek() == "'" and len(ident) == 1:
                self._advance()  # consume closing '
                span = Span(start, self._pos, start_line, start_col)
                return Token(kind=TokenKind.CharLit(ident), span=span)

            # What: Lifetime.
            span = Span(start, self._pos, start_line, start_col)
            return Token(kind=TokenKind.Lifetime(ident), span=span)

        # What: Not an identifier start -- must be a char literal.
        if ch == "\\":
            self._advance()  # consume '\'
            char_val = self._scan_escape_sequence(start, start_line, start_col)
        else:
            char_val = ch
            self._advance()

        if self._is_at_end() or self._peek() != "'":
            raise LexError(
                LexErrorKind.UnterminatedCharLiteral(),
                Span(start, self._pos, start_line, start_col),
            )
        self._advance()  # consume closing '
        span = Span(start, self._pos, start_line, start_col)
        return Token(kind=TokenKind.CharLit(char_val), span=span)

    # -----------------------------------------------------------------
    # Byte literal / byte string scanner
    # -----------------------------------------------------------------

    def _scan_byte_literal(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """What: Scan b'x', b\"...\", or br#\"...\"# byte literals."""
        self._advance()  # consume 'b'

        if self._peek() == "'":
            # What: Single byte literal b'x'.
            self._advance()  # consume '
            if self._is_at_end():
                raise LexError(
                    LexErrorKind.UnterminatedCharLiteral(),
                    Span(start, self._pos, start_line, start_col),
                )
            if self._peek() == "\\":
                self._advance()
                escaped = self._scan_escape_sequence(start, start_line, start_col)
                byte_val = ord(escaped) & 0xFF
            else:
                byte_val = ord(self._peek()) & 0xFF
                self._advance()
            if self._is_at_end() or self._peek() != "'":
                raise LexError(
                    LexErrorKind.UnterminatedCharLiteral(),
                    Span(start, self._pos, start_line, start_col),
                )
            self._advance()  # consume closing '
            span = Span(start, self._pos, start_line, start_col)
            return Token(kind=TokenKind.ByteLit(byte_val), span=span)

        if self._peek() == '"':
            # What: Byte string literal b"...".
            self._advance()  # consume "
            byte_list: List[int] = []
            while not self._is_at_end() and self._peek() != '"':
                if self._peek() == "\\":
                    self._advance()
                    escaped = self._scan_escape_sequence(start, start_line, start_col)
                    byte_list.append(ord(escaped) & 0xFF)
                else:
                    byte_list.append(ord(self._peek()) & 0xFF)
                    self._advance()
            if self._is_at_end():
                raise LexError(
                    LexErrorKind.UnterminatedByteString(),
                    Span(start, self._pos, start_line, start_col),
                )
            self._advance()  # consume closing "
            span = Span(start, self._pos, start_line, start_col)
            return Token(kind=TokenKind.ByteStringLit(byte_list), span=span)

        if self._peek() == "r":
            # What: Raw byte string br#"..."#.
            self._advance()  # consume 'r'
            return self._scan_raw_string_inner(start, start_line, start_col, is_byte=True)

        # What: Fallback -- just 'b' as identifier.
        span = Span(start, self._pos, start_line, start_col)
        return Token(kind=TokenKind.Ident("b"), span=span)

    # -----------------------------------------------------------------
    # Raw string scanner
    # -----------------------------------------------------------------

    def _scan_raw_string(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """What: Scan r\"...\", r#\"...\"#, etc."""
        self._advance()  # consume 'r'
        return self._scan_raw_string_inner(start, start_line, start_col, is_byte=False)

    def _scan_raw_string_inner(
        self, start: int, start_line: int, start_col: int, is_byte: bool,
    ) -> Token:
        """
        What: Core raw string scanning, shared between r\"...\" and br\"...\".
        Why:  Raw strings use hash-delimiters: r#\"can contain \" here\"#.
              Count hashes on open, match on close.
        """
        hash_count = 0
        while not self._is_at_end() and self._peek() == "#":
            hash_count += 1
            self._advance()

        if self._is_at_end() or self._peek() != '"':
            raise LexError(
                LexErrorKind.UnterminatedRawString(),
                Span(start, self._pos, start_line, start_col),
            )
        self._advance()  # consume opening "

        value_parts: List[str] = []
        while True:
            if self._is_at_end():
                raise LexError(
                    LexErrorKind.UnterminatedRawString(),
                    Span(start, self._pos, start_line, start_col),
                )
            if self._peek() == '"':
                self._advance()  # consume "
                closing_hashes = 0
                while (closing_hashes < hash_count
                       and not self._is_at_end()
                       and self._peek() == "#"):
                    closing_hashes += 1
                    self._advance()
                if closing_hashes == hash_count:
                    break  # matched closing delimiter
                # What: Not enough hashes -- " and partial hashes are content.
                value_parts.append('"')
                value_parts.extend("#" for _ in range(closing_hashes))
                continue
            value_parts.append(self._peek())
            self._advance()

        span = Span(start, self._pos, start_line, start_col)
        value = "".join(value_parts)
        if is_byte:
            return Token(
                kind=TokenKind.ByteStringLit(list(value.encode("ascii"))),
                span=span,
            )
        return Token(kind=TokenKind.RawStringLit(value), span=span)

    # -----------------------------------------------------------------
    # Punctuation scanner (maximal munch)
    # -----------------------------------------------------------------

    def _scan_punctuation(
        self, start: int, start_line: int, start_col: int,
    ) -> Token:
        """
        What: Scan punctuation and operators using maximal-munch strategy.
        Why:  Try the longest match first: >>= before >> before >= before >.
        """
        ch = self._peek()
        self._advance()

        kind: Optional[TokenKind] = None

        if ch == "(":   kind = TokenKind.LParen()
        elif ch == ")": kind = TokenKind.RParen()
        elif ch == "{": kind = TokenKind.LBrace()
        elif ch == "}": kind = TokenKind.RBrace()
        elif ch == "[": kind = TokenKind.LBracket()
        elif ch == "]": kind = TokenKind.RBracket()
        elif ch == ",": kind = TokenKind.Comma()
        elif ch == ";": kind = TokenKind.Semicolon()
        elif ch == "#": kind = TokenKind.Hash()
        elif ch == "@": kind = TokenKind.At()
        elif ch == "?": kind = TokenKind.Question()
        elif ch == "~": kind = TokenKind.Tilde()
        elif ch == ":":
            if self._eat(":"):   kind = TokenKind.DoubleColon()
            else:                kind = TokenKind.Colon()
        elif ch == ".":
            if self._eat("."):
                if self._eat("."):   kind = TokenKind.DotDotDot()
                elif self._eat("="): kind = TokenKind.DotDotEq()
                else:                kind = TokenKind.DotDot()
            else:
                kind = TokenKind.Dot()
        elif ch == "=":
            if self._eat("="):   kind = TokenKind.EqEq()
            elif self._eat(">"): kind = TokenKind.FatArrow()
            else:                kind = TokenKind.Eq()
        elif ch == "!":
            if self._eat("="):   kind = TokenKind.Ne()
            else:                kind = TokenKind.Bang()
        elif ch == "<":
            if self._eat("<"):
                if self._eat("="): kind = TokenKind.ShlEq()
                else:              kind = TokenKind.Shl()
            elif self._eat("="):   kind = TokenKind.Le()
            else:                  kind = TokenKind.Lt()
        elif ch == ">":
            if self._eat(">"):
                if self._eat("="): kind = TokenKind.ShrEq()
                else:              kind = TokenKind.Shr()
            elif self._eat("="):   kind = TokenKind.Ge()
            else:                  kind = TokenKind.Gt()
        elif ch == "+":
            if self._eat("="):   kind = TokenKind.PlusEq()
            else:                kind = TokenKind.Plus()
        elif ch == "-":
            if self._eat(">"):   kind = TokenKind.Arrow()
            elif self._eat("="): kind = TokenKind.MinusEq()
            else:                kind = TokenKind.Minus()
        elif ch == "*":
            if self._eat("="):   kind = TokenKind.StarEq()
            else:                kind = TokenKind.Star()
        elif ch == "/":
            if self._eat("="):   kind = TokenKind.SlashEq()
            else:                kind = TokenKind.Slash()
        elif ch == "%":
            if self._eat("="):   kind = TokenKind.PercentEq()
            else:                kind = TokenKind.Percent()
        elif ch == "^":
            if self._eat("="):   kind = TokenKind.CaretEq()
            else:                kind = TokenKind.Caret()
        elif ch == "&":
            if self._eat("&"):   kind = TokenKind.AmpAmp()
            elif self._eat("="): kind = TokenKind.AmpEq()
            else:                kind = TokenKind.Amp()
        elif ch == "|":
            if self._eat("|"):   kind = TokenKind.PipePipe()
            elif self._eat("="): kind = TokenKind.PipeEq()
            else:                kind = TokenKind.Pipe()

        if kind is not None:
            span = Span(start, self._pos, start_line, start_col)
            return Token(kind=kind, span=span)

        raise LexError(
            LexErrorKind.UnexpectedChar(ch),
            Span(start, self._pos, start_line, start_col),
        )

    # -----------------------------------------------------------------
    # Character-level helpers
    # -----------------------------------------------------------------

    def _is_at_end(self) -> bool:
        """What: Check if we've consumed all input."""
        return self._pos >= len(self._input)

    def _peek(self) -> str:
        """What: Return the current character without advancing."""
        return self._input[self._pos]

    def _peek_at(self, offset: int) -> Optional[str]:
        """What: Return the character at pos + offset, or None if out of bounds."""
        idx = self._pos + offset
        if idx < len(self._input):
            return self._input[idx]
        return None

    def _advance(self) -> None:
        """What: Advance position by one character, updating line/col."""
        if self._pos < len(self._input):
            if self._input[self._pos] == "\n":
                self._line += 1
                self._col = 1
            else:
                self._col += 1
            self._pos += 1

    def _eat(self, expected: str) -> bool:
        """
        What: If the current character matches expected, consume it.
        Why:  Used by maximal-munch punctuation scanner to try longer operators.
        """
        if not self._is_at_end() and self._peek() == expected:
            self._advance()
            return True
        return False


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/lexer/lexer.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.1 (Lexer Bootstrap)
# exports: Lexer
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
# Lines:      957
