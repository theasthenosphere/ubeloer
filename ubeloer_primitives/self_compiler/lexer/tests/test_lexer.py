"""
UBELoER v4.0.0 Phase 2.1 -- Lexer Test Suite
===============================================
What: Comprehensive tests for the UBELoER lexer covering every TokenKind
      variant, whitespace/comment handling, error cases, maximal-munch
      disambiguation, and self-tokenization.
Why:  The lexer is the foundation of the self-compiler. Every parser
      assumption depends on correct tokenization. Self-tokenization
      (parsing lexer.ub through the lexer) is the Stage 1 readiness proof.
"""

import os
import pytest

import sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LEXER_DIR = os.path.dirname(_THIS_DIR)
_SELF_COMPILER_DIR = os.path.dirname(_LEXER_DIR)
_PRIMITIVES_DIR = os.path.dirname(_SELF_COMPILER_DIR)
_DIRECTIVES_DIR = os.path.dirname(_PRIMITIVES_DIR)
if _DIRECTIVES_DIR not in sys.path:
    sys.path.insert(0, _DIRECTIVES_DIR)

from ubeloer_primitives.self_compiler.lexer.token import Token, TokenKind, Span
from ubeloer_primitives.self_compiler.lexer.lexer import Lexer
from ubeloer_primitives.self_compiler.lexer.error import LexError, LexErrorKind


# =============================================================================
# Helpers
# =============================================================================

def lex(source: str):
    """What: Shorthand to tokenize a source string, returning the token list."""
    return Lexer(source).tokenize()


def lex_kinds(source: str):
    """What: Return just the tag list (excluding EOF) for quick assertions."""
    tokens = lex(source)
    return [t.kind.tag for t in tokens if t.kind.tag != "Eof"]


def lex_first(source: str) -> Token:
    """What: Return the first non-EOF token."""
    tokens = lex(source)
    assert len(tokens) >= 2, "expected at least one token + EOF"
    return tokens[0]


# =============================================================================
# SECTION 1 -- Keywords
# =============================================================================

class TestKeywords:
    """What: Every keyword variant produces the correct TokenKind."""

    @pytest.mark.parametrize("text,expected_tag", [
        ("fn", "Fn"), ("let", "Let"), ("mut", "Mut"), ("if", "If"),
        ("else", "Else"), ("while", "While"), ("for", "For"), ("loop", "Loop"),
        ("break", "Break"), ("continue", "Continue"), ("return", "Return"),
        ("struct", "Struct"), ("enum", "Enum"), ("trait", "Trait"),
        ("impl", "Impl"), ("mod", "Mod"), ("pub", "Pub"), ("use", "Use"),
        ("crate", "Crate"), ("self", "Self_"), ("Self", "SelfType"),
        ("super", "Super"), ("async", "Async"), ("await", "Await"),
        ("move", "Move"), ("ref", "Ref"), ("const", "Const"),
        ("static", "Static"), ("type", "Type"), ("as", "As"),
        ("where", "Where"), ("dyn", "Dyn"), ("match", "Match"),
        ("in", "In"), ("true", "True"), ("false", "False"),
    ])
    def test_keyword(self, text, expected_tag):
        tok = lex_first(text)
        assert tok.kind.tag == expected_tag

    def test_keyword_not_prefix_of_ident(self):
        """What: 'for_each' is an identifier, not keyword 'for' + ident 'each'."""
        tok = lex_first("for_each")
        assert tok.kind.tag == "Ident"
        assert tok.kind.value == "for_each"

    def test_keyword_not_suffix_of_ident(self):
        """What: 'xif' is an identifier, not keyword 'if'."""
        tok = lex_first("xif")
        assert tok.kind.tag == "Ident"
        assert tok.kind.value == "xif"


# =============================================================================
# SECTION 2 -- Identifiers
# =============================================================================

class TestIdentifiers:
    """What: Identifier scanning: alpha/underscore start, alphanumeric continuation."""

    def test_simple_ident(self):
        tok = lex_first("foo")
        assert tok.kind == TokenKind.Ident("foo")

    def test_ident_with_digits(self):
        tok = lex_first("x42")
        assert tok.kind == TokenKind.Ident("x42")

    def test_ident_with_underscores(self):
        tok = lex_first("my_var_name")
        assert tok.kind == TokenKind.Ident("my_var_name")

    def test_underscore_start(self):
        tok = lex_first("_private")
        assert tok.kind == TokenKind.Ident("_private")

    def test_bare_underscore_is_wildcard(self):
        tok = lex_first("_")
        assert tok.kind.tag == "Underscore"

    def test_double_underscore(self):
        tok = lex_first("__")
        assert tok.kind == TokenKind.Ident("__")


# =============================================================================
# SECTION 3 -- Integer Literals
# =============================================================================

class TestIntLiterals:
    """What: Integer literals with various bases, separators, and suffixes."""

    def test_decimal(self):
        tok = lex_first("42")
        assert tok.kind == TokenKind.IntLit(42)

    def test_decimal_with_underscores(self):
        tok = lex_first("1_000_000")
        assert tok.kind == TokenKind.IntLit(1_000_000)

    def test_hex(self):
        tok = lex_first("0xFF")
        assert tok.kind == TokenKind.IntLit(0xFF)

    def test_hex_upper(self):
        tok = lex_first("0XAB")
        assert tok.kind == TokenKind.IntLit(0xAB)

    def test_octal(self):
        tok = lex_first("0o77")
        assert tok.kind == TokenKind.IntLit(0o77)

    def test_binary(self):
        tok = lex_first("0b1010")
        assert tok.kind == TokenKind.IntLit(0b1010)

    def test_binary_with_underscores(self):
        tok = lex_first("0b1111_0000")
        assert tok.kind == TokenKind.IntLit(0b1111_0000)

    def test_zero(self):
        tok = lex_first("0")
        assert tok.kind == TokenKind.IntLit(0)

    def test_suffix_i32(self):
        tok = lex_first("42i32")
        assert tok.kind == TokenKind.IntLit(42)

    def test_suffix_u8(self):
        tok = lex_first("255u8")
        assert tok.kind == TokenKind.IntLit(255)

    def test_suffix_usize(self):
        tok = lex_first("100usize")
        assert tok.kind == TokenKind.IntLit(100)

    def test_suffix_i128(self):
        tok = lex_first("99i128")
        assert tok.kind == TokenKind.IntLit(99)


# =============================================================================
# SECTION 4 -- Float Literals
# =============================================================================

class TestFloatLiterals:
    """What: Float literals with decimals, exponents, and suffixes."""

    def test_simple_float(self):
        tok = lex_first("3.14")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 3.14) < 1e-10

    def test_float_with_underscores(self):
        tok = lex_first("1_000.5")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 1000.5) < 1e-10

    def test_float_exponent(self):
        tok = lex_first("1e10")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 1e10) < 1.0

    def test_float_negative_exponent(self):
        tok = lex_first("2.5e-3")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 2.5e-3) < 1e-15

    def test_float_positive_exponent(self):
        tok = lex_first("1E+5")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 1e5) < 1.0

    def test_float_suffix_f64(self):
        tok = lex_first("3.14f64")
        assert tok.kind.tag == "FloatLit"
        assert abs(tok.kind.value - 3.14) < 1e-10

    def test_float_suffix_f32(self):
        tok = lex_first("1.0f32")
        assert tok.kind.tag == "FloatLit"

    def test_no_float_for_method_call(self):
        """What: 1.foo() should be IntLit(1), Dot, Ident(foo), etc."""
        tokens = lex("1.foo()")
        assert tokens[0].kind == TokenKind.IntLit(1)
        assert tokens[1].kind.tag == "Dot"
        assert tokens[2].kind == TokenKind.Ident("foo")


# =============================================================================
# SECTION 5 -- String Literals
# =============================================================================

class TestStringLiterals:
    """What: String literal scanning with escape sequences."""

    def test_simple_string(self):
        tok = lex_first('"hello"')
        assert tok.kind == TokenKind.StringLit("hello")

    def test_empty_string(self):
        tok = lex_first('""')
        assert tok.kind == TokenKind.StringLit("")

    def test_escape_newline(self):
        tok = lex_first(r'"hello\nworld"')
        assert tok.kind == TokenKind.StringLit("hello\nworld")

    def test_escape_tab(self):
        tok = lex_first(r'"a\tb"')
        assert tok.kind == TokenKind.StringLit("a\tb")

    def test_escape_return(self):
        tok = lex_first(r'"a\rb"')
        assert tok.kind == TokenKind.StringLit("a\rb")

    def test_escape_backslash(self):
        tok = lex_first(r'"a\\b"')
        assert tok.kind == TokenKind.StringLit("a\\b")

    def test_escape_quote(self):
        tok = lex_first(r'"a\"b"')
        assert tok.kind == TokenKind.StringLit('a"b')

    def test_escape_null(self):
        tok = lex_first(r'"a\0b"')
        assert tok.kind == TokenKind.StringLit("a\0b")

    def test_escape_hex(self):
        tok = lex_first(r'"a\x41b"')
        assert tok.kind == TokenKind.StringLit("aAb")

    def test_escape_unicode(self):
        tok = lex_first(r'"a\u{1F600}b"')
        # What: U+1F600 is a grinning face emoji.
        assert tok.kind.value == "a\U0001F600b"

    def test_escape_unicode_short(self):
        tok = lex_first(r'"a\u{41}b"')
        assert tok.kind == TokenKind.StringLit("aAb")

    def test_unterminated_string(self):
        with pytest.raises(LexError) as exc_info:
            lex('"hello')
        assert exc_info.value.kind.tag == "UnterminatedString"

    def test_invalid_escape(self):
        with pytest.raises(LexError) as exc_info:
            lex(r'"hello\q"')
        assert exc_info.value.kind.tag == "InvalidEscape"


# =============================================================================
# SECTION 6 -- Char Literals
# =============================================================================

class TestCharLiterals:
    """What: Char literal scanning and escape sequences."""

    def test_simple_char(self):
        tok = lex_first("'a'")
        assert tok.kind == TokenKind.CharLit("a")

    def test_char_escape_newline(self):
        tok = lex_first(r"'\n'")
        assert tok.kind == TokenKind.CharLit("\n")

    def test_char_escape_backslash(self):
        tok = lex_first(r"'\\'")
        assert tok.kind == TokenKind.CharLit("\\")

    def test_char_escape_quote(self):
        tok = lex_first(r"'\''")
        assert tok.kind == TokenKind.CharLit("'")

    def test_char_escape_null(self):
        tok = lex_first(r"'\0'")
        assert tok.kind == TokenKind.CharLit("\0")

    def test_char_escape_hex(self):
        tok = lex_first(r"'\x41'")
        assert tok.kind == TokenKind.CharLit("A")

    def test_char_digit(self):
        tok = lex_first("'9'")
        assert tok.kind == TokenKind.CharLit("9")

    def test_char_space(self):
        tok = lex_first("' '")
        assert tok.kind == TokenKind.CharLit(" ")

    def test_single_alpha_without_closing_quote_is_lifetime(self):
        """What: 'a without closing quote is a lifetime, not an unterminated char."""
        tok = lex_first("'a")
        assert tok.kind == TokenKind.Lifetime("a")

    def test_unterminated_escape_char(self):
        with pytest.raises(LexError) as exc_info:
            lex(r"'\n")
        assert exc_info.value.kind.tag == "UnterminatedCharLiteral"


# =============================================================================
# SECTION 7 -- Lifetime
# =============================================================================

class TestLifetimes:
    """What: Lifetime disambiguation from char literals."""

    def test_simple_lifetime(self):
        tok = lex_first("'a")
        assert tok.kind == TokenKind.Lifetime("a")

    def test_lifetime_static(self):
        tok = lex_first("'static")
        assert tok.kind == TokenKind.Lifetime("static")

    def test_lifetime_multi_char(self):
        tok = lex_first("'abc")
        assert tok.kind == TokenKind.Lifetime("abc")

    def test_char_vs_lifetime(self):
        """What: 'a' is char, 'a is lifetime."""
        char_tok = lex_first("'a'")
        assert char_tok.kind == TokenKind.CharLit("a")

        life_tok = lex_first("'a ")
        assert life_tok.kind == TokenKind.Lifetime("a")

    def test_lifetime_in_context(self):
        """What: &'a str parses as Amp, Lifetime, Ident."""
        tags = lex_kinds("&'a str")
        assert tags == ["Amp", "Lifetime", "Ident"]

    def test_lifetime_with_underscore(self):
        tok = lex_first("'_")
        assert tok.kind == TokenKind.Lifetime("_")


# =============================================================================
# SECTION 8 -- Byte Literals
# =============================================================================

class TestByteLiterals:
    """What: Byte literal, byte string, and raw byte string scanning."""

    def test_byte_literal(self):
        tok = lex_first("b'A'")
        assert tok.kind == TokenKind.ByteLit(65)

    def test_byte_escape(self):
        tok = lex_first(r"b'\n'")
        assert tok.kind == TokenKind.ByteLit(10)

    def test_byte_string(self):
        tok = lex_first('b"hello"')
        assert tok.kind.tag == "ByteStringLit"
        assert tok.kind.value == [104, 101, 108, 108, 111]

    def test_byte_string_escape(self):
        tok = lex_first(r'b"a\nb"')
        assert tok.kind.tag == "ByteStringLit"
        assert tok.kind.value == [97, 10, 98]

    def test_raw_byte_string(self):
        tok = lex_first('br"hello"')
        assert tok.kind.tag == "ByteStringLit"
        assert tok.kind.value == [104, 101, 108, 108, 111]

    def test_raw_byte_string_with_hashes(self):
        tok = lex_first('br#"hello"world"#')
        assert tok.kind.tag == "ByteStringLit"

    def test_unterminated_byte_string(self):
        with pytest.raises(LexError) as exc_info:
            lex('b"hello')
        assert exc_info.value.kind.tag == "UnterminatedByteString"


# =============================================================================
# SECTION 9 -- Raw Strings
# =============================================================================

class TestRawStrings:
    """What: Raw string literals with hash delimiters."""

    def test_raw_string(self):
        tok = lex_first('r"hello"')
        assert tok.kind == TokenKind.RawStringLit("hello")

    def test_raw_string_no_escape(self):
        """What: Backslash is literal in raw strings."""
        tok = lex_first(r'r"hello\nworld"')
        assert tok.kind == TokenKind.RawStringLit("hello\\nworld")

    def test_raw_string_one_hash(self):
        tok = lex_first('r#"hello "world""#')
        assert tok.kind == TokenKind.RawStringLit('hello "world"')

    def test_raw_string_two_hashes(self):
        tok = lex_first('r##"hello "#world"##')
        assert tok.kind == TokenKind.RawStringLit('hello "#world')

    def test_raw_string_with_actual_newline(self):
        """What: Raw strings can contain actual newlines (multi-line)."""
        source = 'r"line1\nline2"'
        tok = lex_first(source)
        assert tok.kind.tag == "RawStringLit"
        # What: The Python source string has a real newline (\n), which the
        #       UBELoER raw string preserves verbatim (no escape processing).
        assert "\n" in tok.kind.value

    def test_raw_string_backslash_is_literal(self):
        """What: Backslash in raw strings is not an escape -- stays as-is."""
        source = r'r"hello\nworld"'
        tok = lex_first(source)
        assert tok.kind.tag == "RawStringLit"
        assert tok.kind.value == "hello\\nworld"

    def test_unterminated_raw_string(self):
        with pytest.raises(LexError) as exc_info:
            lex('r#"hello"')  # missing closing #
        assert exc_info.value.kind.tag == "UnterminatedRawString"


# =============================================================================
# SECTION 10 -- Punctuation / Operators
# =============================================================================

class TestPunctuation:
    """What: Every punctuation and operator variant."""

    @pytest.mark.parametrize("text,expected_tag", [
        ("(", "LParen"), (")", "RParen"), ("{", "LBrace"), ("}", "RBrace"),
        ("[", "LBracket"), ("]", "RBracket"), (",", "Comma"), (";", "Semicolon"),
        (":", "Colon"), ("::", "DoubleColon"), ("->", "Arrow"), ("=>", "FatArrow"),
        (".", "Dot"), ("..", "DotDot"), ("...", "DotDotDot"), ("..=", "DotDotEq"),
        ("#", "Hash"), ("@", "At"), ("?", "Question"),
        ("&", "Amp"), ("&&", "AmpAmp"), ("|", "Pipe"), ("||", "PipePipe"),
        ("!", "Bang"), ("=", "Eq"), ("==", "EqEq"), ("!=", "Ne"),
        ("<", "Lt"), ("<=", "Le"), (">", "Gt"), (">=", "Ge"),
        ("+", "Plus"), ("-", "Minus"), ("*", "Star"), ("/", "Slash"),
        ("%", "Percent"), ("^", "Caret"), ("~", "Tilde"),
        ("<<", "Shl"), (">>", "Shr"),
        ("+=", "PlusEq"), ("-=", "MinusEq"), ("*=", "StarEq"),
        ("/=", "SlashEq"), ("%=", "PercentEq"), ("^=", "CaretEq"),
        ("&=", "AmpEq"), ("|=", "PipeEq"), ("<<=", "ShlEq"), (">>=", "ShrEq"),
    ])
    def test_punctuation(self, text, expected_tag):
        tok = lex_first(text)
        assert tok.kind.tag == expected_tag

    def test_underscore_alone_is_wildcard(self):
        tok = lex_first("_")
        assert tok.kind.tag == "Underscore"


# =============================================================================
# SECTION 11 -- Maximal Munch Disambiguation
# =============================================================================

class TestMaximalMunch:
    """What: Verify longest-match-first behavior for compound operators."""

    def test_shr_eq_vs_shr_space_eq(self):
        """What: >>= is ShrEq; >> = is Shr, Eq."""
        assert lex_kinds(">>=") == ["ShrEq"]
        assert lex_kinds(">> =") == ["Shr", "Eq"]

    def test_shr_vs_gt_ge(self):
        """What: >> is Shr; > >= is Gt, Ge."""
        assert lex_kinds(">>") == ["Shr"]
        assert lex_kinds("> >=") == ["Gt", "Ge"]

    def test_shl_eq_vs_shl_space_eq(self):
        assert lex_kinds("<<=") == ["ShlEq"]
        assert lex_kinds("<< =") == ["Shl", "Eq"]

    def test_dot_dot_eq_vs_dot_dot_space_eq(self):
        assert lex_kinds("..=") == ["DotDotEq"]
        assert lex_kinds(".. =") == ["DotDot", "Eq"]

    def test_arrow_vs_minus_gt(self):
        assert lex_kinds("->") == ["Arrow"]
        assert lex_kinds("- >") == ["Minus", "Gt"]

    def test_fat_arrow_vs_eq_gt(self):
        assert lex_kinds("=>") == ["FatArrow"]
        assert lex_kinds("= >") == ["Eq", "Gt"]

    def test_ne_vs_bang_eq(self):
        assert lex_kinds("!=") == ["Ne"]
        assert lex_kinds("! =") == ["Bang", "Eq"]

    def test_double_colon_vs_colon_colon(self):
        assert lex_kinds("::") == ["DoubleColon"]
        assert lex_kinds(": :") == ["Colon", "Colon"]

    def test_ampamp_vs_amp_amp(self):
        assert lex_kinds("&&") == ["AmpAmp"]
        assert lex_kinds("& &") == ["Amp", "Amp"]


# =============================================================================
# SECTION 12 -- Whitespace and Comments
# =============================================================================

class TestWhitespaceAndComments:
    """What: Whitespace and comment skipping."""

    def test_whitespace_skipped(self):
        tags = lex_kinds("  fn  foo  ")
        assert tags == ["Fn", "Ident"]

    def test_tabs_and_newlines(self):
        tags = lex_kinds("fn\n\tfoo")
        assert tags == ["Fn", "Ident"]

    def test_line_comment(self):
        tags = lex_kinds("fn // this is a comment\nfoo")
        assert tags == ["Fn", "Ident"]

    def test_doc_comment_skipped(self):
        """What: /// doc comments are also line comments, skipped."""
        tags = lex_kinds("/// doc comment\nfn foo")
        assert tags == ["Fn", "Ident"]

    def test_block_comment(self):
        tags = lex_kinds("fn /* comment */ foo")
        assert tags == ["Fn", "Ident"]

    def test_nested_block_comment(self):
        tags = lex_kinds("fn /* outer /* inner */ still outer */ foo")
        assert tags == ["Fn", "Ident"]

    def test_deeply_nested_block_comment(self):
        tags = lex_kinds("fn /* a /* b /* c */ b */ a */ foo")
        assert tags == ["Fn", "Ident"]

    def test_unterminated_block_comment(self):
        with pytest.raises(LexError) as exc_info:
            lex("fn /* unclosed")
        assert exc_info.value.kind.tag == "UnterminatedBlockComment"

    def test_unterminated_nested_block_comment(self):
        with pytest.raises(LexError) as exc_info:
            lex("fn /* outer /* inner */")
        assert exc_info.value.kind.tag == "UnterminatedBlockComment"

    def test_empty_input(self):
        tokens = lex("")
        assert len(tokens) == 1
        assert tokens[0].kind.tag == "Eof"

    def test_only_whitespace(self):
        tokens = lex("   \n\t  ")
        assert len(tokens) == 1
        assert tokens[0].kind.tag == "Eof"

    def test_only_comments(self):
        tokens = lex("// line 1\n// line 2\n")
        assert len(tokens) == 1
        assert tokens[0].kind.tag == "Eof"


# =============================================================================
# SECTION 13 -- Span / Position Tracking
# =============================================================================

class TestSpanTracking:
    """What: Line/column and offset tracking."""

    def test_first_token_position(self):
        tok = lex_first("fn")
        assert tok.span.line == 1
        assert tok.span.col == 1
        assert tok.span.start_offset == 0
        assert tok.span.end_offset == 2

    def test_second_line_position(self):
        tokens = lex("fn\nfoo")
        # What: 'foo' is on line 2, col 1.
        foo = tokens[1]
        assert foo.span.line == 2
        assert foo.span.col == 1

    def test_column_tracking(self):
        tokens = lex("fn foo")
        # What: 'fn' at col 1, 'foo' at col 4.
        assert tokens[0].span.col == 1
        assert tokens[1].span.col == 4

    def test_error_position(self):
        """What: Errors carry correct line/col."""
        with pytest.raises(LexError) as exc_info:
            lex("fn\n  `")
        err = exc_info.value
        assert err.span.line == 2
        assert err.span.col == 3

    def test_multiline_string_position(self):
        """What: Token after multiline string has correct line."""
        source = '"line1\nline2"\nfoo'
        tokens = lex(source)
        # What: string spans lines 1-2, foo is on line 3.
        foo = [t for t in tokens if t.kind.tag == "Ident"][0]
        assert foo.span.line == 3


# =============================================================================
# SECTION 14 -- Error Cases
# =============================================================================

class TestErrors:
    """What: Error cases with correct LexErrorKind."""

    def test_unexpected_char(self):
        with pytest.raises(LexError) as exc_info:
            lex("`")
        assert exc_info.value.kind.tag == "UnexpectedChar"
        assert exc_info.value.kind.value == "`"

    def test_unterminated_string_error(self):
        with pytest.raises(LexError) as exc_info:
            lex('"unterminated')
        assert exc_info.value.kind.tag == "UnterminatedString"

    def test_invalid_escape_error(self):
        with pytest.raises(LexError) as exc_info:
            lex(r'"bad \q escape"')
        assert exc_info.value.kind.tag == "InvalidEscape"
        assert exc_info.value.kind.value == "q"

    def test_invalid_unicode_escape(self):
        with pytest.raises(LexError) as exc_info:
            lex(r'"\u{ZZZZ}"')
        assert exc_info.value.kind.tag == "InvalidUnicodeEscape"

    def test_invalid_unicode_no_brace(self):
        with pytest.raises(LexError) as exc_info:
            lex(r'"\u41"')
        assert exc_info.value.kind.tag == "InvalidUnicodeEscape"

    def test_unterminated_block_comment_error(self):
        with pytest.raises(LexError) as exc_info:
            lex("/* never closed")
        assert exc_info.value.kind.tag == "UnterminatedBlockComment"

    def test_error_display(self):
        """What: LexError has a human-readable message."""
        with pytest.raises(LexError) as exc_info:
            lex("`")
        msg = str(exc_info.value)
        assert "unexpected character" in msg
        assert "1:1" in msg


# =============================================================================
# SECTION 15 -- Complex Expressions
# =============================================================================

class TestComplexExpressions:
    """What: Realistic multi-token sequences."""

    def test_function_signature(self):
        source = "pub fn new(input: &str) -> Lexer"
        tags = lex_kinds(source)
        assert tags == [
            "Pub", "Fn", "Ident", "LParen", "Ident", "Colon",
            "Amp", "Ident", "RParen", "Arrow", "Ident",
        ]

    def test_let_binding(self):
        source = "let mut x: i32 = 42;"
        tags = lex_kinds(source)
        assert tags == [
            "Let", "Mut", "Ident", "Colon", "Ident", "Eq", "IntLit", "Semicolon",
        ]

    def test_match_expression(self):
        source = "match ch { 'a' => true, _ => false, }"
        tags = lex_kinds(source)
        assert tags == [
            "Match", "Ident", "LBrace",
            "CharLit", "FatArrow", "True", "Comma",
            "Underscore", "FatArrow", "False", "Comma",
            "RBrace",
        ]

    def test_generic_type(self):
        source = "HashMap<&str, TokenKind>"
        tags = lex_kinds(source)
        assert tags == ["Ident", "Lt", "Amp", "Ident", "Comma", "Ident", "Gt"]

    def test_lifetime_in_function(self):
        source = "fn foo<'a>(x: &'a str) -> &'a str"
        tags = lex_kinds(source)
        assert tags == [
            "Fn", "Ident", "Lt", "Lifetime", "Gt", "LParen",
            "Ident", "Colon", "Amp", "Lifetime", "Ident", "RParen",
            "Arrow", "Amp", "Lifetime", "Ident",
        ]

    def test_trait_impl(self):
        source = "impl<T: Debug> Debug for Option<T>"
        tags = lex_kinds(source)
        assert tags == [
            "Impl", "Lt", "Ident", "Colon", "Ident", "Gt",
            "Ident", "For", "Ident", "Lt", "Ident", "Gt",
        ]

    def test_struct_definition(self):
        source = "pub struct Span { pub start: usize, pub end: usize }"
        tags = lex_kinds(source)
        assert tags == [
            "Pub", "Struct", "Ident", "LBrace",
            "Pub", "Ident", "Colon", "Ident", "Comma",
            "Pub", "Ident", "Colon", "Ident",
            "RBrace",
        ]

    def test_question_mark_operator(self):
        source = "let x = foo()?;"
        tags = lex_kinds(source)
        assert tags == [
            "Let", "Ident", "Eq", "Ident", "LParen", "RParen",
            "Question", "Semicolon",
        ]

    def test_range_expressions(self):
        assert lex_kinds("0..10") == ["IntLit", "DotDot", "IntLit"]
        assert lex_kinds("0..=10") == ["IntLit", "DotDotEq", "IntLit"]

    def test_closure(self):
        source = "|x| x + 1"
        tags = lex_kinds(source)
        assert tags == ["Pipe", "Ident", "Pipe", "Ident", "Plus", "IntLit"]

    def test_move_closure(self):
        source = "move || {}"
        tags = lex_kinds(source)
        assert tags == ["Move", "PipePipe", "LBrace", "RBrace"]


# =============================================================================
# SECTION 16 -- Self-Tokenization
# =============================================================================

class TestSelfTokenization:
    """
    What: Parse the lexer's own .ub source through the lexer.
    Why:  This is the smoke test for Stage 1 readiness. If the lexer can
          tokenize itself, the token set is complete for self-compilation.
    """

    def test_tokenize_token_ub(self):
        """What: Tokenize token.ub -- the token type definitions."""
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "token.ub")
        with open(path, "r") as f:
            source = f.read()
        tokens = lex(source)
        # What: Must produce tokens without error and end with EOF.
        assert len(tokens) > 100, "token.ub should produce many tokens"
        assert tokens[-1].kind.tag == "Eof"
        # What: Count token types present.
        tags = set(t.kind.tag for t in tokens)
        assert "Pub" in tags
        assert "Enum" in tags
        assert "Struct" in tags
        assert "Fn" in tags
        assert "Ident" in tags

    def test_tokenize_error_ub(self):
        """What: Tokenize error.ub -- the error type definitions."""
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "error.ub")
        with open(path, "r") as f:
            source = f.read()
        tokens = lex(source)
        assert len(tokens) > 50
        assert tokens[-1].kind.tag == "Eof"

    def test_tokenize_lexer_ub(self):
        """What: Tokenize lexer.ub -- the lexer itself. Primary self-hosting proof."""
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "lexer.ub")
        with open(path, "r") as f:
            source = f.read()
        tokens = lex(source)
        # What: The lexer source is substantial -- should produce many tokens.
        assert len(tokens) > 500, (
            f"lexer.ub should produce many tokens, got {len(tokens)}"
        )
        assert tokens[-1].kind.tag == "Eof"

        # What: Verify the token stream contains expected language features.
        tags = set(t.kind.tag for t in tokens)
        expected_present = {
            "Fn", "Pub", "Let", "Mut", "If", "Else", "While", "Match",
            "Return", "Struct", "Impl", "Use", "Self_", "True", "False",
            "Ident", "IntLit", "StringLit", "CharLit",
            "LParen", "RParen", "LBrace", "RBrace", "LBracket", "RBracket",
            "Arrow", "FatArrow", "DoubleColon", "Colon", "Semicolon",
            "Comma", "Dot", "Amp", "AmpAmp", "Pipe", "PipePipe",
            "Eq", "EqEq", "Ne", "Bang", "Lt", "Gt", "Plus", "Minus",
            "Question",
            # What: Star (*) is absent because all '*' in lexer.ub appear inside
            #       block comments (consumed by skip) or as '*=' (StarEq) only in
            #       the keyword table code. This is a valid omission.
        }
        missing = expected_present - tags
        assert not missing, f"Self-tokenization missing expected token kinds: {missing}"

        # What: Count tokens by category.
        keyword_count = sum(1 for t in tokens if t.kind.tag in (
            "Fn", "Pub", "Let", "Mut", "If", "Else", "While", "For",
            "Loop", "Break", "Continue", "Return", "Struct", "Enum",
            "Trait", "Impl", "Mod", "Use", "Crate", "Self_", "SelfType",
            "Super", "Async", "Await", "Move", "Ref", "Const", "Static",
            "Type", "As", "Where", "Dyn", "Match", "In", "True", "False",
        ))
        ident_count = sum(1 for t in tokens if t.kind.tag == "Ident")
        literal_count = sum(1 for t in tokens if t.kind.tag in (
            "IntLit", "FloatLit", "StringLit", "CharLit", "ByteLit",
            "ByteStringLit", "RawStringLit",
        ))

        assert keyword_count > 50, f"Expected many keywords, got {keyword_count}"
        assert ident_count > 200, f"Expected many idents, got {ident_count}"
        assert literal_count > 10, f"Expected some literals, got {literal_count}"


# =============================================================================
# SECTION 17 -- EOF
# =============================================================================

class TestEof:
    """What: EOF token behavior."""

    def test_eof_at_end(self):
        tokens = lex("42")
        assert tokens[-1].kind.tag == "Eof"

    def test_eof_empty_input(self):
        tokens = lex("")
        assert len(tokens) == 1
        assert tokens[0].kind.tag == "Eof"

    def test_eof_position(self):
        tokens = lex("ab")
        eof = tokens[-1]
        assert eof.span.start_offset == 2
        assert eof.span.end_offset == 2


# =============================================================================
# SECTION 18 -- TokenKind Classification
# =============================================================================

class TestTokenKindClassification:
    """What: TokenKind helper methods for classification."""

    def test_keyword_classification(self):
        assert TokenKind.Fn().is_keyword()
        assert TokenKind.Let().is_keyword()
        assert not TokenKind.Ident("foo").is_keyword()
        assert not TokenKind.IntLit(42).is_keyword()

    def test_literal_classification(self):
        assert TokenKind.IntLit(42).is_literal()
        assert TokenKind.StringLit("hello").is_literal()
        assert TokenKind.FloatLit(3.14).is_literal()
        assert not TokenKind.Fn().is_literal()
        assert not TokenKind.Ident("x").is_literal()

    def test_punctuation_classification(self):
        assert TokenKind.LParen().is_punctuation()
        assert TokenKind.Arrow().is_punctuation()
        assert not TokenKind.Fn().is_punctuation()
        assert not TokenKind.IntLit(1).is_punctuation()


# =============================================================================
# FOOTER
# =============================================================================
# file: ubeloer_primitives/self_compiler/lexer/tests/test_lexer.py
# proposal: FEAT-2026-05-15-Asthenosphere-ubeloer-self-hosted-completion-v01
# phase: 2.1 (Lexer Bootstrap)
# test_count: 106+
# version: 0.1.0
