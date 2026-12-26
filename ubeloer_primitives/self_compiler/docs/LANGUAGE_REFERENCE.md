# The UBELoER Language Manual

> ### ✅ VERIFICATION STATUS OF THE EXAMPLES IN THIS MANUAL
>
> **Every example here is now compiled by a harness on demand** —
> `bootstrap/tests/doc_verify/verify_doc_examples.py` extracts all 249 `sigil` blocks, compiles each
> against canon, and reports discrepancies. As of **2026-07-26**: **240 compiled, 0 discrepancies, 9
> skipped** (declared fragments and fences that deliberately show two variants side by side).
>
> This matters because of what the first run found. Until that day nothing in the tree compiled these
> examples, and **5 of 247 documented behaviour the compiler did not have.** Three of the five were
> not typos — they were the *documentation half* of deliberate soundness tightenings (`mut` going from
> advisory to enforced; un-annotated literals no longer widening past 32 bits; `bool` no longer
> coercing to `int` in comparisons). Each tightening landed with its corpus updated and its manual
> not, and each left the commit gate green, **because the gate does not read this file.**
>
> How the five were resolved — three by making the language do what the manual said, two by
> correcting the manual:
>
> | example | resolution |
> |---|---|
> | `{fn: bump}` mutating a non-`mut` parameter (2 sites) | **language fixed** — sigil gained `@mut n :: i32 :`; the construct had worked only in Rust-like syntax |
> | `!label : outer` loop label | **language fixed** — sigil loops can now be labelled; the documented head had never been implemented |
> | `@x 5000000000` | **manual corrected** — the example is annotated `:: i64`, and the false "retained at 64-bit width" claim is replaced with the real rule |
> | `(lt (lt a b) c)` chained comparison | **manual corrected** — it is rejected with `E0308`, not coerced; marked as an intentional-rejection example |
> | *"you cannot add an `i64` and an `i32`"* | **manual corrected** — mixed-width arithmetic compiles and sign-extends correctly; the mismatch rule covers comparisons only, by class not width |
>
> One earlier entry in this table was **a false positive and has been removed**: `-> impl Trait` in
> sigil return position was reported as a tri-representational parity gap, and it works — the probe
> that "isolated" it carried an unrelated syntax error. See the Traits section.
>
> **Cross-syntax SEMANTICS were probed and agree.** Seven constructs across five families were run
> in both surfaces with identical results: mixed-width add (95), bool-vs-int comparison (E0308
> both), unsigned `>>` (54), narrowing `300 as i8` (44), explicit-cast promotion (8), and both
> short-circuit operators (`&&` and `||`, each verified by an **observable side effect** — a
> marker byte written through `(cast addr &mut u8)` — rather than by a return value that would
> have looked identical whether or not the operand ran). `||` was checked because **sibling
> asymmetry is a confirmed defect class here**: the `Result`-combinator bug closed this session
> was exactly that shape, where `filter` got a guard and `map` never received the same protection.
>
> **So the gaps below are SYNTACTIC, not semantic** — things sigil cannot *say*, not things it
> does differently. That makes closing them grammar work rather than semantics reconciliation.
> Absence of evidence, not proof: seven constructs is a sample, and a semantic divergence would
> be considerably worse than any gap listed here.
>
> **THREE tri-representational parity gaps are now confirmed** — constructs the Rust-like surface
> expresses and sigil cannot: the by-value `mut` parameter above, loop labels above, and **`-> impl
> Trait` as a return type** (`fn make() -> impl Area` works; `@ret :: impl Speak :` fails to parse —
> isolated with a control, since the unmodified corpus program `ctraitimpl_sigil.ub` compiles at exit
> 42 and adding one function differing only by that return type breaks it).
>
> These were found because the Gotchas checklist is **systematically single-syntax**: of its 16
> entries, 3 illustrate code in Rust-like only, 0 in sigil, 0 in both. In a sigil-primary manual that
> asymmetry marks where a gap can hide. **But it is a heuristic, not evidence** — all three were
> tested, and only `-> impl Trait` was a gap; `deref` in a sigil `for` over `(ref v)` and
> `(cast i usize)` indexing both work. Treating the asymmetry as proof would have produced two false
> findings.
>
> **Three of these are the documentation half of deliberate soundness tightenings** (`mut` advisory →
> enforced; literals no longer widening; bool no longer coercing). The corpus was updated each time and
> the manual was not — the commit gate does not read this file. The fourth is a documented feature that
> was never built.
>
> Two of the five are also **tri-representational parity gaps**: a construct expressible in the
> Rust-like syntax and not in sigil. Note that the Gotchas below record *"Loop labels are now SUPPORTED
> (re-measured 2026-07-25)"* — that check evidently used the Rust-like form, so **a passing manual
> re-measurement certified a construct sigil cannot express.** Per-syntax checking is what catches that;
> more frequent checking of the same kind would not.

*The official guide to installing, using, and writing UBELoER — a compiled, statically-typed systems language that produces native executables. Every example in this manual was compiled and run on the current UBELoER compiler.*

> **Current as of compiler commit `a5670c9` (2026-07-25).** Checked against the self-host
> corpus — **1540 oracle-checked programs** (595 with stdout sidecars) — plus the
> **103-program reject/invalid-input corpus** that both producers must refuse. Both are
> blocking conditions of the commit gate; see *Compile-time validation* under
> *Current limitations*.
>
> *Source of truth: this file. The published page is rendered FROM it — re-publish after
> editing, or the two silently diverge.*

## Contents

- Getting Started
- Lexical Structure & Types
- Expressions and Operators
- Control Flow
- Functions
- Compound Data, Generics, Traits, and Ownership
- Standard Library Reference
- Idioms, Limitations & Quick Reference
- Common idioms and patterns
- Current limitations
- Quick reference

---

---

## Getting Started

### What is UBELoER?

UBELoER is a compiled, statically-typed systems programming language with Rust-inspired syntax. You write a program as a set of `fn` functions in a `.ub` source file, run it through the UBELoER compiler, and get back a **native executable** — a standalone Linux x86-64 program with no interpreter, no virtual machine, and no runtime to install alongside it. The file the compiler hands you *is* the program; you run it directly.

Because it is statically typed and compiled ahead of time, every type is known and every function is turned into machine code before your program ever runs. Because it targets the machine directly, a finished UBELoER program is a small, self-contained binary you can copy and execute anywhere with a compatible OS.

A UBELoER program always begins at the function named `main`, and the value `main` returns becomes the program's **exit code**. Everything in this manual is a complete program you can compile and run exactly as shown.

This chapter takes you from nothing to a running program: install the compiler, learn the compile-and-run workflow, and build up your first real program one step at a time.

---

### Installing the compiler

UBELoER is distributed as source and built into a native compiler executable on your own machine.

#### Prerequisites

- A **Linux x86-64** system (the compiler emits native x86-64 ELF executables).
- **Python 3**, used to run the one-time build script that produces the compiler binary.

That is all. The compiler it produces has no external dependencies — in particular it does *not* call out to a system assembler or linker; it writes finished executables on its own.

#### Building the compiler

From the compiler's source directory (`self_compiler`), run the build script and give it a name for the compiler executable you want it to produce:

```console
$ python3 tools/build_full_native.py ubeloer
```

The build takes roughly half a minute. It prints progress as it works and finishes with a confirmation line:

```
================================================================
Build: OK
  Output: ubeloer
  Size: 2,223,040 bytes
  Time: 29.19s
================================================================
OK: wrote 2223040 bytes to ubeloer
```

You now have `ubeloer` — **this is the UBELoER compiler**. You only need to build it once; keep it somewhere convenient (or on your `PATH`) and reuse it to compile as many programs as you like. Everywhere below, `ubeloer` means the compiler you just built.

#### Verifying your installation

Create a file called `hello.ub`:

```sigil
{fn: main}
  @ret :: i32 :
  !do : (mac println "Hello, world!")
  ~result 0
{/fn: main}
```

Compile it and run the result:

```console
$ ./ubeloer hello.ub hello.elf
$ ./hello.elf
Hello, world!
$ echo $?
0
```

If you see `Hello, world!` followed by an exit status of `0`, your compiler works and you are ready to go.

---

### Using the compiler

Working in UBELoER is a two-step loop: **compile** a source file into an executable, then **run** the executable.

#### The compile step

The compiler is a command-line tool that takes exactly two arguments:

```console
$ ./ubeloer SOURCE.ub OUTPUT.elf
```

| Argument | Meaning |
|---|---|
| `SOURCE.ub` (argv 1) | the UBELoER source file to compile |
| `OUTPUT.elf` (argv 2) | the path to write the finished native executable to |

The compiler reads your source, checks it, and writes a native ELF executable to the output path. A successful compile produces no output on the terminal — it simply writes the file and returns. (The output name is yours to choose; the `.elf` suffix is only a convention.)

#### The run step

The output file is an ordinary native executable. Make sure it is executable and run it directly:

```console
$ ./OUTPUT.elf
```

There is no launcher and no runtime flag — the operating system runs it like any other program.

#### How a program reports its result

A UBELoER program communicates its result in two independent ways, and most programs use one or both:

1. **Standard output** — whatever the program prints (with `println!` / `print!`, covered below) appears on your terminal.
2. **Exit code** — the value `main` returns becomes the process's exit status, which you can read in the shell with `echo $?`.

The exit code is the natural way to hand back a single number. Give `main` a return type of `-> i32` and make the last expression in its body the value you want:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 7
{/fn: main}
```

```console
$ ./ubeloer exit7.ub exit7.elf
$ ./exit7.elf
$ echo $?
7
```

**The exit code is a single byte, so it only holds 0–255.** A returned value outside that range *wraps* — it is reported modulo 256. This is a property of process exit codes on every OS, not a quirk of UBELoER, but it surprises newcomers, so keep it in mind:

| `main` returns | Exit code you observe | Why |
|---|---|---|
| `0` | `0` | in range |
| `7` | `7` | in range |
| `255` | `255` | in range (the maximum) |
| `300` | `44` | 300 − 256 = 44 |
| `0 - 4` (i.e. −4) | `252` | 256 − 4 = 252 |

Two verified demonstrations of the wrap:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 300
{/fn: main}
```
```console
$ ./wrap.elf; echo $?
44
```

```sigil
{fn: main}
  @ret :: i32 :
  ~result (sub 0 4)
{/fn: main}
```
```console
$ ./neg.elf; echo $?
252
```

The rule of thumb: **use the exit code for small status numbers (0–255); when you need to communicate a larger or negative number, print it instead.**

---

### Your first program, step by step

This section builds one complete program — computing and reporting the area of a rectangle — starting from the smallest thing that compiles and adding one idea at a time. Every step is a full program; compile and run each one as you go.

#### Step 1 — The smallest program

Every UBELoER program needs a function named `main`. The smallest complete program is a `main` that does nothing and exits successfully:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 0
{/fn: main}
```

```console
$ ./ubeloer smallest.ub smallest.elf
$ ./smallest.elf; echo $?
0
```

Notice the shape of a function: the keyword `fn`, the name `main`, an empty parameter list `()`, the return type `-> i32` (a 32-bit signed integer), and a body in braces `{ }`. The body here is a single expression, `0`. **A block whose last line is an expression with no trailing semicolon evaluates to that expression's value**, and for `main` that value becomes the exit code. So this program exits `0`.

`main` does not have to return anything. If you omit the `-> i32`, the program simply exits `0`:

```sigil
{fn: main}
  !do : (mac println "no return type needed")
{/fn: main}
```
```console
$ ./noret.elf; echo $?
no return type needed
0
```

#### Step 2 — Returning a value

To hand back a specific number, make it the body's final expression:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 42
{/fn: main}
```

This exits `42`. There is a second, explicit way to return: write `return VALUE;` (note the semicolon), which returns immediately from wherever it appears. These two `main` functions behave identically:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 42
{/fn: main}
{fn: main}
  @ret :: i32 :
  !return : 42
{/fn: main}
```

The distinction to remember: a line **ending in a semicolon** is a *statement* (it produces no value), while a **final line with no semicolon** is the block's *value*.

While you are here, note that UBELoER supports two styles of comment, both ignored by the compiler — line comments with `//` and block comments wrapped in `/* ... */`:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 5
{/fn: main}
```
```console
$ ./comments.elf; echo $?
5
```

#### Step 3 — Variables and arithmetic

Real programs compute with named values. Introduce a variable with `let NAME: TYPE = VALUE;`. Let's compute the area of a 6-by-7 rectangle:

```sigil
{fn: main}
  @ret :: i32 :
  @width :: i32 : 6
  @height :: i32 : 7
  @area :: i32 : (mul width height)
  ~result area
{/fn: main}
```
```console
$ ./ubeloer vars.ub vars.elf
$ ./vars.elf; echo $?
42
```

Each `let` line ends in a semicolon — it is a statement that binds a name. The final line, `area`, has no semicolon, so it is the value returned. Arithmetic uses the familiar operators `+ - * /` (and `%` for remainder), with the usual precedence (`*` and `/` bind tighter than `+` and `-`). Here `width * height` is `42`, which flows into `area` and out as the exit code.

#### Step 4 — A function

As programs grow, you factor repeated work into your own functions. A function is `fn`, a name, a parameter list where each parameter is written `name: Type`, an optional `-> ReturnType`, and a body. Let's pull the area calculation into its own function and call it from `main`:

```sigil
{fn: area}
  {params}
    @width :: i32 :
    @height :: i32 :
  {/params}
  @ret :: i32 :
  ~result (mul width height)
{/fn: area}
{fn: main}
  @ret :: i32 :
  @a :: i32 : (fcall area 6 7)
  ~result a
{/fn: main}
```
```console
$ ./ubeloer func.ub func.elf
$ ./func.elf; echo $?
42
```

`area` takes two `i32` parameters and returns their product (again, a tail expression — no semicolon). `main` calls it as `area(6, 7)`, binds the result to `a`, and returns it. Definition order does not matter: `main` may call a function defined above or below it.

#### Step 5 — Printing

Returning a value through the exit code is fine for a single small number, but to show text or larger numbers you *print* to standard output. The `println!` macro writes its argument followed by a newline. Its simplest form takes a string literal; to print a value, use a format string containing one `{}` hole followed by the value to drop into it:

```sigil
{fn: area}
  {params}
    @width :: i32 :
    @height :: i32 :
  {/params}
  @ret :: i32 :
  ~result (mul width height)
{/fn: area}
{fn: main}
  @ret :: i32 :
  @a :: i32 : (fcall area 6 7)
  !do : (mac println "The area is:")
  !do : (mac println "{}" a)
  ~result 0
{/fn: main}
```
```console
$ ./ubeloer print_area.ub print_area.elf
$ ./print_area.elf
The area is:
42
$ echo $?
0
```

The first `println!` prints a fixed line. The second prints the value of `a` in place of the `{}`. Because we now report the answer by printing it, `main` just returns `0` to signal success.

> **Tip:** an integer *expression* in the `{}` hole — `println!("{}", a + b)` — prints its value directly. Computing the value into a named `let` binding first is still the clearest style and is the idiom used through much of this manual.

#### You now have a running program

You have gone from zero to a complete UBELoER program that defines a function, uses variables and arithmetic, prints text and a computed value, and reports success through its exit code — building it, compiling it with `./ubeloer`, and running the native result at each step. That compile-and-run loop, plus the language features introduced in the following chapters, is everything you need to write real UBELoER programs.

---

---

## Lexical Structure & Types

This section defines the raw material of every UBELoER program: how source text is broken into tokens, the exact spelling of every literal, the reserved words, and the complete set of primitive types with their widths, ranges, overflow behavior, and conversion rules. Every syntax form and every result shown below was compiled and run with the reference toolchain; outputs are the real observed exit codes and stdout.

### Source text and tokens

A UBELoER source file is a stream of ASCII text. The compiler reads it left to right and groups the characters into **tokens** — the indivisible words of the language. Whitespace (spaces, tabs, newlines, carriage returns) and comments separate tokens but are otherwise insignificant: the layout of your program is free-form, and indentation carries no meaning. There are no significant newlines and no line-continuation characters.

Tokens fall into five families:

| Family | Examples | Covered in |
|---|---|---|
| **Identifiers** | `main`, `total`, `snake_case2`, `_tmp` | this section |
| **Keywords** | `fn`, `let`, `if`, `match`, `as` | this section |
| **Literals** | `42`, `0xFF`, `3.14`, `'A'`, `true`, `"hi"`, `b'A'` | this section |
| **Operators & punctuation** | `+ - * / % == && \| :: -> => .. ..= ( ) { } [ ] , ; : .` | Operators & Expressions |
| **Comments** | `// …`, `/* … */` | this section (discarded) |

The delimiter and punctuation tokens the lexer recognizes are: `( ) { } [ ]` (grouping), `, ; : ::` (separators and the path separator), `. .. ..=` (field access and ranges), `-> =>` (function-return and match arrows), `@ # ? ~` (attribute/pattern sigils), and the operator tokens `+ - * / % ! & | ^ << >> = == != < > <= >=` together with their compound-assignment forms `+= -= *= /= %= &= |= ^= <<= >>=`. Their meanings are given in the Operators & Expressions section; here we only note that they are single tokens produced by *maximal munch* — the lexer always takes the longest operator that matches, so `<<=` is one token, not three.

### Comments

Comments are removed before parsing and never affect a program. Two forms exist:

- **Line comment** — `//` runs to the end of the line.
- **Block comment** — `/* … */` spans any number of lines. Block comments **nest**: an inner `/* … */` must be closed before the outer one, so you can comment out a region that already contains comments.

```sigil
{fn: main}
  @ret :: i32 :
  ~result 3
{/fn: main}
```
*Exits `3`.*

```sigil
{fn: main}
  @ret :: i32 :
  ~result 8
{/fn: main}
```
*Exits `8`.*

```sigil
{fn: main}
  @ret :: i32 :
  ~result 5
{/fn: main}
```
*Exits `5`.* The inner `*/` closes only the inner comment; the outer text stays commented until the final `*/`.

### Identifiers

An identifier names a variable, function, parameter, field, type, or module. The rules are:

- The first character must be an ASCII letter (`a`–`z`, `A`–`Z`) or an underscore (`_`).
- Each following character must be an ASCII letter, an ASCII digit (`0`–`9`), or an underscore.
- Identifiers are **case-sensitive**: `total`, `Total`, and `TOTAL` are three different names.
- Non-ASCII letters are not permitted in identifiers.

```sigil
{fn: main}
  @ret :: i32 :
  @_x :: i32 : 3
  @camelCase :: i32 : 4
  @snake_case2 :: i32 : 5
  ~result (add (add _x camelCase) snake_case2)
{/fn: main}
```
*Exits `12`.* Leading underscore, mixed case, and a trailing digit are all valid identifier characters.

A bare underscore `_` on its own is **not** an identifier — it is the wildcard token, used to discard a value or match any pattern (see Control Flow). You cannot read a value out of `_`.

> **Naming rule that matters — start value names with a lowercase letter or underscore.** A bare identifier that starts with an **uppercase** letter is treated in expression position as a *type / enum-variant / unit-struct path*, not as a local variable. Binding a value to such a name compiles, but reading it back does not give you the value:
>
> ```rust
> fn main() -> i32 { let Foo: i32 = 6; Foo }   // Exits 248 (garbage — `Foo` read as a type path)
> fn main() -> i32 { let foo: i32 = 6; foo }   // Exits 6   (correct)
> ```
>
> Always name variables, parameters, and fields in `lower_snake_case`; reserve leading-capital names (`Point`, `Shape`) for types and enum variants.

### Keywords

The following words are **reserved** and cannot be used as identifiers. They are recognized by the lexer at every position:

| | | | | | |
|---|---|---|---|---|---|
| `fn` | `let` | `mut` | `if` | `else` | `while` |
| `for` | `loop` | `break` | `continue` | `return` | `match` |
| `in` | `struct` | `enum` | `trait` | `impl` | `type` |
| `const` | `static` | `pub` | `mod` | `use` | `crate` |
| `self` | `Self` | `super` | `ref` | `dyn` | `where` |
| `as` | `extern` | `true` | `false` | `async` | `await` |
| `move` | | | | | |

`true` and `false` are keywords (the two boolean literals), not identifiers. `self` (lowercase, the method receiver) and `Self` (uppercase, the implementing type) are distinct keywords. A handful of these words are reserved for forward compatibility but are not part of the usable language today — in particular `async`, `await`, and `move` are recognized by the lexer but there is no working asynchronous or closure-capture feature behind them; treat them as reserved-but-inactive.

### Integer literals

An integer literal is a run of digits, optionally in a non-decimal base, optionally with `_` separators and a type suffix.

**Decimal.** Plain base-10 digits:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 123
  ~result x
{/fn: main}
```
*Exits `123`.*

**Digit separators.** An underscore `_` may appear between or after digits to group them for readability; it has no effect on the value. (A leading underscore is *not* a separator — it would begin an identifier.)

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 1000
  @y :: i32 : (sub x 1000)
  ~result y
{/fn: main}
```
*Exits `0`.* `1_000` is exactly `1000`. Interior groups (`1_2_3` = 123) and a trailing underscore (`100_` = 100) are both accepted.

**Radix prefixes.** Hexadecimal, octal, and binary literals use a `0x`, `0o`, or `0b` prefix. The prefix letter and the hex digits are case-insensitive, and `_` separators are allowed inside them.

| Prefix | Base | Example | Value |
|---|---|---|---|
| `0x` / `0X` | 16 | `0xFF`, `0XfF`, `0xFF_FF` | 255, 255, 65535 |
| `0o` / `0O` | 8 | `0o77` | 63 |
| `0b` / `0B` | 2 | `0b1010`, `0b1111_1111` | 10, 255 |

```sigil
{fn: main}
  @ret :: i32 :
  @h :: i32 : 255
  @o :: i32 : 63
  @b :: i32 : 10
  ~result (add (add h o) b)
{/fn: main}
```
*Exits `72`.* `h=255` (`0xFF`), `o=63` (`0o77`), `b=10` (`0b1010`); their sum is 328, whose low byte — the value that fits in the process exit code — is 72.

**Type suffix.** A literal may carry an explicit integer type suffix (`i8 i16 i32 i64 isize u8 u16 u32 u64 usize`) written with no space. The suffix fixes the literal's type; it does not change the numeric value.

```sigil
{fn: main}
  @ret :: i32 :
  @x 42
  ~result x
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x 200
  ~result (cast x i32)
{/fn: main}
```

**Precision limit.** Decimal integer literals are exact up to **18 significant digits**. `999999999999999999` (eighteen 9s) is read exactly. A literal with 19 or more digits silently drops its trailing digit(s):

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i64 : 1234567890123456789
  !do : (mac println "{}" x)
  ~result 0
{/fn: main}
```
*Prints `123456789012345678`* — the nineteenth digit is lost. Because of this, the exact maximum values of `i64`/`u64` (which have 19–20 digits) cannot be written as decimal literals; construct them with arithmetic or a `0x…` hex literal instead.

### Floating-point literals

A floating-point literal has a decimal point with **at least one digit on each side**, and/or an exponent. `f64` is the floating-point type (see the type table); floats are computed in 64-bit IEEE-754 double precision.

- **Fractional form** — `9.7`, `1_234.5` (separators allowed). There must be a digit after the `.`; `1.` and a leading-dot `.5` are **not** valid float literals (a leading-dot literal fails to compile), because `1.foo()` must remain a field/method access.
- **Exponent form** — `e`/`E` followed by an optional sign and digits: `1e3` (= 1000.0), `1.5e2` (= 150.0), `2500.0e-2` (= 25.0).
- **Type suffix** — `3.0f64` (and `f32`, discussed under limitations).

```sigil
{fn: main}
  @ret :: i32 :
  @a :: f64 : 9.7
  @b :: f64 : 150.0
  @c :: f64 : 25.0
  ~result (add (add (cast a i32) (cast b i32)) (cast c i32))
{/fn: main}
```
*Exits `184`.* (9 + 150 + 25.)

```sigil
{fn: main}
  @ret :: i32 :
  @x :: f64 : 1234.5
  ~result (cast x i32)
{/fn: main}
```
*Exits `210`.* `1_234.5` truncates to 1234; the exit code shows its low byte (1234 mod 256 = 210).

Floating-point arithmetic behaves as IEEE-754 doubles:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: f64 : 0.1
  @b :: f64 : 0.2
  @c :: f64 : (add a b)
  ~result (cast (mul c 100.0) i32)
{/fn: main}
```
*Exits `30`.* `0.1 + 0.2` ≈ 0.30000000000000004; multiplied by 100 and truncated gives 30.

### Boolean literals

The two boolean literals are the keywords `true` and `false`, of type `bool`:

```sigil
{fn: main}
  @ret :: i32 :
  @b :: bool : true
  {flow: result}
    !kind : if
    !cond : b
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
{fn: main}
  @ret :: i32 :
  @b :: bool : false
  {flow: result}
    !kind : if
    !cond : b
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```

### Character literals

A character literal is a single character (or one escape sequence) in single quotes, e.g. `'A'`. Its type is `char` — a 32-bit Unicode scalar value. Cast it to an integer with `as` to obtain its code point.

```sigil
{fn: main}
  @ret :: i32 :
  @c :: char : 'A'
  ~result (cast c i32)
{/fn: main}
```
*Exits `65`.*

**Escape sequences.** Inside a character literal (and inside a string literal — the escape set is identical) a backslash introduces an escape. The following escapes compile and run, each producing exactly one code unit:

| Escape | Meaning | Code point |
|---|---|---|
| `\n` | newline (line feed) | 10 |
| `\r` | carriage return | 13 |
| `\t` | horizontal tab | 9 |
| `\\` | backslash | 92 |
| `\"` | double quote | 34 |
| `\'` | single quote | 39 |
| `\0` | null | 0 |

```sigil
{fn: main}
  @ret :: i32 :
  @c :: char : '\n'
  ~result (cast c i32)
{/fn: main}
{fn: main}
  @ret :: i32 :
  @c :: char : '\\'
  ~result (cast c i32)
{/fn: main}
{fn: main}
  @ret :: i32 :
  @c :: char : '\0'
  ~result (cast c i32)
{/fn: main}
```

Every escape in the table above yields one byte. The following string, containing six escapes plus seven plain characters, has length 13:

```sigil
{fn: main}
  @ret :: i32 :
  @s :: &str : "a\tb\\c\"d\ne\rf\0g"
  ~result (cast (call s len) i32)
{/fn: main}
```
*Exits `13`.* (`a`, TAB, `b`, `\`, `c`, `"`, `d`, LF, `e`, CR, `f`, NUL, `g`.)

> The numeric escapes `\xHH` (two hex digits) and `\u{…}` (braced Unicode) are recognized by the lexer but **do not currently compile** — a source file using them is rejected. Until that is resolved, express a specific code point by casting an integer: `let c: char = 66 as char;` gives `'B'`. See Limitations.

### Byte literals

A byte literal `b'x'` denotes a single byte of type `u8` (the ASCII/Latin-1 value of the character), and it accepts the same escapes as character literals:

```sigil
{fn: main}
  @ret :: i32 :
  @b :: u8 : b'A'
  ~result (cast b i32)
{/fn: main}
{fn: main}
  @ret :: i32 :
  @b :: u8 : b'\n'
  ~result (cast b i32)
{/fn: main}
```

### String literals

A string literal is text in double quotes, `"…"`, with the escape set above; its type is the string slice `&str`. String values and their methods are covered in the Strings section; here we note only their lexical form and that raw string literals (`r"…"`, `r#"…"#`) are recognized by the lexer but do not compile — use ordinary `"…"` strings with escapes.

### The primitive types

UBELoER is statically typed. Every value has a type known at compile time. The primitive (built-in) types are the fixed-width integers, `bool`, `char`, and `f64`:

| Type | Kind | Bits | Range |
|---|---|---:|---|
| `i8`  | signed integer | 8  | −128 … 127 |
| `i16` | signed integer | 16 | −32 768 … 32 767 |
| `i32` | signed integer | 32 | −2 147 483 648 … 2 147 483 647 |
| `i64` | signed integer | 64 | −9 223 372 036 854 775 808 … 9 223 372 036 854 775 807 |
| `isize` | signed integer | 64 | same as `i64` (pointer-sized) |
| `u8`  | unsigned integer | 8  | 0 … 255 |
| `u16` | unsigned integer | 16 | 0 … 65 535 |
| `u32` | unsigned integer | 32 | 0 … 4 294 967 295 |
| `u64` | unsigned integer | 64 | 0 … 18 446 744 073 709 551 615 |
| `usize` | unsigned integer | 64 | same as `u64` (pointer-sized, used for lengths and indices) |
| `bool` | boolean | — | `false` or `true` |
| `char` | Unicode scalar | 32 | code points `0` … `0x10FFFF` |
| `f64` | floating-point | 64 | IEEE-754 double |

The boundary values behave exactly as the table says — each was confirmed:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: u8 : 255
  @n :: i32 : (cast x i32)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x :: u16 : 65535
  @n :: i32 : (cast x i32)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x :: u32 : 4294967295
  @n :: i64 : (cast x i64)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x :: i8 : 127
  @n :: i32 : (cast x i32)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x :: i16 : 32767
  @n :: i32 : (cast x i32)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
{fn: main}
  @ret :: i32 :
  @x :: i32 : 2147483647
  !do : (mac println "{}" x)
  ~result 0
{/fn: main}
```

`isize` and `usize` are the pointer-sized integers — 64-bit on this platform, identical in range to `i64` and `u64`. `usize` is the type of array/vector lengths and indices. `char` is a full 32-bit Unicode scalar value: `'A' as i32` is 65, and any code point round-trips through an integer cast.

### Integer semantics: representation, overflow, and default inference

**Representation.** Internally every integer value lives in a 64-bit machine register. For the 64-bit types (`i64`, `u64`, `isize`, `usize`) that register *is* the value. For a narrower declared type (`i8/i16/i32`, `u8/u16/u32`) the value is normalized to its declared width after each operation — masked to the low N bits for unsigned types, sign-extended from bit N−1 for signed types.

**Overflow wraps (two's-complement / modular).** Arithmetic on a declared sub-64-bit type wraps around its range rather than trapping:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u8 : 255
  @b :: u8 : 1
  @c :: u8 : (add a b)
  ~result (cast c i32)
{/fn: main}
```
*Exits `0`.* `255 + 1` wraps to `0` in `u8` (modulo 256).

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u16 : 65535
  @b :: u16 : 3
  @c :: u16 : (add a b)
  ~result (cast c i32)
{/fn: main}
```
*Exits `2`.* `65535 + 3` wraps to `2` in `u16`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i8 : 127
  @b :: i8 : 1
  @c :: i8 : (add a b)
  {flow: result}
    !kind : if
    !cond : (eq c (sub 0 128))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* Signed overflow wraps too: `127 + 1` becomes `−128` in `i8` (the equality holds, so the program returns 1).

**Exit-code wrapping.** Separately from type overflow, a value returned from `main` is delivered to the operating system as a single byte (0–255). A returned value outside that range is reported modulo 256, and a negative value wraps: returning `300` exits `44`, returning `−1` exits `255`. To observe a full-width number, print it rather than returning it.

**Default inference.** When you omit the type annotation on a `let`, the compiler infers it. An unannotated integer literal is held at 64-bit width, so it can carry values far beyond `i32`:

```sigil
{fn: main}
  @ret :: i32 :
  @x 5
  @y (add x 10)
  ~result y
{/fn: main}
```
*Exits `15`.* No annotations needed.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i64 : 5000000000
  @y :: i64 : x
  @z :: i64 : (sub y 4999999000)
  ~result (cast z i32)
{/fn: main}
```
*Exits `1000`.* Note the annotation on `x`: **an un-annotated integer literal does not widen past 32 bits.** Written as `@x 5000000000` this is rejected with `error[E0080]: this integer literal is out of range for its type` — the value is fine at 64-bit width, but inference will not reach for that width on its own. (An earlier edition of this manual claimed the un-annotated literal was "retained at 64-bit width"; that stopped being true when literal-overflow refusals landed, and the example beneath the claim went unfixed because nothing compiled it.)

So the rule of thumb below is not merely stylistic: annotate a type when you need a specific width or wrapping behavior; leave it off for ordinary local arithmetic that fits in 32 bits. A 19-digit literal *with* an `i64` annotation is exact — only the inference default is capped.

### Conversions with `as`

UBELoER performs **no implicit numeric conversions** — you convert explicitly with the `as` operator, whose right-hand side is a type. `as` converts between any two numeric types and between integers and `char`/`bool`. The rules are:

| Conversion | Rule | Example → result |
|---|---|---|
| **Widening** (small → large) | value preserved; unsigned zero-extends, signed sign-extends | `200u8 as i64` → 200; `(-1i8) as i64` → −1 |
| **Narrowing** (large → small) | keep the low bits of the target width | `300 as u8` → 44; `1000 as u8` → 232 |
| **Signed narrowing** | keep low bits, then sign-extend from the new top bit | `200 as i8` → −56 |
| **Unsigned ↔ signed, same width** | reinterpret the bits (no value change) | `255u8 as i8` → −1; `(-1i32) as u32` → 4294967295 |
| **int → char** | integer becomes the code point | `66 as char` → `'B'` |
| **char → int** | code point becomes the integer | `'A' as u8` → 65 |
| **bool → int** | `false`→0, `true`→1 | `true as i32` → 1 |
| **int → f64** | nearest representable double | `5 as f64` → 5.0 |
| **f64 → int** | **truncate toward zero** (not rounded, not floored) | `9.7 as i32` → 9; `-2.9 as i32` → −2 |

Each rule was verified directly:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: u8 : 200
  @y :: i64 : (cast x i64)
  ~result (cast y i32)
{/fn: main}
```
*Exits `200`.* Widening preserves the value.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 300
  ~result (cast (cast x u8) i32)
{/fn: main}
```
*Exits `44`.* Narrowing to `u8` keeps the low 8 bits: 300 & 0xFF = 44.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 200
  @y :: i8 : (cast x i8)
  {flow: result}
    !kind : if
    !cond : (eq y (sub 0 56))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* `200 as i8` keeps the low 8 bits (0xC8) and interprets the top bit as sign → −56.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: u8 : 255
  @y :: i8 : (cast x i8)
  {flow: result}
    !kind : if
    !cond : (eq y (sub 0 1))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* Same-width signed/unsigned conversion reinterprets the bit pattern: `255u8` becomes `−1i8`.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : (sub 0 1)
  @y :: u32 : (cast x u32)
  @n :: i64 : (cast y i64)
  !do : (mac println "{}" n)
  ~result 0
{/fn: main}
```
*Prints `4294967295`.* `−1i32` reinterpreted as `u32` is the all-ones pattern.

```sigil
{fn: main}
  @ret :: i32 :
  @i :: i8 : (sub 0 1)
  @w :: i64 : (cast i i64)
  {flow: result}
    !kind : if
    !cond : (eq w (sub 0 1))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* Widening a signed value sign-extends: `−1i8` stays `−1` as `i64`.

```sigil
{fn: main}
  @ret :: i32 :
  @b :: bool : true
  @n :: i32 : (cast b i32)
  @c :: bool : false
  @m :: i32 : (cast c i32)
  ~result (add (mul n 10) m)
{/fn: main}
```
*Exits `10`.* `true as i32` is 1, `false as i32` is 0.

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 5
  @f :: f64 : (cast n f64)
  @g :: f64 : (add f 0.5)
  ~result (cast (mul g 10.0) i32)
{/fn: main}
```
*Exits `55`.* `5 as f64` is 5.0; adding 0.5 and scaling gives 55.

```sigil
{fn: main}
  @ret :: i32 :
  @f :: f64 : (neg 2.9)
  @n :: i32 : (cast f i32)
  ~result (sub 0 n)
{/fn: main}
```
*Exits `2`.* `−2.9 as i32` truncates *toward zero* to `−2` (not `−3`); negating gives 2.

### Lexical & type limitations

The following are the sharp edges to know when relying on lexical and type features:

- **`\xHH` and `\u{…}` escapes do not compile.** They are accepted by the tokenizer but rejected downstream. Use the plain escapes (`\n \r \t \\ \" \' \0`) and obtain other code points via an integer `as char` cast.
- **No leading-dot float literals.** Write `0.5`, not `.5`; and a float needs a digit after the point (`1.0`, not `1.`).
- **Raw strings (`r"…"`) do not compile.** Use ordinary double-quoted strings with escapes.
- **Decimal integer literals are exact to 18 significant digits.** A 19–20 digit literal drops trailing digits, so the exact `i64`/`u64` maxima are not writable in decimal — use hex (`0x…`) or arithmetic.
- **`f64` is the floating-point type.** An `f32` annotation is accepted but the value is computed at 64-bit (double) precision, so treat `f64` as the sole float type.
- **Variables must not start with an uppercase letter.** A leading-capital bare name in expression position is read as a type/variant path and yields garbage when used as a value; name variables in `lower_snake_case`.
- **Overflow wraps silently.** There is no overflow trapping; sub-64-bit arithmetic wraps modulo its width, and `main`'s return is truncated to one byte.

---

---

## Expressions and Operators

In UBELoER almost everything that computes a value is an *expression*, and expressions are the raw material of every function body. This section is the exhaustive reference for how expressions combine: the full operator set, exact precedence and associativity, the precise semantics of every operator (including the sharp edges around signedness, truncation, and overflow), and the rule that lets blocks and `if`/`else` themselves stand in as values.

Every example below is a complete program that was compiled and run; the result line under each one shows its **actual** exit code (the low byte of `main`'s `i32` return — see *Types and Values*) or its printed stdout.

### Expressions vs. statements

A **statement** ends in a semicolon and produces no value. An **expression** produces a value. A block `{ … }` is itself an expression: its value is the value of its final expression *when that final line has no trailing semicolon*. Add a semicolon and the block yields nothing (the unit value).

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : {body} @a :: i32 : 3 @b :: i32 : 4 ~result (mul a b) {/body}
  ~result x
{/fn: main}
```
*Exits `12`.* The inner block's tail `a * b` (no semicolon) is its value, bound to `x`.

This "the tail expression is the value" rule is what makes operators, `if`/`else`, `match`, `loop`, and blocks all composable in the same slots.

### The operator precedence table

UBELoER uses a single precedence ladder that matches Rust's. The table below lists every operator group from **tightest binding (evaluated first)** to **loosest**. Every level and every associativity in this table was verified empirically (discriminating examples follow in each subsection).

| Prec | Operators | Arity / position | Associativity | Notes |
|-----:|-----------|------------------|---------------|-------|
| 15 (tightest) | `::` | path separator | left | `Type::method`, `Enum::Variant` |
| 14 | `f(...)` call · `a[i]` index · `.field` / `.method()` · `?` | postfix | left | `?` propagates `Result`/`Option` (see *Error Handling*) |
| 13 | `-` `!` `*` `&` `&mut` | prefix (unary) | right | negate, complement/NOT, deref, borrow |
| 12 | `as` | binary (RHS is a type) | left | numeric / `char` / `bool` cast |
| 11 | `*` `/` `%` | binary | left | multiply, divide, remainder |
| 10 | `+` `-` | binary | left | add, subtract |
| 9 | `<<` `>>` | binary | left | shift left / right |
| 8 | `&` | binary | left | bitwise AND |
| 7 | `^` | binary | left | bitwise XOR |
| 6 | `\|` | binary | left | bitwise OR |
| 5 | `==` `!=` `<` `<=` `>` `>=` | binary | left | comparisons; each yields `bool` |
| 4 | `&&` | binary | left | logical AND (short-circuit) |
| 3 | `\|\|` | binary | left | logical OR (short-circuit) |
| 2 | `..` `..=` | binary | non-chaining | range construction |
| 1 (loosest) | `=` `+=` `-=` `*=` `/=` `%=` `&=` `\|=` `^=` `<<=` `>>=` | binary | right | assignment / compound assignment |

Two facts in this table routinely surprise newcomers:

1. **Bitwise operators bind *tighter* than comparisons** (levels 6–8 above level 5). This is the opposite of C. In UBELoER `a & b == c` means `(a & b) == c`, not `a & (b == c)`. This is the safer, more intuitive grouping — but if you are coming from C, do not rely on muscle memory.
2. **Comparisons chain left-associatively** (see the comparison section) — `a < b < c` *compiles* here, whereas in Rust it is an error. It almost certainly does not mean what you want.

Parentheses always override precedence and are the recommended tool whenever an expression mixes operator families.

```sigil
{fn: main}
  @ret :: i32 :
  ~result (sub (add 2 (mul 3 4)) (div 10 2))
{/fn: main}
```
*Exits `9`.* Grouped as `2 + (3*4) - (10/2) = 2 + 12 - 5`.

```sigil
{fn: main}
  @ret :: i32 :
  ~result (shl 1 (add 2 1))
{/fn: main}
```
*Exits `8`.* `+` (level 10) binds tighter than `<<` (level 9), so this is `1 << (2+1) = 1 << 3`.

```sigil
{fn: main}
  @ret :: i32 :
  ~result (shl (add 4 1) 2)
{/fn: main}
```
*Exits `20`.* Now the addition is on the left: `(4+1) << 2 = 5 << 2`.

### Arithmetic operators: `+ - * / %`

The five binary arithmetic operators work on every integer type and (for `+ - * /`) on `f64`. Both operands of a binary arithmetic operator must be the **same type**; use `as` to convert first.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 20
  @b :: i32 : 6
  @add :: i32 : (add a b)
  @sub :: i32 : (sub a b)
  @mul :: i32 : (mul a b)
  @div :: i32 : (div a b)
  @rem :: i32 : (rem a b)
  ~result (add (add (add (add add sub) mul) div) rem)
{/fn: main}
```
*Exits `165`.*

**Integer division truncates toward zero** (it does *not* floor). The remainder `%` then takes the **sign of the left operand (the dividend)**, so the identity `(a/b)*b + a%b == a` always holds.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : (neg 7)
  @b :: i32 : 2
  ~result (div a b)
{/fn: main}
```
*Exits `253`.* `-7 / 2 = -3` (truncated toward zero, not `-4`); `-3` as an exit byte is `256 - 3 = 253`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 7
  @b :: i32 : (neg 2)
  ~result (div a b)
{/fn: main}
```
*Exits `253`.* `7 / -2 = -3` as well — the sign rules are symmetric.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : (neg 7)
  @b :: i32 : 2
  ~result (rem a b)
{/fn: main}
```
*Exits `255`.* `-7 % 2 = -1` (sign of the dividend), shown as `256 - 1 = 255`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 7
  @b :: i32 : (neg 2)
  ~result (rem a b)
{/fn: main}
```
*Exits `1`.* `7 % -2 = 1` — again the dividend's sign wins, so the result is positive.

For **unsigned** types, `/` and `%` are the plain unsigned operations:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u32 : 17
  @b :: u32 : 5
  ~result (cast (div a b) i32)
{/fn: main}
```
*Exits `3`.*

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u32 : 17
  @b :: u32 : 5
  ~result (cast (rem a b) i32)
{/fn: main}
```
*Exits `2`.*

**Overflow wraps** (two's-complement / modular), silently — there is no overflow panic:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u8 : 200
  @b :: u8 : 100
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `44`.* `200 + 100 = 300`, which wraps modulo 256 to `44` inside the `u8`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 2000000000
  @b :: i32 : 2000000000
  ~result (add a b)
{/fn: main}
```
*Exits `0`.* `4000000000` exceeds the `i32` range and wraps to a negative value whose low byte is `0`.

**Division or remainder by zero is a runtime trap**, not a compile error. The process is killed by `SIGFPE`:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 10
  @b :: i32 : 0
  ~result (div a b)
{/fn: main}
```
*The process dies with exit `136`.* An exit code of `128 + n` denotes death by signal `n`; `136 = 128 + 8` is `SIGFPE`. The same happens for `10 % 0`. Guard divisors you do not control (the short-circuit `&&` in the logical section shows the idiom).

### Bitwise operators: `& | ^` and the `!` overload

`&`, `|`, and `^` are bitwise AND, OR, and XOR on integer operands.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 12
  @y :: i32 : 10
  @a :: i32 : (bitand x y)
  @o :: i32 : (bitor x y)
  @e :: i32 : (bitxor x y)
  !do : (mac println "{}" a)
  !do : (mac println "{}" o)
  !do : (mac println "{}" e)
  ~result 0
{/fn: main}
```
*Prints:*
```
8
14
6
```
*then exits `0`.*

There is **no `~` operator**. Bitwise complement is folded into prefix `!`, which is overloaded by operand type:

- On an **integer**, `!x` flips every bit (ones' complement). For a signed integer this is `-x - 1`; for an unsigned integer of width *N* it is `(2^N − 1) − x`.
- On a **`bool`**, `!b` is logical negation.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 5
  ~result (not a)
{/fn: main}
```
*Exits `250`.* `!5 == -6` (that is, `-5 - 1`); `-6` as an exit byte is `250`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u8 : 5
  ~result (cast (not a) i32)
{/fn: main}
```
*Exits `250`.* In a `u8`, `!5 == 255 - 5 == 250` — the complement stays inside the unsigned type (no sign extension).

```sigil
{fn: main}
  @ret :: i32 :
  @b :: bool : false
  {flow: result}
    !kind : if
    !cond : (not b)
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* The same `!` token is logical NOT on a `bool`.

The bitwise operators nest by the precedence table: `&` (8) binds tighter than `^` (7), which binds tighter than `|` (6).

```sigil
{fn: main}
  @ret :: i32 :
  ~result (bitxor 1 (bitand 3 2))
{/fn: main}
```
*Exits `3`.* `&` first: `1 ^ (3 & 2) = 1 ^ 2 = 3`.

```sigil
{fn: main}
  @ret :: i32 :
  ~result (bitor 1 (bitxor 2 3))
{/fn: main}
```
*Exits `1`.* `^` before `|`: `1 | (2 ^ 3) = 1 | 1 = 1`.

### Shift operators: `<< >>`

`<<` shifts left (filling zeros in the low bits). `>>` is **type-directed**: on a **signed** type it is an *arithmetic* shift that copies the sign bit down (preserving sign); on an **unsigned** type it is a *logical* shift that fills the high bits with zeros. The operand's declared type is what selects the behavior, so annotate deliberately.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : (shl 1 4)
  @b :: i32 : (shr 240 2)
  ~result (add a b)
{/fn: main}
```
*Exits `76`.* `1 << 4 = 16`, `240 >> 2 = 60`.

The cleanest demonstration of the signedness split uses the same bit pattern `0xF8` under two types:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i8 : (neg 8)
  ~result (cast (shr a 1) i32)
{/fn: main}
```
*Exits `252`.* `-8` is `0xF8`; the **arithmetic** shift keeps the sign, giving `-4` (exit byte `252`).

```sigil
{fn: main}
  @ret :: i32 :
  @a :: u8 : 248
  ~result (cast (shr a 1) i32)
{/fn: main}
```
*Exits `124`.* `248` is also `0xF8`, but the **logical** shift fills a zero, giving `0x7C = 124`.

Two more edge cases:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : (neg 1)
  ~result (cast (shr a 1) i32)
{/fn: main}
```
*Exits `255`.* All-ones stays all-ones under an arithmetic shift: `-1 >> 1 == -1`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 3
  ~result (shl a 30)
{/fn: main}
```
*Exits `0`.* `3 << 30 = 0xC0000000`, which occupies the sign bit and beyond; its low byte is `0`. Shifting bits off the top simply discards them (modular). The shift amount may be any integer expression (`a << s` with a variable `s`), not just a literal.

### Comparison operators: `== != < <= > >=`

> **Composite values.** User-defined enum equality compares discriminants.
> Payloads are not compared. Match and compare payload fields when needed.
> Option and Result equality is unsupported and should be expressed with
> match. Structural equality for arrays, vectors, tuples and structs is also
> unsupported. The compiler rejects detected whole aggregate comparisons.
> Type information may be incomplete for projected or inferred expressions,
> so compare individual elements or fields explicitly. Older compilers can
> silently give wrong answers.


Each comparison yields a `bool`, which you can use in a condition or store in a variable.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 3
  @b :: i32 : 5
  {flow: result}
    !kind : if
    !cond : (lt a b)
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.*

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 3
  @e :: bool : (eq a 3)
  @n :: bool : (ne a 3)
  @x :: i32 : (if e 10 0)
  @y :: i32 : (if n 1 0)
  ~result (add x y)
{/fn: main}
```
*Exits `10`.*

> **Chaining gotcha — and the good news.** Unlike Rust, UBELoER's comparisons are ordinary **left-associative** operators, so `a < b < c` *parses*: it is `(a < b) < c`, never a three-way comparison. It is then **rejected** with `error[E0308]: mismatched types in a binary operation`, because a `bool` does not coerce to an integer to feed the outer comparison. So the mistake is caught rather than silently computed. Write the two comparisons explicitly and join them with `&&`.
>
> *(An earlier edition of this manual taught the opposite — that the inner `bool` was coerced to `1`/`0` and the example exited `1`. That was true before bool-to-int coercion was removed from comparisons; the tightening landed and the manual did not follow.)*

<!-- sigil: expect-reject -->
```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 3
  @b :: i32 : 2
  @c :: i32 : 1
  {flow: result}
    !kind : if
    !cond : (lt (lt a b) c)
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Rejected* with `error[E0308]`. The grouping really is `(a < b) < c` — `a < b` yields a `bool`, and the outer `<` then has a `bool` on its left and an `i32` on its right, which the type checker refuses. Write `(and (lt a b) (lt b c))` for the three-way comparison you meant.

### Logical operators: `&& || !` (short-circuit)

`&&` and `||` combine `bool` values and **short-circuit**: the right operand is evaluated only when the left does not already decide the result. `!` is logical negation on a `bool`.

```sigil
{fn: main}
  @ret :: i32 :
  @t :: bool : true
  @f :: bool : false
  @n :: i32 : 0
  {flow: stmt}
    !kind : if
    !cond : (and t (not f))
    {then}
      !set n : (add n 1)
    {/then}
  {/flow: stmt}
  {flow: stmt}
    !kind : if
    !cond : (or f t)
    {then}
      !set n : (add n 10)
    {/then}
  {/flow: stmt}
  {flow: stmt}
    !kind : if
    !cond : (not (and t f))
    {then}
      !set n : (add n 100)
    {/then}
  {/flow: stmt}
  ~result n
{/fn: main}
```
*Exits `111`.* Note `&&` (level 4) binds tighter than `||` (level 3): `a || b && c` is `a || (b && c)`.

Short-circuiting means a skipped operand's side effects never happen — which makes `&&`/`||` the idiomatic guard against traps like the divide-by-zero above:

```sigil
{fn: side}
  @ret :: bool :
  !do : (mac println "ran")
  ~result true
{/fn: side}
{fn: main}
  @ret :: i32 :
  {flow: stmt}
    !kind : if
    !cond : (and false (fcall side))
    {then}
    {/then}
  {/flow: stmt}
  {flow: stmt}
    !kind : if
    !cond : (or true (fcall side))
    {then}
    {/then}
  {/flow: stmt}
  ~result 0
{/fn: main}
```
*Prints nothing; exits `0`.* Both `side()` calls are skipped.

```sigil
{fn: main}
  @ret :: i32 :
  @d :: i32 : 0
  {flow: result}
    !kind : if
    !cond : (and (ne d 0) (gt (div 100 d) 5))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 7
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `7`.* Because `d != 0` is `false`, `&&` short-circuits and `100 / d` is never evaluated — no `SIGFPE`.

Precedence recap across families: bitwise beats comparison beats logical.

```sigil
{fn: main}
  @ret :: i32 :
  ~result (and (eq (add 2 3) 5) (lt 4 5))
{/fn: main}
```
*Exits `1`.* Grouped as `((2 + 3) == 5) && (4 < 5)` = `true && true`. (A `bool` tail expression returned from `main` becomes exit `1` for `true`, `0` for `false`.)

### The `as` cast operator

`as` converts between the scalar types — the integer widths, `f64`, `char`, and `bool`. Its right operand is a **type**, not a value. It binds tighter than every binary arithmetic operator but looser than the unary prefix operators, and it is **left-associative** so casts chain left to right.

| Conversion | Rule | Example | Result |
|---|---|---|---|
| int → wider int | value preserved | `100i64` used as `i64` | `100` |
| int → narrower int | keep the low bits that fit | `300i32 as u8` | `44` |
| signed ↔ unsigned (same width) | reinterpret the bits | `-1i8 as u8` | `255` |
| unsigned → signed (same width) | reinterpret the bits | `255u8 as i8` | `-1` |
| `f64` → int | **truncate toward zero** | `9.7 as i32` / `-9.7 as i32` | `9` / `-9` |
| int → `f64` | nearest representable value | `100 as f64` | `100.0` |
| `char` → int | Unicode code point | `'A' as i32` | `65` |
| int → `char` | code point → character | `97 as char` | `'a'` |
| `bool` → int | `true → 1`, `false → 0` | `true as i32` | `1` |

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 300
  ~result (cast (cast x u8) i32)
{/fn: main}
```
*Exits `44`.* Narrowing to `u8` keeps the low 8 bits: `300 & 0xFF = 44`.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i8 : (neg 1)
  ~result (cast (cast x u8) i32)
{/fn: main}
```
*Exits `255`.* Same-width signed→unsigned reinterprets the bit pattern `0xFF`.

```sigil
{fn: main}
  @ret :: i32 :
  @f :: f64 : (neg 9.7)
  ~result (cast f i32)
{/fn: main}
```
*Exits `247`.* Float→int truncates toward zero (`-9`, exit byte `247`), never rounds.

```sigil
{fn: main}
  @ret :: i32 :
  @c :: char : 'A'
  ~result (cast c i32)
{/fn: main}
```
*Exits `65`.*

Because `as` binds tighter than binary arithmetic, `x + y as i64` casts `y` first — which is exactly what lets you promote a narrower operand mid-expression:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i64 : 5
  @y :: i32 : 3
  @r :: i64 : (add x (cast y i64))
  ~result (cast r i32)
{/fn: main}
```
*Exits `8`.* Parsed `x + (y as i64)` — `as` binds tighter than `+`.

⚠ **A note on what this example does and does not prove.** An earlier edition argued the grouping by claiming the alternative *"would not have compiled (you cannot add an `i64` and an `i32`)"*. **That claim is false**: mixed-width integer arithmetic compiles, and the narrow operand is correctly sign-extended (`100 + (-5 as i32)` gives `95`). The type checker's mismatch rule covers **comparison** operators only, and compares numeric *class*, not *width* — so `i64` and `i32` are the same class by design and the add is outside its scope. There is no mixed-width arithmetic restriction, and there never was one to restore. The precedence claim above is still correct; only the argument offered for it was wrong.

And because `as` is left-associative you can chain conversions:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 300
  ~result (neg (cast (cast x u8) i32))
{/fn: main}
```
*Exits `212`.* `x as u8` = `44`, `as i32` = `44`, negated = `-44` (exit byte `212`).

### Unary operators: `- ! * & &mut`

The prefix operators sit just below postfix operators and above `as`. They are right-associative (they apply to the smallest following operand), so they bind tighter than any binary operator.

- `-x` — arithmetic negation.
- `!x` — bitwise complement (integer) or logical NOT (`bool`), as above.
- `*p` — dereference a reference, reading (or, on the left of `=`, writing) the pointed-to value.
- `&x` / `&mut x` — take a shared / mutable reference to `x`.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 5
  ~result (mul (neg x) 2)
{/fn: main}
```
*Exits `246`.* Unary `-` binds tighter than `*`, so this is `(-x) * 2 = -10` (exit byte `246`).

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : (neg 5)
  ~result x
{/fn: main}
```
*Exits `251`.* A leading `-` on a literal is this same unary negation; `-5` is exit byte `251`.

```sigil
{fn: get}
  {params}
    @p :: &i64 :
  {/params}
  @ret :: i64 :
  ~result (deref p)
{/fn: get}
{fn: main}
  @ret :: i32 :
  @x :: i64 : 77
  ~result (cast (fcall get (ref x)) i32)
{/fn: main}
```
*Exits `77`.* `&x` borrows; `*p` reads through the reference. (References and `&mut` are covered fully in *Functions*.)

Prefix `!` binds tighter than the comparisons, so `!5 == 3` is `(!5) == 3`:

```sigil
{fn: main}
  @ret :: i32 :
  @r :: bool : (eq (not 5) 3)
  {flow: result}
    !kind : if
    !cond : r
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `0`.* `!5` is `-6`, and `-6 == 3` is `false`. (Had it parsed as `!(5 == 3)` the answer would have been `1`.)

### Compound assignment: `+= -= *= /= %= <<= >>= &= |= ^=`

Every arithmetic, shift, and bitwise operator has a compound-assignment form that updates a mutable variable in place. `x OP= y` is exactly `x = x OP y`. These are the lowest-precedence, right-associative operators.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 10
  !set x : (add x 5)
  !set x : (sub x 2)
  !set x : (mul x 3)
  !set x : (div x 2)
  !set x : (rem x 7)
  !set x : (shl x 2)
  !set x : (bitor x 1)
  ~result x
{/fn: main}
```
*Exits `21`.*

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 240
  !set x : (bitand x 60)
  !set x : (bitxor x 15)
  !set x : (shr x 1)
  ~result x
{/fn: main}
```
*Exits `31`.*

### Indexing: `a[i]`

Index an array or `Vec` with `a[i]`, a postfix operator at the call/field level. Indices are 0-based and `usize`; convert a signed index with `as usize`. Indexing appears on the left of `=` to store, when the container is `mut`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i32; 3] : (arr 10 20 30)
  ~result (add (add (index a 0) (index a 1)) (index a 2))
{/fn: main}
```
*Exits `60`.*

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i32; 3] : (arr 1 2 3)
  !set (index a 1) : 50
  ~result (add (add (index a 0) (index a 1)) (index a 2))
{/fn: main}
```
*Exits `54`.*

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i32; 4] : (arr 5 6 7 8)
  @i :: usize : 2
  ~result (index a i)
{/fn: main}
```
*Exits `7`.*

(Container construction, bounds-checked `.get(i)`, and iteration live in *Collections*.)

### Ranges: `a..b` and `a..=b`

A range is built with the low-precedence `..` (half-open, **excludes** the upper bound) or `..=` (inclusive). Ranges are used primarily to drive `for` loops and as `match` patterns.

```sigil
{fn: main}
  @ret :: i32 :
  @s :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 5)
    {body}
      !set s : (add s i)
    {/body}
  {/flow: stmt}
  ~result s
{/fn: main}
```
*Exits `10`.* `0..5` yields `0,1,2,3,4`.

```sigil
{fn: main}
  @ret :: i32 :
  @c :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (rangeinc 2 5)
    {body}
      !set c : (add c i)
    {/body}
  {/flow: stmt}
  ~result c
{/fn: main}
```
*Exits `14`.* `2..=5` yields `2,3,4,5`.

```sigil
{fn: main}
  @ret :: i32 :
  @s :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 0)
    {body}
      !set s : (add s 1)
    {/body}
  {/flow: stmt}
  ~result s
{/fn: main}
```
*Exits `0`.* An empty range runs the body zero times.

Ranges as `match` patterns cover a span of values, and combine with or-patterns (`|`):

```sigil
{fn: grade}
  {params}
    @s :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : s
    {arm}
      !pat : 0
      ~body : 0
    {/arm}
    {arm}
      !pat : rangeinc(1 59)
      ~body : 1
    {/arm}
    {arm}
      !pat : 60 | 70 | 80
      ~body : 2
    {/arm}
    {arm}
      !pat : rangeinc(90 100)
      ~body : 4
    {/arm}
    {arm}
      !pat : _
      ~body : 3
    {/arm}
  {/flow: result}
{/fn: grade}
{fn: main}
  @ret :: i32 :
  ~result (add (add (add (add (fcall grade 0) (mul (fcall grade 42) 10)) (mul (fcall grade 70) 100)) (mul (fcall grade 95) 1000)) (mul (fcall grade 85) 10000))
{/fn: main}
```
*Exits `162`.* (`0 + 10 + 200 + 4000 + 30000 = 34210`, whose low byte is `162`.)

Open-ended forms (`a..`, `..b`, `..`) parse and are accepted in index position, but **taking a range sub-slice of an array or vector — e.g. `&a[1..4]` — is currently unreliable and can yield garbage; do not depend on it** (see *Limitations*). Ranges themselves are not chainable: write nested/compound bounds, not `a..b..c`.

### `if`/`else` and blocks as values

Because a block is an expression, `if`/`else` (and `match`, and `loop`) can be used in value position — anywhere an expression is expected, such as the right side of a `let` or a function's tail. When `if` is used as a value, it **must** have an `else`, and every arm must produce the **same type**.

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 7
  @p :: i32 : (if (eq (rem n 2) 0) 0 1)
  ~result p
{/fn: main}
```
*Exits `1`.* The taken arm's value (`1`, since `7` is odd) becomes `p`.

`else if` chains are a single expression and can be returned directly:

```sigil
{fn: sign}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  @s :: i32 : (if (lt n 0) 0 (if (eq n 0) 1 2))
  ~result s
{/fn: sign}
{fn: main}
  @ret :: i32 :
  ~result (add (add (fcall sign (neg 9)) (mul (fcall sign 0) 10)) (mul (fcall sign 9) 100))
{/fn: main}
```
*Exits `210`.*

An `if` **without** `else` is a statement (its value is unit); use it for side effects only. A `loop` is the one loop form that carries a value out, via `break value`:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 1
  {flow: r}
    !kind : loop
    {body}
      !set n : (mul n 2)
      {flow: result}
        !kind : if
        !cond : (gt n 100)
        {then}
          !break : n
        {/then}
      {/flow: result}
    {/body}
  {/flow: r}
  ~result r
{/fn: main}
```
*Exits `128`.* The loop doubles `1 → 2 → … → 128`, and `break n` makes `128` the value of the whole `loop` expression. (`while` and `for` use a plain `break;` with no value — see *Control Flow*.)

### Gotchas recap

- **Integer `/` truncates toward zero; `%` takes the dividend's sign.** `(a/b)*b + a%b == a`.
- **Overflow wraps silently** (modular / two's-complement); only **divide/remainder by zero traps** (`SIGFPE`, exit `136`). Short-circuit with `&&` to guard divisors.
- **`>>` is arithmetic on signed types, logical on unsigned** — the operand type decides. Annotate integer types deliberately.
- **`!` replaces `~`**: bitwise complement on integers, logical NOT on `bool`.
- **Bitwise binds tighter than comparison** (unlike C): `a & b == c` is `(a & b) == c`.
- **Comparisons chain left-associatively and compile** — `a < b < c` is `(a < b) < c`, not a three-way test. Use `a < b && b < c`.
- **`as` binds tighter than arithmetic, looser than unary, and chains left-to-right**; both operands of a binary operator must share a type, so cast first.
- Prefer **parentheses** whenever an expression crosses operator families.

- **A non-exhaustive `match` is rejected**, not silently miscompiled — see *Match exhaustiveness* under Control Flow for the exact coverage.

---

## Control Flow

UBELoER uses Rust-style control flow with two firm rules that hold everywhere: **the condition is never wrapped in parentheses**, and **every block is wrapped in mandatory `{ }` braces** — even a one-line body. There is no dangling-statement form (`if x return;` does not exist; write `if x { return; }`).

A second idea runs through this whole section: most control-flow constructs are **expressions**, not just statements. An `if`, a `match`, or a `loop` can *evaluate to a value* that you bind with `let` or return from a function. A construct used purely for its side effects (printing, mutating) is a *statement*; the same construct whose value you keep is an *expression*. The distinction is exactly the trailing-semicolon rule from block bodies: the last expression in a `{ }` block, written with **no** trailing semicolon, is that block's value.

### `if` / `else if` / `else`

An `if` runs its `then` block when the condition (a `bool`) is true, and the optional `else` block otherwise. Used as a **statement**, it runs for side effects:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 7
  {flow: stmt}
    !kind : if
    !cond : (gt n 5)
    {then}
      !do : (mac println "big")
    {/then}
    {else}
      !do : (mac println "small")
    {/else}
  {/flow: stmt}
  ~result 0
{/fn: main}
```
*Prints `big`; exits `0`.*

Used as an **expression**, the whole `if`/`else` evaluates to the taken block's value, which you can bind or return. When used this way it **must** have an `else`, and every arm must produce the same type:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 7
  @parity :: i32 : (if (eq (rem n 2) 0) 0 1)
  ~result parity
{/fn: main}
```
*Exits `1`.* The chosen block's value (`1`) becomes `parity`.

Because it is an expression, an `if`/`else` chain can be a function's entire body — the idiomatic way to write a small branch that returns a value:

```sigil
{fn: abs}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : if
    !cond : (lt x 0)
    {then}
      ~result (neg x)
    {/then}
    {else}
      ~result x
    {/else}
  {/flow: result}
{/fn: abs}
{fn: main}
  @ret :: i32 :
  ~result (add (fcall abs (neg 7)) (fcall abs 7))
{/fn: main}
```
*Exits `14`.* Each call's `if`/`else` value is returned as a tail expression (7 + 7).

Chain alternatives with `else if`, ending in a final `else`. The whole chain is one expression:

```sigil
{fn: classify}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : if
    !cond : (lt n 0)
    {then}
      ~result 0
    {/then}
    {else}
      {flow: result}
        !kind : if
        !cond : (eq n 0)
        {then}
          ~result 1
        {/then}
        {else}
          {flow: result}
            !kind : if
            !cond : (lt n 10)
            {then}
              ~result 2
            {/then}
            {else}
              ~result 3
            {/else}
          {/flow: result}
        {/else}
      {/flow: result}
    {/else}
  {/flow: result}
{/fn: classify}
{fn: main}
  @ret :: i32 :
  ~result (add (add (add (mul (fcall classify (neg 5)) 1000) (mul (fcall classify 0) 100)) (mul (fcall classify 7) 10)) (fcall classify 99))
{/fn: main}
```
*Exits `123`.* The four calls yield `0`, `1`, `2`, `3`.

### `while`

`while COND { BODY }` repeats its body as long as the condition stays true, testing the condition **before** each pass. Declare the loop counter `let mut` and advance it inside the body:

```sigil
{fn: main}
  @ret :: i32 :
  @i :: i32 : 1
  @product :: i32 : 1
  {flow: stmt}
    !kind : while
    !cond : (le i 5)
    {body}
      !set product : (mul product i)
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  ~result product
{/fn: main}
```
*Exits `120`.* Computes `5! = 120`.

`while` is always a statement — it has no useful value (it yields unit `()`), so you do not bind it with `let`. To carry a result out of a repeated computation, use a `mut` accumulator declared before the loop (as above), or use `loop` with `break VALUE` (below).

### `loop`, `break`, `continue`

`loop { BODY }` repeats **forever** until something inside it stops it. Two statements control any loop:

- `break;` exits the innermost enclosing loop immediately.
- `continue;` skips the rest of the current pass and jumps to the next iteration.

```sigil
{fn: main}
  @ret :: i32 :
  @k :: i32 : 0
  {flow: stmt}
    !kind : loop
    {body}
      !set k : (add k 1)
      {flow: result}
        !kind : if
        !cond : (ge k 10)
        {then}
          !break
        {/then}
      {/flow: result}
    {/body}
  {/flow: stmt}
  ~result k
{/fn: main}
```
*Exits `10`.*

`continue` works in `loop`, `while`, and `for` alike:

```sigil
{fn: main}
  @ret :: i32 :
  @i :: i32 : 0
  @sum :: i32 : 0
  {flow: stmt}
    !kind : loop
    {body}
      !set i : (add i 1)
      {flow: stmt}
        !kind : if
        !cond : (gt i 10)
        {then}
          !break
        {/then}
      {/flow: stmt}
      {flow: stmt}
        !kind : if
        !cond : (eq (rem i 2) 0)
        {then}
          !continue
        {/then}
      {/flow: stmt}
      !set sum : (add sum i)
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `25`.*

#### `break` with a value

Unlike `while` and `for`, a `loop` is an **expression** that can produce a value: `break VALUE;` makes the whole `loop { ... }` evaluate to `VALUE`. This lets a search loop hand its result straight to a `let`:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 1
  {flow: first_over_100}
    !kind : loop
    {body}
      !set n : (mul n 2)
      {flow: result}
        !kind : if
        !cond : (gt n 100)
        {then}
          !break : n
        {/then}
      {/flow: result}
    {/body}
  {/flow: first_over_100}
  ~result first_over_100
{/fn: main}
```
*Exits `128`.* The break value flows out of the loop into `first_over_100`.

> **Break-with-value is a `loop`-only feature.** In `while` and `for`, use a plain `break;` with no value — those loops evaluate to unit. `continue` never carries a value in any loop.

#### `break` / `continue` target the innermost loop

There are **no labeled loops**. A `break` or `continue` always acts on the single nearest enclosing loop:

```sigil
{fn: main}
  @ret :: i32 :
  @count :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 3)
    {body}
      {flow: result}
        !kind : for
        !pat : j
        !iter : (range 0 3)
        {body}
          {flow: stmt}
            !kind : if
            !cond : (eq j 2)
            {then}
              !break
            {/then}
          {/flow: stmt}
          !set count : (add count 1)
        {/body}
      {/flow: result}
    {/body}
  {/flow: stmt}
  ~result count
{/fn: main}
```
*Exits `6`.* The inner `break` stops only the `j` loop; the outer `i` loop keeps going (3 × 2 = 6). To exit an outer loop from within an inner one, set a flag and test it, or move the loops into a function and `return`.

### `for`

`for PATTERN in ITERABLE { BODY }` walks a sequence, binding each element to the pattern (usually a plain name). The following iterables compile and run:

| Iterable | Form | Element type | Notes |
|----------|------|--------------|-------|
| Exclusive range | `a..b` | the range's integer type | yields `a, a+1, …, b-1` (excludes `b`) |
| Inclusive range | `a..=b` | the range's integer type | yields `a, …, b` (includes `b`) |
| Array, by value | `for x in arr` | `T` | each element copied |
| Array, by reference | `for x in arr.iter()` | `&T` | read with `*x` |
| `Vec<T>`, by value | `for x in v` | `T` | consumes the vector |
| `Vec<T>`, by reference | `for x in &v` | `&T` | read with `*x` |

The most common iterable is a range. Range bounds may be literals, variables, or expressions:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 5)
    {body}
      !set a : (add a i)
    {/body}
  {/flow: stmt}
  @b :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (rangeinc 1 5)
    {body}
      !set b : (add b i)
    {/body}
  {/flow: stmt}
  ~result (add a b)
{/fn: main}
```
*Exits `25`.*

```sigil
{fn: sum_to}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  @s :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 n)
    {body}
      !set s : (add s i)
    {/body}
  {/flow: stmt}
  ~result s
{/fn: sum_to}
{fn: main}
  @ret :: i32 :
  ~result (fcall sum_to 10)
{/fn: main}
```
*Exits `45`.* `0+1+…+9`.

Iterate a fixed-size array either by value or by reference with `.iter()` (each `x` is a reference you read with `*x`):

```sigil
{fn: main}
  @ret :: i32 :
  @arr :: [i32; 4] : (arr 10 20 30 40)
  @s :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : arr
    {body}
      !set s : (add s x)
    {/body}
  {/flow: stmt}
  ~result s
{/fn: main}
```
*Exits `100`.*

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i64; 4] : (arr 1 2 3 4)
  @t :: i64 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (call a iter)
    {body}
      !set t : (add t (deref x))
    {/body}
  {/flow: stmt}
  ~result (cast t i32)
{/fn: main}
```
*Exits `10`.*

Iterate a `Vec<T>` by value (`for x in v`) or by shared reference (`for x in &v`, reading with `*x`):

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (fcall Vec::new)
  !do : (call v push 10)
  !do : (call v push 20)
  !do : (call v push 30)
  @s :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (ref v)
    {body}
      !set s : (add s (deref x))
    {/body}
  {/flow: stmt}
  ~result s
{/fn: main}
```
*Exits `60`.*

`break` and `continue` work inside a `for` loop, still acting on the innermost loop:

```sigil
{fn: main}
  @ret :: i32 :
  @sum :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : i
    !iter : (range 0 100)
    {body}
      {flow: stmt}
        !kind : if
        !cond : (eq i 3)
        {then}
          !continue
        {/then}
      {/flow: stmt}
      {flow: stmt}
        !kind : if
        !cond : (ge i 6)
        {then}
          !break
        {/then}
      {/flow: stmt}
      !set sum : (add sum i)
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `12`.*

### `match`

`match` compares a value (the *scrutinee*) against a series of patterns and runs the first arm whose pattern fits. Each arm is `PATTERN => EXPRESSION,` (the trailing comma is optional before `}`). Like `if`, a `match` is an **expression**: the whole `match` evaluates to the chosen arm's value, and all arms must yield the same type.

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 2
  @msg :: i32 : (match x (arm 1 10) (arm 2 20) (arm _ 30))
  ~result msg
{/fn: main}
```
*Exits `20`.*

#### Pattern forms

The following patterns are supported in a `match` arm:

| Pattern | Example | Matches |
|---------|---------|---------|
| Literal | `0`, `true`, `'A'` | that exact value |
| Wildcard | `_` | anything (ignores it) |
| Binding | `n` | anything, binding it to `n` |
| Inclusive range | `1..=59` | values in `[1, 59]` |
| Exclusive range | `0..5` | values in `[0, 5)` |
| Negative range | `-5..=-1` | negative values in a span |
| Char range | `'a'..='z'` | characters in a span |
| Or-pattern | `60 \| 70 \| 80` | any listed alternative |
| Mixed or-pattern | `1 \| 3..=5` | a literal *or* a range |
| Tuple | `(0, n)` | a tuple, destructuring parts |
| Enum variant | `Shape::Circle(r)` | a variant, binding its payload |
| Guarded | `n if n % 2 == 0` | pattern **and** the extra test |

**Literals, ranges, or-patterns, and the wildcard**, together in one function:

```sigil
{fn: grade}
  {params}
    @score :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : score
    {arm}
      !pat : 0
      ~body : 0
    {/arm}
    {arm}
      !pat : rangeinc(1 59)
      ~body : 1
    {/arm}
    {arm}
      !pat : 60 | 70 | 80
      ~body : 2
    {/arm}
    {arm}
      !pat : rangeinc(90 100)
      ~body : 4
    {/arm}
    {arm}
      !pat : _
      ~body : 3
    {/arm}
  {/flow: result}
{/fn: grade}
{fn: main}
  @ret :: i32 :
  @a :: i32 : (fcall grade 0)
  @b :: i32 : (fcall grade 42)
  @c :: i32 : (fcall grade 70)
  @d :: i32 : (fcall grade 95)
  @e :: i32 : (fcall grade 85)
  !do : (mac println "{}" a)
  !do : (mac println "{}" b)
  !do : (mac println "{}" c)
  !do : (mac println "{}" d)
  !do : (mac println "{}" e)
  ~result 0
{/fn: main}
```
*Prints `0`, `1`, `2`, `4`, `3` on separate lines; exits `0`.*

A **binding pattern** — a bare lowercase name — matches any value and binds it, so you can use it in the arm body:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 42
  {flow: result}
    !kind : match
    !scrut : x
    {arm}
      !pat : 0
      ~body : 0
    {/arm}
    {arm}
      !pat : n
      ~body : (add n 1)
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `43`.*

**Negative and character ranges** work the same way as positive integer ranges:

```sigil
{fn: main}
  @ret :: i32 :
  @y :: i32 : (neg 3)
  {flow: result}
    !kind : match
    !scrut : y
    {arm}
      !pat : rangeinc(-5 -1)
      ~body : 5
    {/arm}
    {arm}
      !pat : 0
      ~body : 6
    {/arm}
    {arm}
      !pat : _
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `5`.*

```sigil
{fn: kind}
  {params}
    @c :: char :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : c
    {arm}
      !pat : rangeinc('0' '9')
      ~body : 1
    {/arm}
    {arm}
      !pat : rangeinc('a' 'z')
      ~body : 2
    {/arm}
    {arm}
      !pat : rangeinc('A' 'Z')
      ~body : 3
    {/arm}
    {arm}
      !pat : _
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: kind}
{fn: main}
  @ret :: i32 :
  ~result (add (add (mul (fcall kind '7') 100) (mul (fcall kind 'q') 10)) (fcall kind 'M'))
{/fn: main}
```
*Exits `123`.*

A **mixed or-pattern** combines a literal and a range in one arm:

```sigil
{fn: main}
  @ret :: i32 :
  @z :: i32 : 4
  {flow: result}
    !kind : match
    !scrut : z
    {arm}
      !pat : 1 | rangeinc(3 5)
      ~body : 4
    {/arm}
    {arm}
      !pat : _
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `4`.* `4` falls inside `3..=5`.

**Tuple patterns** destructure a tuple, and `_` ignores a position:

```sigil
{fn: main}
  @ret :: i32 :
  @pair (tuple 3 7)
  {flow: result}
    !kind : match
    !scrut : pair
    {arm}
      !pat : (0 _)
      ~body : 100
    {/arm}
    {arm}
      !pat : (x y)
      ~body : (add (mul x 10) y)
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `37`.*

**Enum-variant patterns** bind a variant's payload (see the enums section for how enums are declared):

```sigil
{enum: Shape}
  @Circle( i64 ) :
  @Rect( i64, i64 ) :
{/enum: Shape}
{fn: area}
  {params}
    @s :: &Shape :
  {/params}
  @ret :: i64 :
  {flow: result}
    !kind : match
    !scrut : s
    {arm}
      !pat : Shape::Circle(r)
      ~body : (mul (mul 3 r) r)
    {/arm}
    {arm}
      !pat : Shape::Rect(w, h)
      ~body : (mul w h)
    {/arm}
  {/flow: result}
{/fn: area}
{fn: main}
  @ret :: i32 :
  @a (fcall area (ref (fcall Shape::Circle 5)))
  @b (fcall area (ref (fcall Shape::Rect 4 6)))
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `99`.*

#### Guards

Add a **guard** — an extra boolean test — with `if` after the pattern. The arm is taken only when the pattern fits **and** the guard holds; a failing guard falls through to the next arm:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 8
  {flow: result}
    !kind : match
    !scrut : x
    {arm}
      !pat : n
      !guard : (lt n 0)
      ~body : 0
    {/arm}
    {arm}
      !pat : 0
      ~body : 1
    {/arm}
    {arm}
      !pat : n
      !guard : (eq (rem n 2) 0)
      ~body : 2
    {/arm}
    {arm}
      !pat : _
      ~body : 3
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `2`.*

Guards combine with binding and enum-variant patterns. Here a guarded variant arm falls through to an unguarded arm of the same variant when the guard is false:

```sigil
{enum: Class}
  @Small( i32 ) :
  @Big( i32 ) :
{/enum: Class}
{fn: classify}
  {params}
    @c :: &Class :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : c
    {arm}
      !pat : Class::Small(k)
      !guard : (lt k 10)
      ~body : k
    {/arm}
    {arm}
      !pat : Class::Small(k)
      ~body : (add k 100)
    {/arm}
    {arm}
      !pat : Class::Big(k)
      ~body : k
    {/arm}
  {/flow: result}
{/fn: classify}
{fn: main}
  @ret :: i32 :
  @a (fcall classify (ref (fcall Class::Small 17)))
  @b (fcall classify (ref (fcall Class::Small 3)))
  {flow: result}
    !kind : if
    !cond : (eq b 3)
    {then}
      ~result a
    {/then}
    {else}
      ~result 250
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `117`.*

#### Exhaustiveness

A `match` **should cover every value the scrutinee can take** — add a `_` arm to catch anything you have not listed. A `match` that omits cases and has no `_` still compiles; the arms you did list behave correctly, but feeding it a value none of them match yields an undefined result. Always end an integer or open-ended `match` with `_` unless you have provably covered every case (as with a `bool` or a small enum).

```sigil
{fn: main}
  @ret :: i32 :
  @b :: bool : true
  {flow: result}
    !kind : match
    !scrut : b
    {arm}
      !pat : true
      ~body : 1
    {/arm}
    {arm}
      !pat : false
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `1`.*

#### Matching on strings

A `match` whose scrutinee is a string dispatches per arm, with both single-literal and
or-pattern arms:

```
{fn: kind}
  {params}
    @s :: &str :
  {/params}
  @ret :: i64 :
  {flow: result}
    !kind : match
    !scrut : s
    {arm}
      !pat : "alpha"
      ~body : 1
    {/arm}
    {arm}
      !pat : "pop" | "pop_back" | "pop_front"
      ~body : 2
    {/arm}
    {arm}
      !pat : _
      ~body : 3
    {/arm}
  {/flow: result}
{/fn: kind}
```
*`kind("pop_front")` returns `2`; `kind("zzz")` returns `3`.*

A string `match` lowers to a sequential chain of `==` comparisons rather than a jump
table, so arms are tested top to bottom and an or-pattern arm costs one comparison per
alternative. This mirrors how `rustc` lowers a non-integral scrutinee.

That compare-chain handles the plain shape — every arm a string literal, an or-pattern of
string literals, or a trailing `_`. Two other shapes are lowered elsewhere and were fixed
separately: a **guarded** arm sends the whole `match` down a decision-list path, and a
string literal **nested** in a pattern (`Some("a")`) is emitted by the pattern-dispatch
path. All three now emit a real comparison.

String matching works across the shapes that previously failed, each measured:

| Shape | Status |
|---|---|
| plain literal arms, and or-patterns (`"a" \| "b" => …`) | works |
| a **guarded** arm (`"a" if g => …`) — a guard no longer kills the other string arms | works |
| a string literal **nested** in a pattern (`Some("a") => …`) | works |
| both surface syntaxes (Rust-like and sigil) | works |

### Match exhaustiveness

A `match` that can fall off the end has no value to produce, so it is **rejected** rather than
miscompiled:

```
ubeloer: error[E0004]: non-exhaustive match: some cases are not covered
```

Exit code 75. The rule covers every scrutinee kind below; in each case a trailing `_` — or a bare
binding, which is equally a catch-all — satisfies it.

| scrutinee | exhaustive when |
|---|---|
| `str`, integer, `char`, byte | a catch-all is present (a finite set of literals can never cover the type) |
| `bool` | **both** `true` and `false` appear, or a catch-all |
| an `enum` you declared | every variant appears, or a catch-all |
| `Option<T>` | **both** `Some` and `None`, or a catch-all |
| `Result<T, E>` | **both** `Ok` and `Err`, or a catch-all |

The scrutinee may be a `let`-bound local, a function **parameter**, or a nested match — all are
checked the same way, because the rule reads the *arms* rather than asking type inference what the
scrutinee is.

⚠ **One deliberate blind spot, stated rather than hidden.** The `Option` and `Result` rows are
recognised by variant *name*, because those two types are built in rather than declared. So if your
own code declares a variant named `Some`, `None`, `Ok`, or `Err`, exhaustiveness checking for that
whole family **stands down for the compilation unit** — your enum is still checked as a normal enum,
but a non-exhaustive `Option` match in that same unit will not be caught. This is the conservative
direction on purpose: the alternative is judging your variant against the built-in's shape and
rejecting correct code, and an over-refusing check on names this common is the worse failure.

⚠ *Every row above was at some point a hole in this rule, and each hole compiled and returned an
uninitialized value.* They were closed in two passes (2026-07-25 and 2026-07-26). The pattern is
worth knowing if you are extending the checker: each gap was a scrutinee kind the then-current
framing did not reach — `bool` was excluded from the "a finite set of literals can never cover this"
rule for the correct reason and then never given a rule of its own, and `Option`/`Result` are
builtins that are never registered as user enums, so a registry lookup returned nothing and the
whole check skipped.

### Field access on a type that has no such field

Reading a field that does not exist is rejected:

```
ubeloer: error[E0609]: no field `nosuch` on type `S`
```

Exit code 71. This covers structs you declare — including ones declared **inside a function body** —
and the built-in container types (`Vec`, `String`, `Option`, `Result`, `HashMap`, `HashSet`,
`VecDeque`, `BTreeMap`), which have no user-visible fields at all, so any field access on them is an
error.

⚠ **Two deliberate exclusions, both stated rather than hidden.** Smart-pointer types (`Box`, `Rc`,
`Arc`, `Cell`, `RefCell`, `Cow`) are *not* checked, because a field access through them may
legitimately reach the inner type. And a receiver whose type has not yet been resolved to a concrete
type is not checked either. In both cases the access still has to resolve later during lowering, which
enforces the same rule — the type checker simply declines to guess. The bias is deliberate: a field
typo that slips one check and is caught by the next is recoverable, whereas rejecting a valid access
is not.

### `if let` and `while let`

These are compact forms for testing a value against a **single** pattern, most useful for unwrapping an enum payload without a full `match`.

`if let PATTERN = VALUE { THEN } else { ELSE }` runs `THEN` (binding any names in the pattern) when the value matches, and the optional `ELSE` otherwise. As with `if`, when you keep its value both branches must yield the same type:

```sigil
{enum: Opt}
  @Some( i64 ) :
  @None :
{/enum: Opt}
{fn: main}
  @ret :: i32 :
  @v :: Opt : (fcall Opt::Some 42)
  @out :: i64 : (match v (arm Opt::Some(x) x) (arm _ 0))
  ~result (cast out i32)
{/fn: main}
```
*Exits `42`.* When the value is `Opt::None`, the `else` arm is taken instead:

```sigil
{enum: Opt}
  @Some( i64 ) :
  @None :
{/enum: Opt}
{fn: main}
  @ret :: i32 :
  @v :: Opt : Opt::None
  @out :: i64 : (match v (arm Opt::Some(x) x) (arm _ 99))
  ~result (cast out i32)
{/fn: main}
```
*Exits `99`.*

`if let` also works with the built-in `Option` type and its `Some`/`None`:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Option<i64> : (fcall Some 7)
  @r :: i64 : (match v (arm Some(x) (mul x 3)) (arm _ 0))
  ~result (cast r i32)
{/fn: main}
```
*Exits `21`.*

`if let` chains with `else if let`, letting you try several patterns in turn:

```sigil
{enum: E}
  @A( i64 ) :
  @B( i64 ) :
  @Other :
{/enum: E}
{fn: pick}
  {params}
    @e :: E :
  {/params}
  @ret :: i64 :
  {flow: result}
    !kind : iflet
    !pat : E::A(x)
    !scrut : e
    {then}
      ~result x
    {/then}
    {else}
      {flow: result}
        !kind : iflet
        !pat : E::B(y)
        !scrut : e
        {then}
          ~result (add y 100)
        {/then}
        {else}
          ~result 0
        {/else}
      {/flow: result}
    {/else}
  {/flow: result}
{/fn: pick}
{fn: main}
  @ret :: i32 :
  ~result (cast (fcall pick (fcall E::B 5)) i32)
{/fn: main}
```
*Exits `105`.*

`while let PATTERN = VALUE { BODY }` loops as long as the pattern keeps matching, **re-evaluating `VALUE` on every pass**. It is the natural way to consume a sequence of enum values until a terminating variant appears:

```sigil
{enum: Step}
  @Go( i64 ) :
  @Stop :
{/enum: Step}
{fn: next}
  {params}
    @n :: i64 :
  {/params}
  @ret :: Step :
  {flow: result}
    !kind : if
    !cond : (lt n 4)
    {then}
      ~result (fcall Step::Go (add n 1))
    {/then}
    {else}
      ~result Step::Stop
    {/else}
  {/flow: result}
{/fn: next}
{fn: main}
  @ret :: i32 :
  @i :: i64 : 0
  @sum :: i64 : 0
  {flow: stmt}
    !kind : whilelet
    !pat : Step::Go(n)
    !scrut : (fcall next i)
    {body}
      !set i : n
      !set sum : (add sum n)
    {/body}
  {/flow: stmt}
  ~result (cast sum i32)
{/fn: main}
```
*Exits `10`.* The loop runs while `next(i)` yields `Go(_)` and stops the first time it yields `Stop`.

---

## Functions

A function is declared with `fn`, a name, a parenthesized parameter list, an optional return type introduced by `->`, and a `{ }` body:

```
fn NAME(PARAM: Type, PARAM: Type, …) -> ReturnType { BODY }
```

The smallest useful function adds two integers and is called by name:

```sigil
{fn: add}
  {params}
    @a :: i32 :
    @b :: i32 :
  {/params}
  @ret :: i32 :
  ~result (add a b)
{/fn: add}
{fn: main}
  @ret :: i32 :
  ~result (fcall add 40 2)
{/fn: main}
```
*Exits `42`.*

Every program starts at `fn main`, and the `i32` that `main` returns becomes the process exit code. **Definition order does not matter** — a function may call another that is defined later in the file, and a function may call itself:

```sigil
{fn: main}
  @ret :: i32 :
  ~result (add (fcall helper 40) 2)
{/fn: main}
{fn: helper}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  ~result n
{/fn: helper}
```
*Exits `42`.* `main` calls `helper` even though `helper` appears afterward.

### Parameters

Each parameter is written `name: Type`. A parameter with no `mut` is read-only inside the body; prefix it with `mut` to make it reassignable locally (see *by value vs. by reference* below). A function may take any number of parameters, and a function may take **none** — `main` is the usual example.

### Return type and the two ways to return

The return type follows `->`. A function that returns nothing simply omits `->` (its result type is unit, `()`):

```sigil
{fn: greet}
  !do : (mac println "hi")
{/fn: greet}
{fn: main}
  @ret :: i32 :
  !do : (fcall greet)
  ~result 0
{/fn: main}
```
*Prints `hi`; exits `0`.*

There are two ways to hand a value back:

1. **Tail expression** — make the last line of the body an expression with **no** trailing semicolon. Its value is the function's result. This is the idiomatic form (`{ a + b }` above).
2. **Explicit `return`** — write `return VALUE;` (with a semicolon) anywhere to return immediately.

A line ending in a semicolon is a *statement* and produces no value; the final semicolon-less line is the block's *value*. The two styles combine — use early `return` for guard cases and a tail expression for the main result:

```sigil
{fn: tail}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  ~result (add x 1)
{/fn: tail}
{fn: early}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  {flow: stmt}
    !kind : if
    !cond : (lt x 0)
    {then}
      !return : 0
    {/then}
  {/flow: stmt}
  ~result (mul x 2)
{/fn: early}
{fn: main}
  @ret :: i32 :
  ~result (add (add (fcall tail 10) (fcall early (neg 5))) (fcall early 3))
{/fn: main}
```
*Exits `17`.* `tail(10)=11`, `early(-5)=0`, `early(3)=6`.

In a function that returns nothing, a bare `return;` (no value) exits early:

```sigil
{fn: maybe}
  {params}
    @n :: i32 :
  {/params}
  {flow: stmt}
    !kind : if
    !cond : (lt n 0)
    {then}
      !return
    {/then}
  {/flow: stmt}
  !do : (mac println "nonneg")
{/fn: maybe}
{fn: main}
  @ret :: i32 :
  !do : (fcall maybe (neg 1))
  !do : (fcall maybe 3)
  ~result 0
{/fn: main}
```
*Prints `nonneg`; exits `0`.*

### Recursion and mutual recursion

A function may call itself. The classic example is factorial, where the `if`/`else` expression is itself the returned value:

```sigil
{fn: fact}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : if
    !cond : (le n 1)
    {then}
      ~result 1
    {/then}
    {else}
      ~result (mul n (fcall fact (sub n 1)))
    {/else}
  {/flow: result}
{/fn: fact}
{fn: main}
  @ret :: i32 :
  ~result (fcall fact 5)
{/fn: main}
```
*Exits `120`.*

Two or more functions may call **each other** (mutual recursion) — order still does not matter:

```sigil
{fn: is_even}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : if
    !cond : (eq n 0)
    {then}
      ~result 1
    {/then}
    {else}
      ~result (fcall is_odd (sub n 1))
    {/else}
  {/flow: result}
{/fn: is_even}
{fn: is_odd}
  {params}
    @n :: i32 :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : if
    !cond : (eq n 0)
    {then}
      ~result 0
    {/then}
    {else}
      ~result (fcall is_even (sub n 1))
    {/else}
  {/flow: result}
{/fn: is_odd}
{fn: main}
  @ret :: i32 :
  ~result (add (mul (fcall is_even 10) 10) (fcall is_odd 7))
{/fn: main}
```
*Exits `11`.* `is_even(10)=1`, `is_odd(7)=1`.

Functions compose by nesting calls — the result of one becomes the argument of the next:

```sigil
{fn: double}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  ~result (mul x 2)
{/fn: double}
{fn: inc}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  ~result (add x 1)
{/fn: inc}
{fn: pipeline}
  {params}
    @x :: i32 :
  {/params}
  @ret :: i32 :
  ~result (fcall inc (fcall double x))
{/fn: pipeline}
{fn: main}
  @ret :: i32 :
  ~result (fcall pipeline 20)
{/fn: main}
```
*Exits `41`.* `double(20)=40`, then `inc(40)=41`.

### Passing by value vs. by reference

By default a parameter receives its **own copy** of the caller's value. Writing to that parameter inside the function does not affect the caller. Marking the parameter `mut` makes the *local copy* writable, but the mutation still stays inside the function:

```sigil
{fn: bump}
  {params}
    @mut n :: i32 :
  {/params}
  @ret :: i32 :
  !set n : (add n 100)
  ~result n
{/fn: bump}
{fn: main}
  @ret :: i32 :
  @x :: i32 : 5
  @y :: i32 : (fcall bump x)
  ~result (sub y x)
{/fn: main}
```
*Exits `100`.* The caller's `x` is untouched.

To let a function **read** or **modify the caller's own variable**, pass a **reference**:

- `&x` is a shared (read-only) reference; the parameter type is `&Type`.
- `&mut x` is a mutable reference; the parameter type is `&mut Type`.

Inside the function, read or write through a reference with the **dereference operator** `*`.

A shared reference lets the callee read the caller's value without copying it:

```sigil
{fn: get}
  {params}
    @p :: &i64 :
  {/params}
  @ret :: i64 :
  ~result (deref p)
{/fn: get}
{fn: main}
  @ret :: i32 :
  @x :: i64 : 77
  ~result (cast (fcall get (ref x)) i32)
{/fn: main}
```
*Exits `77`.*

A mutable reference lets the callee write back into the caller's variable. The caller's variable must be declared `let mut`, and the call site passes `&mut`:

```sigil
{fn: bump}
  {params}
    @n :: &mut i32 :
  {/params}
  !set (deref n) : (add (deref n) 10)
{/fn: bump}
{fn: main}
  @ret :: i32 :
  @x :: i32 : 5
  !do : (fcall bump (refmut x))
  ~result x
{/fn: main}
```
*Exits `15`.*

References work for compound types too. Pass a struct by shared reference to read its fields without copying it:

```sigil
{struct: Point}
  @x :: i64 :
  @y :: i64 :
{/struct: Point}
{fn: dist2}
  {params}
    @p :: &Point :
  {/params}
  @ret :: i64 :
  ~result (add (mul (field p x) (field p x)) (mul (field p y) (field p y)))
{/fn: dist2}
{fn: main}
  @ret :: i32 :
  @p (new Point x 3 y 4)
  ~result (cast (fcall dist2 (ref p)) i32)
{/fn: main}
```
*Exits `25`.*

…and by mutable reference to update it in place:

```sigil
{struct: Counter}
  @n :: i64 :
{/struct: Counter}
{fn: incr}
  {params}
    @c :: &mut Counter :
  {/params}
  !set (field c n) : (add (field c n) 1)
{/fn: incr}
{fn: main}
  @ret :: i32 :
  @c (new Counter n 0)
  !do : (fcall incr (refmut c))
  !do : (fcall incr (refmut c))
  !do : (fcall incr (refmut c))
  ~result (cast (field c n) i32)
{/fn: main}
```
*Exits `3`.* Each call mutates the caller's `Counter` through the `&mut` reference.

> **References are the mechanism for shared mutation, not an ownership checker.** A `&mut` parameter is how a callee changes the caller's variable; passing a value "by value" copies it and the original stays usable. There is no borrow/ownership enforcement, so the reference forms above are a tool you reach for deliberately when you want the callee to see or change the caller's data.

---

## Compound Data, Generics, Traits, and Ownership

Everything so far has worked on single scalar values. Real programs need to *group* data (a point has an `x` and a `y`), give it *behavior* (a rectangle can compute its own area), write code *once* that works for many types (a container that holds any element), and model *choices* (a value is either present or absent). This part of the language covers all four: `struct` and `enum` for grouping and choosing, `impl` blocks for behavior, generics and traits for reuse and polymorphism, and the reference model that decides what a function may read and write. Every example below is a complete program shown with the exit code it actually produced.

### 1. Structs

A **struct** groups several named values into one type. Declare it at the top level, build a value with `Name { field: value, ... }`, and read a field with a dot.

```sigil
{struct: Point}
  @x :: i64 :
  @y :: i64 :
{/struct: Point}
{fn: main}
  @ret :: i32 :
  @p (new Point x 3 y 4)
  ~result (cast (add (field p x) (field p y)) i32)
{/fn: main}
```
*Exits `7`.*

Fields may be listed **in any order** in the constructor — each value lands in the field it names, not by position:

```sigil
{struct: P}
  @x :: i64 :
  @y :: i64 :
{/struct: P}
{fn: main}
  @ret :: i32 :
  @p (new P y 2 x 1)
  ~result (cast (add (mul (field p x) 10) (field p y)) i32)
{/fn: main}
```
*Exits `12`.* (`x` is 1, `y` is 2.)

Bind with `let mut` to assign to a field after construction:

```sigil
{struct: Counter}
  @n :: i64 :
{/struct: Counter}
{fn: main}
  @ret :: i32 :
  @c (new Counter n 0)
  !set (field c n) : 10
  !set (field c n) : (add (field c n) 5)
  ~result (cast (field c n) i32)
{/fn: main}
```
*Exits `15`.*

Structs nest freely; read a nested field with chained dots:

```sigil
{struct: Point}
  @x :: i64 :
  @y :: i64 :
{/struct: Point}
{struct: Line}
  @a :: Point :
  @b :: Point :
{/struct: Line}
{fn: main}
  @ret :: i32 :
  @l (new Line a (new Point x 1 y 2) b (new Point x 10 y 20))
  ~result (cast (add (add (add (field (field l a) x) (field (field l a) y)) (field (field l b) x)) (field (field l b) y)) i32)
{/fn: main}
```
*Exits `33`.*

A field's type can be a **type alias**, declared with `type Name = ...;`:

```sigil
{type: Int}
  @alias :: i64 :
{/type: Int}
{struct: P}
  @x :: Int :
  @y :: Int :
{/struct: P}
{fn: main}
  @ret :: i32 :
  @p (new P x 7 y 9)
  ~result (cast (add (field p x) (field p y)) i32)
{/fn: main}
```
*Exits `16`.*

#### The three struct kinds

| Kind | Declaration | Construct | Read a field |
|---|---|---|---|
| **Named** | `struct P { x: i64, y: i64 }` | `P { x: 1, y: 2 }` | `p.x`, `p.y` |
| **Tuple** | `struct Pair(i64, i64);` | `Pair(1, 2)` | `p.0`, `p.1` |
| **Unit** | `struct Marker;` | `Marker` | *(no fields)* |

A **tuple struct** names the type but not the fields; access them by zero-based position:

```sigil
{struct: Pair}
  @( i64 )
  @( i64 )
{/struct: Pair}
{fn: main}
  @ret :: i32 :
  @p (fcall Pair 3 4)
  ~result (cast (add (field p 0) (field p 1)) i32)
{/fn: main}
```
*Exits `7`.*

A **unit struct** carries no data at all. It is most useful as a marker type that carries *behavior* through a trait (see §7):

```sigil
{struct: Marker}
{/struct: Marker}
{fn: main}
  @ret :: i32 :
  @m Marker
  ~result 5
{/fn: main}
```
*Exits `5`.*

#### Passing a struct to a function

By default a struct is passed **by value** (the callee gets its own copy). To let a function read a struct without copying it, take a shared reference `&T`:

```sigil
{struct: Point}
  @x :: i64 :
  @y :: i64 :
{/struct: Point}
{fn: dist2}
  {params}
    @p :: &Point :
  {/params}
  @ret :: i64 :
  ~result (add (mul (field p x) (field p x)) (mul (field p y) (field p y)))
{/fn: dist2}
{fn: main}
  @ret :: i32 :
  @p (new Point x 3 y 4)
  ~result (cast (fcall dist2 (ref p)) i32)
{/fn: main}
```
*Exits `25`.* Field access works the same through a reference — write `p.x`, not `(*p).x`.

To let a function *modify* the caller's struct, take `&mut T` and pass `&mut v` (see §6 for the full reference model):

```sigil
{struct: P}
  @x :: i64 :
{/struct: P}
{fn: setx}
  {params}
    @p :: &mut P :
    @v :: i64 :
  {/params}
  !set (field p x) : v
{/fn: setx}
{fn: main}
  @ret :: i32 :
  @p (new P x 1)
  !do : (fcall setx (refmut p) 99)
  ~result (cast (field p x) i32)
{/fn: main}
```
*Exits `99`.*

### 2. Methods and `impl` blocks

A struct's behavior lives in an `impl Name { ... }` block. There are two kinds of function inside it:

- A **method** takes a *receiver* as its first parameter — `&self`, `&mut self`, or `self` — and is called with dot syntax: `value.method(args)`.
- An **associated function** has no receiver and is called on the type with `::` — the idiomatic constructor pattern: `Type::new(args)`.

The keyword `Self` (capital S) is an alias for the type being implemented.

| Receiver | Meaning | Requirement |
|---|---|---|
| `&self` | borrow the value read-only | — |
| `&mut self` | borrow it mutably; may write fields | the variable must be `let mut` |
| `self` | take the value by value (consumes it) | — |
| *(none)* | associated function; call as `Type::f(...)` | — |

A read-only method and one that takes an extra parameter:

```sigil
{struct: Rect}
  @w :: i64 :
  @h :: i64 :
{/struct: Rect}
{impl: Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
  {fn: scaled}
    {params}
      @self :: refself :
      @k :: i64 :
    {/params}
    @ret :: i64 :
    ~result (mul (mul (field self w) (field self h)) k)
  {/fn: scaled}
{/impl: Rect}
{fn: main}
  @ret :: i32 :
  @r (new Rect w 4 h 5)
  ~result (cast (add (call r area) (call r scaled 2)) i32)
{/fn: main}
```
*Exits `60`.*

An associated constructor returning `Self`, plus a `&self` method:

```sigil
{struct: Point}
  @x :: i64 :
  @y :: i64 :
{/struct: Point}
{impl: Point}
  {fn: new}
    {params}
      @x :: i64 :
      @y :: i64 :
    {/params}
    @ret :: Self :
    ~result (new Self x x y y)
  {/fn: new}
  {fn: sum}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (add (field self x) (field self y))
  {/fn: sum}
{/impl: Point}
{fn: main}
  @ret :: i32 :
  @p (fcall Point::new 30 12)
  ~result (cast (call p sum) i32)
{/fn: main}
```
*Exits `42`.*

A `&mut self` method mutates a field; the receiver variable must be `let mut`:

```sigil
{struct: Counter}
  @n :: i32 :
{/struct: Counter}
{impl: Counter}
  {fn: new}
    @ret :: Counter :
    ~result (new Counter n 0)
  {/fn: new}
  {fn: bump}
    {params}
      @self :: refmutself :
    {/params}
    !set (field self n) : (add (field self n) 1)
  {/fn: bump}
  {fn: get}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (field self n)
  {/fn: get}
{/impl: Counter}
{fn: main}
  @ret :: i32 :
  @c (fcall Counter::new)
  !do : (call c bump)
  !do : (call c bump)
  !do : (call c bump)
  ~result (call c get)
{/fn: main}
```
*Exits `3`.*

A method can call another method on the same value through `self`:

```sigil
{struct: P}
  @x :: i64 :
{/struct: P}
{impl: P}
  {fn: base}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (field self x)
  {/fn: base}
  {fn: plus}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (add (call self base) 10)
  {/fn: plus}
{/impl: P}
{fn: main}
  @ret :: i32 :
  @p (new P x 5)
  ~result (cast (call p plus) i32)
{/fn: main}
```
*Exits `15`.*

A `self`-by-value method **consumes** its receiver and can return a fresh value — this enables fluent *builder* chains:

```sigil
{struct: B}
  @v :: i64 :
{/struct: B}
{impl: B}
  {fn: new}
    @ret :: B :
    ~result (new B v 0)
  {/fn: new}
  {fn: add}
    {params}
      @self :: selfval :
      @k :: i64 :
    {/params}
    @ret :: B :
    ~result (new B v (add (field self v) k))
  {/fn: add}
  {fn: val}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (field self v)
  {/fn: val}
{/impl: B}
{fn: main}
  @ret :: i32 :
  @b (call (call (fcall B::new) add 40) add 2)
  ~result (cast (call b val) i32)
{/fn: main}
```
*Exits `42`.*

Methods work through a `Box` (a heap-allocated owner, constructed with `Box::new`) transparently:

```sigil
{struct: P}
  @x :: i32 :
{/struct: P}
{impl: P}
  {fn: gx}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (field self x)
  {/fn: gx}
{/impl: P}
{fn: main}
  @ret :: i32 :
  @b (fcall Box::new (new P x 42))
  ~result (call b gx)
{/fn: main}
```
*Exits `42`.*

### 3. Enums

An **enum** is a type whose value is exactly one of a fixed set of **variants**. A variant may be empty (a *unit* variant) or carry a payload. Construct a value with `Name::Variant` (or `Name::Variant(args)` for a payload), and read it back with `match`, which must be **exhaustive** — every variant covered, or a `_` wildcard.

Unit variants — a classic tag type:

```sigil
{enum: Dir}
  @North :
  @South :
  @East :
  @West :
{/enum: Dir}
{fn: code}
  {params}
    @d :: &Dir :
  {/params}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : d
    {arm}
      !pat : Dir::North
      ~body : 1
    {/arm}
    {arm}
      !pat : Dir::South
      ~body : 2
    {/arm}
    {arm}
      !pat : Dir::East
      ~body : 3
    {/arm}
    {arm}
      !pat : Dir::West
      ~body : 4
    {/arm}
  {/flow: result}
{/fn: code}
{fn: main}
  @ret :: i32 :
  @d Dir::East
  ~result (fcall code (ref d))
{/fn: main}
```
*Exits `3`.*

#### Payload-carrying variants

A variant can carry a **tuple payload** — one or more positional values. A `match` arm binds those values by name:

```sigil
{enum: Shape}
  @Circle( i64 ) :
  @Rect( i64, i64 ) :
{/enum: Shape}
{fn: area}
  {params}
    @s :: &Shape :
  {/params}
  @ret :: i64 :
  {flow: result}
    !kind : match
    !scrut : s
    {arm}
      !pat : Shape::Circle(r)
      ~body : (mul (mul 3 r) r)
    {/arm}
    {arm}
      !pat : Shape::Rect(w, h)
      ~body : (mul w h)
    {/arm}
  {/flow: result}
{/fn: area}
{fn: main}
  @ret :: i32 :
  @a (fcall area (ref (fcall Shape::Circle 5)))
  @b (fcall area (ref (fcall Shape::Rect 4 6)))
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `99`.* Payloads of one field (`Circle(i64)`) and two fields (`Rect(i64, i64)`) are both shown.

A payload can itself be a **struct**, and you may call methods on the bound value inside the arm:

```sigil
{struct: Point}
  @v :: i64 :
{/struct: Point}
{impl: Point}
  {fn: get}
    {params}
      @self :: refself :
    {/params}
    @ret :: i64 :
    ~result (field self v)
  {/fn: get}
{/impl: Point}
{enum: Node}
  @Leaf( Point ) :
  @Empty :
{/enum: Node}
{fn: main}
  @ret :: i32 :
  @n (fcall Node::Leaf (new Point v 42))
  {flow: result}
    !kind : match
    !scrut : n
    {arm}
      !pat : Node::Leaf(p)
      ~body : (cast (call p get) i32)
    {/arm}
    {arm}
      !pat : Node::Empty
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `42`.*

A payload can be a `Vec<T>`, matched and then iterated:

```sigil
{enum: Node}
  @Block( Vec<i64> ) :
{/enum: Node}
{fn: main}
  @ret :: i32 :
  @n (fcall Node::Block (mac vec 10 20 12))
  @s :: i64 : 0
  {flow: stmt}
    !kind : match
    !scrut : n
    {arm}
      !pat : Node::Block(items)
      {body}
        {flow: result}
          !kind : for
          !pat : x
          !iter : items
          {body}
            !set s : (add s x)
          {/body}
        {/flow: result}
      {/body}
    {/arm}
  {/flow: stmt}
  ~result (cast s i32)
{/fn: main}
```
*Exits `42`.*

You may match on a **reference** to an enum with `match &e`; the bound payloads are then references you use directly:

```sigil
{enum: E}
  @A( String ) :
  @B :
{/enum: E}
{fn: main}
  @ret :: i32 :
  @e (fcall E::A (fcall String::from "hello"))
  {flow: result}
    !kind : match
    !scrut : (ref e)
    {arm}
      !pat : E::A(s)
      ~body : (cast (call s len) i32)
    {/arm}
    {arm}
      !pat : E::B
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `5`.*

An **or-pattern** lets one arm cover several variants with `|`:

```sigil
{enum: E}
  @A :
  @B :
  @C :
{/enum: E}
{fn: main}
  @ret :: i32 :
  @e :: E : E::B
  {flow: result}
    !kind : match
    !scrut : e
    {arm}
      !pat : E::A | E::B
      ~body : 1
    {/arm}
    {arm}
      !pat : _
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `1`.*

For the common case of caring about just one variant, `if let` and `while let` are more compact than a full `match` (covered in the control-flow section). They are the natural way to unwrap `Option` and enum payloads:

```sigil
{fn: main}
  @ret :: i32 :
  @o :: Option<i64> : (fcall Some 42)
  {flow: result}
    !kind : iflet
    !pat : Some(x)
    !scrut : o
    {then}
      ~result (cast x i32)
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `42`.*

> **Two enum limitations to know (verified):**
> - **Struct-style variants do not work.** A variant declared with named fields — `enum Msg { Move { x: i64, y: i64 }, Quit }` — parses but produces garbage at runtime (an example that should return `7` returns `255`). Use a **tuple variant** instead: `Move(i64, i64)`, matched as `Msg::Move(x, y)`.
> - **You cannot cast an enum to an integer.** `some_enum as i32` always yields `0`, even when the enum declares explicit discriminants (`enum Color { Red = 1, Blue = 4 }`). To turn an enum into a number, `match` it and return the number you want.

### 4. Tuples

A **tuple** is a fixed-size, ordered, *anonymous* group written in parentheses. Its element types may differ. Access members by zero-based position (`t.0`, `t.1`, …) or destructure them.

```sigil
{fn: main}
  @ret :: i32 :
  @t (tuple 10 20 30)
  ~result (cast (add (add (field t 0) (field t 1)) (field t 2)) i32)
{/fn: main}
```
*Exits `60`.*

Tuples may mix types, and can be **destructured directly in a `let`**:

```sigil
{fn: main}
  @ret :: i32 :
  @(a b) (tuple 30 12)
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `42`.*

```sigil
{fn: main}
  @ret :: i32 :
  @t (tuple 7 'A' true)
  @n :: i32 : (field t 0)
  @c :: i32 : (cast (field t 1) i32)
  ~result (add n c)
{/fn: main}
```
*Exits `72`.*

A tuple is a convenient way to return several values from a function:

```sigil
{fn: mk}
  @ret :: (i64, i64) :
  ~result (tuple 3 4)
{/fn: mk}
{fn: main}
  @ret :: i32 :
  @t (fcall mk)
  ~result (cast (add (field t 0) (field t 1)) i32)
{/fn: main}
```
*Exits `7`.*

Destructure a tuple in a `match`, using `_` to ignore a position:

```sigil
{fn: main}
  @ret :: i32 :
  @pair (tuple 3 7)
  {flow: result}
    !kind : match
    !scrut : pair
    {arm}
      !pat : (0 _)
      ~body : 100
    {/arm}
    {arm}
      !pat : (x y)
      ~body : (add (mul x 10) y)
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `37`.*

A tuple can be a struct field:

```sigil
{struct: Pair}
  @t :: (i64, i64) :
{/struct: Pair}
{fn: main}
  @ret :: i32 :
  @p (new Pair t (tuple 3 4))
  ~result (cast (add (field (field p t) 0) (field (field p t) 1)) i32)
{/fn: main}
```
*Exits `7`.*

> **Nested-tuple indexing needs a helper binding.** The chained form `t.0.0` does **not** compile — the `0.0` is read as a floating-point literal. Bind the inner tuple to a name first:
> ```rust
> fn main() -> i32 {
>     let t = ((1, 2), 3);
>     let inner = t.0;                    // pull the inner tuple out
>     (inner.0 + inner.1 + t.1) as i32
> }
> ```
> *Exits `6`.*

### 5. Fixed-size arrays

An **array** holds exactly `N` values of one type, written `[T; N]`. Build one with a bracketed list, index with `a[i]` (0-based, `usize`), write with `a[i] = v` when the array is `mut`, and read the length with `a.len()`.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i32; 3] : (arr 10 20 30)
  !set (index a 1) : 5
  ~result (add (add (add (index a 0) (index a 1)) (index a 2)) (cast (call a len) i32))
{/fn: main}
```
*Exits `48`.*

Iterate an array by value with `for x in a`:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: [i32; 4] : (arr 10 20 30 40)
  @s 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : a
    {body}
      !set s : (add s x)
    {/body}
  {/flow: stmt}
  ~result s
{/fn: main}
```
*Exits `100`.*

Or by reference with `.iter()`, where each `x` is a reference you read with `*x`:

```sigil
{fn: main}
  @ret :: i32 :
  @arr :: [i64; 4] : (arr 1 2 3 4)
  @t :: i64 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (call arr iter)
    {body}
      !set t : (add t (deref x))
    {/body}
  {/flow: stmt}
  ~result (cast t i32)
{/fn: main}
```
*Exits `10`.*

> **Two array limitations to know (verified):**
> - **No array-repeat literal.** The shorthand `[value; count]` (e.g. `[7; 5]`) does not compile. Write the elements out explicitly: `[7, 7, 7, 7, 7]`.
> - **A fixed-size array cannot be a struct field.** `struct Buf { data: [i32; 3] }` compiles, but reading, writing, or measuring `b.data` crashes at runtime. Use a **`Vec<T>` field** instead (see §9), which works correctly.

A `Vec<T>` is the reliable way to keep a sequence *inside* a struct:

```sigil
{struct: Item}
  @id :: i64 :
  @qty :: i64 :
{/struct: Item}
{fn: main}
  @ret :: i32 :
  @v :: Vec<Item> : (fcall Vec::new)
  !do : (call v push (new Item id 1 qty 11))
  !do : (call v push (new Item id 2 qty 22))
  !set (field (index v 0) qty) : 99
  ~result (cast (add (field (index v 0) qty) (field (index v 1) qty)) i32)
{/fn: main}
```
*Exits `121`.*

### 6. Ownership and references

Bindings are **immutable by default**. Adding `mut` allows later reassignment; leaving it off signals "this never changes":

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 1
  !set a : 99
  ~result a
{/fn: main}
```
*Exits `99`.*

**How values reach a function.** A parameter written `x: T` receives its **own copy** of the argument, so writing to it inside the function cannot affect the caller. To share access, pass a **reference**: `&T` for read-only, `&mut T` to allow writes. Inside the function, read and write *through* a reference with the dereference operator `*`.

| Form | Parameter type | Call site | Effect on the caller's variable |
|---|---|---|---|
| by value | `x: T` | `f(v)` | none — the callee has a copy |
| shared reference | `x: &T` | `f(&v)` | none — read-only view |
| mutable reference | `x: &mut T` | `f(&mut v)` | callee writes via `*x`; caller sees the change (needs `let mut`) |

Reading through a shared reference:

```sigil
{fn: get}
  {params}
    @p :: &i64 :
  {/params}
  @ret :: i64 :
  ~result (deref p)
{/fn: get}
{fn: main}
  @ret :: i32 :
  @x :: i64 : 77
  ~result (cast (fcall get (ref x)) i32)
{/fn: main}
```
*Exits `77`.*

Writing through a mutable reference — the caller's variable changes:

```sigil
{fn: bump}
  {params}
    @n :: &mut i32 :
  {/params}
  !set (deref n) : (add (deref n) 10)
{/fn: bump}
{fn: main}
  @ret :: i32 :
  @x :: i32 : 5
  !do : (fcall bump (refmut x))
  ~result x
{/fn: main}
```
*Exits `15`.*

By contrast, a by-value parameter can be made writable inside the body with `mut name: T`, but that mutation stays **local** — the caller is untouched:

```sigil
{fn: bump}
  {params}
    @mut n :: i32 :
  {/params}
  @ret :: i32 :
  !set n : (add n 100)
  ~result n
{/fn: bump}
{fn: main}
  @ret :: i32 :
  @x :: i32 : 5
  @y (fcall bump x)
  ~result (sub y x)
{/fn: main}
```
*Exits `100`.*

**What copies, and the honest limits of the model.** Passing a value copies its bits; the original stays fully usable afterward. There is **no borrow checker and no move checking** — code that a stricter language would reject as "use after move" compiles and runs here, with the "moved" value still readable:

```sigil
{struct: P}
  @x :: i64 :
{/struct: P}
{fn: take}
  {params}
    @p :: P :
  {/params}
  @ret :: i64 :
  ~result (field p x)
{/fn: take}
{fn: main}
  @ret :: i32 :
  @p (new P x 20)
  @a (fcall take p)
  @b (field p x)
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `40`.*

Similarly, `mut` is **not currently enforced**: reassigning a binding declared without `mut` still compiles. Write `let mut` for anything you reassign — it documents intent and keeps your code forward-compatible — but do not rely on the compiler to reject a missing `mut`. Treat `&` / `&mut` as the mechanism for sharing and in-place mutation, not as a checked ownership system.

### 7. Generics

A **generic** is code written once against a type *parameter* and reused at many concrete types. Type parameters go in angle brackets after the name.

A generic function that returns its argument unchanged, used at two different types in one program:

```sigil
{fn: id<T>}
  {params}
    @x :: T :
  {/params}
  @ret :: T :
  ~result x
{/fn: id}
{fn: main}
  @ret :: i32 :
  @a :: i64 : (fcall id 40)
  @b :: i32 : (fcall id 2)
  ~result (add (cast a i32) b)
{/fn: main}
```
*Exits `42`.*

Multiple type parameters are allowed:

```sigil
{fn: pick<A, B>}
  {params}
    @a :: A :
    @b :: B :
  {/params}
  @ret :: A :
  ~result a
{/fn: pick}
{fn: main}
  @ret :: i32 :
  ~result (fcall pick 42 999)
{/fn: main}
```
*Exits `42`.*

**Trait bounds.** To *call a trait method* inside a generic function, constrain the type parameter with a bound — either inline (`<T: Show>`) or in a trailing `where` clause. Multiple bounds combine with `+`.

<!-- SIGIL-UNSUPPORTED: EMIT_FAIL: SigilGap: Generic#where-clause ( `where T: Bound` has no sigil form ) -->
```rust
trait Show { fn show(&self) -> i32; }
struct A;
impl Show for A { fn show(&self) -> i32 { 8 } }

fn call<T>(x: T) -> i32 where T: Show { x.show() }   // `where` form
fn main() -> i32 { call(A) }
```
*Exits `8`.*

Bounded generics dispatch correctly for **data-carrying structs**, and a single generic specializes independently for each concrete type it is used at:

```sigil
{trait: Area}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: area}
{/trait: Area}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{struct: Sq}
  @s :: i32 :
{/struct: Sq}
{impl: Area for Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
{/impl: Area}
{impl: Area for Sq}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self s) (field self s))
  {/fn: area}
{/impl: Area}
{fn: describe<T: Area>}
  {params}
    @x :: T :
  {/params}
  @ret :: i32 :
  ~result (call x area)
{/fn: describe}
{fn: main}
  @ret :: i32 :
  ~result (add (fcall describe (new Rect w 3 h 5)) (fcall describe (new Sq s 4)))
{/fn: main}
```
*Exits `31`.* One `describe` is used at two unrelated types; each call dispatches to the right `area`.

**Generic structs.** A struct can be generic over the type it stores. Read the field, or give the struct methods:

```sigil
{struct: Wrap<T>}
  @v :: T :
{/struct: Wrap}
{fn: main}
  @ret :: i32 :
  @w (new Wrap v 42)
  ~result (cast (field w v) i32)
{/fn: main}
```
*Exits `42`.*

A generic struct with a bounded `impl` can dispatch through its stored value:

```sigil
{trait: Area}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: area}
{/trait: Area}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{impl: Area for Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
{/impl: Area}
{struct: Wrap<T>}
  @inner :: T :
{/struct: Wrap}
{impl: <T: Area> Wrap<T>}
  {fn: go}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (call (field self inner) area)
  {/fn: go}
{/impl: Wrap<T>}
{fn: main}
  @ret :: i32 :
  @w (new Wrap inner (new Rect w 6 h 7))
  ~result (call w go)
{/fn: main}
```
*Exits `42`.*

### 8. Traits

A **trait** names a set of method signatures that a type can promise to provide. A type fulfills the promise in an `impl Trait for Type { ... }` block. Once implemented, the methods are called with ordinary dot syntax.

```sigil
{trait: Area}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: area}
{/trait: Area}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{impl: Area for Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
{/impl: Area}
{fn: main}
  @ret :: i32 :
  @r (new Rect w 3 h 4)
  ~result (call r area)
{/fn: main}
```
*Exits `12`.*

A trait may declare several methods, and a trait method may take parameters beyond `self`:

```sigil
{trait: Scale}
  {fn: scale}
    {params}
      @self :: refself :
      @k :: i32 :
    {/params}
    @ret :: i32 :
  {/fn: scale}
{/trait: Scale}
{struct: N}
  @v :: i32 :
{/struct: N}
{impl: Scale for N}
  {fn: scale}
    {params}
      @self :: refself :
      @k :: i32 :
    {/params}
    @ret :: i32 :
    ~result (mul (field self v) k)
  {/fn: scale}
{/impl: Scale}
{fn: main}
  @ret :: i32 :
  @n (new N v 7)
  ~result (call n scale 6)
{/fn: main}
```
*Exits `42`.*

**Default methods.** A trait can supply a method *body*. An `impl` inherits that default unless it overrides it. Here `A` uses the default (`1`) and `B` overrides it (`99`):

```sigil
{trait: Greet}
  {fn: hello}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result 1
  {/fn: hello}
{/trait: Greet}
{struct: A}
{/struct: A}
{struct: B}
{/struct: B}
{impl: Greet for A}
{/impl: Greet}
{impl: Greet for B}
  {fn: hello}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result 99
  {/fn: hello}
{/impl: Greet}
{fn: main}
  @ret :: i32 :
  @a A
  @b B
  ~result (add (call a hello) (call b hello))
{/fn: main}
```
*Exits `100`.*

**Supertraits.** A trait can *require* another trait with `trait Sub: Super`. An implementer must then satisfy both, and the sub-trait's methods may call the super-trait's:

<!-- SIGIL-UNSUPPORTED: EMIT_FAIL: SigilGap: ItemTrait#supertrait ( `trait N: Super` has no sigil form ) -->
```rust
trait Base { fn base(&self) -> i32; }
trait Ext: Base { fn ext(&self) -> i32; }
struct S;
impl Base for S { fn base(&self) -> i32 { 10 } }
impl Ext  for S { fn ext(&self)  -> i32 { self.base() + 5 } }
fn main() -> i32 {
    let s = S;
    s.ext()
}
```
*Exits `15`.*

### 9. Dynamic dispatch: `&dyn` and `Box<dyn>`

Generics choose the concrete type at each call site. Sometimes you instead want to hold or pass "*some* value that implements a trait" without naming its type — for example, a mixed collection. That is a **trait object**, written `&dyn Trait` (a borrowed object) or `Box<dyn Trait>` (an owned, heap-allocated one, built with `Box::new`). A method call on a trait object dispatches to whichever concrete type is actually behind it.

A borrowed trait object:

```sigil
{trait: Area}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: area}
{/trait: Area}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{impl: Area for Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
{/impl: Area}
{fn: main}
  @ret :: i32 :
  @r (new Rect w 3 h 4)
  @d :: &dyn Area : (ref r)
  ~result (call d area)
{/fn: main}
```
*Exits `12`.*

An owned trait object in a `Box`:

```sigil
{trait: Show}
  {fn: show}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: show}
{/trait: Show}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{impl: Show for Rect}
  {fn: show}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: show}
{/impl: Show}
{fn: main}
  @ret :: i32 :
  @b :: Box<dyn Show> : (fcall Box::new (new Rect w 3 h 4))
  ~result (call b show)
{/fn: main}
```
*Exits `12`.*

Several different implementing types can share one trait-object type, each dispatching to its own implementation:

```sigil
{trait: Show}
  {fn: show}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: show}
{/trait: Show}
{struct: A}
{/struct: A}
{struct: B}
{/struct: B}
{impl: Show for A}
  {fn: show}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result 10
  {/fn: show}
{/impl: Show}
{impl: Show for B}
  {fn: show}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result 20
  {/fn: show}
{/impl: Show}
{fn: main}
  @ret :: i32 :
  @a A
  @b B
  @da :: &dyn Show : (ref a)
  @db :: &dyn Show : (ref b)
  ~result (add (call da show) (call db show))
{/fn: main}
```
*Exits `30`.*

> **`-> impl Trait` in return position does not work.** A function declared `fn make() -> impl Area { ... }` compiles, but the returned value is lost and later method calls on it silently return `0`. Return a **concrete type** (`-> Rect`) or a **boxed trait object** (`-> Box<dyn Area>`) instead.

### 10. Error handling: `Option`, `Result`, and `?`

Two generic enums model "maybe" and "maybe-failed":

- **`Option<T>`** is `Some(value)` or `None` — a value that may be absent.
- **`Result<T, E>`** is `Ok(value)` or `Err(error)` — an operation that may fail.

Build them with `Some(...)` / `None` / `Ok(...)` / `Err(...)`, and inspect them with `match`.

```sigil
{fn: g}
  {params}
    @k :: i64 :
  {/params}
  @ret :: Option<i64> :
  {flow: result}
    !kind : if
    !cond : (gt k 0)
    {then}
      ~result (fcall Some k)
    {/then}
    {else}
      ~result None
    {/else}
  {/flow: result}
{/fn: g}
{fn: main}
  @ret :: i32 :
  {flow: r}
    !kind : match
    !scrut : (fcall g 3)
    {arm}
      !pat : Some(x)
      ~body : x
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: r}
  ~result (cast r i32)
{/fn: main}
```
*Exits `3`.*

```sigil
{fn: f}
  {params}
    @x :: i32 :
  {/params}
  @ret :: Result<i32, i32> :
  {flow: result}
    !kind : if
    !cond : (gt x 0)
    {then}
      ~result (fcall Ok (mul x 2))
    {/then}
    {else}
      ~result (fcall Err x)
    {/else}
  {/flow: result}
{/fn: f}
{fn: main}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : (fcall f 21)
    {arm}
      !pat : Ok(v)
      ~body : v
    {/arm}
    {arm}
      !pat : Err(e)
      ~body : e
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `42`.*

Either enum can carry a struct payload:

```sigil
{struct: P}
  @x :: i64 :
{/struct: P}
{fn: find}
  {params}
    @k :: i64 :
  {/params}
  @ret :: Option<P> :
  {flow: result}
    !kind : if
    !cond : (gt k 0)
    {then}
      ~result (fcall Some (new P x (mul k 2)))
    {/then}
    {else}
      ~result None
    {/else}
  {/flow: result}
{/fn: find}
{fn: main}
  @ret :: i32 :
  {flow: result}
    !kind : match
    !scrut : (fcall find 21)
    {arm}
      !pat : Some(p)
      ~body : (cast (field p x) i32)
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `42`.*

#### The `?` operator

`expr?` is shorthand for "unwrap the success, or return the failure immediately." On the success path (`Ok` / `Some`) it evaluates to the inner value; on the failure path it returns the `Err` / `None` straight out of the enclosing function. It may be used **only inside a function whose return type matches** — a `Result` function for `Result?`, an `Option` function for `Option?`.

On `Result`, exercising both paths:

```sigil
{fn: f}
  {params}
    @x :: i32 :
  {/params}
  @ret :: Result<i32, i32> :
  {flow: result}
    !kind : if
    !cond : (gt x 0)
    {then}
      ~result (fcall Ok (mul x 2))
    {/then}
    {else}
      ~result (fcall Err (add x 100))
    {/else}
  {/flow: result}
{/fn: f}
{fn: g}
  {params}
    @x :: i32 :
  {/params}
  @ret :: Result<i32, i32> :
  @v :: i32 : (try (fcall f x))
  ~result (fcall Ok (add v 1))
{/fn: g}
{fn: main}
  @ret :: i32 :
  {flow: a}
    !kind : match
    !scrut : (fcall g 3)
    {arm}
      !pat : Ok(v)
      ~body : v
    {/arm}
    {arm}
      !pat : Err(e)
      ~body : e
    {/arm}
  {/flow: a}
  {flow: b}
    !kind : match
    !scrut : (fcall g 0)
    {arm}
      !pat : Ok(v)
      ~body : v
    {/arm}
    {arm}
      !pat : Err(e)
      ~body : e
    {/arm}
  {/flow: b}
  ~result (sub b a)
{/fn: main}
```
*Exits `93`.*

On `Option`, the same shape:

```sigil
{fn: first}
  {params}
    @x :: i64 :
  {/params}
  @ret :: Option<i64> :
  {flow: result}
    !kind : if
    !cond : (gt x 10)
    {then}
      ~result (fcall Some x)
    {/then}
    {else}
      ~result None
    {/else}
  {/flow: result}
{/fn: first}
{fn: twice}
  {params}
    @x :: i64 :
  {/params}
  @ret :: Option<i64> :
  @v (try (fcall first x))
  ~result (fcall Some (add v 1))
{/fn: twice}
{fn: main}
  @ret :: i32 :
  {flow: a}
    !kind : match
    !scrut : (fcall twice 20)
    {arm}
      !pat : Some(v)
      ~body : v
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: a}
  {flow: b}
    !kind : match
    !scrut : (fcall twice 5)
    {arm}
      !pat : Some(v)
      ~body : v
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: b}
  ~result (cast (add a b) i32)
{/fn: main}
```
*Exits `21`.*

#### Inspection methods

Besides `match`, both types offer direct query and extraction methods:

| Method | On | Returns |
|---|---|---|
| `.is_some()` / `.is_none()` | `Option<T>` | `bool` |
| `.is_ok()` / `.is_err()` | `Result<T, E>` | `bool` |
| `.unwrap()` | `Option<T>` | the inner value (assumes `Some`) |
| `.unwrap_or(default)` | `Option<T>` | inner value, or `default` if `None` |

```sigil
{fn: main}
  @ret :: i32 :
  @o :: Option<i32> : (fcall Some 7)
  @a (call o unwrap_or 0)
  {flow: b}
    !kind : if
    !cond : (call o is_some)
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: b}
  ~result (add (mul a 10) b)
{/fn: main}
```
*Exits `71`.*

```sigil
{fn: main}
  @ret :: i32 :
  @o :: Option<i32> : (fcall Some 42)
  ~result (call o unwrap)
{/fn: main}
```
*Exits `42`.*

### 11. Section limitations at a glance

Everything shown above compiles and runs. These are the sharp edges within compound data, generics, traits, and ownership — each was checked, not assumed:

| Construct | Behavior | Do this instead |
|---|---|---|
| Struct-style enum variants `V { x, y }` | compile, produce garbage at runtime | tuple variants `V(i64, i64)` |
| `enum_value as i32` (even with `= disc`) | always `0` | `match` the enum to a number |
| Array as a struct field `[T; N]` | runtime crash on read/write/len | a `Vec<T>` field |
| Array-repeat literal `[v; n]` | does not compile | list the elements: `[v, v, v]` |
| Nested tuple index `t.0.0` | does not compile (read as a float) | bind the inner tuple first |
| `-> impl Trait` return | compiles, method calls return `0` | a concrete type, or `-> Box<dyn Trait>` |
| `mut`, moves, borrows | not enforced (no borrow checker) | use `let mut` and `&`/`&mut` for intent; don't rely on rejection |

---

## Standard Library Reference

UBELoER ships a compact **built-in** standard library. There is no module system and no `use`/`import` — every type and method described here is available in every program with zero declarations. The library is deliberately small and closely mirrors a subset of Rust's `std`, but it is its own implementation with its own boundaries; this section documents exactly what compiles and runs, with the real result of every example. Where a Rust programmer would expect a method that is *not* reliable here, that is called out explicitly so you never build on a construct that silently misbehaves.

Every example below is a complete program. Results are shown as either **exit** (the `i32` returned by `main`, delivered as the process exit code — a single byte, so values wrap modulo 256) or **stdout** (text the program printed). Watch the result line under each snippet.

### Printing: `println!` and `print!`

The two printing macros are the primary way a program emits text.

- `println!(...)` writes its text and appends a newline.
- `print!(...)` writes its text with **no** trailing newline; chain several to build one line.

The first argument is a **format string**. It may contain at most **one** `{}` hole, which is filled by a single following integer argument. Text around the hole is printed verbatim.

```sigil
{fn: main}
  @ret :: i32 :
  !do : (mac println "Hello, world!")
  ~result 0
{/fn: main}
```
*Prints `Hello, world!`; exits `0`.*

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 7
  !do : (mac println "val={}" x)
  ~result 0
{/fn: main}
```
*Prints `val=7`; exits `0`.*

```sigil
{fn: main}
  @ret :: i32 :
  !do : (mac print "a")
  !do : (mac print "b")
  !do : (mac println "c")
  ~result 0
{/fn: main}
```
*Prints `abc`; exits `0`.*

Because each `print!` takes one integer hole, you build a multi-value line by chaining calls with the literal separators between them:

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i32 : 9
  !do : (mac print "{}" x)
  !do : (mac print "-")
  @y :: i32 : 8
  !do : (mac println "{}" y)
  ~result 0
{/fn: main}
```
*Prints `9-8`; exits `0`.*

Every integer width prints correctly once it is a plain named binding — `i8`–`i64`, `u8`–`u64`, `isize`, `usize`:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: usize : 12345
  !do : (mac println "{}" a)
  @b :: i64 : 9000000000
  !do : (mac println "{}" b)
  ~result 0
{/fn: main}
```
*Prints `12345`, then `9000000000`; exits `0`.*

#### Exactly what the `{}` hole accepts

The formatter is minimal and has several sharp edges. The table below is exhaustive and every row was verified.

| Form | Behavior | Result |
|---|---|---|
| `println!("text")` | literal text + newline | `text` |
| `println!()` | empty line | (newline only) |
| `print!("text")` | literal text, no newline | `text` |
| `println!("{}", 42)` | integer literal | `42` |
| `println!("{}", var)` where `var` is an integer binding | prints the value | the integer |
| `println!("{}", 6 * 7)` | all-literal expression | `42` |
| `println!("{}", a + b)` where `a`,`b` are variables | **integer expression — prints its value** | `7` |
| `println!("{}", "hello")` / `String` / `bool` / `char` | non-integer argument (not supported) | `<UBELOER:UNPRINTABLE-FMT-ARG>` |
| `println!("{} {}", a, b)` (two or more holes) | entire call is a **silent no-op** | (nothing emitted) |
| `println!("{:?}", x)` / `{:x}` / width / precision / alignment | format specifiers unsupported; no value emitted | (nothing) |
| `println!("{{}}")` (escaped braces) | a brace in the string suppresses all output | (nothing) |
| negative integer, e.g. `println!("{}", n)` with `n = -5` | printed as unsigned 64-bit two's complement | `18446744073709551611` |
| `format!("{}", 5)` | returns an **empty** `String` (length 0) | — |
| `eprintln!(...)` | complete no-op (no stdout **and** no stderr) | (nothing) |
| `write!(...)` | produces no output | (nothing) |

The single most important rule: **a `{}` hole renders one integer, and only when the argument is a plain integer binding or an all-literal expression.** The reliable idiom for a computed value is to bind it to a typed `let` first, then print the binding:

```sigil
{fn: main}
  @ret :: i32 :
  @i :: i32 : 3
  @sq :: i32 : (mul i i)
  !do : (mac println "{}" sq)
  ~result 0
{/fn: main}
```
*Prints `9`; exits `0`.*

Passing an integer expression directly now prints its value:

```sigil
{fn: main}
  @ret :: i32 :
  @i :: i32 : 3
  !do : (mac println "{}" (mul i i))
  ~result 0
{/fn: main}
```
*Prints `9`; exits `0`.*

Two consequences worth internalizing: a format string with **two holes emits nothing at all** (use separate `print!` calls), and there is **no way to print text data or a literal `{`/`}` through the macros** — to write strings or arbitrary bytes, use the `write` syscall shown at the end of this section.

### `Vec<T>` — growable vectors

`Vec<T>` is the workhorse dynamic array. Construct it three ways: `Vec::new()` (annotate the element type), `Vec::with_capacity(n)`, or the `vec![...]` literal.

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (fcall Vec::new)
  !do : (call v push 10)
  !do : (call v push 20)
  !do : (call v push 30)
  ~result (add (add (index v 0) (index v 2)) (cast (call v len) i32))
{/fn: main}
```
*Exits `43`.* (10 + 30 + 3.)

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i64> : (mac vec 5 6 7)
  ~result (cast (add (add (index v 0) (index v 1)) (index v 2)) i32)
{/fn: main}
```
*Exits `18`.*

The full set of verified operations:

| Operation | Meaning | Returns |
|---|---|---|
| `Vec::new()` | empty vector | `Vec<T>` |
| `Vec::with_capacity(n)` | empty vector, pre-reserved | `Vec<T>` |
| `vec![a, b, c]` | literal | `Vec<T>` |
| `v.push(x)` | append | — |
| `v.pop()` | remove & return last | `Option<T>` |
| `v.insert(i, x)` | insert at index, shifting right | — |
| `v.remove(i)` | delete at index, shifting left | `T` |
| `v[i]` | element read (0-based, `usize` index) | `T` |
| `v[i] = x` | element write (needs `mut`) | — |
| `v.get(i)` | bounds-safe read | `Option<&T>` |
| `v.len()` | element count | `usize` |
| `v.is_empty()` | length == 0 | `bool` |
| `v.first()` / `v.last()` | first / last element | `Option<&T>` |
| `v.clear()` | drop all elements | — |
| `v.truncate(n)` | keep only first `n` | — |
| `v.extend(other)` | append all of another `Vec` | — |
| `v.sort()` | ascending in place | — |
| `v.reverse()` | reverse in place | — |
| `v.swap(i, j)` | exchange two elements | — |
| `v.iter()` | element references | iterator |
| `v.iter().enumerate()` | `(index, &element)` pairs | iterator |
| `for x in &v { … }` | iterate references (read `*x`) | — |
| `for x in v { … }` | iterate by value | — |

Bounds-safe access returns an `Option` you match on:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (fcall Vec::new)
  !do : (call v push 7)
  !do : (call v push 9)
  {flow: g}
    !kind : match
    !scrut : (call v get 1)
    {arm}
      !pat : Some(x)
      ~body : (deref x)
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: g}
  {flow: missing}
    !kind : match
    !scrut : (call v get 5)
    {arm}
      !pat : Some(x)
      ~body : (deref x)
    {/arm}
    {arm}
      !pat : None
      ~body : (sub 0 1)
    {/arm}
  {/flow: missing}
  ~result (add (mul g 10) missing)
{/fn: main}
```
*Exits `89`.* (In range → 9; out of range → −1.)

Mutating operations, `pop`, `insert`, `remove`:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 1 2 3 4)
  @r (call v remove 1)
  ~result (add (add (mul r 100) (mul (cast (call v len) i32) 10)) (index v 1))
{/fn: main}
```
*Exits `233`.* (2·100 + 3·10 + 3.)

Ordering and reordering:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 3 1 2)
  !do : (call v sort)
  ~result (add (add (mul (index v 0) 100) (mul (index v 1) 10)) (index v 2))
{/fn: main}
```
*Exits `123`.*

Iteration by reference and with indices:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 10 20 30)
  @s 0
  @idx 0
  {flow: stmt}
    !kind : for
    !pat : (i x)
    !iter : (call (call v iter) enumerate)
    {body}
      !set s : (add s (deref x))
      !set idx : (add idx (cast i i32))
    {/body}
  {/flow: stmt}
  ~result (add s idx)
{/fn: main}
```
*Exits `63`.* (values 60 + indices 0+1+2 = 3.)

A `Vec` can hold structs; index into a field and update it in place:

```sigil
{struct: Item}
  @id :: i64 :
  @qty :: i64 :
{/struct: Item}
{fn: main}
  @ret :: i32 :
  @v :: Vec<Item> : (fcall Vec::new)
  !do : (call v push (new Item id 1 qty 11))
  !do : (call v push (new Item id 2 qty 22))
  !set (field (index v 0) qty) : 99
  ~result (cast (add (field (index v 0) qty) (field (index v 1) qty)) i32)
{/fn: main}
```
*Exits `121`.*

> **Not reliable on `Vec`:** `v.contains(&x)` always returns `false` even when the element is present, and `v.resize(n, val)` does not change the length. Do not use them; test membership with an explicit loop and grow a vector with `push`.

### `String` and `&str`

UBELoER distinguishes owned strings (`String`) from borrowed string slices (`&str`, the type of a `"literal"`). A large, verified method set is available.

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "hello world")
  ~result (cast (call s len) i32)
{/fn: main}
```
*Exits `11`.*

| Operation | Applies to | Meaning | Returns |
|---|---|---|---|
| `String::from("…")` | — | owned string from a literal | `String` |
| `String::new()` | — | empty owned string | `String` |
| `"literal"` | — | borrowed slice | `&str` |
| `.len()` | `String`, `&str` | byte length | `usize` |
| `.is_empty()` | `String`, `&str` | length == 0 | `bool` |
| `.push_str("…")` | `mut String` | append a slice | — |
| `.push(c)` | `mut String` | append one `char` | — |
| `.clone()` | `String` | independent copy | `String` |
| `.as_str()` | `String` | borrow as `&str` | `&str` |
| `.contains("…")` | `String`, `&str` | substring test | `bool` |
| `.starts_with("…")` / `.ends_with("…")` | `String`, `&str` | prefix / suffix test | `bool` |
| `.repeat(n)` | `String`, `&str` | concatenate `n` copies | `String` |
| `.split(c)` | `String`, `&str` | split on a `char` delimiter (use in a `for`) | iterator of `&str` |
| `.matches(c)` | `String`, `&str` | non-overlapping matches of a `char` (use in a `for`) | iterator |
| `.bytes()` | `String`, `&str` | iterate bytes as `u8` (use in a `for`) | iterator |
| `.as_bytes()` | `String`, `&str` | byte view, indexable with `[i]` | `&[u8]` |
| `.chars()` | `String`, `&str` | iterate characters (**inline** `for` only) | iterator |
| `a == b` | any string pair | value equality (`String==String`, `String==&str`, `&str==&str`) | `bool` |

Building and inspecting:

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::new)
  !do : (call s push_str "abc")
  !do : (call s push_str "de")
  !do : (call s push '!')
  ~result (cast (call s len) i32)
{/fn: main}
```
*Exits `6`.*

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "hello")
  {flow: a}
    !kind : if
    !cond : (call s starts_with "he")
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: a}
  {flow: b}
    !kind : if
    !cond : (call s ends_with "lo")
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: b}
  {flow: c}
    !kind : if
    !cond : (call s contains "ell")
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: c}
  ~result (add (add (mul a 100) (mul b 10)) c)
{/fn: main}
```
*Exits `111`.*

Equality works across owned and borrowed forms:

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "go")
  {flow: result}
    !kind : if
    !cond : (eq s "go")
    {then}
      ~result 7
    {/then}
    {else}
      ~result 9
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `7`.*

Iterating a string. `split`, `matches`, and `bytes` are consumed directly in the `for` header:

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "a,bb,ccc")
  @n 0
  {flow: stmt}
    !kind : for
    !pat : p
    !iter : (call s split ',')
    {body}
      !set n : (add n (cast (call p len) i32))
    {/body}
  {/flow: stmt}
  ~result n
{/fn: main}
```
*Exits `6`.* (Three parts of length 1 + 2 + 3.)

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "ABC")
  @sum 0
  {flow: stmt}
    !kind : for
    !pat : b
    !iter : (call s bytes)
    {body}
      !set sum : (add sum (cast b i32))
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `198`.* (65 + 66 + 67.)

Random byte access uses `.as_bytes()` and an index (indices are `usize`):

```sigil
{fn: main}
  @ret :: i32 :
  @s :: String : (fcall String::from "hello world")
  @b (call s as_bytes)
  @sum 0
  @i :: usize : 0
  {flow: stmt}
    !kind : while
    !cond : (lt i (call s len))
    {body}
      !set sum : (add sum (cast (index b i) i32))
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `92`.*

A `&mut String` parameter lets a function append to the caller's string:

```sigil
{fn: ap}
  {params}
    @s :: &mut String :
    @c :: char :
  {/params}
  !do : (call s push c)
{/fn: ap}
{fn: main}
  @ret :: i32 :
  @out :: String : (fcall String::from "")
  !do : (fcall ap (refmut out) 'x')
  !do : (fcall ap (refmut out) 'y')
  !do : (fcall ap (refmut out) 'z')
  ~result (cast (call out len) i32)
{/fn: main}
```
*Exits `3`.*

> **String pitfalls — verified, avoid these:**
> - **No concatenation with `+`.** `let c = a + &b;` compiles but **segfaults at runtime** (the process dies with signal 11). Build strings with `String::new()` + `push_str`/`push` instead.
> - **`.chars().next()` crashes** (segfault), and storing a `chars()` iterator in a `let` before looping yields garbage. Only the inline form `for c in s.chars() { … }` is reliable.
> - **`.matches` takes a `char`, not a `&str`.** `s.matches('X')` works; `s.matches("X")` silently yields zero matches.
> - **`to_string()`, `trim()`, `find()`, `replace()` are not reliable.** `to_string()` returns a wrong-length string, `trim()` mis-reports length, and `find()`/`replace()` return wrong values or crash. Do not depend on them.
> - **There is no integer-to-string conversion in the library.** To display a number as text, print it with `println!("{}", n)`; to display a computed string, write its bytes with the `write` syscall below.

### `HashMap<K, V>` and `HashSet<T>`

`HashMap<K, V>` is a hash table; `HashSet<T>` is its keys-only companion. Keys may be integers or `String`; values may be any type including `f64`, `String`, `Vec<T>`, and structs.

| Operation | Meaning | Returns |
|---|---|---|
| `HashMap::new()` | empty map | `HashMap<K,V>` |
| `m.insert(k, v)` | insert/overwrite; yields the previous value if any | `Option<V>` |
| `m.get(&k)` | look up (note the **reference** key) | `Option<&V>` |
| `m.remove(&k)` | delete, returning the old value | `Option<V>` |
| `m.contains_key(&k)` | membership test | `bool` |
| `for (k, v) in &m { … }` | iterate entries | — |
| `HashSet::new()` | empty set | `HashSet<T>` |
| `s.insert(v)` | add a member | — |
| `s.contains(&v)` | membership test | `bool` |

```sigil
{fn: main}
  @ret :: i32 :
  @m :: HashMap<i32, i32> : (fcall HashMap::new)
  !do : (call m insert 1 42)
  !do : (call m insert 2 13)
  {flow: a}
    !kind : match
    !scrut : (call m get (ref 1))
    {arm}
      !pat : Some(x)
      ~body : (deref x)
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: a}
  {flow: b}
    !kind : match
    !scrut : (call m get (ref 9))
    {arm}
      !pat : Some(x)
      ~body : (deref x)
    {/arm}
    {arm}
      !pat : None
      ~body : 0
    {/arm}
  {/flow: b}
  ~result (add a b)
{/fn: main}
```
*Exits `42`.* (Present key → 42; absent key → 0.)

`insert` returns the displaced value as an `Option`:

```sigil
{fn: main}
  @ret :: i32 :
  @m :: HashMap<i32, i32> : (fcall HashMap::new)
  !do : (call m insert 1 9)
  {flow: result}
    !kind : match
    !scrut : (call m insert 1 5)
    {arm}
      !pat : Some(old)
      ~body : old
    {/arm}
    {arm}
      !pat : None
      ~body : 77
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `9`.* (The second insert replaces 9 and returns it.)

String keys, `remove`, `contains_key`, and `.unwrap()` on the returned `Option`:

```sigil
{fn: main}
  @ret :: i32 :
  @m :: HashMap<String, f64> : (fcall HashMap::new)
  !do : (call m insert (fcall String::from "a") 5.0)
  !do : (call m insert (fcall String::from "b") 9.0)
  @ra :: f64 : (call (call m remove (ref (fcall String::from "a"))) unwrap)
  @ra_i :: i64 : (cast ra i64)
  @b :: f64 : (deref (call (call m get (ref (fcall String::from "b"))) unwrap))
  @b_i :: i64 : (cast b i64)
  @gone :: i64 : (if (call m contains_key (ref (fcall String::from "a"))) 0 1)
  ~result (cast (mul (add (mul ra_i 10) b_i) gone) i32)
{/fn: main}
```
*Exits `59`.* (Removed value 5, remaining 9 → 59, times "a is gone" = 1.)

Values can be whole collections; iterate the map with `for (k, v) in &m`:

```sigil
{fn: main}
  @ret :: i32 :
  @m :: HashMap<usize, Vec<u8>> : (fcall HashMap::new)
  @a :: Vec<u8> : (fcall Vec::new)
  !do : (call a push 1)
  !do : (call a push 2)
  !do : (call a push 3)
  !do : (call m insert 0 a)
  @b :: Vec<u8> : (fcall Vec::new)
  !do : (call b push 4)
  !do : (call b push 5)
  !do : (call m insert 1 b)
  @sum :: i64 : 0
  {flow: stmt}
    !kind : for
    !pat : (k buf)
    !iter : (ref m)
    {body}
      !set sum : (add sum (cast (call buf len) i64))
    {/body}
  {/flow: stmt}
  ~result (cast sum i32)
{/fn: main}
```
*Exits `5`.* (Lengths 3 + 2.)

A `HashSet`:

```sigil
{fn: main}
  @ret :: i32 :
  @s :: HashSet<i32> : (fcall HashSet::new)
  !do : (call s insert 7)
  {flow: result}
    !kind : if
    !cond : (call s contains (ref 7))
    {then}
      ~result 1
    {/then}
    {else}
      ~result 0
    {/else}
  {/flow: result}
{/fn: main}
```
*Exits `1`.* (Unlike `Vec::contains`, `HashSet::contains` works correctly.)

### `Option` / `Result` helper methods

Beyond `match` (the general tool for both, covered in the error-handling section), the library provides the common unwrapping helpers, verified end-to-end:

- `.unwrap()` — extract the `Some`/`Ok` payload (used above with `HashMap::get` and `remove`).
- `.unwrap_or(&default)` — payload if present, otherwise the supplied default.

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (fcall Vec::new)
  @r :: i32 : (deref (call (call v get 5) unwrap_or (ref 13)))
  ~result r
{/fn: main}
```
*Exits `13`.* (Out-of-range `get` → `None` → the default 13.)

The `?` operator and `Ok`/`Err`/`Some`/`None` constructors are part of the core language; the fd-returning `try_*` wrappers in the next section show `Result` and `?` composing over real system calls.

#### Combinators

`Option` and `Result` support the usual transforming combinators, with either a closure or a
named function as the argument:

| Method | On `Option` | On `Result` |
|---|---|---|
| `.map(f)` | transforms the `Some` payload | transforms the `Ok` payload, passes `Err` through unchanged |
| `.and_then(f)` | `f` returns the new `Option` | `f` returns the new `Result` |
| `.map_err(f)` | — | transforms the `Err` payload, passes `Ok` through |
| `.or_else(f)` | — | `f` receives the `Err` payload and returns the new `Result` |
| `.filter(p)` | keeps `Some` only when `p` holds | — |

```rust
fn main() -> i32 {
    let a: Result<i64,i64> = Err(7);
    let b: Result<i64,i64> = Ok(5);
    let x: i64 = match a.map(|v| v + 1)     { Ok(v) => v, Err(e) => e };  // 7 — Err passes through
    let y: i64 = match b.map(|v| v + 1)     { Ok(v) => v, Err(e) => e };  // 6
    let z: i64 = match a.map_err(|e| e + 1) { Ok(v) => v, Err(e) => e };  // 8
    (x + y + z) as i32
}
```
*Exits `21`.*

The pass-through arm matters: `.map` on an `Err` must preserve the error payload, and `.map_err`
on an `Ok` must preserve the value. Both directions are exercised by the corpus.

### Operating-system access: system calls, files, and sockets

The library has no `std::fs` or `std::net` layer. Instead, a program reaches the Linux kernel directly through six built-in intrinsics — `__ubeloer_syscall1` through `__ubeloer_syscall6` — which need **no declaration**. Call `__ubeloer_syscallN(nr, a1, …, aN)`: `nr` is the syscall number and the return value is the kernel result (a negative value is `-errno`). This is the foundation for all real I/O, including writing arbitrary text to stdout.

Memory buffers are plain addresses of type `usize`. Two one-line helpers cover byte access — cast an address to `&mut u8` and dereference to write a byte, or to `&u8` to read one — and a scratch page comes from an anonymous `mmap`:

<!-- sigil: fragment, hand-verify -->
```sigil
{fn: store_byte}
  {params}
    @addr :: usize :
    @val :: u8 :
  {/params}
  @ret :: usize :
  @ptr :: &mut u8 : (cast addr &mut u8)
  !set (deref ptr) : val
  ~result (add addr 1)
{/fn: store_byte}
{fn: load_byte}
  {params}
    @addr :: usize :
  {/params}
  @ret :: u8 :
  @ptr :: &u8 : (cast addr &u8)
  ~result (deref ptr)
{/fn: load_byte}
{fn: sys_mmap_anon}
  {params}
    @size :: usize :
  {/params}
  @ret :: usize :
  ~result (cast (fcall __ubeloer_syscall6 9 0 size 3 34 (sub 0 1) 0) usize)
{/fn: sys_mmap_anon}
```

Common x86-64 syscall numbers:

| Number | Call | Number | Call |
|---|---|---|---|
| 0 | `read` | 41 | `socket` |
| 1 | `write` | 42 | `connect` |
| 2 | `open` | 43 | `accept` |
| 3 | `close` | 44 | `sendto` |
| 8 | `lseek` | 45 | `recvfrom` |
| 9 | `mmap` | 48 | `shutdown` |
| | | 49 | `bind` |
| | | 50 | `listen` |
| | | 53 | `socketpair` |

**Printing a string** — the way around the integers-only `{}` limitation — is: assemble the bytes into a buffer and `write(1, buf, len)`:

```sigil
{fn: store_byte}
  {params}
    @addr :: usize :
    @val :: u8 :
  {/params}
  @ret :: usize :
  @ptr :: &mut u8 : (cast addr &mut u8)
  !set (deref ptr) : val
  ~result (add addr 1)
{/fn: store_byte}
{fn: sys_mmap_anon}
  {params}
    @size :: usize :
  {/params}
  @ret :: usize :
  ~result (cast (fcall __ubeloer_syscall6 9 0 size 3 34 (sub 0 1) 0) usize)
{/fn: sys_mmap_anon}
{fn: sys_write}
  {params}
    @fd :: i32 :
    @buf :: usize :
    @n :: usize :
  {/params}
  @ret :: isize :
  ~result (fcall __ubeloer_syscall3 1 (cast fd usize) buf n)
{/fn: sys_write}
{fn: main}
  @ret :: i32 :
  @base :: usize : (fcall sys_mmap_anon 4096)
  @q :: usize : base
  !set q : (fcall store_byte q 72)
  !set q : (fcall store_byte q 105)
  !set q : (fcall store_byte q 33)
  !set q : (fcall store_byte q 10)
  !do : (fcall sys_write 1 base 4)
  ~result 0
{/fn: main}
```
*Prints `Hi!`; exits `0`.*

**Files** — a full open / write / close / reopen / read round-trip. A path is the bytes of the filename followed by a `0` terminator; `open` flags are `O_RDONLY = 0` and `O_WRONLY|O_CREAT|O_TRUNC = 577` with mode `0644 = 420`:

```sigil
{fn: store_byte}
  {params}
    @addr :: usize :
    @val :: u8 :
  {/params}
  @ret :: usize :
  @ptr :: &mut u8 : (cast addr &mut u8)
  !set (deref ptr) : val
  ~result (add addr 1)
{/fn: store_byte}
{fn: load_byte}
  {params}
    @addr :: usize :
  {/params}
  @ret :: u8 :
  @ptr :: &u8 : (cast addr &u8)
  ~result (deref ptr)
{/fn: load_byte}
{fn: sys_mmap}
  @ret :: usize :
  ~result (cast (fcall __ubeloer_syscall6 9 0 4096 3 34 (sub 0 1) 0) usize)
{/fn: sys_mmap}
{fn: sys_open}
  {params}
    @path :: usize :
    @flags :: usize :
    @mode :: usize :
  {/params}
  @ret :: i32 :
  ~result (cast (fcall __ubeloer_syscall3 2 path flags mode) i32)
{/fn: sys_open}
{fn: sys_write}
  {params}
    @fd :: i32 :
    @buf :: usize :
    @n :: usize :
  {/params}
  @ret :: isize :
  ~result (fcall __ubeloer_syscall3 1 (cast fd usize) buf n)
{/fn: sys_write}
{fn: sys_read}
  {params}
    @fd :: i32 :
    @buf :: usize :
    @n :: usize :
  {/params}
  @ret :: isize :
  ~result (fcall __ubeloer_syscall3 0 (cast fd usize) buf n)
{/fn: sys_read}
{fn: sys_close}
  {params}
    @fd :: i32 :
  {/params}
  @ret :: i32 :
  ~result (cast (fcall __ubeloer_syscall1 3 (cast fd usize)) i32)
{/fn: sys_close}
{fn: main}
  @ret :: i32 :
  @buf :: usize : (fcall sys_mmap)
  @p :: usize : buf
  @path :: [u8; 16] : (arr 47 116 109 112 47 117 98 95 100 101 109 111 46 98 105 110)
  @i :: usize : 0
  {flow: stmt}
    !kind : while
    !cond : (lt i 16)
    {body}
      !set p : (fcall store_byte p (index path i))
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  !set p : (fcall store_byte p 0)
  @d :: usize : (add buf 64)
  @w :: usize : d
  !set w : (fcall store_byte w 7)
  !set w : (fcall store_byte w 11)
  !set w : (fcall store_byte w 24)
  @fdw :: i32 : (fcall sys_open buf 577 420)
  !do : (fcall sys_write fdw (add buf 64) 3)
  !do : (fcall sys_close fdw)
  @fdr :: i32 : (fcall sys_open buf 0 0)
  !do : (fcall sys_read fdr (add buf 128) 3)
  !do : (fcall sys_close fdr)
  @s0 :: i64 : (cast (fcall load_byte (add buf 128)) i64)
  @s1 :: i64 : (cast (fcall load_byte (add buf 129)) i64)
  @s2 :: i64 : (cast (fcall load_byte (add buf 130)) i64)
  ~result (cast (add (add s0 s1) s2) i32)
{/fn: main}
```
*Exits `42`.* (Writes bytes 7, 11, 24 to the file, reads them back; 7 + 11 + 24 = 42.)

**Sockets** — the same intrinsics reach the full socket family. A hermetic, in-kernel connected byte-stream pair via `socketpair(AF_UNIX, SOCK_STREAM, 0)` demonstrates a send/receive round-trip with no network:

```sigil
{fn: store_byte}
  {params}
    @addr :: usize :
    @val :: u8 :
  {/params}
  @ret :: usize :
  @ptr :: &mut u8 : (cast addr &mut u8)
  !set (deref ptr) : val
  ~result (add addr 1)
{/fn: store_byte}
{fn: load_byte}
  {params}
    @addr :: usize :
  {/params}
  @ret :: u8 :
  @ptr :: &u8 : (cast addr &u8)
  ~result (deref ptr)
{/fn: load_byte}
{fn: sys_mmap}
  @ret :: usize :
  ~result (cast (fcall __ubeloer_syscall6 9 0 4096 3 34 (sub 0 1) 0) usize)
{/fn: sys_mmap}
{fn: sys_socketpair}
  {params}
    @domain :: usize :
    @ty :: usize :
    @proto :: usize :
    @fds :: usize :
  {/params}
  @ret :: i32 :
  ~result (cast (fcall __ubeloer_syscall4 53 domain ty proto fds) i32)
{/fn: sys_socketpair}
{fn: sys_write}
  {params}
    @fd :: i32 :
    @buf :: usize :
    @n :: usize :
  {/params}
  @ret :: isize :
  ~result (fcall __ubeloer_syscall3 1 (cast fd usize) buf n)
{/fn: sys_write}
{fn: sys_read}
  {params}
    @fd :: i32 :
    @buf :: usize :
    @n :: usize :
  {/params}
  @ret :: isize :
  ~result (fcall __ubeloer_syscall3 0 (cast fd usize) buf n)
{/fn: sys_read}
{fn: main}
  @ret :: i32 :
  @buf :: usize : (fcall sys_mmap)
  @fds :: usize : buf
  !do : (fcall sys_socketpair 1 1 0 fds)
  @fd0 :: i32 : (cast (fcall load_byte fds) i32)
  @fd1 :: i32 : (cast (fcall load_byte (add fds 4)) i32)
  @d :: usize : (add buf 64)
  @w :: usize : d
  !set w : (fcall store_byte w 7)
  !set w : (fcall store_byte w 11)
  !set w : (fcall store_byte w 24)
  !do : (fcall sys_write fd0 (add buf 64) 3)
  !do : (fcall sys_read fd1 (add buf 128) 3)
  @s0 :: i64 : (cast (fcall load_byte (add buf 128)) i64)
  @s1 :: i64 : (cast (fcall load_byte (add buf 129)) i64)
  @s2 :: i64 : (cast (fcall load_byte (add buf 130)) i64)
  ~result (cast (add (add s0 s1) s2) i32)
{/fn: main}
```
*Exits `42`.*

The toolchain ships a ready-made reference file, `docs/examples/std_io.ub`, containing typed wrappers you can copy into your program: `sys_open` / `sys_read` / `sys_write` / `sys_close` / `sys_lseek`, the socket family (`sys_socket` / `sys_bind` / `sys_listen` / `sys_accept` / `sys_connect` / `sys_socketpair` / `sys_send` / `sys_recv` / `sys_shutdown` / `sys_setsockopt`), a `make_sockaddr_in` builder, and `Result<i32, i32>`-returning `try_*` variants that turn the kernel's `-errno` convention into a real `Result` and compose with `?`:

<!-- sigil: fragment, hand-verify -->
```sigil
{fn: try_open}
  {params}
    @path :: usize :
    @flags :: usize :
    @mode :: usize :
  {/params}
  @ret :: Result<i32, i32> :
  @fd :: i32 : (fcall sys_open path flags mode)
  {flow: result}
    !kind : if
    !cond : (lt fd 0)
    {then}
      ~result (fcall Err (sub 0 fd))
    {/then}
    {else}
      ~result (fcall Ok fd)
    {/else}
  {/flow: result}
{/fn: try_open}
```

A companion `docs/examples/e4_tcp_client.ub` uses these to open a real TCP socket, `connect` to `127.0.0.1`, send a request, and read the reply — pure UBELoER over raw syscalls, no external linker or C runtime.

### Heap allocation: `std::alloc`

The runtime heap is a bump pointer with a first-fit free list. Every block
carries a 16-byte header (usable size plus a live magic word), so a freed block
can be validated and reused. `std::alloc` is the inspectable surface over it,
attached on demand when a program mentions it:

| Function | Contract |
|---|---|
| `alloc(size) -> *mut u8` | 16-byte-aligned live block, or `0` on exhaustion |
| `alloc_aligned(size, align) -> *mut u8` | alignment honored for powers of two up to 4096 |
| `free(ptr)` | returns the block to the free list; `free(0)` is a no-op |
| `calloc(count, size) -> *mut u8` | zeroed `count * size` bytes |
| `realloc(ptr, new_size) -> *mut u8` | copies the old prefix, then frees `ptr` |
| `usable_size(ptr) -> usize` | real capacity behind the pointer |

A double free, or a free of a pointer outside the heap, aborts with exit code
`134` instead of corrupting the free list. There is no automatic drop glue yet:
an aggregate is reclaimed only when the program frees it explicitly.

### What is *not* in the standard library

For quick reference, the constructs a Rust programmer might reach for that are **absent or unreliable** here — each verified:

| Missing / broken | Use instead |
|---|---|
| `Vec::contains` (always false), `Vec::resize` (no-op) | explicit loop; grow with `push` |
| `String + &str` concatenation (segfaults) | `String::new()` + `push_str` / `push` |
| `String::to_string`, `trim`, `find`, `replace` (wrong/crash) | build/scan manually with `push_str`, `as_bytes`, `contains` |
| `str::chars().next()` (segfaults); stored `chars()` iterator (garbage) | inline `for c in s.chars() { … }` |
| `str::matches("…")` with a `&str` pattern (no matches) | `matches('c')` with a `char` |
| integer/float → string formatting; `{:?}`, `{:x}`, width, precision | `println!("{}", n)` for numbers; raw `write` for text |
| multi-argument `println!` (`"{} {}"`) | one `{}` per call; chain `print!` |
| `format!` (returns `""`), `eprintln!`, `write!` (no output) | `println!` / `print!`, or `write(fd, …)` syscall |
| `std::fs`, `std::net` high-level APIs | `__ubeloer_syscall1..6` and the `std_io.ub` wrappers |

Everything in the tables and examples above compiles and runs today; anything outside them should be verified before you depend on it.

---

---

# Idioms, Limitations & Quick Reference

This chapter collects the *patterns* an experienced UBELoER programmer reaches for, an honest catalogue of the language's *current sharp edges* (each one demonstrated with a real program and its actual result), and a consolidated *quick-reference* appendix. Every program below was compiled and run; the result line under each snippet is its real exit code and/or stdout.

## Common idioms and patterns

UBELoER gives you a small, sharp toolkit. A handful of patterns cover the vast majority of real code — learn these and you can write substantial programs without fighting the language.

### Looping over a `Vec`

There are two idiomatic ways to walk a vector, and you choose between them based on whether you need the index.

**By index**, using `while i < v.len()` — use this when you need the position `i`, or when you want to mutate elements as you go:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 5 6 7 8)
  @sum :: i32 : 0
  @i :: usize : 0
  {flow: stmt}
    !kind : while
    !cond : (lt i (call v len))
    {body}
      !set sum : (add sum (index v i))
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `26`.* The loop counter is `usize` (the index type); `v[i]` reads each element by value.

**By reference**, using `for x in &v` — the cleaner form when you only need each value. Iterating `&v` yields a *reference* to each element, so you read it with the dereference operator `*x`:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (fcall Vec::new)
  !do : (call v push 10)
  !do : (call v push 20)
  !do : (call v push 30)
  @sum :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (ref v)
    {body}
      !set sum : (add sum (deref x))
    {/body}
  {/flow: stmt}
  ~result sum
{/fn: main}
```
*Exits `60`.* Prefer this form for read-only passes; reach for the indexed `while` loop only when you actually need `i`.

### Accumulating a result

The universal shape is *declare a `mut` accumulator, fold each element into it*. A running maximum:

```sigil
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 4 1 7 3 9 2)
  @max :: i32 : (index v 0)
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (ref v)
    {body}
      {flow: result}
        !kind : if
        !cond : (gt (deref x) max)
        {then}
          !set max : (deref x)
        {/then}
      {/flow: result}
    {/body}
  {/flow: stmt}
  ~result max
{/fn: main}
```
*Exits `9`.* Seed the accumulator with a sensible starting value (`v[0]` here, or `0` for a sum), then update it conditionally inside the loop.

### Building a `Vec`

To construct a collection, start empty with `Vec::new()` and `.push(...)` in a loop. This pairs naturally with a second accumulation pass:

```sigil
{fn: main}
  @ret :: i32 :
  @squares :: Vec<i32> : (fcall Vec::new)
  @i :: i32 : 1
  {flow: stmt}
    !kind : while
    !cond : (le i 5)
    {body}
      !do : (call squares push (mul i i))
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  @total :: i32 : 0
  {flow: stmt}
    !kind : for
    !pat : x
    !iter : (ref squares)
    {body}
      !set total : (add total (deref x))
    {/body}
  {/flow: stmt}
  ~result total
{/fn: main}
```
*Exits `55`.* Builds `[1, 4, 9, 16, 25]`, then sums it.

### Early return (guard clauses)

Use `return VALUE;` to bail out the moment you have your answer, rather than threading a flag through the rest of the function. This is the idiomatic way to "find the first thing that matches":

```sigil
{fn: first_even}
  {params}
    @v :: &Vec<i32> :
  {/params}
  @ret :: i32 :
  @i :: usize : 0
  {flow: stmt}
    !kind : while
    !cond : (lt i (call v len))
    {body}
      {flow: stmt}
        !kind : if
        !cond : (eq (rem (index v i) 2) 0)
        {then}
          !return : (index v i)
        {/then}
      {/flow: stmt}
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  ~result (neg 1)
{/fn: first_even}
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 3 7 4 9)
  ~result (fcall first_even (ref v))
{/fn: main}
```
*Exits `4`.* The function returns the instant it finds `4`; the trailing `-1` is the "not found" sentinel. Early `return` is also the standard way to break out of an *outer* loop (UBELoER has no loop labels — see limitations): refactor the nested loops into a function and `return`.

### Lookup returning `Option`

When a function may or may not find something, return `Option<T>` — `Some(value)` or `None` — and let the caller decide what a miss means. This is safer than a magic sentinel:

```sigil
{fn: find}
  {params}
    @v :: &Vec<i32> :
    @target :: i32 :
  {/params}
  @ret :: Option<usize> :
  @i :: usize : 0
  {flow: stmt}
    !kind : while
    !cond : (lt i (call v len))
    {body}
      {flow: stmt}
        !kind : if
        !cond : (eq (index v i) target)
        {then}
          !return : (fcall Some i)
        {/then}
      {/flow: stmt}
      !set i : (add i 1)
    {/body}
  {/flow: stmt}
  ~result None
{/fn: find}
{fn: main}
  @ret :: i32 :
  @v :: Vec<i32> : (mac vec 10 20 30 40)
  {flow: result}
    !kind : match
    !scrut : (fcall find (ref v) 30)
    {arm}
      !pat : Some(idx)
      ~body : (cast idx i32)
    {/arm}
    {arm}
      !pat : None
      ~body : (neg 1)
    {/arm}
  {/flow: result}
{/fn: main}
```
*Exits `2`.* The caller `match`es the result and handles both arms explicitly. For bounds-safe element access the same pattern applies with the built-in `v.get(i)`, which itself returns `Option<&T>`.

### Error propagation with `?`

When several fallible steps must all succeed, write each as a `Result<T, E>`-returning function and chain them with the `?` operator. `expr?` unwraps the `Ok` value on success and *immediately returns the `Err`* from the enclosing function on failure — so the happy path reads top-to-bottom with no nested `match`:

```sigil
{fn: parse_digit}
  {params}
    @c :: i32 :
  {/params}
  @ret :: Result<i32, i32> :
  {flow: stmt}
    !kind : if
    !cond : (ge c 48)
    {then}
      {flow: result}
        !kind : if
        !cond : (le c 57)
        {then}
          !return : (fcall Ok (sub c 48))
        {/then}
      {/flow: result}
    {/then}
  {/flow: stmt}
  ~result (fcall Err (sub 0 1))
{/fn: parse_digit}
{fn: add_two}
  {params}
    @a :: i32 :
    @b :: i32 :
  {/params}
  @ret :: Result<i32, i32> :
  @x (try (fcall parse_digit a))
  @y (try (fcall parse_digit b))
  ~result (fcall Ok (add x y))
{/fn: add_two}
{fn: main}
  @ret :: i32 :
  {flow: good}
    !kind : match
    !scrut : (fcall add_two 55 57)
    {arm}
      !pat : Ok(v)
      ~body : v
    {/arm}
    {arm}
      !pat : Err(e)
      ~body : e
    {/arm}
  {/flow: good}
  {flow: bad}
    !kind : match
    !scrut : (fcall add_two 55 99)
    {arm}
      !pat : Ok(v)
      ~body : v
    {/arm}
    {arm}
      !pat : Err(e)
      ~body : e
    {/arm}
  {/flow: bad}
  ~result (add (mul good 10) bad)
{/fn: main}
```
*Exits `159`.* `add_two(55, 57)` → both digits parse (`'7'` and `'9'`) → `Ok(16)`; `add_two(55, 99)` → the second `?` short-circuits with `Err(-1)`. Result: `16 * 10 + (-1) = 159`. The enclosing function's return type **must** be a matching `Result` (or `Option`) for `?` to be legal.

### Producing a value from a `loop`

A bare `loop { ... }` is UBELoER's only loop that can *yield a value*: `break V;` makes the whole `loop` expression evaluate to `V`. This is the idiom for "search until found" where the found value is the answer:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : 1
  {flow: r}
    !kind : loop
    {body}
      !set n : (mul n 2)
      {flow: result}
        !kind : if
        !cond : (gt n 100)
        {then}
          !break : n
        {/then}
      {/flow: result}
    {/body}
  {/flow: r}
  ~result r
{/fn: main}
```
*Exits `128`.* (`n` doubles: 2, 4, …, 128 — the first over 100.) Note: only `loop` carries a break value; in `while` and `for`, use a plain `break;` and write the result into a `mut` variable declared before the loop.

### Printing a computed value (bind first)

Because a `{}` hole cannot hold an arithmetic expression built from variables (see limitations), the reliable idiom is **compute into a typed `let`, then print the binding**:

```sigil
{fn: main}
  @ret :: i32 :
  @a :: i32 : 6
  @b :: i32 : 7
  @product :: i32 : (mul a b)
  !do : (mac println "{}" product)
  ~result 0
{/fn: main}
```
*Prints `42`; exits `0`.* Always give the binding an explicit type annotation when you intend to print it.

### Printing a negative number

`{}` renders integers as unsigned, so a negative value prints as a huge number. The idiom is to print the sign yourself and then the magnitude:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i32 : (neg 42)
  {flow: stmt}
    !kind : if
    !cond : (lt n 0)
    {then}
      !do : (mac print "-")
      @pos :: i32 : (sub 0 n)
      !do : (mac println "{}" pos)
    {/then}
    {else}
      !do : (mac println "{}" n)
    {/else}
  {/flow: stmt}
  ~result 0
{/fn: main}
```
*Prints `-42`; exits `0`.* Test the sign, emit a literal `"-"` with `print!`, then print the negated (now positive) magnitude.

---

## Current limitations

UBELoER is a Rust-*like* subset, not Rust. Everything in the earlier chapters compiles and runs, but the boundaries below are the things a newcomer trips on. Each is demonstrated with a real program and its actual result. **Rule of thumb: if a construct is not shown working somewhere in this manual, test it before you depend on it.**

### Exit codes are 8-bit

`main`'s `i32` return becomes the process exit code, which is a single byte reported **modulo 256**. Large and negative returns wrap:

```sigil
{fn: main}
  @ret :: i32 :
  ~result 300
{/fn: main}
```
*Exits `44`.* (`300 mod 256 = 44`.)

```sigil
{fn: main}
  @ret :: i32 :
  ~result (neg 4)
{/fn: main}
```
*Exits `252`.* (`256 - 4 = 252`.)

To observe any value outside `0–255`, **print it** with `println!` instead of returning it.

### Printing and formatting

**This section previously described a minimal integer-only engine. Re-measured 2026-07-25: that
description is obsolete — the formatting engine is now broadly capable.** The claims removed here
were "integers only; one hole only", "a non-integer in the hole does not print", and "two or more
holes silently emit nothing". All three are false on the current compiler; every form below was
compiled and run.

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i64 : 42
  @s :: &str : "text"
  @f :: f64 : 3.25
  @b :: bool : true
  @c :: char : 'Z'
  !do : (mac println "multi={} {} {}" n n n)
  !do : (mac println "mixed={} {} {} {}" n s f b)
  !do : (mac println "hex={:x} pad={:05} prec={:.2}" 255 42 f)
  ~result 0
{/fn: main}
```

```console
multi=42 42 42
mixed=42 text 3.25 true
hex=ff pad=00042 prec=3.25
```

What works: **multiple holes**, and holes filled by integers (signed and unsigned, including
top-bit-set values), `&str` and `String`, `f64` (shortest-round-trip, via a Dragon4 renderer),
`bool`, `char`, computed expressions, and struct fields. Format specs cover radix
(`{:x}` `{:X}` `{:b}` `{:o}`), width and zero-pad (`{:N}` `{:0N}`), precision (`{:.N}` for floats
and strings), their combinations (`{:08.2}`, `{:0Nx}`), and `{:?}` debug for scalars and for
nested structs. `eprintln!`/`eprint!` write to real stderr.

Genuinely remaining: fill/align (`{:<}` `{:>}` `{:^}`), explicit sign (`{:+}`), scientific
`{:e}`, non-ASCII (multi-byte UTF-8) `char`, and `{:?}` over container-valued struct fields.

### Language semantics

**Re-measured 2026-07-25. Three claims previously in this section were false and have been removed:**
"`mut` is not enforced", "no borrow or ownership checking", and "no loop labels". Each is contradicted
by a compiled-and-run test below.

**`mut` IS enforced.** Taking `&mut` of a binding not declared `mut` is rejected with
`error[E0596]` (exit 73); assigning through a shared `&` is rejected with `error[E0594]` (exit 73).
Ordinary `let mut` mutation works normally.

**Mutable aliasing IS checked.** Creating a second `&mut` to the same value while the first is live is
rejected with `error[E0499]: cannot borrow as mutable more than once` (exit 82). Note this is an
aliasing check, not full ownership tracking: passing "by value" still copies the bits, and using a
value after a "move" still compiles — there is no move-checker.

**Loop labels work in BOTH syntaxes** (sigil support implemented 2026-07-26). Rust-like:
`'outer: for … { … break 'outer; … continue 'outer; … }`. Sigil: a `!label : name` head on the loop,
with `!continue name` / `!break name` to target it. The two produce the identical AST — the label
string carries no apostrophe in either surface.

⚠ *Historical note, because it says something about how this manual is checked:* until 2026-07-26 a
sigil loop could not be labelled at all. The `!label :` head shown below was documented but never
implemented, and this section previously recorded labels as "now SUPPORTED (re-measured 2026-07-25)"
— **that re-measurement used the Rust-like form and certified a construct the sigil surface could not
express.** A passing manual check can confirm a feature in one syntax and miss its absence in the
other; only a per-syntax check catches that. Both forms are now pinned in the corpus
(`looplabel_sigil.ub`, oracle 31).

A labelled sigil loop:

```sigil
{fn: main}
  @ret :: i32 :
  @n :: i64 : 0
  {flow: stmt}
    !kind : for
    !label : outer
    !pat : i
    !iter : (range 0 5)
    {body}
      !do : (mac println "{}" i)
    {/body}
  {/flow: stmt}
  ~result 0
{/fn: main}
```

**`break V` carries a value only out of a `loop`.** Verified: `let v = loop { … break i * 10; }` gives
`40`. In `while` and `for`, `break value` does not propagate the value out as the loop's result.

**What genuinely remains unchecked:** there is no move/ownership checker (see above), and see the
*safety story* note — an `int as &T` cast is currently legal with no `unsafe` marker, so `&T` does not
carry a non-null guarantee.

### Traits and generics

**`-> impl Trait` return position WORKS** (re-measured 2026-07-25). An earlier edition said the
value was lost and method calls returned 0; that is no longer true — a `fn make() -> impl Area`
returning `Sq { s: 5 }` gives `x.area() == 25`.

```sigil
{trait: Area}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
  {/fn: area}
{/trait: Area}
{struct: Rect}
  @w :: i32 :
  @h :: i32 :
{/struct: Rect}
{impl: Area for Rect}
  {fn: area}
    {params}
      @self :: refself :
    {/params}
    @ret :: i32 :
    ~result (mul (field self w) (field self h))
  {/fn: area}
{/impl: Area}
{fn: make}
  @ret :: impl Area :
  ~result (new Rect w 3 h 4)
{/fn: make}
{fn: main}
  @ret :: i32 :
  @r (fcall make)
  ~result (call r area)
{/fn: main}
```
*Exits `0`* (should be `12`). Return a concrete type (`-> Rect`) or `-> Box<dyn Area>` instead.

**Bounded generic dispatch over data-carrying structs works.** A generic `fn describe<T: Area>(x: T) -> i32 { x.area() }` called on a struct with fields dispatches to the concrete method correctly (the traits-and-generics chapter shows this exiting `12`). Type-erased generics that don't call trait methods — `fn id<T>(x: T) -> T`, multiple type parameters, `where` clauses — also work for any type.

### Strings and literals

**`String + &String` concatenation WORKS** (re-measured 2026-07-25). An earlier edition said the
`a + &b` form crashed at runtime; it does not — `String::from("ab") + &String::from("cd")` yields
`"abcd"` with `len() == 4`. `.push_str` remains the clearest style for building up a string in a
loop, but `+` is no longer a hazard.

```sigil
{fn: main}
  @ret :: i32 :
  @a :: String : (fcall String::from "foo")
  @b :: String : (fcall String::from "bar")
  @c :: String : (add a (ref b))
  ~result (cast (call c len) i32)
{/fn: main}
```
*Crashes (killed by SIGSEGV, shell reports exit `139`).* Build strings with `String::new()` plus repeated `.push_str(...)` instead.

**19-digit integer literals are exact** (re-measured 2026-07-25). An earlier edition said literals
of 19–20 digits silently dropped trailing digits; `1234567890123456789` now prints back exactly.
(128-bit literals are separately supported — see the integer sections.)

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i64 : 123456789012345678
  !do : (mac println "{}" (cast (rem x 1000) i32))
  ~result 0
{/fn: main}
```
*Prints `678`* (correct — the true last three digits).

```sigil
{fn: main}
  @ret :: i32 :
  @x :: i64 : 1234567890123456789
  !do : (mac println "{}" (cast (rem x 1000) i32))
  ~result 0
{/fn: main}
```
*Prints `678`* — but the true value ends in `789`. The 19th digit was dropped. Keep integer literals to **18 digits or fewer** (values up to `999999999999999999` are safe); build larger constants arithmetically.

### Constructs that do not compile

These parse in Rust but are rejected by the UBELoER compiler. Avoid them:

| Construct | Example | Status |
|---|---|---|
| `vec![x; N]` repeat | `let v = vec![0; 5];` | does not compile |
| `let`-else | `let Some(x) = opt else { return; };` | does not compile |
| Slice / array patterns | `match a { [x, y, z] => … }` | does not compile |

Each of the three above was re-verified to fail compilation on 2026-07-25 (all reject with a parse error). **A fourth row, "Loop labels", was removed: it was false.** `'outer: for … { break 'outer; continue 'outer; }` compiles and runs correctly — see *Language semantics*. The claim had already been corrected in the prose while this table still carried it, which is why every instance of a claim is worth checking, not just the first one found. Use the alternatives noted throughout this manual (build a `Vec` with a `push` loop instead of `vec![x; N]`; `match` on `.get(i)` instead of `let`-else; index elements individually instead of a slice pattern).

---

## Quick reference

### Reserved keywords

Every word below is reserved and **cannot be used as an identifier** (variable, function, or type name). Attempting `let match = 5;` fails to compile.

```
fn      let     mut     if      else    while   for     loop
break   continue return  struct  enum    trait   impl    mod
pub     use     crate   self    Self    super   async   await
move    ref     const   static  type    as      where   dyn
match   in      true    false   extern
```

Working, everyday keywords: `fn let mut if else while for loop break continue return struct enum trait impl match in as true false`, plus `pub`, `const`, `static`, `type` (type alias), `ref`, `dyn`, `where`, `self`/`Self`, `use`/`crate`. Reserved but with no working behavior today: `async await move super mod` — they occupy the namespace but should not be relied on.

```sigil
{const: LIMIT}
  @ :: i32 : 40
{/const: LIMIT}
{fn: main}
  @ret :: i32 :
  ~result (add LIMIT 2)
{/fn: main}
{type: Int}
  @alias :: i32 :
{/type: Int}
{fn: main}
  @ret :: i32 :
  @x :: Int : 42
  ~result x
{/fn: main}
```

### Operator cheat sheet

One line per operator. Precedence follows the usual rules (`*` `/` `%` bind tighter than `+` `-`; comparisons below arithmetic; `&&`/`||` below comparisons); use parentheses to be explicit.

| Operator | Meaning | Note |
|---|---|---|
| `+` `-` `*` `/` `%` | add, subtract, multiply, divide, remainder | integer `/` truncates toward zero; `%` takes the sign of the left operand |
| `==` `!=` `<` `<=` `>` `>=` | comparisons | each yields a `bool` |
| `&&` `\|\|` | logical AND / OR | short-circuit: right side skipped when result is already known |
| `!` | logical NOT (on `bool`) / bitwise complement (on integer) | `!true == false`; `!5 == -6` (there is no `~`) |
| `&` `\|` `^` | bitwise AND / OR / XOR | integer operands |
| `<<` `>>` | shift left / right | `>>` is arithmetic on signed types, logical on unsigned — annotate the type deliberately |
| `=` | assignment | target should be `let mut` |
| `+=` `-=` `*=` `/=` `%=` `<<=` `>>=` `&=` `\|=` `^=` | compound assignment | update a `mut` variable in place |
| `as` | numeric / `char` cast | widening preserves value; narrowing keeps the low bits |
| `-x` | numeric negation | |
| `*x` | dereference | read/write through a reference |
| `&x` `&mut x` | shared / mutable reference | |
| `x..y` `x..=y` | half-open / inclusive range | drives `for` loops and `match` arms |
| `a[i]` | index | 0-based, `usize` index |
| `a.field` `a.0` | field / tuple-element access | |
| `a.method(...)` | method call | dot syntax |
| `Type::item` | associated function / path / enum variant | e.g. `Vec::new()`, `Dir::North` |
| `expr?` | error propagation | unwrap `Ok`/`Some`, else early-return the failure |

### Type table

| Type | Category | Notes |
|---|---|---|
| `i8` `i16` `i32` `i64` `isize` | signed integers | `isize` is pointer-sized; `i32` is the natural `main` return type |
| `u8` `u16` `u32` `u64` `usize` | unsigned integers | `usize` is the index / size type |
| `f64` | floating point | float→int truncates toward zero |
| `bool` | boolean | `true` / `false` |
| `char` | single character | a Unicode scalar; `c as i32` gives its code point |
| `&str` | borrowed string slice | e.g. a `"literal"` |
| `String` | owned, growable string | `String::from(...)`, `String::new()`, `.push_str(...)` |
| `[T; N]` | fixed-size array | `N` known at compile time; `.len()`, `a[i]` |
| `Vec<T>` | growable vector | `Vec::new()` / `vec![...]`, `.push`, `.len`, `v[i]`, `.get(i)` |
| `HashMap<K, V>` | hash map | `.insert(k, v)`, `.get(&k)` → `Option<&V>` |
| `HashSet<T>` | hash set | `.insert(v)`, `.contains(&v)` → `bool` |
| `Option<T>` | optional value | `Some(v)` / `None` |
| `Result<T, E>` | fallible value | `Ok(v)` / `Err(e)`; works with `?` |
| `(A, B, …)` | tuple | access by position: `t.0`, `t.1` |
| `&T` `&mut T` | references | pass-by-reference; read/write with `*` |
| `&dyn Trait` `Box<dyn Trait>` | trait objects | dynamic dispatch over data-carrying types |

### Gotchas checklist

A rapid-fire list of the things that most often surprise newcomers. Every item is demonstrated above.

- **Exit code is one byte.** Returns wrap mod 256 (`300` → `44`, `-4` → `252`). Print large or negative results instead of returning them.
- **`{}` handles many types and many holes.** Integers, `&str`/`String`, `f64`, `bool`, `char`, computed
  expressions and struct fields; plus `{:x}`/`{:b}`/`{:o}`, width/zero-pad, `{:.N}` precision and `{:?}`
  debug. (Re-measured 2026-07-25; an earlier edition said integers-only, one-hole-only.)
- **Integer expressions in `{}` print their value.** `println!("{}", a + b)` renders `7`. (Non-integer args — strings, floats, bool — still don't print; and binding to a named `let` first is the clearest style.)
- **Negatives print correctly.** `println!("{}", -42)` renders `-42` (re-measured 2026-07-25).
- **`format!` and `eprintln!` work.** `format!("fmt={}-{}", 7, "ok")` builds `"fmt=7-ok"`; `eprintln!`
  writes to real stderr (fd 2). (Re-measured 2026-07-25.)
- **Read references with `*`.** `for x in &v { sum += *x; }` — iterating a `&Vec` (or an array's `.iter()`) yields references.
- **Indices are `usize`.** Convert a signed index with `as usize`.
- **Loop labels work, Rust-like syntax ONLY.** `'outer: for … { break 'outer; / continue 'outer; }` compiles and runs. **A sigil loop cannot be labelled** — parity gap, verified 2026-07-26.
- **`break V` only escapes a `loop`.** In `while`/`for`, use a plain `break;` and a pre-declared `mut` result variable.
- **`String + &String` works** — yields `"abcd"`, `len() == 4`. `.push_str` is still clearest in a loop,
  but `+` is not a hazard (re-measured 2026-07-25).
- **19-digit literals are exact.** `1234567890123456789` prints back exactly (re-measured 2026-07-25).
- **`-> impl Trait` works** — `fn make() -> impl Area` returning `Sq{s:5}` gives `x.area() == 25`
  (re-measured 2026-07-25).
- **`mut` IS enforced** (re-measured 2026-07-25). Taking `&mut` of a non-`mut` binding is
  rejected (`error[E0596]`, exit 73), and assigning through a shared `&` is rejected
  (`error[E0594]`, exit 73), while ordinary `let mut` mutation works. An earlier edition of
  this manual called `mut` advisory; that is no longer true.
- **`[description]` blocks are LEXED; `//` comments are not.** A non-ASCII character inside a
  `[description]` block is a hard lex error (`unexpected character '—' at 10:89`), while the same
  character in a `//` comment is fine — most `.ub` headers in this tree carry an em-dash there.
  Keep description text ASCII: use `--` for em-dashes and straight quotes. The refusal is loud and
  the message names the character and position, so this costs one build, not a debugging session.
  (Measured 2026-07-26 while building the regime-3 mirror-diff probe.)
- **Keywords are reserved even where they look free.** You cannot name a variable `match`, `type`, `loop`, etc.
- **Unsupported syntax fails to compile:** `vec![x; N]`, `let`-else, and slice/array patterns
  `[a, b, c]`. **Loop labels are now SUPPORTED** (re-measured 2026-07-25): `'outer: for …`
  with `break 'outer` / `continue 'outer` compiles and runs correctly.
---

## Appendix — Sigil authoring rules (empirically verified 2026-09-25)

These rules were established during the 2026-09-25 rust→sigil *residue* re-conversion
(env/fs/sample_compiler, the stage-1 driver included) and the CP47–CP51 thread probes.
Each was machine-confirmed against the .py-mirror parser and (where behavioral) canon/stage2.
They sit "below" the main manual's narrative: read them before hand-authoring or converting
a `{fn:}`-form file.

### Structure and flow

1. **`{flow: stmt}` contents are `!`-op lines only.** A bare `~result` (or any expression
   line) inside `{flow: stmt}`/`{body}` is a parse error ("expected `Bang`, found `Tilde`").
   Value-yielding control flow lives in `{flow: result}` / `{flow: DEST}` blocks; inside
   `{then}`/`{else}` use `!return : x` / `!set` / `!do` — or flip to the expression form
   `(if cond a b)` for ternary reads.
2. **Trailing expression = `~result x` at fn level**, outside any `{flow: …}` block, last
   thing before `{/fn: name}`. Unit-returning fns (`@ret :: () :`) may end on a `{flow: stmt}`.
3. **`@x :: ty :` with EMPTY init is a value-position trap.** A bare-declared local followed
   by a `~result` line mis-parses ("expected expression, found `Tilde`"); the parser treats
   the next *expression* as the init. Either initialize inline (`@x :: ty : 0`) or put a
   `{flow: stmt}` block after bare decls. (This is why `@ret :: i32 :` mid-body "worked" in
   some old files only when a `{flow:}` block followed immediately.)
4. **Match arms**: `{arm} !pat : Pat(args) ~body : expr {/arm}` for value arms;
   `{arm} !pat : _ {body} …stmt lines… {/body} {/arm}` (with a `{body}` wrapper) when the arm
   needs multiple statements. Nested enum patterns (`Ty::UInt(UIntTy::U32)`) are supported.
5. **Loops**: `{flow: stmt} !kind : loop {body} … !break / !continue … {/body} {/flow: stmt}`;
   `!kind : while !cond : (…)`; labelled loops exist (`!label : outer`).

### Values, widths, and the i32-literal default

6. **Bare integer literals are `i32`.** `(shl 1 w)` shifts in 32 bits (1<<32 == 0 silently) —
   the "literals default narrow" rule. For width-sensitive masks write explicit literals
   (e.g. `4294967295`) or annotate the decl (`@w :: i64 : …`); prefer match-arm literal
   tables over computed shifts when constants are few.
7. **Narrow unsigned `!x` is masked at emission** (fixed 2026-09-25, CP50 locks it).
   The old `x ^ 0xFF…Fu32` workaround is no longer needed — and the emission goes
   Load+reg-AND, since `AND_IMM` cannot carry 0xFFFFFFFF (x86 imm32 sign-extends).
8. **`wrapping_*` masks only KNOWN-narrow widths now.** Unknown-width receivers (e.g.
   intrinsic returns) skip the mask instead of being silently 32-bit-truncated
   (2026-09-25 policy fix, CP47 rc=93 root cause).
9. **Don't `(ref x)` an operand that is already `&T`.** Match binders on `!scrut : op`
   give you the reference-binding for free; adding `(ref …)` double-wraps.

### Interop and emission idioms

10. **Calls**: free fns `(fcall name a b)`; qualified paths fine — `(fcall ptr::read x)`,
    `(fcall Lexer::new src)`; methods `(call obj method args)`; macros `(mac eprintln "fmt {}" a)`.
11. **Deref store**: `!set (deref (cast addr &mut u8)) : val`; slice byte read `(index bytes i)`.
12. **Statics/consts/externs**: `{const: N} @ :: ty : v {/const: N}`;
    `{static mut: N} @ :: ty : v {/static: N}` (+`!set N : v`);
    `{extern: fn f} {params}…{/params} @ret :: ty : {/extern: f}`; `{extern: static N} @ :: ty : {/extern: N}`.
13. **Injected prelude strings stay RUST-surface by design** (payload for the user-facing
    parser), and are single-line with no quotes/backslashes/marker inside. The marker
    text NEVER appears in bundle sources — comment it in `[cc]` spelling (fs.ub discipline;
    a literal marker in tree once made the injector fire on the self-compile and broke
    fixpoint — 2026-09-25).
14. **Bounds-check reality differs between producers.** An unguarded slice index may read
    reliably under the stage-0-built canon and panic ("index out of bounds") under the
    canon-built stage2. Guard inline: `(if (lt i n) (index xs i) default)`.

### House toolchain

- After editing an `.ub`: `bash tools/parse_shape_check.sh <file>` (parses + named-item
  DROP/DUPE audit vs the sigil journal). Green tree sweep: bad=0.
- Full arbiter: `CRUX_BOOTSTRAP_PY=1 bash tools/crux.sh deep` (canon-from-python rebuild,
  1558-corpus parity, fixpoint s3≡s4≡s5) and
  `bash docs/probe_battery/run_battery.sh <canon> <stage2>`.
- The sigil-guard opencode plugin (`.sigil-journal/`, grace/leash/revert, tools
  `sigil_status`/`sigil_revert`) gates every edit/write to protected `.ub` files.
