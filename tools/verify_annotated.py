#!/usr/bin/env python3
"""Experimental verifier for a deliberately small, pure UBELoER i64 subset.

Specifications are mathematical integer predicates in // @... comments.
Unsupported syntax is rejected. This tool does not verify the native compiler.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

try:
    import z3
except ImportError:
    sys.exit("Install the Python z3-solver package to run this verifier.")

MIN, MAX = -(1 << 63), (1 << 63) - 1
TOKEN = re.compile(r"//[^\n]*|[A-Za-z_][A-Za-z_0-9]*|[0-9]+|->|==|!=|<=|>=|&&|\|\||[{}():;,=+*<>!\-]")
ANNOT = re.compile(r"//\s*@(requires|ensures|invariant|decreases|assert)\s+(.+)")
PREC = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, "<=": 4,
        ">": 4, ">=": 4, "+": 5, "-": 5, "*": 6}


class Unsupported(ValueError):
    pass


def lex(source):
    tokens = []
    pos = 0
    while pos < len(source):
        if source[pos].isspace():
            pos += 1
            continue
        match = TOKEN.match(source, pos)
        if not match:
            raise Unsupported(f"unsupported token near {source[pos:pos+24]!r}")
        token = match.group()
        if token.startswith("//"):
            ann = ANNOT.fullmatch(token)
            if ann:
                tokens.append(("@", ann.group(1), ann.group(2)))
            elif re.match(r"//\s*@", token):
                raise Unsupported(f"unknown or malformed annotation {token!r}")
        else:
            tokens.append(token)
        pos = match.end()
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, want=None):
        value = self.peek()
        if value is None or (want is not None and value != want):
            raise Unsupported(f"expected {want!r}, got {value!r}")
        self.i += 1
        return value

    def name(self):
        t = self.take()
        if not isinstance(t, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", t):
            raise Unsupported(f"invalid name {t!r}")
        return t

    def annotations(self, allowed):
        out = []
        while isinstance(self.peek(), tuple):
            _, kind, expr = self.take()
            if kind not in allowed:
                raise Unsupported(f"unexpected @{kind}")
            p = Parser(lex(expr))
            tree = p.expr()
            if p.peek() is not None:
                raise Unsupported("trailing annotation tokens")
            out.append((kind, tree))
        return out

    def expr(self, minimum=1):
        t = self.take()
        if t == "(":
            left = self.expr()
            self.take(")")
        elif t in ("!", "-"):
            left = ("unary", t, self.expr(7))
        elif isinstance(t, str) and t.isdigit():
            n = int(t)
            if n > 2147483647:
                raise Unsupported("integer literals must fit positive i32")
            left = ("num", n)
        elif t in ("true", "false"):
            left = ("bool", t == "true")
        elif isinstance(t, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", t):
            left = ("var", t)
        else:
            raise Unsupported(f"invalid expression {t!r}")
        while isinstance(self.peek(), str) and PREC.get(self.peek(), 0) >= minimum:
            op = self.take()
            right = self.expr(PREC[op]+1)
            left = ("bin", op, left, right)
        return left

    def block(self, in_loop=False, nested=False):
        self.take("{")
        statements = []
        while self.peek() != "}":
            anns = self.annotations({"invariant", "decreases", "assert"})
            for kind, tree in anns:
                if kind == "assert":
                    statements.append(("assert", tree))
            loop_anns = [(k, t) for k, t in anns if k != "assert"]
            t = self.peek()
            if loop_anns and t != "while":
                raise Unsupported("loop annotations must immediately precede while")
            if t == "let":
                if nested:
                    raise Unsupported("nested declarations are unsupported")
                self.take()
                mutable = self.peek() == "mut"
                if mutable:
                    self.take()
                name = self.name()
                self.take(":"); self.take("i64"); self.take("=")
                value = self.expr(); self.take(";")
                statements.append(("let", name, mutable, value))
            elif t == "return":
                if in_loop:
                    raise Unsupported("return inside a loop is unsupported")
                self.take(); value = self.expr(); self.take(";")
                statements.append(("return", value))
            elif t == "if":
                self.take(); cond = self.expr()
                yes = self.block(in_loop, True)
                no = []
                if self.peek() == "else":
                    self.take(); no = self.block(in_loop, True)
                statements.append(("if", cond, yes, no))
            elif t == "while":
                if in_loop:
                    raise Unsupported("nested loops are unsupported")
                self.take(); cond = self.expr()
                inv = [v for k, v in loop_anns if k == "invariant"]
                dec = [v for k, v in loop_anns if k == "decreases"]
                if not inv or len(dec) != 1:
                    raise Unsupported("while needs invariants and one decreases")
                statements.append(("while", cond, inv, dec[0], self.block(True, True)))
            else:
                name = self.name()
                self.take("="); value = self.expr(); self.take(";")
                statements.append(("assign", name, value))
        self.take("}")
        return statements

    def program(self):
        annotations = self.annotations({"requires", "ensures"})
        if not any(k == "ensures" for k, _ in annotations):
            raise Unsupported("at least one @ensures is required")
        if self.peek() == "pub":
            self.take()
        self.take("fn"); name = self.name(); self.take("(")
        params = []
        if self.peek() != ")":
            while True:
                p = self.name(); self.take(":"); self.take("i64")
                if p in params or p == "result":
                    raise Unsupported("duplicate or reserved parameter")
                params.append(p)
                if self.peek() != ",":
                    break
                self.take(",")
        self.take(")"); self.take("->"); self.take("i64")
        body = self.block()
        if self.peek() is not None:
            raise Unsupported("only one function is supported")
        return name, params, annotations, body


def bounds(v, lo=MIN, hi=MAX):
    return z3.And(v >= lo, v <= hi)


def boolean(v):
    if not z3.is_bool(v):
        raise Unsupported("expected a boolean")
    return v


def integer(v):
    if not z3.is_int(v):
        raise Unsupported("expected an integer")
    return v


@dataclass
class State:
    env: dict
    mutable: set
    path: object


class Verifier:
    def __init__(self, timeout):
        self.timeout = timeout
        self.obligations = 0
        self.failures = []
        self.fresh = 0

    def check(self, path, goal, label):
        self.obligations += 1
        solver = z3.Solver()
        solver.set(timeout=self.timeout)
        solver.add(path, z3.Not(boolean(goal)))
        result = solver.check()
        if result != z3.unsat:
            detail = str(solver.model()) if result == z3.sat else solver.reason_unknown()
            self.failures.append(f"{label}: {result} {detail}")

    def eval(self, tree, env, path, spec=False):
        kind = tree[0]
        if kind == "num":
            return z3.IntVal(tree[1])
        if kind == "bool":
            return z3.BoolVal(tree[1])
        if kind == "var":
            if tree[1] not in env:
                raise Unsupported(f"unknown variable {tree[1]}")
            return env[tree[1]]
        if kind == "unary":
            v = self.eval(tree[2], env, path, spec)
            if tree[1] == "!":
                return z3.Not(boolean(v))
            out = -integer(v)
            if not spec:
                self.check(path, bounds(out), "negation overflow")
            return out
        _, op, a, b = tree
        x = self.eval(a, env, path, spec)
        rhs_path = path
        if op == "&&":
            rhs_path = z3.And(path, boolean(x))
        elif op == "||":
            rhs_path = z3.And(path, z3.Not(boolean(x)))
        y = self.eval(b, env, rhs_path, spec)
        if op == "&&": return z3.And(boolean(x), boolean(y))
        if op == "||": return z3.Or(boolean(x), boolean(y))
        if op in ("==", "!="):
            if x.sort() != y.sort():
                raise Unsupported("comparison type mismatch")
            return x == y if op == "==" else x != y
        x, y = integer(x), integer(y)
        if op == "<": return x < y
        if op == "<=": return x <= y
        if op == ">": return x > y
        if op == ">=": return x >= y
        out = {"+": lambda: x+y, "-": lambda: x-y, "*": lambda: x*y}[op]()
        if not spec:
            self.check(path, bounds(out), f"{op} overflow")
            if not self.has_var(a) and not self.has_var(b):
                self.check(path, bounds(out, -(1 << 31), (1 << 31)-1), "literal arithmetic overflow")
        return out

    def has_var(self, tree):
        if tree[0] == "var": return True
        if tree[0] == "unary": return self.has_var(tree[2])
        if tree[0] == "bin": return self.has_var(tree[2]) or self.has_var(tree[3])
        return False

    def writes(self, body):
        names = set()
        for s in body:
            if s[0] == "assign": names.add(s[1])
            if s[0] == "if": names |= self.writes(s[2]) | self.writes(s[3])
            if s[0] == "let":
                raise Unsupported("declarations inside loop branches are unsupported")
        return names

    def block(self, body, states, ensures, loop_body=False):
        for stmt in body:
            next_states = []
            for st in states:
                env, mut, path = st.env, st.mutable, st.path
                kind = stmt[0]
                if kind == "let":
                    _, name, mutable, expr = stmt
                    if name in env or name == "result":
                        raise Unsupported("shadowing is unsupported")
                    new = dict(env); new[name] = integer(self.eval(expr, env, path))
                    next_states.append(State(new, mut | ({name} if mutable else set()), path))
                elif kind == "assign":
                    _, name, expr = stmt
                    if name not in mut: raise Unsupported(f"assignment to immutable {name}")
                    new = dict(env); new[name] = integer(self.eval(expr, env, path))
                    next_states.append(State(new, mut, path))
                elif kind == "assert":
                    self.check(path, self.eval(stmt[1], env, path, True), "assert")
                    next_states.append(st)
                elif kind == "return":
                    result = integer(self.eval(stmt[1], env, path))
                    post = {"result": result}
                    # Parameters in postconditions refer to their original values.
                    post.update(self.inputs)
                    for expr in ensures:
                        self.check(path, self.eval(expr, post, path, True), "postcondition")
                elif kind == "if":
                    cond = boolean(self.eval(stmt[1], env, path))
                    next_states += self.block(stmt[2], [State(dict(env), set(mut), z3.And(path, cond))],
                                              ensures, loop_body)
                    next_states += self.block(stmt[3], [State(dict(env), set(mut), z3.And(path, z3.Not(cond)))],
                                              ensures, loop_body)
                elif kind == "while":
                    _, cond, invs, dec, loop = stmt
                    for inv in invs:
                        self.check(path, self.eval(inv, env, path, True), "invariant entry")
                    head = dict(env)
                    for name in self.writes(loop):
                        if name not in mut: raise Unsupported(f"loop assigns immutable {name}")
                        self.fresh += 1
                        head[name] = z3.FreshInt(name)
                    head_path = z3.And(path, *(bounds(v) for v in head.values()),
                        *(boolean(self.eval(i, head, path, True)) for i in invs))
                    guard = boolean(self.eval(cond, head, head_path))
                    active = z3.And(head_path, guard)
                    measure = integer(self.eval(dec, head, active, True))
                    self.check(active, measure >= 0, "decreases lower bound")
                    ends = self.block(loop, [State(head, mut, active)], ensures, True)
                    for end in ends:
                        for inv in invs:
                            self.check(end.path, self.eval(inv, end.env, end.path, True), "invariant preservation")
                        after = integer(self.eval(dec, end.env, end.path, True))
                        self.check(end.path, after < measure, "decreases progress")
                    next_states.append(State(head, mut, z3.And(head_path, z3.Not(guard))))
            states = next_states
        return states

    def verify(self, program):
        _, params, annotations, body = program
        self.inputs = {p: z3.Int(p) for p in params}
        path = z3.And(*(bounds(v) for v in self.inputs.values()))
        for kind, expr in annotations:
            if kind == "requires":
                path = z3.And(path, boolean(self.eval(expr, self.inputs, path, True)))
        solver = z3.Solver(); solver.set(timeout=self.timeout); solver.add(path)
        if solver.check() != z3.sat:
            raise Unsupported("preconditions are unsatisfiable or inconclusive")
        ensures = [e for k, e in annotations if k == "ensures"]
        remaining = self.block(body, [State(dict(self.inputs), set(), path)], ensures)
        for st in remaining:
            self.check(st.path, z3.BoolVal(False), "missing return")
        return not self.failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--timeout-ms", type=int, default=3000)
    args = parser.parse_args()
    if args.timeout_ms <= 0:
        parser.error("timeout must be positive")
    try:
        program = Parser(lex(args.source.read_text())).program()
        verifier = Verifier(args.timeout_ms)
        ok = verifier.verify(program)
    except (OSError, Unsupported) as error:
        print(f"UNSUPPORTED: {error}", file=sys.stderr)
        return 2
    for failure in verifier.failures:
        print(f"FAILED {failure}", file=sys.stderr)
    print(f"{'PROVED' if ok else 'UNPROVED'} {args.source.name}: {verifier.obligations} obligations")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
