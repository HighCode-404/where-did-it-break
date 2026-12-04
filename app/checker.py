"""Exact step checking with SymPy. No language model is involved here.

Idea: every correct line of a solution keeps the same set of roots as the
question. The first line that gains or loses a root is where it broke.
"""
import re
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr, standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


class Unreadable(ValueError):
    pass


def normalise(text: str) -> str:
    """Turn handwriting-OCR / LaTeX / unicode maths into plain ASCII."""
    s = text.strip().replace("$", "").translate(str.maketrans("", "", "₀₁₂₃₄"))  # x₁ -> x
    s = re.sub(r"^\(?\d{1,2}\)\s+|^\d{1,2}\.\s+", "", s)  # step numbers: "1) ", "(2) ", "3. "
    s = re.sub(r"(?i)^(solve|find)\b[^=:]*:", "", s)  # "Solve for x:"
    # A superscript read as a normal digit: "x2" means x^2 (a student writes 2x, not x2).
    s = re.sub(r"(?<![a-zA-Z])([a-zA-Z])([23])(?!\d)", r"\1^\2", s)
    s = re.sub(r"\\(left|right|,|;|!)", "", s)
    for _ in range(3):  # nested fractions
        s = re.sub(r"\\d?frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    for old, new in {
        "\\pm": "±", "+-": "±", "+/-": "±", "\\times": "*", "\\cdot": "*", "×": "*", "·": "*",
        "÷": "/", "−": "-", "–": "-", "²": "^2", "³": "^3", "{": "(", "}": ")",
        "[": "(", "]": ")", "\\Rightarrow": " ", "\\implies": " ", "\\therefore": " ",
        "⇒": " ", "∴": " ", "=>": " ", "->": " ", "→": " ", "\\text": " ", "\\quad": " ",
        "\\sqrt": "√", "\\Delta": "D", "Δ": "D",
    }.items():
        s = s.replace(old, new)
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*(\d+|[a-z])", r"sqrt(\1)", s)
    s = re.sub(r"(?i)^\s*(solve|find|step\s*\d+|so|then|now|hence|therefore)\b[\s:.)-]*", "", s)
    return s.strip(" .:;")


def to_expr(s: str):
    """Parse one expression. parse_expr uses eval, so the input is strictly whitelisted."""
    if len(s) > 120 or not re.fullmatch(r"[0-9a-zA-Z+\-*/^(). ]+", s):
        raise Unreadable(s)
    if re.search(r"[a-zA-Z)]\s*\.|\.\s*[a-zA-Z(]", s) or re.search(r"\^\s*\(?\s*\d{2,}|\^[^+\-=]*\^", s):
        raise Unreadable(s)
    # Only sqrt may be a word; "ac" means a*c. So no Python names can be reached.
    s = re.sub(r"[a-zA-Z]+", lambda m: m[0] if m[0] == "sqrt" else "*".join(m[0]), s)
    names = {c: sp.Symbol(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    try:
        return parse_expr(s, local_dict={**names, "sqrt": sp.sqrt}, transformations=TRANSFORMS)
    except Exception as exc:
        raise Unreadable(s) from exc


def expand_pm(s: str) -> list[str]:
    if "±" not in s:
        return [s]
    return [s.replace("±", "+"), s.replace("±", "-")]


def split_alternatives(line: str, var: str) -> list[str]:
    """'x = 2 or x = 3' and 'x = 2, 3' become separate equations."""
    # "x - 3 = 0  x - 4 = 0": the word "or" was dropped between two equations.
    line = re.sub(r"(=\s*-?\d+(?:\.\d+)?)\s+(?=[a-z]\s*[-+=])", r"\1 or ", line)
    parts = [p.strip() for p in re.split(r"(?i)\bor\b|\band\b|,|;", line) if p.strip()]
    return [as_equation(p, var) for p in parts]


def as_equation(part: str, var: str) -> str:
    if "=" in part:
        return part
    if var.lower() not in part.replace("sqrt", "").lower():
        return f"{var} = {part}"  # a bare value: "3" or "(5 ± 1)/4"
    if re.search(r"\)\s*\(", part):
        return f"{part} = 0"  # factors written without "= 0"
    raise Unreadable(part)


def solve_line(line: str, var: sp.Symbol) -> list:
    """All values of var that satisfy this line."""
    if var.name.islower():
        line = line.replace(var.name.upper(), var.name)  # handwriting: X and x look alike
    line = re.sub(r"(?i)^(the\s+)?(roots?|solutions?|answers?|zeroe?s)(\s+(are|is))?\s*:?\s*(?=[-\d(√s])",
                  f"{var.name} = ", line)
    roots = []
    for part in split_alternatives(line, var.name):
        for option in expand_pm(part):
            sides = option.split("=")
            if len(sides) < 2:
                raise Unreadable(option)
            exprs = [to_expr(x) for x in sides]
            eq = exprs[0] - exprs[-1]
            if eq.free_symbols != {var}:
                raise Unreadable(option)
            for r in sp.solve(eq, var):
                if not any(same(r, q) for q in roots):
                    roots.append(r)
    return roots


def same(a, b) -> bool:
    # A student's rounded decimal (2.414) is allowed to be a little off.
    rounded = any(sp.sympify(v).atoms(sp.Float) for v in (a, b))
    return abs(complex(sp.N(a)) - complex(sp.N(b))) < (5e-3 if rounded else 1e-6)


def covers(big: list, small: list) -> bool:
    return all(any(same(s, b) for b in big) for s in small)


@dataclass
class Question:
    text: str
    var: sp.Symbol
    expr: sp.Expr  # the equation written as expr = 0
    roots: list


def parse_question(text: str) -> Question:
    s = normalise(text)
    sides = s.split("=")
    if len(sides) != 2:
        raise Unreadable("The question should be one equation, like x^2 - 5x + 6 = 0")
    expr = to_expr(sides[0]) - to_expr(sides[1])
    if len(expr.free_symbols) != 1:
        raise Unreadable("The question should have exactly one unknown")
    var = next(iter(expr.free_symbols))
    num, _ = sp.fraction(sp.together(expr))
    if sp.Poly(num, var).degree() > 4:
        raise Unreadable("Only equations up to degree 4 are supported")
    return Question(s, var, expr, solve_line(s, var))


@dataclass
class Report:
    status: str  # "solved" | "on_track" | "broken" | "unreadable"
    lines: list = field(default_factory=list)  # {"text", "verdict": ok|broken|skipped|after}
    broken_index: int | None = None
    mistake: str = ""
    lost: list = field(default_factory=list)
    extra: list = field(default_factory=list)


def check_side_line(line: str, q: Question) -> bool | None:
    """Check helper lines: a=1, b=-5, c=6 and D = b^2 - 4ac = ... . None if not one."""
    poly = sp.Poly(sp.fraction(sp.together(q.expr))[0], q.var)
    if poly.degree() != 2 or q.var.name in "abcD":
        return None
    a, b, c = poly.all_coeffs()
    coeffs = dict(zip("abc", (a, b, c)))
    found = re.findall(r"\b([abc])\s*=\s*(-?\s*\d+)", line)
    if found:
        ratios = {sp.Rational(int(v.replace(" ", "")), 1) / coeffs[k] for k, v in found if coeffs[k] != 0}
        zeros_ok = all(int(v.replace(" ", "")) == 0 for k, v in found if coeffs[k] == 0)
        return len(ratios) <= 1 and zeros_ok
    match = re.match(r"^\s*D\s*=(.+)$", line)
    if match:
        values = [to_expr(x).subs({sp.Symbol(k): v for k, v in coeffs.items()}) for x in match[1].split("=")]
        return all(same(v, b**2 - 4 * a * c) for v in values)
    return None


def classify(q: Question, prev: str, line: str, lost: list, extra: list) -> str:
    """Name the likely misconception from what changed between two lines."""
    squared = re.search(r"\^\s*2", prev)
    if lost and not extra:
        if any(same(r, 0) for r in lost):
            return "divided_by_variable"
        if re.search(rf"\(?{q.var}[^=]*\)?\^2\s*=", prev) and "±" not in line:
            return "missed_negative_root"
        return "lost_a_root"
    if re.search(r"\)\s*\(", prev) and re.search(r"=\s*-?[1-9]", prev):
        return "zero_product_misused"
    found = extra + [r for r in q.roots if not covers(lost, [r])]
    if extra and covers([-r for r in q.roots], found):
        return "sign_error"
    if re.search(r"\)\s*\(", line) and not re.search(r"\)\s*\(", prev):
        return "wrong_factorisation"
    if "sqrt" in line or "sqrt" in prev:
        return "quadratic_formula_slip"
    if squared and re.search(r"\([^()]*[+-][^()]*\)\s*\^\s*2", prev):
        return "binomial_square"
    return "algebra_slip"


def check(question: str, lines: list[str]) -> tuple[Question, Report]:
    q = parse_question(question)
    report = Report("on_track", [{"text": t, "verdict": "skipped"} for t in lines])
    clean = [normalise(t) for t in lines]
    prev, last_roots, readable, i = q.text, None, 0, 0
    no_real = False

    while i < len(clean) and report.broken_index is None:
        if re.search(r"(?i)\bno\s+real\s+(roots?|solutions?)", clean[i]):
            real = [r for r in q.roots if r.is_real]
            report.lines[i]["verdict"] = "broken" if real else "ok"
            readable += 1
            if real:
                report.broken_index, report.mistake, report.lost = i, "quadratic_formula_slip", real
            else:
                prev, last_roots, no_real = clean[i], None, True
            i += 1
            continue
        try:
            side = check_side_line(clean[i], q)
            if side is not None:
                report.lines[i]["verdict"] = "ok" if side else "broken"
                readable += 1
                if not side:
                    report.broken_index, report.mistake = i, "quadratic_formula_slip"
                i += 1
                continue
            roots = solve_line(clean[i], q.var)
        except Unreadable:
            i += 1
            continue

        # "x - 2 = 0" then "x - 3 = 0" on separate lines is one step: merge them.
        group = [i]
        if covers(q.roots, roots) and not covers(roots, q.roots):
            for j in range(i + 1, len(clean)):
                if covers(roots, q.roots):  # all roots found, later lines are new steps
                    break
                try:
                    more = solve_line(clean[j], q.var)
                except Unreadable:
                    break
                if not covers(q.roots, more):
                    break
                roots += [r for r in more if not covers(roots, [r])]
                group.append(j)

        readable += 1
        lost = [r for r in q.roots if not covers(roots, [r])]
        extra = [r for r in roots if not covers(q.roots, [r])]
        ok = not lost and not extra
        for j in group:
            report.lines[j]["verdict"] = "ok" if ok else "broken"
        if not ok:
            report.broken_index = i
            for j in group[1:]:
                report.lines[j]["verdict"] = "after"
            report.mistake = classify(q, prev, clean[i], lost, extra)
            report.lost, report.extra = lost, extra
        else:
            prev, last_roots = clean[group[-1]], group
        i = group[-1] + 1

    if report.broken_index is not None:
        report.status = "broken"
        for entry in report.lines[report.broken_index + 1:]:
            entry["verdict"] = "after"
    elif not readable:
        report.status = "unreadable"
    elif no_real or (last_roots and is_final(clean, last_roots, q)):
        report.status = "solved"
    return q, report


def is_final(clean: list[str], group: list[int], q: Question) -> bool:
    """Solved means the last lines state values, e.g. x = 2 or x = 3."""
    value = rf"^\s*{q.var}\s*=\s*[^{q.var}=]+$"
    flags = re.IGNORECASE if q.var.name.islower() else 0
    return all(
        re.match(value, part, flags)
        for i in group
        for part in split_alternatives(re.sub(r"(?i)^[a-z ]*(are|is)\b", "", clean[i]), q.var.name)
    )
