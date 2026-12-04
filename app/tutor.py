"""Hint ladder. The level goes up each time the student is still stuck.

1 point at the line  2 let them test it  3 the concept  4 a similar worked example
5 hand over to a human teacher
"""
import random
import re

import sympy as sp

from . import config, llm, textbook
from .checker import Question, Report, covers

MAX_LEVEL = 5

LABELS = {
    "sign_error": "a sign flipped",
    "wrong_factorisation": "the factors do not multiply back",
    "zero_product_misused": "zero product rule used on a non-zero product",
    "divided_by_variable": "divided by the unknown",
    "missed_negative_root": "only the positive square root taken",
    "lost_a_root": "one solution went missing",
    "quadratic_formula_slip": "slip in the formula values",
    "binomial_square": "squared a bracket incorrectly",
    "algebra_slip": "the equation changed value",
}

QUESTIONS = {
    "sign_error": ("What happens to the sign of a number when it moves across the equals sign?",
                   "Jab number equals ke doosri taraf jaata hai, toh sign ka kya hota hai?"),
    "wrong_factorisation": ("If you multiply your brackets back out, do you get the line above?",
                            "Apne brackets ko wapas multiply karo. Kya upar wali line milti hai?"),
    "zero_product_misused": ("If two numbers multiply to something other than zero, must one of them equal it?",
                             "Agar do numbers ka product zero nahi hai, kya ek number uske barabar hona zaroori hai?"),
    "divided_by_variable": ("What did you divide by, and could it have been zero?",
                            "Tumne kis cheez se divide kiya? Kya woh zero ho sakti thi?"),
    "missed_negative_root": ("How many different numbers give that value when squared?",
                             "Kitne alag numbers ka square yeh value deta hai?"),
    "lost_a_root": ("How many answers can this type of equation have? How many do you have?",
                    "Is equation ke kitne answers ho sakte hain? Tumhare paas kitne hain?"),
    "quadratic_formula_slip": ("Can you write a, b and c again, keeping their signs?",
                               "a, b aur c ko sign ke saath dobara likhoge?"),
    "binomial_square": ("How many terms should a squared bracket give?",
                        "Bracket ka square karne par kitne terms aane chahiye?"),
    "algebra_slip": ("Compare this line with the one above, term by term. What changed?",
                     "Is line ko upar wali line se term by term compare karo. Kya badla?"),
}


def show(value) -> str:
    return str(sp.nsimplify(value) if value.is_Float else value).replace("sqrt", "√").replace("**", "^")


def similar_example(q: Question) -> str:
    """A worked example of the same type with different numbers, built by code, not by a model."""
    rng = random.Random(str(q.expr))
    choices = [n for n in range(-9, 10) if n != 0 and not covers(q.roots, [sp.Integer(n)])
               and not covers(q.roots, [sp.Integer(-n)])]
    r, s = rng.sample(choices, 2)
    x = q.var
    if covers(q.roots, [sp.S.Zero]):  # same shape as theirs: x^2 = kx
        k = abs(r)
        return "\n".join([f"{x}^2 = {k}{x}", f"{x}^2 - {k}{x} = 0", f"{x}({x} - {k}) = 0",
                          f"{x} = 0  or  {x} - {k} = 0", f"{x} = 0  or  {x} = {k}"])
    while r == -s:  # keep a middle term in the example
        r, s = rng.sample(choices, 2)
    total, product = -(r + s), r * s
    quad = sp.sstr(x**2 + total * x + product).replace("**", "^").replace("*", "")
    factor = lambda n: f"({x} {'-' if n > 0 else '+'} {abs(n)})"
    return "\n".join([
        f"{quad} = 0",
        f"Two numbers with sum {total} and product {product}: {-r} and {-s}",
        f"{factor(r)}{factor(s)} = 0",
        f"{factor(r)[1:-1]} = 0  or  {factor(s)[1:-1]} = 0",
        f"{x} = {r}  or  {x} = {s}",
    ])


def template(level: int, q: Question, report: Report, concept: dict, lang: str) -> str:
    hi = lang == "hinglish"
    n = report.broken_index + 1
    question = QUESTIONS[report.mistake][1 if hi else 0]
    kept = report.broken_index
    if level == 1:
        if hi:
            start = f"Line {kept} tak sahi hai. " if kept else ""
            return f"{start}Line {n} ko dhyan se dekho. {question}"
        start = f"Everything up to line {kept} holds. " if kept else ""
        return f"{start}Look closely at line {n}. {question}"
    if level == 2:
        if report.extra:  # let them see it fail with their own value
            v = show(report.extra[0])
            return (f"Khud test karo: line {n} se {q.var} = {v} aata hai. Ise original question mein daalo. Left aur right side barabar aate hain?"
                    if hi else
                    f"Test it yourself: line {n} allows {q.var} = {v}. Put that into the original question. Do both sides match?")
        return (f"Line {n} tak aate aate ek answer kho gaya. {question}"
                if hi else f"One possible answer disappeared at line {n}. {question}")
    if level == 3:
        return (f"Concept: {concept['note']}\nAb line {n} dobara likho." if hi
                else f"The idea you need: {concept['note']}\nNow rewrite line {n}.")
    if level == 4:
        head = "Ek milta-julta sawaal solve karke dikhata hoon:" if hi else "Here is a different question of the same kind, fully solved:"
        tail = f"Ab yahi steps apne sawaal par lagao, line {n} se." if hi else f"Now apply the same moves to yours, from line {n}."
        return f"{head}\n{similar_example(q)}\n{tail}"
    return ("Koi baat nahi, yeh mushkil hai. Maine tumhare teacher ke liye note bana diya hai, unhe dikhao." if hi
            else "That is fine, this one is tricky. I have written a note for your teacher so you can work through it together.")


def leaks_answer(text: str, allowed_source: str) -> bool:
    """Reject model text that writes equations or introduces numbers the student has not seen."""
    seen = set(re.findall(r"\d+", allowed_source))
    return "=" in text or any(n not in seen for n in re.findall(r"\d+", text))


def rephrase(draft: str, question: str, line: str, passage: str) -> str:
    """Let the small model make the draft warmer. Keep the draft if it misbehaves."""
    prompt = f"""You are a kind Class 10 maths teacher. Rewrite the HINT in simple English, at most 3 short sentences.
Do not solve anything. Do not add numbers or equations. End with a question.

Question: {question}
Student's wrong line: {line}
Textbook context: {passage[:500]}
HINT: {draft}

Rewritten hint:"""
    try:
        text = llm.ollama_generate(config.TEXT_MODEL, prompt, timeout=40)
    except Exception:
        return draft
    text = re.sub(r"(?i)^(rewritten )?hint:\s*", "", text).strip(' "')
    garbled = "\\" in text or not text.endswith("?")  # LaTeX leftovers or a cut-off reply
    if not text or garbled or len(text) > 400 or leaks_answer(text, f"{question} {line} {draft}") \
            or ("line " in draft and "line " not in text):
        return draft
    return text


def hint(q: Question, report: Report, level: int, lang: str = "en", use_model: bool = True) -> dict:
    level = max(1, min(level, MAX_LEVEL))
    concept = textbook.retrieve(report.mistake) if level in (1, 3) else {"note": textbook.NOTES[report.mistake], "passage": "", "source": ""}
    message = template(level, q, report, concept, lang)
    line = report.lines[report.broken_index]["text"]
    # Only the first English nudge is rephrased; the later levels must stay exact.
    if use_model and lang == "en" and level == 1:
        message = rephrase(message, q.text, line, concept["passage"])
    result = {"level": level, "message": message, "label": LABELS[report.mistake], "source": concept["source"]}
    if level == MAX_LEVEL:
        result["teacher_note"] = (
            f"Question: {q.text}\nStuck at line {report.broken_index + 1}: {line}\n"
            f"Likely misconception: {LABELS[report.mistake]}\nTried: nudge, self-test, concept, worked example."
        )
    return result


def praise(solved: bool, level: int, lang: str) -> str:
    if solved:
        if lang == "hinglish":
            return "Bilkul sahi! Tumne khud solve kiya." + (" Ek baar bolkar batao, galti kya thi." if level else "")
        return "Solved, and you did it yourself." + (" Before you move on, say out loud what the mistake was." if level else "")
    return ("Yahan tak sahi hai. Agli line likho." if lang == "hinglish"
            else "Every line so far is correct. Write your next line.")
