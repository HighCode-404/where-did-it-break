import pytest

from app import checker, tutor
from app.vision import compare, parse_transcript

Q = "x^2 - 5x + 6 = 0"


@pytest.mark.parametrize("question,lines,status,index,mistake", [
    (Q, ["(x-2)(x-3) = 0", "x = 2 or x = 3"], "solved", None, ""),
    (Q, ["x^2 - 2x - 3x + 6 = 0", "(x-2)(x-3) = 0"], "on_track", None, ""),
    (Q, ["(x-2)(x-3) = 0", "x - 2 = 0", "x - 3 = 0", "x = 2", "x = 3"], "solved", None, ""),
    (Q, ["(x-2)(x-3) = 0", "x = -2 or x = -3"], "broken", 1, "sign_error"),
    (Q, ["(x+2)(x+3) = 0", "x = -2, -3"], "broken", 0, "sign_error"),
    (Q, ["(x-1)(x-6) = 0"], "broken", 0, "wrong_factorisation"),
    ("x^2 = 5x", ["x = 5"], "broken", 0, "divided_by_variable"),
    ("x^2 = 49", ["x = 7"], "broken", 0, "missed_negative_root"),
    (Q, ["x = 2"], "broken", 0, "lost_a_root"),
    ("(x-3)^2 = 16", ["x - 3 = 4", "x = 7"], "broken", 0, "missed_negative_root"),
    ("(x-2)(x-3) = 2", ["x - 2 = 2 or x - 3 = 2"], "broken", 0, "zero_product_misused"),
    (Q, ["a = 1, b = -5, c = 6", "D = 25 - 24 = 1", "x = (5 ± √1)/2", "x = 3 or x = 2"], "solved", None, ""),
    (Q, ["a = 1, b = -5, c = 6", "D = 25 + 24 = 49"], "broken", 1, "quadratic_formula_slip"),
    (r"x^{2} - 5x + 6 = 0", [r"x = \frac{5 \pm \sqrt{1}}{2}"], "solved", None, ""),
    (Q, ["hello there"], "unreadable", None, ""),
])
def test_checker(question, lines, status, index, mistake):
    _, report = checker.check(question, lines)
    assert (report.status, report.broken_index) == (status, index)
    if mistake:
        assert report.mistake == mistake


@pytest.mark.parametrize("bad", ["__import__('os')", "x.__class__", "9^9^9", "x^999999"])
def test_unsafe_input_rejected(bad):
    with pytest.raises(checker.Unreadable):
        checker.to_expr(bad)


@pytest.mark.parametrize("lang", ["en", "hinglish"])
def test_ladder_never_states_the_answer(lang):
    q, report = checker.check(Q, ["(x-2)(x-3) = 0", "x = -2 or x = -3"])
    for level in range(1, 6):
        text = tutor.hint(q, report, level, lang, use_model=False)["message"]
        assert "x = 2" not in text and "x = 3" not in text


def test_model_output_guard():
    assert tutor.leaks_answer("So x = 2.", "x^2")
    assert tutor.leaks_answer("Try 3 instead", "(x+2)")
    assert not tutor.leaks_answer("What happens to the sign?", "x")


def test_transcript():
    out = parse_transcript("```\nQ: x^2 = 4\nx = 2\n```")
    assert out == {"question": "x^2 = 4", "lines": ["x = 2"]}

    assert parse_transcript("\\( x^2 = 4 \\)\nx = 2")["question"] == "x^2 = 4"


@pytest.mark.parametrize("question,lines,status", [
    ("x^2 - 2x - 1 = 0", ["x = 2.414 or x = -0.414"], "solved"),
    ("x^2 + x + 1 = 0", ["D = 1 - 4 = -3", "No real roots"], "solved"),
    (Q, ["No real roots"], "broken"),
    (Q, ["x2 - 5x + 6 = 0"], "on_track"),
    (Q, ["X = 2 or X = 3"], "solved"),
    (Q, ["x₁ = 2, x₂ = 3"], "solved"),
    (Q, ["Roots are 2 and 3"], "solved"),
    (Q, ["1) (x-2)(x-3) = 0", "2) x = 2 or x = 3"], "solved"),
    ("Solve for x: x² − 5x + 6 = 0", ["x = 2 OR x = 3"], "solved"),
])
def test_messy_student_writing(question, lines, status):
    assert checker.check(question, lines)[1].status == status


def test_lost_or_between_equations():
    assert checker.check(Q, ["x - 2 = 0 x - 3 = 0", "x = 2 or x = 3"])[1].status == "solved"


def test_factors_without_equals_zero():
    assert checker.check(Q, ["(x-2)(x-3)", "x = 2, 3"])[1].status == "solved"
    assert checker.check(Q, ["(x-1)(x-6)"])[1].status == "broken"


def test_two_readings_flag_doubts():
    a = {"question": "x^2 = 7x", "lines": ["x = 7", "x = T"]}
    b = {"question": "x^{2} = 7x", "lines": ["x = 1"]}
    out = compare(a, b)
    assert out["unsure"] and not out["question_unsure"]
    bad = {"question": "u' = F", "lines": ["x = T"]}
    assert compare(bad, bad)["question_unsure"]
