"""Photo -> the question and the student's lines. The model only transcribes."""
import base64
import io
import re

from PIL import Image, ImageOps

from . import checker, config, llm, locate, preprocess

# Kept deliberately short: longer instructions made the 3B model skip lines.
PROMPT = """Read all the text in this image line by line, top to bottom. There are several lines; output every one of them. Keep any mistakes exactly as written."""


def load(data: bytes) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1280, 1280))
    return img


def encode(img: Image.Image) -> str:
    out = io.BytesIO()
    img.save(out, "JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode()


def parse_transcript(text: str) -> dict:
    lines = [re.sub(r"\\[()\[\]]", "", ln).strip().strip("`").strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in ("latex", "plaintext", "text", "\\[", "\\]")]
    question = ""
    for i, ln in enumerate(lines):
        if ln.upper().startswith("Q:"):
            question = ln[2:].strip()
            del lines[i]
            break
    if not question and lines:
        question = lines.pop(0)
    return {"question": question, "lines": lines}


def canonical(line: str) -> str:
    s = re.sub(r"\^\((\d+)\)", r"^\1", checker.normalise(line))  # x^{2} is x^2
    return re.sub(r"[\s*,]", "", s).lower()


def readable(line: str, var: str) -> bool:
    """Can the checker make sense of this line as maths?"""
    s = checker.normalise(line)
    if re.search(r"(?i)no\s+real|^\s*[abc]\s*=\s*-?\s*\d+", s):
        return True
    try:
        if s.startswith("D"):
            checker.to_expr(s.split("=")[-1])
        else:
            checker.solve_line(s, checker.sp.Symbol(var))
        return True
    except checker.Unreadable:
        return False


def compare(first: dict, second: dict) -> dict:
    """Keep the more readable of two readings and mark every line we are not sure of."""
    def score(reading):
        try:
            var = checker.parse_question(reading["question"]).var.name
        except Exception:
            return (False, 0, 0), "x"
        good = [readable(ln, var) for ln in reading["lines"]]
        return (True, -good.count(False), sum(good)), var  # fewest unreadable lines first

    (score_a, var_a), (score_b, var_b) = score(first), score(second)
    best, other, var, ok = ((second, first, var_b, score_b[0]) if score_b > score_a
                            else (first, second, var_a, score_a[0]))
    seen = "".join(canonical(ln) for ln in other["lines"])  # line breaks may differ
    unsure = [i for i, ln in enumerate(best["lines"])
              if canonical(ln) not in seen or not readable(ln, var)]
    question_unsure = not ok or canonical(best["question"]) != canonical(other["question"])
    return {**best, "unsure": unsure, "question_unsure": question_unsure}


def read_photo(data: bytes, use_cloud: bool = False) -> dict:
    """Read the original photo and a cleaned-up copy; disagreement means 'not sure'."""
    original = load(data)
    readings = []
    for img in (original, preprocess.clean(original)):
        if use_cloud and config.ANTHROPIC_API_KEY:
            text = llm.claude_vision(PROMPT, encode(img))
        else:
            text = llm.ollama_generate(config.VISION_MODEL, PROMPT, [encode(img)], timeout=180, temperature=0.0)
        readings.append(parse_transcript(text))
    result = compare(readings[1], readings[0])  # on a tie, trust the cleaned-up copy
    # Positions of the question line and every step, used to circle a line on the photo.
    result["boxes"] = locate.line_boxes(original, len(result["lines"]) + 1)
    return result
