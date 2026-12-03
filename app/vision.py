"""Photo -> the question and the student's lines. The model only transcribes."""
import base64
import io
import re

from PIL import Image, ImageOps

from . import config, llm

# Kept deliberately short: longer instructions made the 3B model skip lines.
PROMPT = """Read all the text in this image line by line, top to bottom. There are several lines; output every one of them. Keep any mistakes exactly as written."""


def prepare(data: bytes) -> str:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1280, 1280))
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


def read_photo(data: bytes, use_cloud: bool = False) -> dict:
    image = prepare(data)
    if use_cloud and config.ANTHROPIC_API_KEY:
        return parse_transcript(llm.claude_vision(PROMPT, image))
    # The small model sometimes stops after the first line, so try once more if that happens.
    for temperature in (0.0, 0.4):
        out = parse_transcript(llm.ollama_generate(
            config.VISION_MODEL, PROMPT, [image], timeout=180, temperature=temperature))
        if out["lines"]:
            break
    return out
