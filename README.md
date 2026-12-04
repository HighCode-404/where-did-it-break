# Where did it break?

A maths tutor for Class 10 quadratics. A student photographs their handwritten attempt on a phone;
the app finds the first line that went wrong and coaches them to fix it, without giving the answer.

**Demo video** (3½ min, silent with captions): [docs/demo.mp4](docs/demo.mp4)

## Approach

Small models are unreliable at maths, so they are not asked to do it.

| Job | Done by |
|---|---|
| Read the handwriting | Photo is cleaned up (shadows, contrast, crop), then `qwen2.5vl:3b` reads both versions; lines that differ or do not parse are flagged for the student |
| Decide which line is wrong | SymPy: a correct line keeps the same roots as the question |
| Name the misconception | Rules comparing the broken line with the one above |
| Find the textbook concept | `nomic-embed-text` + cosine similarity over NCERT Chapter 4 |
| Phrase the first nudge | `qwen2.5:3b`, discarded if it writes an equation or a new number |

The broken line is also circled in red on the student's own photo (found by image processing, not by a model;
no circle is drawn if the line count does not match).

The hint ladder climbs only while the student is stuck:

1. Point at the line
2. Let them test their own value in the original question
3. The concept
4. A worked example of a *different* question
5. A note for a human teacher

Levels 2 to 5, and all Hinglish hints, are fixed templates, so a model cannot leak the answer there.

## Setup (macOS / Linux)

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```sh
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m scripts.ingest   # optional: download and index the NCERT chapter
./run.sh                             # open http://localhost:8000
```

Tests: `.venv/bin/python -m pytest`  
One test: `.venv/bin/python -m pytest -k sign_error`

To use it from a phone, join the same Wi-Fi and open the address `run.sh` prints.

Optional cloud reader: set `ANTHROPIC_API_KEY` in `.env` and tick the box on the page. The photo then
goes to Anthropic. By default nothing leaves your machine except the one-off textbook download.

## Limits

- Equations in one unknown only (built around quadratics). No geometry, word problems or proofs.
- Lines the parser cannot read are shown grey and skipped, so an error inside one is caught at the next readable line.
- The checker tests whether roots are preserved. It does not judge whether the method is complete.
- Misconception names come from rules and can be wrong; the broken line itself is computed exactly.
- The 3B reader struggles with very messy handwriting. Warnings catch many, but not all, misreads, so check the transcription.
- The models run on a laptop, not yet on the phone itself.
- No accounts or storage; the hint level lives in the browser.

## Credits

FastAPI, Uvicorn, SymPy, NumPy, Pillow, pypdf, HTTPX, python-dotenv, pytest, Ollama,
Qwen2.5 and Qwen2.5-VL (Alibaba), nomic-embed-text (Nomic). Textbook: NCERT Class 10 Mathematics,
downloaded at setup and not redistributed here. Built with help from an AI coding tool (Claude Code).
