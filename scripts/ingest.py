"""Download NCERT Class 10 maths, chapter 4 (Quadratic Equations), and index it locally.

The PDF and the index stay in data/, which is not committed.
Run: python -m scripts.ingest [path/to/other.pdf ...]
"""
import json
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader

from app import llm, textbook

URL = "https://ncert.nic.in/textbook/pdf/jemh104.pdf"


def chunks(path: Path, size: int = 800, overlap: int = 100):
    for number, page in enumerate(PdfReader(path).pages, 1):
        text = " ".join((page.extract_text() or "").split())
        for start in range(0, len(text), size - overlap):
            piece = text[start:start + size]
            if len(piece) > 200:
                yield {"text": piece, "source": f"{path.stem} p.{number}"}


def main():
    data = textbook.INDEX.parent
    data.mkdir(exist_ok=True)
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        target = data / "NCERT-10-Maths-Ch4.pdf"
        if not target.exists():
            # curl uses the macOS certificate store, which can complete NCERT's certificate chain
            subprocess.run(["curl", "-fsSL", "-o", str(target), URL], check=True)
        paths = [target]
    items = [c for p in paths for c in chunks(p)]
    vectors = llm.ollama_embed([f"search_document: {c['text']}" for c in items])
    for item, vector in zip(items, vectors):
        item["vector"] = vector
    textbook.INDEX.write_text(json.dumps(items))
    print(f"Indexed {len(items)} passages")


if __name__ == "__main__":
    main()
