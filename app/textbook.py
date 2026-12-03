"""Tiny retrieval store: embeddings in a JSON file, cosine similarity with numpy."""
import json

import numpy as np

from . import config, llm

INDEX = config.ROOT / "data" / "index.json"

# Used when the index has not been built. Written for this project.
NOTES = {
    "sign_error": "When a product is zero, set each factor to zero and then solve it. Watch the sign when a number crosses the equals sign.",
    "wrong_factorisation": "To split the middle term of ax^2+bx+c, find two numbers whose sum is b and whose product is a times c, signs included.",
    "zero_product_misused": "The zero product rule works only when the product equals zero. If it equals another number, expand and bring everything to one side first.",
    "divided_by_variable": "Dividing both sides by an expression containing the unknown can throw away a root, because that expression may be zero. Factorise instead.",
    "missed_negative_root": "Both a positive and a negative number have the same square, so taking a square root gives two possibilities.",
    "lost_a_root": "A quadratic equation can have two roots. Every factor and every sign choice must be followed through.",
    "quadratic_formula_slip": "Write a, b and c with their signs from standard form, then compute the discriminant b^2-4ac before using the formula.",
    "binomial_square": "The square of a sum has three terms: the two squares and twice the product.",
    "algebra_slip": "Whatever you do to one side of an equation, do the same to the other side, to every term.",
}


def retrieve(mistake: str) -> dict:
    """Closest textbook passage for this mistake, falling back to the built-in note."""
    note = NOTES.get(mistake, NOTES["algebra_slip"])
    if INDEX.exists():
        try:
            index = json.loads(INDEX.read_text())
            matrix = np.array([c["vector"] for c in index])
            query = np.array(llm.ollama_embed([f"search_query: {note}"])[0])
            scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
            best = index[int(scores.argmax())]
            return {"note": note, "passage": best["text"], "source": best["source"]}
        except Exception:
            pass
    return {"note": note, "passage": "", "source": ""}
