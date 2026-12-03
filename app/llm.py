"""Thin wrappers around Ollama (local) and the optional Anthropic fallback."""
import httpx

from . import config


def ollama_generate(model: str, prompt: str, images: list[str] | None = None, timeout: float = 90,
                    temperature: float = 0.2) -> str:
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}}
    if images:
        body["images"] = images
    r = httpx.post(f"{config.OLLAMA_URL}/api/generate", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"].strip()


def ollama_embed(texts: list[str]) -> list[list[float]]:
    r = httpx.post(f"{config.OLLAMA_URL}/api/embed",
                   json={"model": config.EMBED_MODEL, "input": texts}, timeout=120)
    r.raise_for_status()
    return r.json()["embeddings"]


def claude_vision(prompt: str, image_b64: str) -> str:
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"},
        json={"model": config.ANTHROPIC_MODEL, "max_tokens": 1000, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
            {"type": "text", "text": prompt},
        ]}]},
        timeout=60,
    )
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"])
