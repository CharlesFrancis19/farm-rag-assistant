"""Optional generative answering with an LLM, grounded in retrieved text.

Only used when FARM_RAG_LLM is set to "openai" or "anthropic" AND the
matching API key is present. The model is given the retrieved guide
passages as its only source and told to answer from them alone. Any
error returns None, and the caller falls back to extractive mode.
"""

from __future__ import annotations

import os

SYSTEM = (
    "You answer questions about dairy farming using ONLY the guide "
    "passages provided. Use short, plain words a young reader can follow. "
    "If the passages do not answer the question, say you don't have that "
    "in the guides yet. Never invent numbers. Never give treatment or "
    "medicine advice — for animal health, tell the farmer to call a vet."
)


def _context(retrieved) -> str:
    return "\n\n".join(
        f"[{hit.chunk.citation}]\n{hit.chunk.text}" for hit in retrieved
    )


def generate_answer(question: str, retrieved) -> str | None:
    provider = os.environ.get("FARM_RAG_LLM", "").lower()
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        return _openai(question, retrieved)
    if provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        return _anthropic(question, retrieved)
    return None


def _openai(question: str, retrieved) -> str | None:
    from openai import OpenAI

    client = OpenAI()
    resp = client.chat.completions.create(
        model=os.environ.get("FARM_RAG_OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Guide passages:\n{_context(retrieved)}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def _anthropic(question: str, retrieved) -> str | None:
    import anthropic

    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=os.environ.get("FARM_RAG_ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        max_tokens=600,
        system=SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"Guide passages:\n{_context(retrieved)}\n\nQuestion: {question}",
            }
        ],
    )
    parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
    return "\n".join(parts) if parts else None
