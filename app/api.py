"""A small FastAPI wrapper: POST /ask with {"question": "..."}.

Run:  uvicorn app.api:app --reload   (needs the optional fastapi extra)
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .rag import FarmRAG

app = FastAPI(title="Farm RAG Assistant")
_rag = FarmRAG()


class AskRequest(BaseModel):
    question: str
    k: int = 4


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(_rag.chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    answer = _rag.ask(req.question, k=req.k)
    return {
        "question": answer.question,
        "answer": answer.text,
        "citations": answer.citations,
        "mode": answer.mode,
        "sources": [
            {"document": hit.chunk.document, "score": round(hit.score, 4)}
            for hit in answer.retrieved
        ],
    }
