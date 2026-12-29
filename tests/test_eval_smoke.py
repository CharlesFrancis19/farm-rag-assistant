import json
from pathlib import Path

from app.rag import FarmRAG

QUESTIONS = json.loads(
    (Path(__file__).parent.parent / "eval" / "eval_questions.json").read_text(encoding="utf-8")
)


def test_all_eval_questions_hit_their_guide():
    rag = FarmRAG()
    misses = []
    for item in QUESTIONS:
        found = [h.chunk.document for h in rag.retrieve(item["question"], k=4)]
        if item["expected"] not in found:
            misses.append(item["question"])
    assert not misses, f"missed: {misses}"
