"""Retrieval evaluation: every question should find its guide in the top-k.

Run:  python eval/run_eval.py [--k 4]
Prints the hit rate and lists any misses. Exit code 0 only if all hit.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("FARM_RAG_EMBEDDER", "tfidf")

from app.rag import FarmRAG  # noqa: E402


def main() -> int:
    k = 4
    if "--k" in sys.argv:
        k = int(sys.argv[sys.argv.index("--k") + 1])
    questions = json.loads(
        (Path(__file__).parent / "eval_questions.json").read_text(encoding="utf-8")
    )
    rag = FarmRAG()
    hits = 0
    misses = []
    for item in questions:
        found = [hit.chunk.document for hit in rag.retrieve(item["question"], k=k)]
        if item["expected"] in found:
            hits += 1
        else:
            misses.append((item["question"], item["expected"], found))
    total = len(questions)
    print(f"Retrieval eval: {hits}/{total} questions found their guide in top-{k}")
    for q, expected, found in misses:
        print(f"  MISS: {q!r} expected {expected}, got {found}")
    return 0 if hits == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
