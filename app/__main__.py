"""Command line: python -m app "How do I check the water trough?" """

from __future__ import annotations

import sys

from .rag import FarmRAG


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python -m app "your question"')
        raise SystemExit(2)
    rag = FarmRAG()
    answer = rag.ask(question)
    print(answer.text)
    if answer.citations:
        print("\nSources:", ", ".join(answer.citations))
    print(f"(mode: {answer.mode})")


if __name__ == "__main__":
    main()
