import pytest

from app.rag import FarmRAG


@pytest.fixture(scope="module")
def rag():
    return FarmRAG()


def test_knowledge_base_has_twelve_guides(rag):
    docs = {c.document for c in rag.chunks}
    assert len(docs) == 12


def test_water_question_finds_water_guide(rag):
    found = [h.chunk.document for h in rag.retrieve("How do I check the trough flow?", k=4)]
    assert "04-trough-and-water-checks.md" in found


def test_mastitis_question_finds_mastitis_guide(rag):
    found = [h.chunk.document for h in rag.retrieve("What are the signs of mastitis?", k=4)]
    assert "09-mastitis-warning-signs.md" in found


def test_feed_question_finds_feed_guide(rag):
    found = [h.chunk.document for h in rag.retrieve("How much do 350 cows eat each day?", k=4)]
    assert "02-feed-budget-plain-numbers.md" in found


def test_every_chunk_has_text(rag):
    assert all(c.text.strip() for c in rag.chunks)
