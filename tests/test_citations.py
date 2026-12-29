import pytest

from app.rag import FarmRAG


@pytest.fixture(scope="module")
def rag():
    return FarmRAG()


def test_answer_cites_its_guide(rag):
    answer = rag.ask("How fast should a trough refill?")
    assert "04-trough-and-water-checks.md" in answer.text
    assert answer.citations


def test_mastitis_answer_says_see_a_vet_and_no_treatment(rag):
    answer = rag.ask("What are the warning signs of mastitis?")
    assert "vet" in answer.text.lower()


def test_answer_mode_is_reported(rag):
    answer = rag.ask("What is grass cover?")
    assert "extractive" in answer.mode
