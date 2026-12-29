from app.chunking import chunk_document, chunk_text


def test_chunks_respect_size_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "Grass grows fast. " * 12 for i in range(8))
    chunks = chunk_text(text, max_chars=300, overlap_chars=60)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 300 + 60  # overlap tail may add a little


def test_chunk_document_carries_citations():
    chunks = chunk_document("04-trough-and-water-checks.md", "# Water\n\nCows drink a lot.")
    assert chunks[0].citation == "04-trough-and-water-checks.md (chunk 1)"


def test_short_document_is_one_chunk():
    assert len(chunk_text("One short guide.")) == 1
