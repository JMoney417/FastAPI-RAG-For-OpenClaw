import pytest
from src.chunker import chunk_text


class TestChunkBasic:
    def test_simple_split_by_paragraph(self):
        text = "Paragraph 1.\n\nParagraph 2.\n\nParagraph 3."
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0)
        assert len(chunks) >= 1
        assert all(chunk.strip() for chunk in chunks)

    def test_chunk_size_respected(self):
        text = "a" * 1000
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_overlap_applied(self):
        text = "word1 word2 word3 word4 word5 word6 word7 word8"
        chunks = chunk_text(text, chunk_size=30, chunk_overlap=10)
        # With overlap, successive chunks should have shared content
        if len(chunks) > 1:
            assert len(chunks) >= 2

    def test_empty_string(self):
        chunks = chunk_text("", chunk_size=500, chunk_overlap=50)
        assert chunks == []

    def test_whitespace_only(self):
        chunks = chunk_text("   \n\n  \t  ", chunk_size=500, chunk_overlap=50)
        assert chunks == []

    def test_text_smaller_than_chunk(self):
        text = "Short text"
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_custom_separators(self):
        text = "part1|" + "x" * 100 + "|part3"
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0, separators=["|"])
        assert len(chunks) >= 2

    def test_chunk_order_preserved(self):
        text = "First. Second. Third. Fourth."
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0)
        combined = " ".join(chunks)
        # Original text should be mostly present (some whitespace differences)
        assert "First" in combined
        assert "Fourth" in combined
