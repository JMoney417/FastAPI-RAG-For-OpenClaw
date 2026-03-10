import pytest
from src.ingestion import ingest_text
from src.chroma_client import get_or_create_collection, list_collections


@pytest.mark.integration
class TestIngestionBasic:
    def test_ingest_text_returns_doc_id_and_chunks(self, temp_chroma_dir):
        text = "FastAPI is a modern web framework for building APIs with Python."
        doc_id, chunks = ingest_text(text)
        assert doc_id
        assert chunks > 0

    def test_ingest_creates_collection(self, temp_chroma_dir):
        text = "Test document content"
        ingest_text(text)
        collections = list_collections()
        assert "default" in collections

    def test_ingest_with_metadata(self, temp_chroma_dir):
        text = "Document with metadata"
        metadata = {"source": "test", "author": "tester"}
        doc_id, chunks = ingest_text(text, metadata=metadata)
        assert doc_id
        assert chunks > 0

    def test_ingest_to_named_collection(self, temp_chroma_dir):
        text = "Test in named collection"
        doc_id, chunks = ingest_text(text, collection_name="custom_col")
        collections = list_collections()
        assert "custom_col" in collections

    def test_multiple_documents_same_collection(self, temp_chroma_dir):
        text1 = "First document about Python"
        text2 = "Second document about FastAPI"
        doc_id1, chunks1 = ingest_text(text1)
        doc_id2, chunks2 = ingest_text(text2)
        assert doc_id1 != doc_id2
        assert chunks1 > 0 and chunks2 > 0

    def test_empty_text_handled(self, temp_chroma_dir):
        doc_id, chunks = ingest_text("")
        assert doc_id
        assert chunks == 0
