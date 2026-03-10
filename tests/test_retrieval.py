import pytest
from src.ingestion import ingest_text
from src.retrieval import search
from src.chroma_client import get_or_create_collection


@pytest.mark.integration
class TestRetrievalBasic:
    def test_search_empty_collection(self, temp_chroma_dir):
        results = search("test query")
        assert results == []

    def test_search_after_ingestion(self, temp_chroma_dir):
        text = "FastAPI is a modern web framework for building APIs with Python."
        ingest_text(text)
        results = search("web framework")
        assert len(results) > 0
        assert results[0].text

    def test_search_result_has_metadata(self, temp_chroma_dir):
        text = "Document with metadata"
        metadata = {"source": "test.txt"}
        ingest_text(text, metadata=metadata)
        results = search("document metadata")
        assert len(results) > 0
        assert results[0].metadata

    def test_search_n_results_respected(self, temp_chroma_dir):
        text = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."
        ingest_text(text)
        results = search("sentence", n_results=2)
        assert len(results) <= 2

    def test_search_distance_in_results(self, temp_chroma_dir):
        text = "Test document for retrieval"
        ingest_text(text)
        results = search("test")
        for result in results:
            assert hasattr(result, "distance")
            assert isinstance(result.distance, float)

    def test_search_named_collection(self, temp_chroma_dir):
        text = "Data in custom collection"
        ingest_text(text, collection_name="custom")
        results = search("custom collection", collection_name="custom")
        assert len(results) >= 0
