import pytest
from src.mcp_server import (
    rag_ingest,
    rag_search,
    rag_list_collections,
    rag_collection_info,
)


@pytest.mark.integration
class TestMCPTools:
    def test_rag_ingest_returns_string(self, temp_chroma_dir):
        result = rag_ingest("Test text for ingestion")
        assert isinstance(result, str)
        assert "document" in result.lower()

    def test_rag_ingest_with_metadata(self, temp_chroma_dir):
        result = rag_ingest(
            "Test text", metadata={"source": "test"}, collection="test_col"
        )
        assert isinstance(result, str)
        assert "chunks" in result.lower()

    def test_rag_list_collections_returns_string(self, temp_chroma_dir):
        result = rag_list_collections()
        assert isinstance(result, str)

    def test_rag_list_collections_after_ingest(self, temp_chroma_dir):
        rag_ingest("Test content", collection="my_collection")
        result = rag_list_collections()
        assert "my_collection" in result

    def test_rag_collection_info_returns_string(self, temp_chroma_dir):
        result = rag_collection_info()
        assert isinstance(result, str)
        assert "chunks" in result.lower()

    def test_rag_search_no_results_message(self, temp_chroma_dir):
        result = rag_search("query_that_does_not_exist_xyz123")
        # Will fail without Ollama, but structure should be correct
        assert isinstance(result, str)
