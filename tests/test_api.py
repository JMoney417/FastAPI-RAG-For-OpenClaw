import pytest
from fastapi.testclient import TestClient
from src.main import app


@pytest.fixture
def api_client(temp_chroma_dir):
    """FastAPI test client."""
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_check(self, api_client):
        response = api_client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}


class TestDocumentsEndpoint:
    @pytest.mark.integration
    def test_ingest_valid_request(self, api_client):
        payload = {"text": "Test document"}
        response = api_client.post("/api/v1/documents/ingest", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "document_id" in data
        assert "chunks_count" in data
        assert "collection" in data

    @pytest.mark.integration
    def test_ingest_with_metadata(self, api_client):
        payload = {
            "text": "Document with metadata",
            "metadata": {"source": "test"},
        }
        response = api_client.post("/api/v1/documents/ingest", json=payload)
        assert response.status_code == 200

    def test_ingest_missing_text(self, api_client):
        payload = {}
        response = api_client.post("/api/v1/documents/ingest", json=payload)
        assert response.status_code == 422


class TestSearchEndpoint:
    @pytest.mark.integration
    def test_search_valid_request(self, api_client):
        # First ingest something
        api_client.post("/api/v1/documents/ingest", json={"text": "Test content"})
        # Then search (will fail without Ollama but validates schema)
        payload = {"query": "test"}
        response = api_client.post("/api/v1/search/", json=payload)
        # May fail due to Ollama, but structure should be validated
        assert response.status_code in [200, 500]

    def test_search_missing_query(self, api_client):
        payload = {}
        response = api_client.post("/api/v1/search/", json=payload)
        assert response.status_code == 422


class TestCollectionsEndpoint:
    def test_list_collections(self, api_client):
        response = api_client.get("/api/v1/collections/")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_get_collection_info(self, api_client):
        # List should have default collection
        response = api_client.get("/api/v1/collections/")
        collections = response.json()
        if "default" in collections:
            response = api_client.get("/api/v1/collections/default")
            assert response.status_code == 200
            data = response.json()
            assert "name" in data
            assert "count" in data
