import pytest
import os
from fastapi.testclient import TestClient


@pytest.fixture
def temp_chroma_dir(tmp_path):
    """Provide a temporary ChromaDB directory for test isolation."""
    os.environ["CHROMA_PERSIST_DIR"] = str(tmp_path / "chroma_test")
    yield str(tmp_path / "chroma_test")


@pytest.fixture
def client(temp_chroma_dir):
    """FastAPI test client with isolated ChromaDB."""
    from src.main import app
    return TestClient(app)
