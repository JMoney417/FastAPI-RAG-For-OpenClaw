# FastRAG - Python FastAPI RAG Application with ChromaDB, Ollama & MCP

## Context

Build a greenfield Python RAG (Retrieval-Augmented Generation) application in `/Users/jasonmonroe/Projects/FastRAG/`. The system uses ChromaDB for vector storage, locally-installed Ollama for embeddings, and exposes functionality via both a FastAPI REST API and an MCP server so AI models/clients (Claude Desktop, Claude Code) can access it as tools.

**Key design principle**: Keep it lean — no LangChain/LlamaIndex. Use ChromaDB's native `OllamaEmbeddingFunction` directly. Total ~15 source files, ~9 runtime dependencies.

---

## Final Directory Layout

```
FastRAG/
  pyproject.toml
  requirements.txt
  .env.example / .env
  .gitignore
  README.md
  src/
    __init__.py
    main.py              # FastAPI entry point + lifespan
    config.py            # pydantic-settings from .env
    models.py            # Pydantic request/response schemas
    chroma_client.py     # ChromaDB connection + collection mgmt
    embeddings.py        # Ollama embedding wrapper
    chunker.py           # Text chunking (no deps)
    ingestion.py         # Document ingestion pipeline
    retrieval.py         # Semantic search logic
    api/
      __init__.py
      documents.py       # Upload/ingest endpoints
      search.py          # Query/search endpoints
      collections.py     # Collection management endpoints
    mcp_server.py        # MCP server exposing RAG tools
  tests/
    __init__.py
    conftest.py
    test_chunker.py
    test_ingestion.py
    test_retrieval.py
    test_api.py
    test_mcp.py
```

---

## Phase 1: Project Scaffolding & Environment Setup

**Goal**: Runnable FastAPI app with health check, proper structure, all deps installable.

**Files to create**:

### `pyproject.toml`
Modern Python packaging with all dependencies:
```toml
[project]
name = "fastrag"
version = "0.1.0"
description = "Lightweight FastAPI RAG with ChromaDB, Ollama embeddings, and MCP server"
requires-python = ">=3.10"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",
    "chromadb>=0.5.0",
    "httpx>=0.27.0",
    "python-multipart>=0.0.9",
    "mcp[cli]>=1.2.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.24.0",
]

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[tool.setuptools.packages.find]
include = ["src*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["integration: tests requiring Ollama to be running"]
```

### `requirements.txt`
Flat pip mirror:
```
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
python-dotenv>=1.0.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
chromadb>=0.5.0
httpx>=0.27.0
python-multipart>=0.0.9
mcp[cli]>=1.2.0
```

### `.env.example`
```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
CHROMA_PERSIST_DIR=./chroma_data
CHROMA_COLLECTION_NAME=default
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### `.gitignore`
```
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.venv/
.env
chroma_data/
.pytest_cache/
```

### `src/__init__.py`
Empty file.

### `src/config.py`
```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "default"
    fastapi_host: str = "0.0.0.0"
    fastapi_port: int = 8000
    chunk_size: int = 500
    chunk_overlap: int = 50

    class Config:
        env_file = ".env"


def get_settings() -> Settings:
    return Settings()
```

### `src/main.py`
```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: verify Ollama is reachable (expanded in Phase 2)
    yield
    # Shutdown: cleanup


app = FastAPI(title="FastRAG", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "healthy"}
```

### `tests/__init__.py`
Empty file.

### `tests/conftest.py`
Stub (expanded in Phase 5).

**Verify**:
```bash
cd /Users/jasonmonroe/Projects/FastRAG
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn src.main:app --reload
# In another terminal:
curl http://localhost:8000/health  # → {"status": "healthy"}
```

---

## Phase 2: Core RAG Engine

**Goal**: Working document ingestion + semantic retrieval backed by Ollama + ChromaDB.

**Design decisions**:
- ChromaDB's built-in `OllamaEmbeddingFunction` (from `chromadb.utils.embedding_functions`) — no framework deps needed
- Embedding model: `nomic-embed-text` (768 dims, fast, purpose-built for embeddings)
- ChromaDB mode: `PersistentClient` (local storage to `./chroma_data/`, no separate server process)
- Chunking: recursive character split on `["\n\n", "\n", ". ", " "]`, 500 chars default, 50 char overlap

**Files to create**:

### `src/embeddings.py`
Thin wrapper around ChromaDB's Ollama integration:
```python
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from src.config import get_settings


def get_embedding_function() -> OllamaEmbeddingFunction:
    settings = get_settings()
    return OllamaEmbeddingFunction(
        url=settings.ollama_base_url,
        model_name=settings.ollama_embed_model,
    )
```

### `src/chroma_client.py`
Module-level singleton for ChromaDB client and collection management:
```python
import chromadb
from chromadb import Collection
from src.config import get_settings
from src.embeddings import get_embedding_function

_client = None


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        settings = get_settings()
        _client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return _client


def get_or_create_collection(name: str | None = None) -> Collection:
    settings = get_settings()
    collection_name = name or settings.chroma_collection_name
    client = get_client()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=get_embedding_function(),
    )


def list_collections() -> list[str]:
    client = get_client()
    return [c.name for c in client.list_collections()]


def delete_collection(name: str) -> None:
    client = get_client()
    client.delete_collection(name)
```

### `src/chunker.py`
~30-line recursive character text splitter, zero external deps:
```python
def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into overlapping chunks using recursive separators."""
    if not text.strip():
        return []
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    chunks = []
    # Try each separator in priority order
    for sep in separators:
        if sep in text:
            splits = text.split(sep)
            current_chunk = ""
            for split in splits:
                candidate = current_chunk + sep + split if current_chunk else split
                if len(candidate) <= chunk_size:
                    current_chunk = candidate
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = split
            if current_chunk:
                chunks.append(current_chunk.strip())
            break
    else:
        # No separator found — force split by chunk_size
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunks.append(text[i : i + chunk_size].strip())

    # Apply overlap: prepend tail of previous chunk to next
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(prev_tail + " " + chunks[i])
        chunks = overlapped

    return [c for c in chunks if c]
```

### `src/models.py`
Pydantic request/response schemas:
```python
from pydantic import BaseModel


class IngestRequest(BaseModel):
    text: str
    metadata: dict | None = None
    collection: str | None = None


class IngestResponse(BaseModel):
    document_id: str
    chunks_count: int
    collection: str


class QueryRequest(BaseModel):
    query: str
    collection: str | None = None
    n_results: int = 5


class QueryResult(BaseModel):
    text: str
    metadata: dict | None = None
    distance: float


class QueryResponse(BaseModel):
    query: str
    results: list[QueryResult]


class CollectionInfo(BaseModel):
    name: str
    count: int
```

### `src/ingestion.py`
Document ingestion pipeline:
```python
import uuid
from src.chunker import chunk_text
from src.chroma_client import get_or_create_collection
from src.config import get_settings


def ingest_text(
    text: str,
    metadata: dict | None = None,
    collection_name: str | None = None,
) -> tuple[str, int]:
    """Chunk text and add to ChromaDB. Returns (doc_id, chunk_count)."""
    settings = get_settings()
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    collection = get_or_create_collection(collection_name)

    doc_id = str(uuid.uuid4())
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {**(metadata or {}), "doc_id": doc_id, "chunk_index": i}
        for i in range(len(chunks))
    ]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return doc_id, len(chunks)
```

### `src/retrieval.py`
Semantic search:
```python
from src.chroma_client import get_or_create_collection
from src.models import QueryResult


def search(
    query: str,
    collection_name: str | None = None,
    n_results: int = 5,
) -> list[QueryResult]:
    """Perform semantic search against a ChromaDB collection."""
    collection = get_or_create_collection(collection_name)
    results = collection.query(query_texts=[query], n_results=n_results)

    query_results = []
    for i in range(len(results["ids"][0])):
        query_results.append(
            QueryResult(
                text=results["documents"][0][i],
                metadata=results["metadatas"][0][i] if results["metadatas"] else None,
                distance=results["distances"][0][i] if results["distances"] else 0.0,
            )
        )
    return query_results
```

### Update `src/main.py` lifespan
Add Ollama connectivity check on startup:
```python
import httpx
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from src.config import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Verify Ollama is reachable and embedding model is available
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if not any(settings.ollama_embed_model in m for m in models):
                logger.warning(
                    f"Embedding model '{settings.ollama_embed_model}' not found in Ollama. "
                    f"Run: ollama pull {settings.ollama_embed_model}"
                )
            else:
                logger.info(f"Ollama connected, embedding model '{settings.ollama_embed_model}' available")
        except Exception as e:
            logger.warning(f"Could not connect to Ollama at {settings.ollama_base_url}: {e}")
    yield
```

**Verify**:
```bash
ollama pull nomic-embed-text  # if not already pulled
python -c "
from src.ingestion import ingest_text
doc_id, n = ingest_text('FastAPI is a modern web framework for building APIs with Python.')
print(f'Ingested {n} chunks, doc_id={doc_id}')

from src.retrieval import search
results = search('web framework')
for r in results:
    print(f'  [{r.distance:.4f}] {r.text[:80]}')
"
```

---

## Phase 3: FastAPI REST Endpoints

**Goal**: Full REST API for ingestion, querying, and collection management.

**Files to create**:

### `src/api/__init__.py`
Empty file.

### `src/api/documents.py`
```python
from fastapi import APIRouter, UploadFile, File
from src.models import IngestRequest, IngestResponse
from src.ingestion import ingest_text

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest):
    """Ingest text content into the RAG system."""
    doc_id, chunks = ingest_text(request.text, request.metadata, request.collection)
    return IngestResponse(
        document_id=doc_id,
        chunks_count=chunks,
        collection=request.collection or "default",
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_file(file: UploadFile = File(...), collection: str | None = None):
    """Upload a text file for ingestion."""
    content = await file.read()
    text = content.decode("utf-8")
    metadata = {"filename": file.filename, "content_type": file.content_type}
    doc_id, chunks = ingest_text(text, metadata, collection)
    return IngestResponse(
        document_id=doc_id,
        chunks_count=chunks,
        collection=collection or "default",
    )
```

### `src/api/search.py`
```python
from fastapi import APIRouter
from src.models import QueryRequest, QueryResponse
from src.retrieval import search

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Semantic search across ingested documents."""
    results = search(request.query, request.collection, request.n_results)
    return QueryResponse(query=request.query, results=results)
```

### `src/api/collections.py`
```python
from fastapi import APIRouter, HTTPException
from src.models import CollectionInfo
from src.chroma_client import list_collections, get_or_create_collection, delete_collection

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.get("/", response_model=list[str])
async def get_collections():
    """List all collections."""
    return list_collections()


@router.get("/{name}", response_model=CollectionInfo)
async def get_collection_info(name: str):
    """Get info about a specific collection."""
    try:
        col = get_or_create_collection(name)
        return CollectionInfo(name=col.name, count=col.count())
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/{name}")
async def remove_collection(name: str):
    """Delete a collection."""
    try:
        delete_collection(name)
        return {"message": f"Collection '{name}' deleted"}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
```

### Update `src/main.py` — register routers
Add after app creation:
```python
from src.api.documents import router as documents_router
from src.api.search import router as search_router
from src.api.collections import router as collections_router

app.include_router(documents_router, prefix="/api/v1")
app.include_router(search_router, prefix="/api/v1")
app.include_router(collections_router, prefix="/api/v1")
```

**Verify**:
```bash
uvicorn src.main:app --reload
# Open http://localhost:8000/docs for Swagger UI
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "FastAPI is a modern web framework for building APIs with Python."}'
curl -X POST http://localhost:8000/api/v1/search/ \
  -H "Content-Type: application/json" \
  -d '{"query": "web framework"}'
curl http://localhost:8000/api/v1/collections/
```

---

## Phase 4: MCP Server Integration

**Goal**: Expose RAG as MCP tools callable by Claude Desktop / Claude Code via stdio transport.

**Design**: MCP server is a **separate entry point** from FastAPI. Uses `mcp.server.fastmcp.FastMCP`. Imports same core functions directly — no HTTP overhead.

### `src/mcp_server.py`
```python
from mcp.server.fastmcp import FastMCP
from src.ingestion import ingest_text
from src.retrieval import search
from src.chroma_client import list_collections, get_or_create_collection

mcp = FastMCP("FastRAG")


@mcp.tool()
def rag_ingest(text: str, collection: str | None = None, metadata: dict | None = None) -> str:
    """Ingest text into the RAG knowledge base. Chunks and embeds the text
    for later semantic retrieval. Returns the document ID and chunk count."""
    doc_id, chunks = ingest_text(text, metadata, collection)
    return f"Ingested document {doc_id} as {chunks} chunks into collection '{collection or 'default'}'"


@mcp.tool()
def rag_search(query: str, collection: str | None = None, n_results: int = 5) -> str:
    """Search the RAG knowledge base using semantic similarity.
    Returns the most relevant text chunks for the given query."""
    results = search(query, collection, n_results)
    if not results:
        return "No results found."
    output_parts = []
    for i, r in enumerate(results, 1):
        output_parts.append(f"[{i}] (distance: {r.distance:.4f})\n{r.text}")
    return "\n\n".join(output_parts)


@mcp.tool()
def rag_list_collections() -> str:
    """List all available collections in the RAG knowledge base."""
    collections = list_collections()
    if not collections:
        return "No collections found."
    return "Collections:\n" + "\n".join(f"- {name}" for name in collections)


@mcp.tool()
def rag_collection_info(collection: str | None = None) -> str:
    """Get information about a specific collection (document count, etc.)."""
    col = get_or_create_collection(collection)
    return f"Collection '{col.name}': {col.count()} chunks stored"


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### Claude Desktop Configuration
Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "fastrag": {
      "command": "/Users/jasonmonroe/Projects/FastRAG/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/Users/jasonmonroe/Projects/FastRAG"
    }
  }
}
```

Or install via CLI: `cd /Users/jasonmonroe/Projects/FastRAG && mcp install src/mcp_server.py`

**Verify**:
```bash
# Test standalone (will wait for stdio input):
cd /Users/jasonmonroe/Projects/FastRAG && python -m src.mcp_server

# Test with MCP Inspector UI:
mcp dev src/mcp_server.py

# Then configure Claude Desktop, restart, and verify tools appear
```

---

## Phase 5: Testing & Polish

**Goal**: Tests, error handling, logging, documentation.

### `tests/conftest.py`
```python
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
```

### `tests/test_chunker.py`
Unit tests (no external deps):
- Basic splitting behavior
- Overlap correctness
- Edge cases: empty string, text smaller than chunk_size, no separators found

### `tests/test_ingestion.py`
Integration tests (`@pytest.mark.integration`):
- Ingesting text creates expected chunk count
- Metadata is preserved on chunks
- Multiple documents coexist in same collection

### `tests/test_retrieval.py`
Integration tests:
- Ingest known doc → search → verify it's returned
- Empty collection returns empty results
- `n_results` parameter works

### `tests/test_api.py`
FastAPI TestClient tests:
- `POST /api/v1/documents/ingest` returns 200 + correct schema
- `POST /api/v1/search/` returns results after ingestion
- `GET /api/v1/collections/` lists collections
- `GET /health` returns healthy

### `tests/test_mcp.py`
Direct function tests:
- `rag_ingest()` returns expected string format
- `rag_search()` returns formatted results
- `rag_list_collections()` works on empty + populated state

### Error handling updates to existing files:
- `src/main.py` — add global exception handler returning JSON, add `logging.basicConfig()` config
- `src/ingestion.py` — validate text is non-empty before chunking
- `src/retrieval.py` — handle missing/empty collection gracefully
- `src/mcp_server.py` — wrap tool functions in try/except for user-friendly error strings

### `README.md`
Cover: prerequisites (Python 3.10+, Ollama + nomic-embed-text), installation, running FastAPI server, running MCP server, Claude Desktop config, API reference summary.

**Verify**:
```bash
pytest -v                           # all tests
pytest tests/test_chunker.py -v     # unit tests only (no Ollama needed)
pytest -m "not integration" -v      # skip integration tests
```

---

## Dependencies Summary

| Package | Purpose |
|---------|---------|
| `fastapi` | Web framework |
| `uvicorn[standard]` | ASGI server |
| `chromadb` | Vector database |
| `pydantic` / `pydantic-settings` | Validation + env settings |
| `python-dotenv` | .env file loading |
| `python-multipart` | File upload support |
| `httpx` | HTTP client (Ollama health checks) |
| `mcp[cli]` | MCP server SDK |
| `pytest` / `pytest-asyncio` | Testing (dev only) |

## End-to-End Verification

1. `ollama serve` (if not running) + `ollama pull nomic-embed-text`
2. `cd FastRAG && source .venv/bin/activate`
3. `uvicorn src.main:app --reload`
4. Ingest: `curl -X POST localhost:8000/api/v1/documents/ingest -H "Content-Type: application/json" -d '{"text": "Python is a versatile programming language used for web development, data science, and automation."}'`
5. Search: `curl -X POST localhost:8000/api/v1/search/ -H "Content-Type: application/json" -d '{"query": "programming language"}'`
6. MCP: `mcp dev src/mcp_server.py` → test in Inspector
7. Tests: `pytest -v`
