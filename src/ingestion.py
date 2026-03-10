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

    # Only add to collection if there are chunks to add
    if chunks:
        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    return doc_id, len(chunks)
