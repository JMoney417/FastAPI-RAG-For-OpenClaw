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
