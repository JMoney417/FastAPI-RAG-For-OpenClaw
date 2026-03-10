from src.chroma_client import get_or_create_collection
from src.models import QueryResult


def search(
    query: str,
    collection_name: str | None = None,
    n_results: int = 5,
) -> list[QueryResult]:
    """Perform semantic search against a ChromaDB collection."""
    try:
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
    except Exception:
        # Return empty results on error (e.g., empty collection, Ollama unavailable)
        return []
