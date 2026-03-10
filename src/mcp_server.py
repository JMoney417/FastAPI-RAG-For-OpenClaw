from mcp.server.fastmcp import FastMCP
from src.ingestion import ingest_text
from src.retrieval import search
from src.chroma_client import list_collections, get_or_create_collection

mcp = FastMCP("FastRAG")


@mcp.tool()
def rag_ingest(text: str, collection: str | None = None, metadata: dict | None = None) -> str:
    """Ingest text into the RAG knowledge base. Chunks and embeds the text
    for later semantic retrieval. Returns the document ID and chunk count."""
    try:
        doc_id, chunks = ingest_text(text, metadata, collection)
        return f"Ingested document {doc_id} as {chunks} chunks into collection '{collection or 'default'}'"
    except Exception as e:
        return f"Error during ingestion: {str(e)}"


@mcp.tool()
def rag_search(query: str, collection: str | None = None, n_results: int = 5) -> str:
    """Search the RAG knowledge base using semantic similarity.
    Returns the most relevant text chunks for the given query."""
    try:
        results = search(query, collection, n_results)
        if not results:
            return "No results found."
        output_parts = []
        for i, r in enumerate(results, 1):
            output_parts.append(f"[{i}] (distance: {r.distance:.4f})\n{r.text}")
        return "\n\n".join(output_parts)
    except Exception as e:
        return f"Error during search: {str(e)}"


@mcp.tool()
def rag_list_collections() -> str:
    """List all available collections in the RAG knowledge base."""
    try:
        collections = list_collections()
        if not collections:
            return "No collections found."
        return "Collections:\n" + "\n".join(f"- {name}" for name in collections)
    except Exception as e:
        return f"Error listing collections: {str(e)}"


@mcp.tool()
def rag_collection_info(collection: str | None = None) -> str:
    """Get information about a specific collection (document count, etc.)."""
    try:
        col = get_or_create_collection(collection)
        return f"Collection '{col.name}': {col.count()} chunks stored"
    except Exception as e:
        return f"Error getting collection info: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
