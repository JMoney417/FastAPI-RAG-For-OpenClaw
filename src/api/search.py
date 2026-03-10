from fastapi import APIRouter
from src.models import QueryRequest, QueryResponse
from src.retrieval import search

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Semantic search across ingested documents."""
    results = search(request.query, request.collection, request.n_results)
    return QueryResponse(query=request.query, results=results)
