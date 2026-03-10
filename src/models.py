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
