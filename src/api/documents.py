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
