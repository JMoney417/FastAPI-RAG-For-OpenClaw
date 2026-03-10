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
