import httpx
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from src.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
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


app = FastAPI(title="FastRAG", version="0.1.0", lifespan=lifespan)

# Register API routers
from src.api.documents import router as documents_router
from src.api.search import router as search_router
from src.api.collections import router as collections_router

app.include_router(documents_router, prefix="/api/v1")
app.include_router(search_router, prefix="/api/v1")
app.include_router(collections_router, prefix="/api/v1")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for all unhandled exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )


@app.get("/health")
def health():
    return {"status": "healthy"}
