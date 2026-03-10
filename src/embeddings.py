from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from src.config import get_settings


def get_embedding_function() -> OllamaEmbeddingFunction:
    settings = get_settings()
    return OllamaEmbeddingFunction(
        url=settings.ollama_base_url,
        model_name=settings.ollama_embed_model,
    )
