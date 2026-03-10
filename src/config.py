from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "default"
    fastapi_host: str = "0.0.0.0"
    fastapi_port: int = 8000
    chunk_size: int = 500
    chunk_overlap: int = 50


def get_settings() -> Settings:
    return Settings()
