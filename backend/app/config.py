from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "AI Data Analyst Agent"
    cors_origins: str = "http://localhost:3000"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    max_upload_size_mb: int = 20

    # Gemini is used for embeddings (turning text into vectors).
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768

    # Groq is used for the chat model (answers + agent), like in the course labs.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "ai_data_analyst_documents"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_top_k: int = 5
    hybrid_search: bool = True  # dense + BM25 fused with RRF (better recall, see benchmarks)
    hybrid_dense_k: int = 20

    # Agent safety limits
    agent_max_rows_returned: int = 50
    agent_recursion_limit: int = 12

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )


settings = Settings()
