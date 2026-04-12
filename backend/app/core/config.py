from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Centralized configuration for SilentGuard AI.

    All values can be overridden via environment variables prefixed with SILENTGUARD_.
    Example: SILENTGUARD_EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
    """

    # Embedding model
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 64

    # Vector store persistence
    vector_store_path: Path = Path("data/vector_store")

    # Detection
    anomaly_threshold: float = 1.0

    # Data paths
    raw_data_path: Path = Path("data/raw/logs.json")

    model_config = {"env_prefix": "SILENTGUARD_", "env_file": ".env", "extra": "ignore"}


def get_settings() -> Settings:
    """Create a new Settings instance. Callers that need a singleton should cache this."""
    return Settings()
