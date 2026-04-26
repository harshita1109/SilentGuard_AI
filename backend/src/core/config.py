from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    embedding_dimension: int = 384
    embedding_model_name: str = "all-MiniLM-L6-v2"
    vector_store_path: str = "data/vector_store"
    baseline_data_path: str = "data/baseline"


@lru_cache
def get_settings() -> Settings:
    return Settings()
