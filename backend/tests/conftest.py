from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.ml.embeddings.embedder import Embedder


@pytest.fixture(scope="session")
def real_settings() -> Settings:
    """Session-scoped settings shared across all tests."""
    return Settings()


@pytest.fixture(scope="session")
def real_embedder(real_settings: Settings) -> Embedder:
    """Session-scoped embedder that loads the model once for all tests that need it."""
    return Embedder(settings=real_settings)
