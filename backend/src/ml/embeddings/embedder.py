from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.src.core.config import Settings


class Embedder:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings or Settings()
        self._model: SentenceTransformer | None = None

    def embed(self, text: str) -> np.ndarray:
        if self._model is None:
            self._model = SentenceTransformer(self._settings.embedding_model_name)
        return self._model.encode(text, convert_to_numpy=True)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._settings.embedding_dimension), dtype=np.float32)
        if self._model is None:
            self._model = SentenceTransformer(self._settings.embedding_model_name)
        return self._model.encode(texts, convert_to_numpy=True)
