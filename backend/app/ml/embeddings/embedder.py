from __future__ import annotations

import numpy as np
import numpy.typing as npt
from sentence_transformers import SentenceTransformer

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class Embedder:
    """Lazy-loaded wrapper around SentenceTransformer.

    The model is not loaded until the first call to embed() or embed_batch().
    Accepts Settings via constructor for testability.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model: SentenceTransformer | None = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self._settings.embedding_model_name)
            self._model = SentenceTransformer(self._settings.embedding_model_name)
            logger.info("Model loaded successfully")
        return self._model

    def embed(self, text: str) -> npt.NDArray[np.float32]:
        """Embed a single text string. Returns a 1-D float32 array of shape (dim,)."""
        model = self._load_model()
        embedding: npt.NDArray[np.float32] = model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)

    def embed_batch(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Embed multiple texts. Returns a 2-D float32 array of shape (n, dim).

        Processes in chunks of embedding_batch_size to control memory usage.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self._load_model()
        batch_size = self._settings.embedding_batch_size
        all_embeddings: list[npt.NDArray[np.float32]] = []

        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            embeddings: npt.NDArray[np.float32] = model.encode(
                chunk, convert_to_numpy=True, show_progress_bar=False
            )
            all_embeddings.append(embeddings.astype(np.float32))

        return np.vstack(all_embeddings)

    @property
    def dimension(self) -> int:
        """The embedding dimension from settings."""
        return self._settings.embedding_dimension
