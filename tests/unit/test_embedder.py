from __future__ import annotations

import numpy as np

from backend.src.core.config import Settings
from backend.src.ml.embeddings.embedder import Embedder


class TestEmbedder:
    def test_embed_returns_correct_shape(
        self, real_embedder: Embedder, real_settings: Settings
    ) -> None:
        result = real_embedder.embed("test sentence")
        assert isinstance(result, np.ndarray)
        assert result.shape == (real_settings.embedding_dimension,)
        assert result.dtype == np.float32

    def test_embed_batch_returns_correct_shape(
        self, real_embedder: Embedder, real_settings: Settings
    ) -> None:
        texts = ["first sentence", "second sentence", "third sentence"]
        result = real_embedder.embed_batch(texts)
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, real_settings.embedding_dimension)
        assert result.dtype == np.float32

    def test_embed_batch_empty_list(self, real_embedder: Embedder, real_settings: Settings) -> None:
        result = real_embedder.embed_batch([])
        assert result.shape == (0, real_settings.embedding_dimension)

    def test_similar_texts_closer_than_dissimilar(self, real_embedder: Embedder) -> None:
        e1 = real_embedder.embed("artificial intelligence")
        e2 = real_embedder.embed("machine learning AI")
        e3 = real_embedder.embed("banana smoothie recipe")

        dist_similar = float(np.linalg.norm(e1 - e2))
        dist_different = float(np.linalg.norm(e1 - e3))
        assert dist_similar < dist_different

    def test_lazy_loading(self) -> None:
        """Model should not be loaded until first embed call."""
        embedder = Embedder()
        assert embedder._model is None
        embedder.embed("trigger load")
        assert embedder._model is not None
