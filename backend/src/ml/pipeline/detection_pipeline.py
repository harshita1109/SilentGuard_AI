from __future__ import annotations

from backend.src.core.config import Settings
from backend.src.ml.embeddings.embedder import Embedder


class DetectionPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = Embedder(settings=settings)

    def load_baseline(self) -> None:
        pass

    def detect(self, text: str) -> dict:
        embedding = self.embedder.embed(text)
        return {"embedding": embedding.tolist(), "status": "ok"}

    def detect_batch(self, texts: list[str]) -> dict:
        embeddings = self.embedder.embed_batch(texts)
        return {"embeddings": embeddings.tolist(), "status": "ok"}
