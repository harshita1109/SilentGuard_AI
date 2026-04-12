from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger
from backend.app.ml.embeddings.embedder import Embedder
from backend.app.ml.embeddings.vector_store import VectorStore

logger = get_logger(__name__)


class DetectionPipeline:
    """Orchestrates embedding generation and vector search for anomaly detection.

    Dependencies (Embedder, VectorStore) are injected via the constructor,
    making this class fully testable without loading real models.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder or Embedder(self._settings)
        self._store = store or VectorStore(self._settings)

    @property
    def store(self) -> VectorStore:
        return self._store

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def load_baseline(self, data_path: Path | None = None) -> int:
        """Load baseline data from a JSON file and populate the vector store.

        Returns the number of records loaded.
        """
        path = data_path or self._settings.raw_data_path

        logger.info("Loading baseline data from %s", path)
        with open(path) as f:
            records = json.load(f)

        texts = [record["output"] for record in records]
        metadata_list = [
            {"input": record.get("input", ""), "label": record.get("label")} for record in records
        ]

        embeddings = self._embedder.embed_batch(texts)
        self._store.add_batch(embeddings, metadata_list)

        logger.info("Loaded %d baseline records into vector store", len(records))
        return len(records)

    def score_output(self, output: str, k: int = 3) -> float:
        """Compute an anomaly score for a single output string.

        Returns the mean L2 distance to the k nearest neighbors.
        Higher score = more anomalous.
        """
        embedding = self._embedder.embed(output)
        results = self._store.search(embedding, k=k)

        if not results:
            return 0.0

        return float(np.mean([r.distance for r in results]))
