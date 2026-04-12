from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import numpy.typing as npt

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """A single nearest-neighbor search result."""

    distance: float
    index: int
    metadata: dict | None = None


class VectorStore:
    """FAISS-based vector store with persistence and metadata support.

    Uses IndexFlatL2 for exact L2 (Euclidean) distance search.
    Metadata is stored in a parallel list alongside the FAISS index.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        dim = self._settings.embedding_dimension
        self._index: faiss.IndexFlatL2 = faiss.IndexFlatL2(dim)
        self._metadata: list[dict] = []

    @property
    def count(self) -> int:
        """Number of vectors in the store."""
        return self._index.ntotal

    def add(self, embedding: npt.NDArray[np.float32], metadata: dict | None = None) -> None:
        """Add a single embedding with optional metadata."""
        vec = np.atleast_2d(embedding).astype(np.float32)
        self._index.add(vec)
        self._metadata.append(metadata or {})

    def add_batch(
        self,
        embeddings: npt.NDArray[np.float32],
        metadata_list: list[dict] | None = None,
    ) -> None:
        """Add multiple embeddings at once. Much faster than repeated add() calls."""
        vecs = np.atleast_2d(embeddings).astype(np.float32)
        n = vecs.shape[0]

        if metadata_list is not None and len(metadata_list) != n:
            raise ValueError(
                f"metadata_list length ({len(metadata_list)}) != embeddings count ({n})"
            )

        self._index.add(vecs)

        if metadata_list is not None:
            self._metadata.extend(metadata_list)
        else:
            self._metadata.extend({} for _ in range(n))

    def search(self, embedding: npt.NDArray[np.float32], k: int = 3) -> list[SearchResult]:
        """Search for the k nearest neighbors.

        Returns a list of SearchResult sorted by distance (ascending).
        Returns empty list if the store is empty.
        """
        if self.count == 0:
            return []

        k = min(k, self.count)
        vec = np.atleast_2d(embedding).astype(np.float32)
        distances, indices = self._index.search(vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            idx_int = int(idx)
            results.append(
                SearchResult(
                    distance=float(dist),
                    index=idx_int,
                    metadata=self._metadata[idx_int] if idx_int < len(self._metadata) else None,
                )
            )
        return results

    def save(self, path: Path | None = None) -> None:
        """Persist the FAISS index and metadata to disk."""
        save_dir = path or self._settings.vector_store_path
        save_dir.mkdir(parents=True, exist_ok=True)

        index_path = save_dir / "index.faiss"
        meta_path = save_dir / "metadata.npy"

        faiss.write_index(self._index, str(index_path))
        np.save(str(meta_path), np.array(self._metadata, dtype=object), allow_pickle=True)
        logger.info("Vector store saved to %s (%d vectors)", save_dir, self.count)

    def load(self, path: Path | None = None) -> None:
        """Load a previously saved FAISS index and metadata from disk."""
        load_dir = path or self._settings.vector_store_path
        index_path = load_dir / "index.faiss"
        meta_path = load_dir / "metadata.npy"

        if not index_path.exists():
            raise FileNotFoundError(f"No FAISS index found at {index_path}")

        self._index = faiss.read_index(str(index_path))

        if meta_path.exists():
            self._metadata = list(np.load(str(meta_path), allow_pickle=True))
        else:
            self._metadata = [{} for _ in range(self._index.ntotal)]

        logger.info("Vector store loaded from %s (%d vectors)", load_dir, self.count)

    def clear(self) -> None:
        """Reset the store to empty."""
        dim = self._settings.embedding_dimension
        self._index = faiss.IndexFlatL2(dim)
        self._metadata = []
