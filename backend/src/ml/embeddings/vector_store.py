from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.src.core.config import Settings


@dataclass
class SearchResult:
    vector: np.ndarray
    distance: float
    metadata: dict


class VectorStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.vectors: list[np.ndarray] = []
        self.metadata_list: list[dict] = []

    @property
    def count(self) -> int:
        return len(self.vectors)

    def add(self, vector: np.ndarray, metadata: dict | None = None) -> None:
        self.vectors.append(vector)
        self.metadata_list.append(metadata or {})

    def add_batch(self, vectors: np.ndarray, metadata_list: list[dict] | None = None) -> None:
        if metadata_list is not None and len(vectors) != len(metadata_list):
            raise ValueError("metadata_list length must match vectors length")
        for i, vec in enumerate(vectors):
            meta = metadata_list[i] if metadata_list else None
            self.add(vec, meta)

    def search(self, query: np.ndarray, k: int = 5) -> list[SearchResult]:
        if not self.vectors:
            return []

        vectors_array = np.array(self.vectors)
        distances = np.linalg.norm(vectors_array - query, axis=1)
        k = min(k, len(distances))
        kth = k - 1
        top_k_indices = np.argpartition(distances, kth)[:k]
        top_k_indices = top_k_indices[np.argsort(distances[top_k_indices])]

        results = []
        for idx in top_k_indices:
            results.append(
                SearchResult(
                    vector=self.vectors[idx],
                    distance=float(distances[idx]),
                    metadata=self.metadata_list[idx],
                )
            )
        return results

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        vectors_array = np.array(self.vectors)
        np.save(path / "vectors.npy", vectors_array)
        with open(path / "metadata.json", "w") as f:
            json.dump(self.metadata_list, f)

    def load(self, path: Path | str) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No data found at {path}")
        self.vectors = list(np.load(path / "vectors.npy"))
        with open(path / "metadata.json", "r") as f:
            self.metadata_list = json.load(f)

    def clear(self) -> None:
        self.vectors.clear()
        self.metadata_list.clear()
