from __future__ import annotations

import numpy as np
import pytest

from backend.src.core.config import Settings
from backend.src.ml.embeddings.vector_store import SearchResult, VectorStore


@pytest.fixture()
def settings() -> Settings:
    return Settings(embedding_dimension=4)


@pytest.fixture()
def store(settings: Settings) -> VectorStore:
    return VectorStore(settings=settings)


def _random_vec(dim: int = 4) -> np.ndarray:
    return np.random.rand(dim).astype(np.float32)


class TestVectorStoreAdd:
    def test_add_single_increments_count(self, store: VectorStore) -> None:
        assert store.count == 0
        store.add(_random_vec())
        assert store.count == 1

    def test_add_batch(self, store: VectorStore) -> None:
        vecs = np.random.rand(10, 4).astype(np.float32)
        store.add_batch(vecs)
        assert store.count == 10

    def test_add_batch_with_metadata(self, store: VectorStore) -> None:
        vecs = np.random.rand(3, 4).astype(np.float32)
        meta = [{"id": i} for i in range(3)]
        store.add_batch(vecs, metadata_list=meta)
        assert store.count == 3

    def test_add_batch_metadata_length_mismatch_raises(self, store: VectorStore) -> None:
        vecs = np.random.rand(3, 4).astype(np.float32)
        meta = [{"id": 0}]
        with pytest.raises(ValueError, match="metadata_list length"):
            store.add_batch(vecs, metadata_list=meta)


class TestVectorStoreSearch:
    def test_search_returns_results(self, store: VectorStore) -> None:
        vecs = np.random.rand(5, 4).astype(np.float32)
        store.add_batch(vecs)
        results = store.search(vecs[0], k=3)
        assert len(results) == 3
        assert isinstance(results[0], SearchResult)
        # First result should be the vector itself (distance ~0)
        assert results[0].distance == pytest.approx(0.0, abs=1e-5)

    def test_search_empty_store_returns_empty(self, store: VectorStore) -> None:
        results = store.search(_random_vec(), k=3)
        assert results == []

    def test_search_k_larger_than_count(self, store: VectorStore) -> None:
        store.add(_random_vec())
        results = store.search(_random_vec(), k=10)
        assert len(results) == 1

    def test_search_returns_metadata(self, store: VectorStore) -> None:
        vec = _random_vec()
        store.add(vec, metadata={"label": "test"})
        results = store.search(vec, k=1)
        assert results[0].metadata == {"label": "test"}


class TestVectorStorePersistence:
    def test_save_and_load_round_trip(self, store: VectorStore, tmp_path) -> None:
        vecs = np.random.rand(5, 4).astype(np.float32)
        meta = [{"idx": i} for i in range(5)]
        store.add_batch(vecs, metadata_list=meta)
        store.save(path=tmp_path)

        new_store = VectorStore(settings=Settings(embedding_dimension=4))
        new_store.load(path=tmp_path)
        assert new_store.count == 5

        results = new_store.search(vecs[0], k=1)
        assert results[0].distance == pytest.approx(0.0, abs=1e-5)
        assert results[0].metadata == {"idx": 0}

    def test_load_missing_index_raises(self, store: VectorStore, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            store.load(path=tmp_path)


class TestVectorStoreClear:
    def test_clear_resets_store(self, store: VectorStore) -> None:
        store.add(_random_vec())
        assert store.count == 1
        store.clear()
        assert store.count == 0
        assert store.search(_random_vec()) == []
