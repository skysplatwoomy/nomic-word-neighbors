from collections.abc import Sequence

import numpy as np
from usearch.index import Index

from word_neighbors.definition_index import (
    build_definition_index,
    load_definition_index,
)
from word_neighbors.embedding_profile import EmbeddingProfile

from .test_semantic import build_catalog_fixture


class ThreeDimensionalEmbedder:
    def __init__(self):
        self.offset = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for _ in texts:
            index = self.offset
            self.offset += 1
            rows.append([index + 1.0, 1.0, 0.5])
        return np.asarray(rows, dtype=np.float32)


def test_definition_index_infers_and_persists_dimensions(tmp_path):
    _, catalog = build_catalog_fixture(tmp_path)

    metadata = build_definition_index(
        catalog=catalog,
        embedder=ThreeDimensionalEmbedder(),
        batch_size=2,
    )
    vectors, graph, loaded_metadata = load_definition_index(catalog)

    assert metadata["dimensions"] == 3
    assert loaded_metadata == metadata
    assert vectors.shape == (catalog.sense_count, 3)
    assert vectors.dtype == np.float16
    assert len(graph) == catalog.sense_count
    assert int(graph.ndim) == 3


class ChangingDimensionsEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        dimensions = 3 if self.calls == 1 else 4
        return np.ones((len(texts), dimensions), dtype=np.float32)


def test_definition_index_rejects_dimension_changes(tmp_path):
    _, catalog = build_catalog_fixture(tmp_path)

    with np.testing.assert_raises_regex(RuntimeError, "dimensions changed"):
        build_definition_index(
            catalog=catalog,
            embedder=ChangingDimensionsEmbedder(),
            batch_size=2,
        )


def test_definition_index_uses_profile_without_headword_leakage(tmp_path):
    words, catalog = build_catalog_fixture(tmp_path)
    profile = EmbeddingProfile(
        provider="ollama",
        model="custom-embed:latest",
        model_digest="sha256:model",
        prompt_preset="custom",
        index_template="document: {text}",
        query_template="query: {text}",
        requested_dimensions=3,
        actual_dimensions=3,
    )

    class RecordingEmbedder(ThreeDimensionalEmbedder):
        def __init__(self):
            super().__init__()
            self.prompts = []

        def embed(self, texts):
            self.prompts.extend(texts)
            return super().embed(texts)

    embedder = RecordingEmbedder()
    index_dir = tmp_path / "model-index"
    metadata = build_definition_index(
        catalog=catalog,
        embedder=embedder,
        batch_size=2,
        profile=profile,
        index_data_dir=index_dir,
    )

    assert all(
        prompt.startswith("document: part of speech:")
        for prompt in embedder.prompts
    )
    assert all(
        f"definition: {word}" not in prompt
        for word in words
        for prompt in embedder.prompts
    )
    assert metadata["embedding_profile"] == profile.to_metadata()
    vectors, _, _ = load_definition_index(
        catalog,
        index_data_dir=index_dir,
        expected_profile=profile,
    )
    assert vectors.shape[1] == profile.actual_dimensions


def test_hnsw_mean_top_thirty_candidate_recall_is_at_least_95_percent():
    random = np.random.default_rng(20260730)
    vectors = random.normal(size=(10_000, 64)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[random.choice(len(vectors), size=25, replace=False)]
    index = Index(
        ndim=64,
        metric="cos",
        dtype="f16",
        connectivity=16,
        expansion_add=128,
        expansion_search=128,
    )
    index.add(
        np.arange(len(vectors), dtype=np.uint64),
        vectors,
        threads=1,
    )

    matches = index.search(queries, count=30, threads=1)
    recalls = []
    for query, approximate in zip(
        queries,
        matches.keys,
        strict=True,
    ):
        exact = set(
            np.argpartition(vectors @ query, -30)[-30:].tolist()
        )
        recalls.append(
            len(exact.intersection(map(int, approximate))) / 30
        )

    assert float(np.mean(recalls)) >= 0.95
