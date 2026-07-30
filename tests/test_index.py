from collections.abc import Sequence

import numpy as np
import pytest

from word_neighbors.config import TASK_PREFIX
from word_neighbors.embedding_profile import EmbeddingProfile
from word_neighbors.index import (
    IndexPaths,
    build_index,
    load_index,
    prepare_words,
)
from word_neighbors.vocabulary import write_vocabulary


class FailingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("simulated interruption")
        return np.asarray([[1.0, index + 1.0] for index, _ in enumerate(texts)])


class RecordingEmbedder:
    def __init__(self):
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.texts.extend(texts)
        return np.asarray(
            [[index + 1.0, 1.0] for index, _ in enumerate(texts)],
            dtype=np.float32,
        )


def test_build_resumes_and_finalizes(tmp_path):
    words = ["a", "b", "c", "d", "e"]
    paths = IndexPaths(tmp_path)
    write_vocabulary(paths.vocabulary, words)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_index(
            paths=paths,
            words=words,
            embedder=FailingEmbedder(),
            batch_size=2,
        )

    assert paths.partial_embeddings.exists()
    assert paths.progress.exists()

    resume = RecordingEmbedder()
    metadata = build_index(
        paths=paths,
        words=words,
        embedder=resume,
        batch_size=2,
    )

    assert resume.texts == [
        TASK_PREFIX + "c",
        TASK_PREFIX + "d",
        TASK_PREFIX + "e",
    ]
    assert metadata["status"] == "complete"
    assert metadata["completed"] == 5
    assert paths.embeddings.exists()
    assert not paths.partial_embeddings.exists()
    assert not paths.progress.exists()

    loaded_words, matrix, loaded_metadata = load_index(paths)
    assert loaded_words == words
    assert matrix.shape == (5, 2)
    np.testing.assert_allclose(
        np.linalg.norm(matrix, axis=1),
        np.ones(5),
        rtol=1e-6,
    )
    assert loaded_metadata == metadata


def test_load_rejects_changed_vocabulary(tmp_path):
    words = ["a", "b"]
    paths = IndexPaths(tmp_path)
    write_vocabulary(paths.vocabulary, words)
    build_index(
        paths=paths,
        words=words,
        embedder=RecordingEmbedder(),
        batch_size=2,
    )
    write_vocabulary(paths.vocabulary, ["a", "c"])

    with pytest.raises(RuntimeError, match="does not match"):
        load_index(paths)


def test_completed_index_can_be_extended_without_reembedding_prefix(tmp_path):
    paths = IndexPaths(tmp_path)
    initial_words = ["a", "b"]
    write_vocabulary(paths.vocabulary, initial_words)
    build_index(
        paths=paths,
        words=initial_words,
        embedder=RecordingEmbedder(),
        batch_size=2,
    )
    original_matrix = np.load(paths.embeddings).copy()

    expanded_words = prepare_words(
        paths,
        4,
        lambda _: ["a", "b", "c", "d"],
    )
    extension = RecordingEmbedder()
    metadata = build_index(
        paths=paths,
        words=expanded_words,
        embedder=extension,
        batch_size=2,
    )

    assert extension.texts == [TASK_PREFIX + "c", TASK_PREFIX + "d"]
    assert metadata["word_count"] == 4
    assert not paths.partial_vocabulary.exists()
    loaded_words, expanded_matrix, _ = load_index(paths)
    assert loaded_words == ["a", "b", "c", "d"]
    np.testing.assert_allclose(expanded_matrix[:2], original_matrix)


def test_index_uses_and_persists_selected_embedding_profile(tmp_path):
    words = ["alpha", "beta"]
    paths = IndexPaths(tmp_path)
    write_vocabulary(paths.vocabulary, words)
    profile = EmbeddingProfile(
        provider="ollama",
        model="custom-embed:latest",
        model_digest="sha256:model",
        prompt_preset="custom",
        index_template="document: {text}",
        query_template="query: {text}",
        requested_dimensions=2,
        actual_dimensions=2,
    )
    embedder = RecordingEmbedder()

    metadata = build_index(
        paths=paths,
        words=words,
        embedder=embedder,
        batch_size=2,
        profile=profile,
    )

    assert embedder.texts == ["document: alpha", "document: beta"]
    assert metadata["dimensions"] == 2
    assert metadata["embedding_profile"] == profile.to_metadata()
    _, _, loaded_metadata = load_index(
        paths,
        expected_profile=profile,
    )
    assert loaded_metadata == metadata


def test_profile_dimensions_are_inferred_not_hardcoded(tmp_path):
    words = ["alpha"]
    paths = IndexPaths(tmp_path)
    write_vocabulary(paths.vocabulary, words)
    profile = EmbeddingProfile(
        provider="ollama",
        model="five-dimensional:latest",
        model_digest="sha256:model",
        prompt_preset="plain",
        index_template="{text}",
        query_template="{text}",
        requested_dimensions=None,
        actual_dimensions=5,
    )

    class FiveDimensionalEmbedder:
        def embed(self, texts):
            return np.ones((len(texts), 5), dtype=np.float32)

    metadata = build_index(
        paths=paths,
        words=words,
        embedder=FiveDimensionalEmbedder(),
        batch_size=1,
        profile=profile,
    )

    assert metadata["dimensions"] == 5
    assert np.load(paths.embeddings, mmap_mode="r").shape == (1, 5)
