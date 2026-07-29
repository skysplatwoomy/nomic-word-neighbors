from collections.abc import Sequence

import numpy as np
import pytest

from word_neighbors.config import TASK_PREFIX
from word_neighbors.index import (
    IndexPaths,
    build_index,
    load_index,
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
