import numpy as np
import pytest

from word_neighbors.search import nearest_words


def test_nearest_words_ranks_scores_and_excludes_query():
    words = ["east", "query", "north", "west", "south"]
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.8, 0.2],
            [-1.0, 0.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    results = nearest_words(
        words=words,
        embeddings=embeddings,
        query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
        vocabulary_size=5,
        top_k=3,
        query_word="query",
    )

    assert [result.word for result in results] == ["east", "north", "south"]
    assert [result.score for result in results] == sorted(
        [result.score for result in results], reverse=True
    )


def test_nearest_words_respects_vocabulary_slice():
    words = ["a", "b", "c"]
    embeddings = np.eye(3, dtype=np.float32)

    results = nearest_words(
        words=words,
        embeddings=embeddings,
        query_vector=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        vocabulary_size=2,
        top_k=10,
    )

    assert {result.word for result in results} == {"a", "b"}


def test_nearest_words_rejects_invalid_size():
    with pytest.raises(ValueError, match="vocabulary_size"):
        nearest_words(
            words=["a"],
            embeddings=np.ones((1, 2), dtype=np.float32),
            query_vector=np.ones(2, dtype=np.float32),
            vocabulary_size=2,
            top_k=1,
        )
