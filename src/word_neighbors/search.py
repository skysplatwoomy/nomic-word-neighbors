from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Neighbor:
    word: str
    score: float


def nearest_words(
    *,
    words: list[str],
    embeddings: np.ndarray,
    query_vector: np.ndarray,
    vocabulary_size: int,
    top_k: int,
    query_word: str | None = None,
) -> list[Neighbor]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not 0 < vocabulary_size <= len(words):
        raise ValueError(
            f"vocabulary_size must be between 1 and {len(words):,}"
        )

    query = np.asarray(query_vector, dtype=np.float32).reshape(-1).copy()
    if embeddings.ndim != 2 or embeddings.shape[0] != len(words):
        raise ValueError("Embedding matrix and vocabulary lengths do not match.")
    if embeddings.shape[1] != query.shape[0]:
        raise ValueError("Query and index embedding dimensions do not match.")

    norm = float(np.linalg.norm(query))
    if norm == 0:
        raise ValueError("Query embedding has zero length.")
    query /= norm
    scores = np.asarray(embeddings[:vocabulary_size] @ query)

    if query_word is not None:
        for index, word in enumerate(words[:vocabulary_size]):
            if word == query_word:
                scores[index] = -np.inf

    available = int(np.isfinite(scores).sum())
    count = min(top_k, available)
    if count == 0:
        return []

    candidate_indices = np.argpartition(scores, -count)[-count:]
    ranked_indices = candidate_indices[
        np.argsort(scores[candidate_indices])[::-1]
    ]
    return [
        Neighbor(word=words[index], score=float(scores[index]))
        for index in ranked_indices
    ]
