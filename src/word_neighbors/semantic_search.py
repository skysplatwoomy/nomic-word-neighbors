from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from usearch.index import Index

from .semantic import SemanticCatalog, SenseRecord

RANKING_MODES = ("word", "definition", "hybrid")
HYBRID_DEFINITION_WEIGHT = 0.8
MAX_ANN_CANDIDATES_PER_SENSE = 4_096


@dataclass(frozen=True)
class SemanticNeighbor:
    word: str
    score: float
    family_id: int
    query_sense_id: int | None
    candidate_sense_id: int | None
    query_fallback: bool


@dataclass(frozen=True)
class _RankedFamily:
    score: float
    family_id: int
    query_sense_id: int | None
    candidate_sense_id: int | None
    member_ids: tuple[int, ...]


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    rows = np.asarray(values, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot compare zero-length semantic vectors.")
    return rows / norms


def _top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    count = min(max(0, count), len(scores))
    if count == 0:
        return np.empty(0, dtype=np.int64)
    candidates = np.argpartition(scores, -count)[-count:]
    return candidates[np.argsort(scores[candidates])[::-1]]


def _batch_match_keys(matches) -> list[np.ndarray]:
    keys = np.asarray(matches.keys)
    if keys.ndim == 1:
        keys = keys.reshape(1, -1)
    counts = getattr(matches, "counts", None)
    if counts is None:
        return [row for row in keys]
    return [
        row[: int(count)]
        for row, count in zip(keys, np.asarray(counts), strict=True)
    ]


def _family_is_available(
    catalog: SemanticCatalog,
    family_id: int,
    vocabulary_size: int,
) -> bool:
    members = catalog.word_ids_for_family(family_id)
    return bool(np.any(members < vocabulary_size))


def _definition_candidates(
    *,
    graph: Index,
    query_vectors: np.ndarray,
    catalog: SemanticCatalog,
    vocabulary_size: int,
    top_k: int,
) -> set[int]:
    target = max(600, 20 * top_k)
    count = min(
        max(64, 4 * top_k),
        catalog.sense_count,
    )
    families: set[int] = set()
    while count:
        matches = graph.search(query_vectors, count=count)
        for row in _batch_match_keys(matches):
            for key in row:
                sense_id = int(key)
                if not 0 <= sense_id < catalog.sense_count:
                    continue
                family_id = int(catalog.sense_family_ids[sense_id])
                if _family_is_available(
                    catalog,
                    family_id,
                    vocabulary_size,
                ):
                    families.add(family_id)
        if (
            len(families) >= target
            or count >= min(
                MAX_ANN_CANDIDATES_PER_SENSE,
                catalog.sense_count,
            )
        ):
            break
        count = min(
            count * 2,
            MAX_ANN_CANDIDATES_PER_SENSE,
            catalog.sense_count,
        )
    return families


def nearest_semantic_words(
    *,
    words: list[str],
    word_embeddings: np.ndarray,
    raw_query_vector: np.ndarray,
    vocabulary_size: int,
    top_k: int,
    query_word: str,
    ranking_mode: str,
    catalog: SemanticCatalog,
    definition_vectors: np.ndarray,
    graph: Index,
    word_id_by_value: dict[str, int] | None = None,
    balance_senses: bool = True,
    supplied_query_vectors: np.ndarray | None = None,
    supplied_query_sense_ids: np.ndarray | None = None,
) -> list[SemanticNeighbor]:
    if ranking_mode not in {"definition", "hybrid"}:
        raise ValueError("Semantic search requires definition or hybrid mode.")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not 0 < vocabulary_size <= len(words):
        raise ValueError("Invalid vocabulary size.")
    if catalog.word_count != len(words):
        raise ValueError("Semantic catalog and vocabulary lengths do not match.")
    if word_embeddings.shape[0] != len(words):
        raise ValueError("Word matrix and vocabulary lengths do not match.")
    if definition_vectors.shape[0] != catalog.sense_count:
        raise ValueError("Definition matrix and catalog lengths do not match.")

    raw_query = _normalize_rows(np.asarray(raw_query_vector))[0]
    if word_embeddings.shape[1] != raw_query.shape[0]:
        raise ValueError("Raw query and word-vector dimensions do not match.")
    if definition_vectors.shape[1] != raw_query.shape[0]:
        raise ValueError(
            "Raw query and definition-vector dimensions do not match."
        )

    if word_id_by_value is None:
        word_id_by_value = {
            word: index for index, word in enumerate(words)
        }
    query_word_id = word_id_by_value.get(query_word)
    if (supplied_query_vectors is None) != (
        supplied_query_sense_ids is None
    ):
        raise ValueError(
            "Supplied query vectors and sense ids must be provided together."
        )
    if supplied_query_vectors is not None:
        query_vectors = _normalize_rows(supplied_query_vectors)
        query_sense_ids = np.asarray(
            supplied_query_sense_ids,
            dtype=np.int64,
        )
        if len(query_vectors) != len(query_sense_ids):
            raise ValueError(
                "Supplied query vectors and sense ids must have equal lengths."
            )
        if not len(query_sense_ids):
            raise ValueError("At least one supplied query sense is required.")
        if query_vectors.shape[1] != raw_query.shape[0]:
            raise ValueError(
                "Supplied query and definition-vector dimensions do not match."
            )
        query_fallback = False
    else:
        query_sense_ids = (
            catalog.sense_ids_for_word(query_word_id)
            if query_word_id is not None
            else np.empty(0, dtype=np.int32)
        )
        query_fallback = len(query_sense_ids) == 0
        if query_fallback:
            query_vectors = raw_query.reshape(1, -1)
        else:
            query_vectors = _normalize_rows(
                definition_vectors[query_sense_ids]
            )

    candidate_families = _definition_candidates(
        graph=graph,
        query_vectors=query_vectors,
        catalog=catalog,
        vocabulary_size=vocabulary_size,
        top_k=top_k,
    )

    word_scores = np.asarray(
        word_embeddings[:vocabulary_size] @ raw_query,
        dtype=np.float32,
    )
    if ranking_mode == "hybrid":
        word_pool_size = min(
            vocabulary_size,
            max(600, 20 * top_k),
        )
        for word_id in _top_indices(word_scores, word_pool_size):
            for family_id in catalog.family_ids_for_word(int(word_id)):
                candidate_families.add(int(family_id))

    excluded_families = (
        {
            int(family_id)
            for family_id in catalog.family_ids_for_word(query_word_id)
        }
        if query_word_id is not None
        else set()
    )
    candidate_families.difference_update(excluded_families)

    ranked: list[_RankedFamily] = []
    for family_id in candidate_families:
        member_ids = [
            int(word_id)
            for word_id in catalog.word_ids_for_family(family_id)
            if int(word_id) < vocabulary_size
        ]
        if not member_ids:
            continue
        member_ids.sort(key=lambda value: float(word_scores[value]), reverse=True)
        family_word_score = max(float(word_scores[value]) for value in member_ids)
        canonical_word_id = word_id_by_value.get(catalog.families[family_id])
        if canonical_word_id in member_ids:
            member_ids.remove(canonical_word_id)
            member_ids.insert(0, canonical_word_id)

        candidate_sense_ids = catalog.sense_ids_for_family(family_id)
        if len(candidate_sense_ids):
            candidates = _normalize_rows(
                definition_vectors[candidate_sense_ids]
            )
            similarities = query_vectors @ candidates.T
            if balance_senses and not query_fallback:
                query_rows = range(len(query_sense_ids))
            else:
                flat_index = int(np.argmax(similarities))
                query_row, _ = np.unravel_index(
                    flat_index,
                    similarities.shape,
                )
                query_rows = (int(query_row),)
            for query_row in query_rows:
                candidate_column = int(
                    np.argmax(similarities[query_row])
                )
                definition_score = float(
                    similarities[query_row, candidate_column]
                )
                score = (
                    definition_score
                    if ranking_mode == "definition"
                    else (
                        HYBRID_DEFINITION_WEIGHT * definition_score
                        + (
                            1.0 - HYBRID_DEFINITION_WEIGHT
                        ) * family_word_score
                    )
                )
                ranked.append(
                    _RankedFamily(
                        score=score,
                        family_id=family_id,
                        query_sense_id=(
                            None
                            if query_fallback
                            else int(query_sense_ids[query_row])
                        ),
                        candidate_sense_id=int(
                            candidate_sense_ids[candidate_column]
                        ),
                        member_ids=tuple(member_ids),
                    )
                )
        elif ranking_mode == "definition":
            continue
        else:
            ranked.append(
                _RankedFamily(
                    score=family_word_score,
                    family_id=family_id,
                    query_sense_id=None,
                    candidate_sense_id=None,
                    member_ids=tuple(member_ids),
                )
            )

    ranked.sort(key=lambda value: value.score, reverse=True)
    results: list[SemanticNeighbor] = []
    used_words: set[int] = set()

    used_families: set[int] = set()

    def add_result(candidate: _RankedFamily) -> bool:
        if candidate.family_id in used_families:
            return False
        representative = next(
            (
                word_id
                for word_id in candidate.member_ids
                if word_id not in used_words
                and words[word_id] != query_word
            ),
            None,
        )
        if representative is None:
            return False
        used_words.add(representative)
        used_families.add(candidate.family_id)
        results.append(
            SemanticNeighbor(
                word=words[representative],
                score=candidate.score,
                family_id=candidate.family_id,
                query_sense_id=candidate.query_sense_id,
                candidate_sense_id=candidate.candidate_sense_id,
                query_fallback=(
                    query_fallback
                    or candidate.candidate_sense_id is None
                ),
            )
        )
        return True

    if balance_senses and not query_fallback:
        query_order = [int(sense_id) for sense_id in query_sense_ids]
        buckets = {
            sense_id: [
                candidate
                for candidate in ranked
                if candidate.query_sense_id == sense_id
            ]
            for sense_id in query_order
        }
        positions = {sense_id: 0 for sense_id in query_order}
        while len(results) < top_k:
            made_progress = False
            for sense_id in query_order:
                bucket = buckets[sense_id]
                while positions[sense_id] < len(bucket):
                    candidate = bucket[positions[sense_id]]
                    positions[sense_id] += 1
                    if add_result(candidate):
                        made_progress = True
                        break
                if len(results) == top_k:
                    break
            if not made_progress:
                break

    for candidate in ranked:
        if len(results) == top_k:
            break
        add_result(candidate)
    return results


def sense_excerpt(record: SenseRecord, limit: int = 72) -> str:
    prefix = record.label
    text = f"{prefix} · {record.gloss}" if prefix else record.gloss
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"
