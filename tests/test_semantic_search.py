import json

import numpy as np
from usearch.index import Index

from word_neighbors.semantic import SemanticCatalog
from word_neighbors.semantic_search import nearest_semantic_words


def _csr(rows):
    offsets = [0]
    values = []
    for row in rows:
        values.extend(row)
        offsets.append(len(values))
    return (
        np.asarray(offsets, dtype=np.int64),
        np.asarray(values, dtype=np.int32),
    )


def _catalog(tmp_path):
    # Words: query has two senses, fruit and technology have one each,
    # undefined has no semantic sense.
    word_family_offsets, word_family_ids = _csr([[0], [1], [2], [3]])
    family_word_offsets, family_word_ids = _csr([[0], [1], [2], [3]])
    word_sense_offsets, word_sense_ids = _csr([[0, 1], [2], [3], []])
    family_sense_offsets, family_sense_ids = _csr(
        [[0, 1], [2], [3], []]
    )
    payloads = [
        ("noun", "a kind of fruit"),
        ("noun", "a software operation"),
        ("noun", "an edible fruit"),
        ("noun", "a computing technique"),
    ]
    offsets = np.zeros(len(payloads) + 1, dtype=np.uint64)
    senses = tmp_path / "definition_senses.jsonl"
    with senses.open("wb") as output:
        for sense_id, (pos, gloss) in enumerate(payloads):
            offsets[sense_id] = output.tell()
            output.write(
                (
                    json.dumps(
                        {
                            "sense_id": sense_id,
                            "family_id": [0, 0, 1, 2][sense_id],
                            "part_of_speech": pos,
                            "labels": [],
                            "gloss": gloss,
                        }
                    )
                    + "\n"
                ).encode()
            )
        offsets[-1] = output.tell()
    return SemanticCatalog(
        data_dir=tmp_path,
        word_count=4,
        families=("query", "fruit", "technology", "undefined"),
        sense_count=4,
        word_family_offsets=word_family_offsets,
        word_family_ids=word_family_ids,
        family_word_offsets=family_word_offsets,
        family_word_ids=family_word_ids,
        word_sense_offsets=word_sense_offsets,
        word_sense_ids=word_sense_ids,
        family_sense_offsets=family_sense_offsets,
        family_sense_ids=family_sense_ids,
        sense_family_ids=np.asarray([0, 0, 1, 2], dtype=np.int32),
        sense_line_offsets=offsets,
    )


def _graph(vectors):
    graph = Index(
        ndim=vectors.shape[1],
        metric="cos",
        dtype="f16",
        connectivity=16,
        expansion_add=128,
        expansion_search=128,
    )
    graph.add(np.arange(len(vectors), dtype=np.uint64), vectors)
    return graph


def _balance_catalog(tmp_path):
    words = ["query", "fruita", "fruitb", "technology", "undefined"]
    word_family_offsets, word_family_ids = _csr(
        [[0], [1], [2], [3], [4]]
    )
    family_word_offsets, family_word_ids = _csr(
        [[0], [1], [2], [3], [4]]
    )
    word_sense_offsets, word_sense_ids = _csr(
        [[0, 1], [2], [3], [4], []]
    )
    family_sense_offsets, family_sense_ids = _csr(
        [[0, 1], [2], [3], [4], []]
    )
    glosses = [
        "a kind of fruit",
        "a software operation",
        "the first edible fruit",
        "the second edible fruit",
        "a computing technique",
    ]
    sense_families = [0, 0, 1, 2, 3]
    offsets = np.zeros(len(glosses) + 1, dtype=np.uint64)
    senses = tmp_path / "definition_senses.jsonl"
    with senses.open("wb") as output:
        for sense_id, gloss in enumerate(glosses):
            offsets[sense_id] = output.tell()
            output.write(
                (
                    json.dumps(
                        {
                            "sense_id": sense_id,
                            "family_id": sense_families[sense_id],
                            "part_of_speech": "noun",
                            "labels": [],
                            "gloss": gloss,
                        }
                    )
                    + "\n"
                ).encode()
            )
        offsets[-1] = output.tell()
    return words, SemanticCatalog(
        data_dir=tmp_path,
        word_count=len(words),
        families=tuple(words),
        sense_count=len(glosses),
        word_family_offsets=word_family_offsets,
        word_family_ids=word_family_ids,
        family_word_offsets=family_word_offsets,
        family_word_ids=family_word_ids,
        word_sense_offsets=word_sense_offsets,
        word_sense_ids=word_sense_ids,
        family_sense_offsets=family_sense_offsets,
        family_sense_ids=family_sense_ids,
        sense_family_ids=np.asarray(sense_families, dtype=np.int32),
        sense_line_offsets=offsets,
    )


def test_semantic_search_uses_all_query_senses_and_exact_reranking(tmp_path):
    catalog = _catalog(tmp_path)
    definitions = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.05, 0.95, 0.0],
        ],
        dtype=np.float16,
    )
    words = ["query", "fruit", "technology", "undefined"]
    word_vectors = np.eye(4, 3, dtype=np.float32)

    results = nearest_semantic_words(
        words=words,
        word_embeddings=word_vectors,
        raw_query_vector=np.asarray([1.0, 0.0, 0.0]),
        vocabulary_size=4,
        top_k=2,
        query_word="query",
        ranking_mode="definition",
        catalog=catalog,
        definition_vectors=definitions,
        graph=_graph(definitions.astype(np.float32)),
    )

    assert {result.word for result in results} == {"fruit", "technology"}
    matched = {result.word: result.query_sense_id for result in results}
    assert matched == {"fruit": 0, "technology": 1}


def test_sense_balance_gives_each_query_sense_a_result(tmp_path):
    words, catalog = _balance_catalog(tmp_path)
    definitions = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.999, 0.01, 0.0],
            [0.995, 0.02, 0.0],
            [0.1, 0.9, 0.0],
        ],
        dtype=np.float16,
    )
    word_vectors = np.zeros((len(words), 3), dtype=np.float32)
    common = dict(
        words=words,
        word_embeddings=word_vectors,
        raw_query_vector=np.asarray([1.0, 0.0, 0.0]),
        vocabulary_size=len(words),
        top_k=2,
        query_word="query",
        ranking_mode="definition",
        catalog=catalog,
        definition_vectors=definitions,
        graph=_graph(definitions.astype(np.float32)),
    )

    global_results = nearest_semantic_words(
        **common,
        balance_senses=False,
    )
    balanced_results = nearest_semantic_words(
        **common,
        balance_senses=True,
    )

    assert [result.word for result in global_results] == [
        "fruita",
        "fruitb",
    ]
    assert [result.query_sense_id for result in global_results] == [0, 0]
    assert {result.word for result in balanced_results} == {
        "fruita",
        "technology",
    }
    assert [result.query_sense_id for result in balanced_results] == [0, 1]


def test_family_result_prefers_the_canonical_headword(tmp_path):
    words = ["query", "fruits", "fruit"]
    word_family_offsets, word_family_ids = _csr([[0], [1], [1]])
    family_word_offsets, family_word_ids = _csr([[0], [1, 2]])
    word_sense_offsets, word_sense_ids = _csr([[0], [1], [1]])
    family_sense_offsets, family_sense_ids = _csr([[0], [1]])
    offsets = np.zeros(3, dtype=np.uint64)
    senses = tmp_path / "definition_senses.jsonl"
    with senses.open("wb") as output:
        for sense_id, family_id in enumerate([0, 1]):
            offsets[sense_id] = output.tell()
            output.write(
                (
                    json.dumps(
                        {
                            "sense_id": sense_id,
                            "family_id": family_id,
                            "part_of_speech": "noun",
                            "labels": [],
                            "gloss": ["a request", "an edible plant part"][
                                sense_id
                            ],
                        }
                    )
                    + "\n"
                ).encode()
            )
        offsets[-1] = output.tell()
    catalog = SemanticCatalog(
        data_dir=tmp_path,
        word_count=len(words),
        families=("query", "fruit"),
        sense_count=2,
        word_family_offsets=word_family_offsets,
        word_family_ids=word_family_ids,
        family_word_offsets=family_word_offsets,
        family_word_ids=family_word_ids,
        word_sense_offsets=word_sense_offsets,
        word_sense_ids=word_sense_ids,
        family_sense_offsets=family_sense_offsets,
        family_sense_ids=family_sense_ids,
        sense_family_ids=np.asarray([0, 1], dtype=np.int32),
        sense_line_offsets=offsets,
    )
    definitions = np.asarray(
        [[1.0, 0.0], [0.9, 0.1]],
        dtype=np.float16,
    )

    results = nearest_semantic_words(
        words=words,
        word_embeddings=np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
        raw_query_vector=np.asarray([1.0, 0.0]),
        vocabulary_size=len(words),
        top_k=1,
        query_word="query",
        ranking_mode="definition",
        catalog=catalog,
        definition_vectors=definitions,
        graph=_graph(definitions.astype(np.float32)),
    )

    assert results[0].word == "fruit"


def test_no_definition_query_uses_labeled_raw_word_fallback(tmp_path):
    catalog = _catalog(tmp_path)
    definitions = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float16,
    )
    words = ["query", "fruit", "technology", "undefined"]
    word_vectors = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    results = nearest_semantic_words(
        words=words,
        word_embeddings=word_vectors,
        raw_query_vector=np.asarray([1.0, 0.0, 0.0]),
        vocabulary_size=4,
        top_k=1,
        query_word="undefined",
        ranking_mode="definition",
        catalog=catalog,
        definition_vectors=definitions,
        graph=_graph(definitions.astype(np.float32)),
    )

    assert results[0].word == "fruit"
    assert results[0].query_fallback is True
    assert results[0].query_sense_id is None


def test_supplied_definition_replaces_raw_word_fallback(tmp_path):
    catalog = _catalog(tmp_path)
    definitions = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float16,
    )
    words = ["query", "fruit", "technology", "undefined"]
    word_vectors = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    results = nearest_semantic_words(
        words=words,
        word_embeddings=word_vectors,
        raw_query_vector=np.asarray([0.0, 1.0, 0.0]),
        vocabulary_size=4,
        top_k=1,
        query_word="undefined",
        ranking_mode="definition",
        catalog=catalog,
        definition_vectors=definitions,
        graph=_graph(definitions.astype(np.float32)),
        supplied_query_vectors=np.asarray([[1.0, 0.0, 0.0]]),
        supplied_query_sense_ids=np.asarray([-1]),
    )

    assert results[0].word == "fruit"
    assert results[0].query_fallback is False
    assert results[0].query_sense_id == -1
