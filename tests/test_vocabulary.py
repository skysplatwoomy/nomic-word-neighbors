import gzip
import json

import pytest

from word_neighbors.vocabulary import collect_vocabulary, iter_kaikki_words


def test_collect_vocabulary_filters_and_preserves_order():
    tokens = [
        "the",
        "Apple",
        "can't",
        "two2",
        "the",
        "café",
        "apple",
        "banana",
        "pear",
    ]

    assert collect_vocabulary(tokens, 3) == ["the", "apple", "banana"]


def test_collect_vocabulary_reports_short_source():
    with pytest.raises(RuntimeError, match="supplied only 2 eligible words"):
        collect_vocabulary(["one", "TWO", "three"], 3)


def test_kaikki_yields_headwords_before_filtered_forms(tmp_path):
    source = tmp_path / "kaikki.jsonl.gz"
    rows = [
        {
            "word": "alpha",
            "forms": [
                {"form": "alphas", "tags": ["plural"]},
                {"form": "alpha-template", "tags": ["inflection-template"]},
            ],
        },
        {
            "word": "beta",
            "forms": [
                {"form": "betas", "tags": ["plural"]},
                {"form": "strong", "tags": ["table-tags"]},
            ],
        },
    ]
    with gzip.open(source, "wt", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")

    assert list(iter_kaikki_words(source)) == [
        "alpha",
        "beta",
        "alphas",
        "betas",
    ]
