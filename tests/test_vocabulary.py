import pytest

from word_neighbors.vocabulary import collect_vocabulary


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
