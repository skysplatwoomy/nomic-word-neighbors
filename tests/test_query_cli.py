from types import SimpleNamespace

import pytest

from word_neighbors import query_cli
from word_neighbors.query_cli import (
    EXIT_COMMANDS,
    configure_session,
    normalize_query,
    print_neighbors,
)
from word_neighbors.semantic import SenseRecord
from word_neighbors.semantic_search import SemanticNeighbor


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" Apple ", "apple"),
        ("WORD", "word"),
    ],
)
def test_normalize_query(raw, expected):
    assert normalize_query(raw) == expected


@pytest.mark.parametrize("raw", ["", "two words", "can't", "café", "123"])
def test_normalize_query_rejects_non_ascii_word(raw):
    with pytest.raises(ValueError, match="one word"):
        normalize_query(raw)


def test_configure_session_changes_both_values():
    answers = iter(["300k", "25", "definition", "on", "off"])
    output: list[str] = []

    mode, top_k, ranking, details, balance = configure_session(
        "100k",
        10,
        "hybrid",
        False,
        True,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k, ranking, details, balance) == (
        "300k",
        25,
        "definition",
        True,
        False,
    )
    assert output == []


def test_configure_session_reprompts_and_can_keep_values():
    answers = iter(
        [
            "invalid",
            "",
            "zero",
            "-2",
            "",
            "invalid",
            "",
            "maybe",
            "",
            "maybe",
            "",
        ]
    )
    output: list[str] = []

    mode, top_k, ranking, details, balance = configure_session(
        "50k",
        7,
        "hybrid",
        False,
        True,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k, ranking, details, balance) == (
        "50k",
        7,
        "hybrid",
        False,
        True,
    )
    assert output == [
        "error: choose 50k, 100k, 300k, ultra, ultraultra",
        "error: enter a positive whole number",
        "error: enter a positive whole number",
        "error: choose word, definition, hybrid",
        "error: choose on or off",
        "error: choose on or off",
    ]


def test_exit_commands_include_both_aliases():
    assert EXIT_COMMANDS == {"/quit", "/exit"}


@pytest.mark.parametrize(
    ("mode", "size"),
    [("ultra", 500_000), ("ultraultra", 1_000_000)],
)
def test_extended_vocabulary_modes(mode, size):
    from word_neighbors.config import VOCABULARY_MODES

    assert VOCABULARY_MODES[mode] == size


def test_print_neighbors_heading_includes_top_vocabulary_and_response_time(
    monkeypatch, capsys
):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    timestamps = iter([10.0, 10.1234])
    monkeypatch.setattr(
        query_cli.time,
        "perf_counter",
        lambda: next(timestamps),
    )
    monkeypatch.setattr(
        query_cli,
        "nearest_words",
        lambda **_: [SimpleNamespace(word="fruit", score=0.9)],
    )

    print_neighbors(
        word="apple",
        vocabulary_size=1_000_000,
        top_k=30,
        words=["fruit"],
        embeddings=None,
        embedder=FakeEmbedder(),
    )

    assert (
        "30 closest words to 'apple' "
        "(1,000,000-word vocabulary, word, 0.123s):"
    ) in capsys.readouterr().out


def test_semantic_output_shows_query_sense_and_candidate_gloss_with_details(
    monkeypatch, capsys
):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    class FakeCatalog:
        def read_senses(self, sense_ids):
            return {
                1: SenseRecord(1, 0, "noun", ("food",), "an edible fruit"),
                2: SenseRecord(
                    2,
                    1,
                    "noun",
                    ("food",),
                    "a sweet fruit with a narrow top",
                ),
            }

    monkeypatch.setattr(
        query_cli,
        "nearest_semantic_words",
        lambda **_: [
            SemanticNeighbor(
                word="pear",
                score=0.91,
                family_id=1,
                query_sense_id=1,
                candidate_sense_id=2,
                query_fallback=False,
            )
        ],
    )

    print_neighbors(
        word="apple",
        vocabulary_size=100_000,
        top_k=1,
        words=["pear"],
        embeddings=None,
        embedder=FakeEmbedder(),
        ranking_mode="hybrid",
        show_details=True,
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    output = capsys.readouterr().out
    assert "[query sense: noun · food · an edible fruit]" in output
    assert (
        "candidate sense: noun · food — a sweet fruit with a narrow top"
        in output
    )


def test_semantic_output_hides_all_sense_text_without_details(
    monkeypatch, capsys
):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    class FakeCatalog:
        def read_senses(self, sense_ids):
            raise AssertionError("sense records should not be loaded")

    monkeypatch.setattr(
        query_cli,
        "nearest_semantic_words",
        lambda **_: [
            SemanticNeighbor(
                word="pear",
                score=0.91,
                family_id=1,
                query_sense_id=1,
                candidate_sense_id=2,
                query_fallback=False,
            )
        ],
    )

    print_neighbors(
        word="apple",
        vocabulary_size=100_000,
        top_k=1,
        words=["pear"],
        embeddings=None,
        embedder=FakeEmbedder(),
        ranking_mode="hybrid",
        show_details=False,
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    output = capsys.readouterr().out
    assert "[query sense:" not in output
    assert "candidate sense:" not in output
