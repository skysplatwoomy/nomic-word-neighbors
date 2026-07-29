from types import SimpleNamespace

import pytest

from word_neighbors import query_cli
from word_neighbors.query_cli import (
    EXIT_COMMANDS,
    configure_session,
    normalize_query,
    print_neighbors,
)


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
    answers = iter(["300k", "25"])
    output: list[str] = []

    mode, top_k = configure_session(
        "100k",
        10,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k) == ("300k", 25)
    assert output == []


def test_configure_session_reprompts_and_can_keep_values():
    answers = iter(["invalid", "", "zero", "-2", ""])
    output: list[str] = []

    mode, top_k = configure_session(
        "50k",
        7,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k) == ("50k", 7)
    assert output[:3] == [
        "error: choose 50k, 100k, 300k, ultra, ultraultra",
        "error: enter a positive whole number",
        "error: enter a positive whole number",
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
        "(1,000,000-word vocabulary, 0.123s):"
    ) in capsys.readouterr().out
