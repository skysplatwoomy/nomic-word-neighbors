import pytest

from word_neighbors.query_cli import EXIT_COMMANDS, configure_session, normalize_query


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
        "error: choose 50k, 100k, or 300k",
        "error: enter a positive whole number",
        "error: enter a positive whole number",
    ]


def test_exit_commands_include_both_aliases():
    assert EXIT_COMMANDS == {"/quit", "/exit"}
