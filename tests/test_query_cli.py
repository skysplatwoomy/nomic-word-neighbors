from types import SimpleNamespace

import numpy as np
import pytest

from word_neighbors import query_cli
from word_neighbors.query_cli import (
    EXIT_COMMANDS,
    configure_session,
    normalize_query,
    parse_args,
    print_neighbors,
    prompt_for_query_definition,
)
from word_neighbors.semantic import SenseRecord
from word_neighbors.semantic_search import SemanticNeighbor
from word_neighbors.settings import Settings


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
        "off",
        True,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k, ranking, details, balance) == (
        "300k",
        25,
        "definition",
        "on",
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
        "off",
        True,
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert (mode, top_k, ranking, details, balance) == (
        "50k",
        7,
        "hybrid",
        "off",
        True,
    )
    assert output == [
        "error: choose 50k, 100k, 300k, ultra, ultraultra",
        "error: enter a positive whole number",
        "error: enter a positive whole number",
        "error: choose word, definition, hybrid",
        "error: choose off, on, short",
        "error: choose on or off",
    ]


def test_exit_commands_include_both_aliases():
    assert EXIT_COMMANDS == {"/quit", "/exit"}


def test_short_details_cli_override():
    assert (
        parse_args(["apple", "--short-details"]).definition_details
        == "short"
    )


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
        definition_details="on",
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
        definition_details="off",
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    output = capsys.readouterr().out
    assert "[query sense:" not in output
    assert "candidate sense:" not in output


def test_query_sense_is_kept_on_one_uncapped_result_line(monkeypatch, capsys):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    class FakeCatalog:
        def read_senses(self, sense_ids):
            return {
                1: SenseRecord(
                    1,
                    0,
                    "noun",
                    ("a very long semantic label",),
                    "a definition with embedded\nwhitespace that stays "
                    "entirely visible beside the result word",
                ),
                2: SenseRecord(2, 1, "noun", (), "a candidate"),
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
        definition_details="on",
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    result_line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if "[query sense:" in line
    )
    assert len(result_line) > 88
    assert "embedded" in result_line
    assert "\n" not in result_line
    assert result_line.endswith("result word]")


def test_candidate_sense_is_full_and_kept_on_one_line(monkeypatch, capsys):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    candidate_gloss = (
        "a deliberately long candidate definition with embedded\n"
        "whitespace that must remain visible on the same output line"
    )

    class FakeCatalog:
        def read_senses(self, sense_ids):
            return {
                1: SenseRecord(1, 0, "noun", (), "a query definition"),
                2: SenseRecord(2, 1, "noun", ("technical",), candidate_gloss),
            }

    monkeypatch.setattr(
        query_cli,
        "nearest_semantic_words",
        lambda **_: [
            SemanticNeighbor(
                word="result",
                score=0.91,
                family_id=1,
                query_sense_id=1,
                candidate_sense_id=2,
                query_fallback=False,
            )
        ],
    )

    print_neighbors(
        word="query",
        vocabulary_size=100_000,
        top_k=1,
        words=["result"],
        embeddings=None,
        embedder=FakeEmbedder(),
        ranking_mode="hybrid",
        definition_details="on",
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    candidate_line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.lstrip().startswith("candidate sense:")
    )
    assert "embedded whitespace" in candidate_line
    assert candidate_line.endswith("same output line")


def test_prompt_for_query_definition_cancels_on_blank():
    answers = iter([""])
    output: list[str] = []

    result = prompt_for_query_definition(
        "madeupword",
        input_func=lambda _: next(answers),
        output_func=output.append,
    )

    assert result is None
    assert output == [
        "No indexed dictionary definition was found for 'madeupword'."
    ]


def test_interactive_blank_definition_returns_to_word_prompt(
    monkeypatch, tmp_path
):
    prompts: list[str] = []
    answers = iter(["madeupword", "", "/exit"])

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(
        query_cli,
        "load_settings",
        lambda _: Settings(
            vocabulary_mode="50k",
            ranking_mode="definition",
        ),
    )
    selected = SimpleNamespace(
        index_id="test-index",
        profile=query_cli.EmbeddingProfile(
            provider="ollama",
            model="test-model:latest",
            model_digest="sha256:test",
            prompt_preset="plain",
            index_template="{text}",
            query_template="{text}",
            requested_dimensions=None,
            actual_dimensions=2,
        ),
    )
    catalog = SimpleNamespace(
        sense_ids_for_word=lambda _: np.empty(0, dtype=np.int32)
    )
    monkeypatch.setattr(
        query_cli,
        "resolve_index",
        lambda *_: selected,
    )
    monkeypatch.setattr(query_cli, "discover_indexes", lambda _: [selected])
    monkeypatch.setattr(
        query_cli,
        "load_runtime",
        lambda *_: (
            query_cli.IndexPaths(tmp_path),
            ["known"],
            np.asarray([[1.0, 0.0]]),
            {"word_count": 50_000},
            catalog,
            object(),
            object(),
            object(),
            {"known": 0},
        ),
    )
    monkeypatch.setattr(
        query_cli,
        "print_neighbors",
        lambda **_: pytest.fail("a cancelled query must not be searched"),
    )

    result = query_cli.main(["--data-dir", str(tmp_path)])

    assert result == 0
    assert prompts == [
        "word> ",
        "definition (blank to cancel)> ",
        "word> ",
    ]


def test_prompt_for_query_definition_uses_index_prompt_format():
    answers = iter(
        [
            "  a device that folds time  ",
            " noun ",
            " science fiction, technical, science fiction ",
        ]
    )

    result = prompt_for_query_definition(
        "chronofolder",
        input_func=lambda _: next(answers),
        output_func=lambda _: None,
    )

    assert result is not None
    assert result[0].labels == ("science fiction", "technical")
    assert result[0].prompt == (
        "clustering: part of speech: noun; "
        "labels: science fiction, technical; "
        "definition: a device that folds time"
    )


def test_short_details_number_query_definitions_before_results(
    monkeypatch, capsys
):
    class FakeEmbedder:
        def embed(self, texts):
            return [[1.0, 0.0]]

    class FakeCatalog:
        def sense_ids_for_word(self, word_id):
            return [1, 2]

        def read_senses(self, sense_ids):
            records = {
                1: SenseRecord(1, 0, "noun", (), "an edible fruit"),
                2: SenseRecord(2, 0, "noun", (), "a technology company"),
                3: SenseRecord(3, 1, "noun", (), "a sweet edible fruit"),
            }
            return {sense_id: records[sense_id] for sense_id in sense_ids}

    monkeypatch.setattr(
        query_cli,
        "nearest_semantic_words",
        lambda **_: [
            SemanticNeighbor(
                word="pear",
                score=0.91,
                family_id=1,
                query_sense_id=1,
                candidate_sense_id=3,
                query_fallback=False,
            ),
            SemanticNeighbor(
                word="computer",
                score=0.89,
                family_id=2,
                query_sense_id=2,
                candidate_sense_id=2,
                query_fallback=False,
            ),
        ],
    )

    print_neighbors(
        word="apple",
        vocabulary_size=100_000,
        top_k=2,
        words=["apple", "pear", "computer"],
        embeddings=None,
        embedder=FakeEmbedder(),
        ranking_mode="definition",
        definition_details="short",
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
        word_id_by_value={"apple": 0},
    )

    output = capsys.readouterr().out
    assert output.index("definition 1: noun — an edible fruit") < output.index(
        "2 closest words to 'apple'"
    )
    assert output.index(
        "definition 2: noun — a technology company"
    ) < output.index("2 closest words to 'apple'")
    assert "[query sense: definition 1]" in output
    assert "[query sense: definition 2]" in output
    assert "candidate sense: noun — a sweet edible fruit" in output


def test_supplied_definition_is_embedded_and_numbered(monkeypatch, capsys):
    embedded_prompts: list[str] = []
    search_arguments = {}

    class FakeEmbedder:
        def embed(self, texts):
            embedded_prompts.extend(texts)
            return [[0.0, 1.0], [1.0, 0.0]]

    class FakeCatalog:
        def read_senses(self, sense_ids):
            assert sense_ids == {2}
            return {
                2: SenseRecord(
                    2,
                    1,
                    "noun",
                    ("science fiction",),
                    "a machine that bends time",
                )
            }

    def fake_search(**kwargs):
        search_arguments.update(kwargs)
        return [
            SemanticNeighbor(
                word="chronomachine",
                score=0.93,
                family_id=1,
                query_sense_id=-1,
                candidate_sense_id=2,
                query_fallback=False,
            )
        ]

    monkeypatch.setattr(query_cli, "nearest_semantic_words", fake_search)
    supplied = (
        SenseRecord(
            -1,
            -1,
            "noun",
            ("science fiction",),
            "a device that folds time",
        ),
    )

    print_neighbors(
        word="chronofolder",
        vocabulary_size=100_000,
        top_k=1,
        words=["chronomachine"],
        embeddings=None,
        embedder=FakeEmbedder(),
        ranking_mode="definition",
        definition_details="short",
        supplied_query_senses=supplied,
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
    )

    assert embedded_prompts == [
        "clustering: chronofolder",
        (
            "clustering: part of speech: noun; "
            "labels: science fiction; "
            "definition: a device that folds time"
        ),
    ]
    assert np.array_equal(
        search_arguments["supplied_query_vectors"],
        [[1.0, 0.0]],
    )
    assert np.array_equal(
        search_arguments["supplied_query_sense_ids"],
        [-1],
    )
    output = capsys.readouterr().out
    assert (
        "definition 1: noun · science fiction — "
        "a device that folds time"
    ) in output
    assert "[query sense: definition 1]" in output


def test_asymmetric_profile_reembeds_known_senses_with_query_template(
    monkeypatch, capsys
):
    embedded_prompts = []
    search_arguments = {}
    profile = query_cli.EmbeddingProfile(
        provider="ollama",
        model="custom-embed:latest",
        model_digest="sha256:model",
        prompt_preset="custom",
        index_template="document: {text}",
        query_template="query: {text}",
        requested_dimensions=None,
        actual_dimensions=2,
    )
    sense = SenseRecord(
        4,
        2,
        "noun",
        ("food",),
        "a crisp edible fruit",
    )

    class FakeEmbedder:
        def embed(self, texts):
            embedded_prompts.extend(texts)
            return np.asarray(
                [[1.0, 0.0], [0.0, 1.0]],
                dtype=np.float32,
            )

    class FakeCatalog:
        def sense_ids_for_word(self, word_id):
            assert word_id == 0
            return np.asarray([4], dtype=np.int32)

        def read_senses(self, sense_ids):
            assert set(sense_ids) == {4}
            return {4: sense}

    def fake_search(**kwargs):
        search_arguments.update(kwargs)
        return []

    monkeypatch.setattr(query_cli, "nearest_semantic_words", fake_search)
    print_neighbors(
        word="apple",
        vocabulary_size=1,
        top_k=1,
        words=["apple"],
        embeddings=np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedder=FakeEmbedder(),
        profile=profile,
        ranking_mode="definition",
        definition_details="off",
        catalog=FakeCatalog(),
        definition_vectors=object(),
        definition_graph=object(),
        word_id_by_value={"apple": 0},
    )

    assert embedded_prompts == [
        "query: apple",
        "query: part of speech: noun; labels: food; "
        "definition: a crisp edible fruit",
    ]
    np.testing.assert_array_equal(
        search_arguments["supplied_query_vectors"],
        [[0.0, 1.0]],
    )
    np.testing.assert_array_equal(
        search_arguments["supplied_query_sense_ids"],
        [4],
    )


def test_runtime_rejects_changed_ollama_model_digest(
    monkeypatch,
    tmp_path,
):
    profile = query_cli.EmbeddingProfile(
        provider="ollama",
        model="example:latest",
        model_digest="sha256:indexed",
        prompt_preset="plain",
        index_template="{text}",
        query_template="{text}",
        requested_dimensions=None,
        actual_dimensions=2,
    )
    installed = query_cli.InstalledIndex(
        index_id=profile.index_id,
        data_dir=tmp_path,
        profile=profile,
        word_count=50_000,
    )
    monkeypatch.setattr(
        query_cli,
        "resolve_model",
        lambda *_args, **_kwargs: (
            "example:latest",
            "sha256:changed",
        ),
    )

    with pytest.raises(RuntimeError, match="digest|no longer matches"):
        query_cli.load_runtime(installed, None)
