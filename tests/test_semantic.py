import gzip
import json

from word_neighbors.semantic import (
    build_semantic_catalog,
    build_semantic_lexicon,
    load_semantic_catalog,
    semantic_prompt,
)


def _write_kaikki_fixture(path):
    rows = [
        {
            "word": "apple",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["A firm edible fruit produced by a tree."],
                    "topics": ["food", "botany"],
                    "tags": ["countable", "informal"],
                }
            ],
        },
        {
            "word": "apples",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["plural of apple"],
                    "tags": ["form-of", "plural"],
                    "form_of": [{"word": "apple"}],
                },
                {
                    "glosses": ["A slang term for testicles."],
                    "tags": ["slang"],
                },
            ],
        },
        {
            "word": "axe",
            "pos": "noun",
            "senses": [{"glosses": ["A tool used for chopping wood."]}],
        },
        {
            "word": "axis",
            "pos": "noun",
            "senses": [{"glosses": ["A line around which an object rotates."]}],
        },
        {
            "word": "axes",
            "pos": "noun",
            "senses": [
                {
                    "glosses": ["plural of axe"],
                    "tags": ["form-of", "plural"],
                    "form_of": [{"word": "axe"}],
                },
                {
                    "glosses": ["plural of axis"],
                    "tags": ["form-of", "plural"],
                    "form_of": [{"word": "axis"}],
                },
            ],
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def build_catalog_fixture(tmp_path):
    kaikki = tmp_path / "kaikki.jsonl.gz"
    _write_kaikki_fixture(kaikki)
    lexicon = tmp_path / "lexicon.sqlite3"
    build_semantic_lexicon(kaikki, lexicon)
    words = ["apple", "apples", "axe", "axis", "axes", "mystery"]
    build_semantic_catalog(
        words=words,
        vocabulary_sha256="fixture-vocabulary",
        lexicon_path=lexicon,
        data_dir=tmp_path,
    )
    return words, load_semantic_catalog(tmp_path)


def test_semantic_prompt_excludes_injected_headword():
    prompt = semantic_prompt(
        "noun",
        ("food", "informal"),
        "A firm edible fruit produced by a tree.",
    )

    assert prompt == (
        "clustering: part of speech: noun; labels: food, informal; "
        "definition: A firm edible fruit produced by a tree."
    )
    assert "apple" not in prompt


def test_catalog_preserves_many_to_many_families(tmp_path):
    words, catalog = build_catalog_fixture(tmp_path)
    axes_id = words.index("axes")
    family_names = {
        catalog.families[int(family_id)]
        for family_id in catalog.family_ids_for_word(axes_id)
    }

    assert family_names == {"axe", "axis"}
    apples_families = {
        catalog.families[int(family_id)]
        for family_id in catalog.family_ids_for_word(words.index("apples"))
    }
    assert apples_families == {"apple", "apples"}
    prompts = list(catalog.iter_prompts())
    assert all("part of speech:" in prompt for prompt in prompts)
    assert all("definition:" in prompt for prompt in prompts)

