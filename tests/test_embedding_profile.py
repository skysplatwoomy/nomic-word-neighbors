import pytest

from word_neighbors.embedding_profile import (
    EmbeddingProfile,
    resolve_prompt_preset,
)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "nomic-embed-text:v1.5",
            ("nomic", "clustering: {text}", "clustering: {text}"),
        ),
        (
            "mxbai-embed-large:latest",
            ("plain", "{text}", "{text}"),
        ),
        (
            "multilingual-e5-large:latest",
            ("e5", "query: {text}", "query: {text}"),
        ),
        (
            "bge-m3:latest",
            ("bge", "{text}", "{text}"),
        ),
    ],
)
def test_auto_prompt_presets(model, expected):
    assert resolve_prompt_preset(model=model, preset="auto") == expected


def test_custom_prompt_templates_can_be_asymmetric():
    resolved = resolve_prompt_preset(
        model="custom-model:latest",
        preset="custom",
        index_template="document: {text}",
        query_template="query: {text}",
    )

    assert resolved == (
        "custom",
        "document: {text}",
        "query: {text}",
    )


@pytest.mark.parametrize(
    "template",
    ["missing placeholder", "{text} {text}", "{unknown}"],
)
def test_invalid_custom_prompt_template_is_rejected(template):
    with pytest.raises(ValueError, match="template|placeholder"):
        resolve_prompt_preset(
            model="custom-model:latest",
            preset="custom",
            index_template=template,
            query_template="{text}",
        )


def test_profile_fingerprint_covers_digest_prompts_and_dimensions():
    base = dict(
        provider="ollama",
        model="example:latest",
        model_digest="sha256:first",
        prompt_preset="custom",
        index_template="document: {text}",
        query_template="query: {text}",
        requested_dimensions=256,
        actual_dimensions=256,
    )
    first = EmbeddingProfile(**base)
    same = EmbeddingProfile.from_metadata(first.to_metadata())
    changed = EmbeddingProfile(
        **{**base, "model_digest": "sha256:second"}
    )

    assert same == first
    assert same.fingerprint == first.fingerprint
    assert changed.index_id != first.index_id

