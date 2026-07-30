from pathlib import Path

from word_neighbors.embedding_profile import EmbeddingProfile
from word_neighbors.index import atomic_write_json
from word_neighbors.index_registry import (
    catalog_dir_for_index,
    discover_indexes,
    resolve_index,
    target_index_dir,
    write_active_index,
)


def make_profile(model: str, digest: str) -> EmbeddingProfile:
    return EmbeddingProfile(
        provider="ollama",
        model=model,
        model_digest=digest,
        prompt_preset="plain",
        index_template="{text}",
        query_template="{text}",
        requested_dimensions=None,
        actual_dimensions=3,
    )


def write_completed_profile(
    root: Path,
    profile: EmbeddingProfile,
    *,
    word_count: int = 50_000,
) -> Path:
    data_dir = root / "indexes" / profile.index_id
    atomic_write_json(
        data_dir / "metadata.json",
        {
            "status": "complete",
            "word_count": word_count,
            "dimensions": profile.actual_dimensions,
            "embedding_profile": profile.to_metadata(),
        },
    )
    atomic_write_json(
        data_dir / "definition_metadata.json",
        {
            "status": "complete",
            "word_count": word_count,
            "dimensions": profile.actual_dimensions,
            "model": profile.model,
            "embedding_profile": profile.to_metadata(),
            "catalog_path": "../../catalogs/shared",
        },
    )
    return data_dir


def test_registry_ignores_profiles_without_a_complete_definition_index(
    tmp_path,
):
    profile = make_profile("example:latest", "sha256:one")
    data_dir = tmp_path / "indexes" / profile.index_id
    atomic_write_json(
        data_dir / "metadata.json",
        {
            "status": "complete",
            "word_count": 50_000,
            "dimensions": 3,
            "embedding_profile": profile.to_metadata(),
        },
    )

    assert discover_indexes(tmp_path) == []
    assert target_index_dir(tmp_path, profile) == data_dir


def test_active_index_selection_and_catalog_location_are_per_profile(
    tmp_path,
):
    first = make_profile("first:latest", "sha256:first")
    second = make_profile("second:latest", "sha256:second")
    write_completed_profile(tmp_path, first)
    second_dir = write_completed_profile(tmp_path, second)

    write_active_index(tmp_path, second.index_id)

    assert resolve_index(tmp_path).profile == second
    assert resolve_index(tmp_path, first.index_id).profile == first
    assert resolve_index(tmp_path, "first:latest").profile == first
    selected = resolve_index(tmp_path, second.index_id)
    assert selected.data_dir == second_dir
    assert catalog_dir_for_index(selected) == (
        tmp_path / "catalogs" / "shared"
    ).resolve()

