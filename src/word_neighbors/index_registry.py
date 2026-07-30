from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .embedding_profile import EmbeddingProfile, legacy_nomic_profile
from .index import atomic_write_json, read_json

ACTIVE_INDEX_FORMAT_VERSION = 1


@dataclass(frozen=True)
class InstalledIndex:
    index_id: str
    data_dir: Path
    profile: EmbeddingProfile
    word_count: int
    legacy: bool = False


def profile_from_index_metadata(
    metadata: dict[str, object],
) -> EmbeddingProfile:
    payload = metadata.get("embedding_profile")
    if isinstance(payload, dict):
        return EmbeddingProfile.from_metadata(payload)
    return legacy_nomic_profile(int(metadata["dimensions"]))


def _has_complete_definition_index(
    data_dir: Path,
    *,
    word_metadata: dict[str, object],
    profile: EmbeddingProfile,
) -> bool:
    metadata_path = data_dir / "definition_metadata.json"
    if not metadata_path.exists():
        return False
    metadata = read_json(metadata_path)
    if (
        metadata.get("status") != "complete"
        or int(metadata.get("word_count", -1))
        != int(word_metadata["word_count"])
        or int(metadata.get("dimensions", -1))
        != profile.actual_dimensions
    ):
        return False
    payload = metadata.get("embedding_profile")
    if isinstance(payload, dict):
        return (
            EmbeddingProfile.from_metadata(payload).fingerprint
            == profile.fingerprint
        )
    return (
        profile.model_digest is None
        and metadata.get("model") == profile.model
    )


def discover_indexes(root: Path) -> list[InstalledIndex]:
    candidates: list[tuple[Path, bool]] = [(root, True)]
    indexes_dir = root / "indexes"
    if indexes_dir.exists():
        candidates.extend(
            (path, False)
            for path in sorted(indexes_dir.iterdir())
            if path.is_dir()
        )

    installed: list[InstalledIndex] = []
    for data_dir, legacy in candidates:
        metadata_path = data_dir / "metadata.json"
        if not metadata_path.exists():
            continue
        try:
            metadata = read_json(metadata_path)
            if metadata.get("status") != "complete":
                continue
            profile = profile_from_index_metadata(metadata)
            if not _has_complete_definition_index(
                data_dir,
                word_metadata=metadata,
                profile=profile,
            ):
                continue
            installed.append(
                InstalledIndex(
                    index_id=profile.index_id,
                    data_dir=data_dir,
                    profile=profile,
                    word_count=int(metadata["word_count"]),
                    legacy=legacy,
                )
            )
        except (KeyError, OSError, TypeError, ValueError):
            continue
    return installed


def active_index_path(root: Path) -> Path:
    return root / "active_index.json"


def write_active_index(root: Path, index_id: str) -> None:
    atomic_write_json(
        active_index_path(root),
        {
            "format_version": ACTIVE_INDEX_FORMAT_VERSION,
            "index_id": index_id,
        },
    )


def resolve_index(root: Path, requested: str | None = None) -> InstalledIndex:
    installed = discover_indexes(root)
    if not installed:
        raise RuntimeError(
            f"No completed indexes found in {root}. Run build-word-index first."
        )
    by_id = {item.index_id: item for item in installed}
    if requested is not None:
        match = by_id.get(requested)
        if match is None:
            matches = [
                item
                for item in installed
                if item.profile.model == requested
            ]
            if len(matches) == 1:
                return matches[0]
            available = ", ".join(sorted(by_id))
            raise RuntimeError(
                f"Unknown or ambiguous index '{requested}'. Available: "
                f"{available}"
            )
        return match

    active_path = active_index_path(root)
    if active_path.exists():
        payload = read_json(active_path)
        if payload.get("format_version") != ACTIVE_INDEX_FORMAT_VERSION:
            raise RuntimeError("active_index.json has an unsupported format.")
        index_id = str(payload["index_id"])
        if index_id not in by_id:
            raise RuntimeError(
                f"The active index '{index_id}' is missing or incomplete."
            )
        return by_id[index_id]

    legacy = next((item for item in installed if item.legacy), None)
    if legacy is not None:
        return legacy
    if len(installed) == 1:
        return installed[0]
    raise RuntimeError(
        "Multiple indexes are installed but none is active. Use --index or "
        "/config to select one."
    )


def target_index_dir(root: Path, profile: EmbeddingProfile) -> Path:
    for installed in discover_indexes(root):
        if installed.profile.fingerprint == profile.fingerprint:
            return installed.data_dir
    return root / "indexes" / profile.index_id


def catalog_dir_for_index(index: InstalledIndex) -> Path:
    metadata_path = index.data_dir / "definition_metadata.json"
    if not metadata_path.exists():
        return index.data_dir
    metadata = read_json(metadata_path)
    relative = metadata.get("catalog_path")
    if relative is None:
        return index.data_dir
    return (index.data_dir / str(relative)).resolve()
