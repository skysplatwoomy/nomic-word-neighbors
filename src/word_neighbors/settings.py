from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_TOP_K, VOCABULARY_MODES
from .index import atomic_write_json, read_json

DEFAULT_VOCABULARY_MODE = "100k"
SETTINGS_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Settings:
    vocabulary_mode: str = DEFAULT_VOCABULARY_MODE
    top_k: int = DEFAULT_TOP_K


def validate_settings(settings: Settings) -> None:
    if settings.vocabulary_mode not in VOCABULARY_MODES:
        raise ValueError(
            "vocabulary_mode must be one of: "
            + ", ".join(VOCABULARY_MODES)
        )
    if settings.top_k <= 0:
        raise ValueError("top_k must be positive")


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    try:
        payload = read_json(path)
        if payload.get("format_version") != SETTINGS_FORMAT_VERSION:
            raise ValueError("unsupported settings format")
        settings = Settings(
            vocabulary_mode=str(payload["vocabulary_mode"]),
            top_k=int(payload["top_k"]),
        )
        validate_settings(settings)
        return settings
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid settings file {path}: {exc}") from exc


def save_settings(path: Path, settings: Settings) -> None:
    validate_settings(settings)
    atomic_write_json(
        path,
        {
            "format_version": SETTINGS_FORMAT_VERSION,
            "top_k": settings.top_k,
            "vocabulary_mode": settings.vocabulary_mode,
        },
    )
