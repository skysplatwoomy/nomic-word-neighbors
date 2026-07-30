from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_TOP_K, VOCABULARY_MODES
from .index import atomic_write_json, read_json

DEFAULT_VOCABULARY_MODE = "100k"
DEFAULT_RANKING_MODE = "hybrid"
RANKING_MODES = ("word", "definition", "hybrid")
DEFINITION_DETAIL_MODES = ("off", "on", "short")
SETTINGS_FORMAT_VERSION = 4


@dataclass(frozen=True)
class Settings:
    vocabulary_mode: str = DEFAULT_VOCABULARY_MODE
    top_k: int = DEFAULT_TOP_K
    ranking_mode: str = DEFAULT_RANKING_MODE
    definition_details: str = "off"
    balance_senses: bool = True


def validate_settings(settings: Settings) -> None:
    if settings.vocabulary_mode not in VOCABULARY_MODES:
        raise ValueError(
            "vocabulary_mode must be one of: "
            + ", ".join(VOCABULARY_MODES)
        )
    if settings.top_k <= 0:
        raise ValueError("top_k must be positive")
    if settings.ranking_mode not in RANKING_MODES:
        raise ValueError(
            "ranking_mode must be one of: " + ", ".join(RANKING_MODES)
        )
    if settings.definition_details not in DEFINITION_DETAIL_MODES:
        raise ValueError(
            "definition_details must be one of: "
            + ", ".join(DEFINITION_DETAIL_MODES)
        )
    if not isinstance(settings.balance_senses, bool):
        raise ValueError("balance_senses must be true or false")


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    try:
        payload = read_json(path)
        format_version = payload.get("format_version")
        if format_version not in {1, 2, 3, SETTINGS_FORMAT_VERSION}:
            raise ValueError("unsupported settings format")
        if (
            format_version in {2, 3}
            and not isinstance(payload.get("show_details"), bool)
        ):
            raise ValueError("show_details must be true or false")
        settings = Settings(
            vocabulary_mode=str(payload["vocabulary_mode"]),
            top_k=int(payload["top_k"]),
            ranking_mode=(
                DEFAULT_RANKING_MODE
                if format_version == 1
                else str(payload["ranking_mode"])
            ),
            definition_details=(
                (
                    "on"
                    if payload["show_details"]
                    else "off"
                )
                if format_version in {2, 3}
                else (
                    "off"
                    if format_version == 1
                    else str(payload["definition_details"])
                )
            ),
            balance_senses=(
                True
                if format_version in {1, 2}
                else payload["balance_senses"]
            ),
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
            "balance_senses": settings.balance_senses,
            "definition_details": settings.definition_details,
            "ranking_mode": settings.ranking_mode,
            "top_k": settings.top_k,
            "vocabulary_mode": settings.vocabulary_mode,
        },
    )
