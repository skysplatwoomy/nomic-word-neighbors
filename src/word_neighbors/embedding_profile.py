from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

DEFAULT_MODEL_NAME = "nomic-embed-text:v1.5"
DEFAULT_PROMPT_PRESET = "auto"
PROMPT_PRESETS = ("auto", "nomic", "e5", "bge", "plain", "custom")
LEGACY_TASK_PREFIX = "clustering: "

_PRESET_TEMPLATES = {
    "nomic": ("clustering: {text}", "clustering: {text}"),
    "e5": ("query: {text}", "query: {text}"),
    "bge": ("{text}", "{text}"),
    "plain": ("{text}", "{text}"),
}


def validate_template(template: str) -> str:
    if template.count("{text}") != 1:
        raise ValueError(
            "Embedding templates must contain exactly one {text} placeholder."
        )
    try:
        template.format(text="example")
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid embedding template: {exc}") from exc
    return template


def resolve_prompt_preset(
    *,
    model: str,
    preset: str,
    index_template: str | None = None,
    query_template: str | None = None,
) -> tuple[str, str, str]:
    if preset not in PROMPT_PRESETS:
        raise ValueError(
            "prompt preset must be one of: " + ", ".join(PROMPT_PRESETS)
        )
    if preset == "auto":
        lowered = model.lower()
        if "nomic" in lowered:
            preset = "nomic"
        elif "e5" in lowered:
            preset = "e5"
        elif "bge" in lowered:
            preset = "bge"
        else:
            preset = "plain"

    if preset == "custom":
        if index_template is None or query_template is None:
            raise ValueError(
                "The custom prompt preset requires --index-template and "
                "--query-template."
            )
        return (
            preset,
            validate_template(index_template),
            validate_template(query_template),
        )
    if index_template is not None or query_template is not None:
        raise ValueError(
            "Custom templates may only be used with --prompt-preset custom."
        )
    resolved_index, resolved_query = _PRESET_TEMPLATES[preset]
    return preset, resolved_index, resolved_query


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str
    model: str
    model_digest: str | None
    prompt_preset: str
    index_template: str
    query_template: str
    requested_dimensions: int | None
    actual_dimensions: int

    def __post_init__(self) -> None:
        if self.provider != "ollama":
            raise ValueError("Only the Ollama embedding provider is supported.")
        if not self.model:
            raise ValueError("Embedding model must not be empty.")
        if self.actual_dimensions <= 0:
            raise ValueError("actual_dimensions must be positive.")
        if (
            self.requested_dimensions is not None
            and self.requested_dimensions <= 0
        ):
            raise ValueError("requested_dimensions must be positive.")
        validate_template(self.index_template)
        validate_template(self.query_template)

    def format_index(self, text: str) -> str:
        return self.index_template.format(text=text)

    def format_query(self, text: str) -> str:
        return self.query_template.format(text=text)

    @property
    def symmetric(self) -> bool:
        return self.index_template == self.query_template

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            asdict(self),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def index_id(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", self.model.lower()).strip("-")
        slug = slug[:48] or "embedding-model"
        return f"{slug}-{self.fingerprint[:12]}"

    def to_metadata(self) -> dict[str, object]:
        payload = asdict(self)
        payload["fingerprint"] = self.fingerprint
        return payload

    @classmethod
    def from_metadata(cls, payload: dict[str, object]) -> EmbeddingProfile:
        profile = cls(
            provider=str(payload["provider"]),
            model=str(payload["model"]),
            model_digest=(
                None
                if payload.get("model_digest") is None
                else str(payload["model_digest"])
            ),
            prompt_preset=str(payload["prompt_preset"]),
            index_template=str(payload["index_template"]),
            query_template=str(payload["query_template"]),
            requested_dimensions=(
                None
                if payload.get("requested_dimensions") is None
                else int(payload["requested_dimensions"])
            ),
            actual_dimensions=int(payload["actual_dimensions"]),
        )
        fingerprint = payload.get("fingerprint")
        if fingerprint is not None and fingerprint != profile.fingerprint:
            raise ValueError("Embedding profile fingerprint is invalid.")
        return profile


def legacy_nomic_profile(dimensions: int) -> EmbeddingProfile:
    return EmbeddingProfile(
        provider="ollama",
        model=DEFAULT_MODEL_NAME,
        model_digest=None,
        prompt_preset="nomic",
        index_template="clustering: {text}",
        query_template="clustering: {text}",
        requested_dimensions=None,
        actual_dimensions=dimensions,
    )
