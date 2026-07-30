from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ollama


def _value(item, name: str):
    if hasattr(item, name):
        return getattr(item, name)
    if isinstance(item, dict):
        return item.get(name)
    return None


def resolve_model(
    model: str,
    *,
    host: str | None = None,
) -> tuple[str, str]:
    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        response = client.list()
    except Exception as exc:
        raise RuntimeError(
            f"Could not list Ollama models. Ensure Ollama is running: {exc}"
        ) from exc
    models = _value(response, "models") or []
    requested = model.strip()
    accepted = {requested}
    if ":" not in requested:
        accepted.add(requested + ":latest")
    for installed in models:
        installed_name = _value(installed, "model") or _value(
            installed, "name"
        )
        if installed_name in accepted:
            digest = _value(installed, "digest")
            if not digest:
                raise RuntimeError(
                    f"Ollama did not report a digest for '{installed_name}'."
                )
            return str(installed_name), str(digest)
    raise RuntimeError(
        f"Ollama model '{model}' is not installed. Run: ollama pull {model}"
    )


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        host: str | None = None,
        *,
        dimensions: int | None = None,
        keep_alive: str | float | None = "30m",
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.keep_alive = keep_alive
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        try:
            response = self.client.embed(
                model=self.model,
                input=list(texts),
                truncate=False,
                dimensions=self.dimensions,
                keep_alive=self.keep_alive,
            )
        except Exception as exc:
            raise RuntimeError(
                "Ollama embedding failed. Ensure Ollama is running and "
                f"'{self.model}' is installed. Original error: {exc}"
            ) from exc

        raw = (
            response.embeddings
            if hasattr(response, "embeddings")
            else response["embeddings"]
        )
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise RuntimeError(
                f"Ollama returned shape {vectors.shape}; expected "
                f"({len(texts)}, embedding_dimensions)."
            )

        return vectors
