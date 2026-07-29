from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ollama


class OllamaEmbedder:
    def __init__(self, model: str, host: str | None = None) -> None:
        self.model = model
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        try:
            response = self.client.embed(
                model=self.model,
                input=list(texts),
                truncate=False,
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

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("Ollama returned a zero-length embedding.")
        return vectors / norms
