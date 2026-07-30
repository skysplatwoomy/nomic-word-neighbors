from types import SimpleNamespace

import numpy as np
import pytest

from word_neighbors import ollama_backend


class FakeClient:
    def __init__(self, *, models=(), embeddings=()):
        self.models = models
        self.embeddings = embeddings
        self.embed_arguments = None

    def list(self):
        return SimpleNamespace(models=self.models)

    def embed(self, **kwargs):
        self.embed_arguments = kwargs
        return SimpleNamespace(embeddings=self.embeddings)


def test_resolve_model_records_canonical_name_and_digest(monkeypatch):
    client = FakeClient(
        models=[
            SimpleNamespace(
                model="example:latest",
                digest="sha256:resolved",
            )
        ]
    )
    monkeypatch.setattr(
        ollama_backend.ollama,
        "Client",
        lambda **_: client,
    )

    assert ollama_backend.resolve_model("example") == (
        "example:latest",
        "sha256:resolved",
    )


def test_embedder_forwards_reduced_dimensions_without_normalizing(
    monkeypatch,
):
    client = FakeClient(embeddings=[[3.0, 4.0]])
    monkeypatch.setattr(
        ollama_backend.ollama,
        "Client",
        lambda **_: client,
    )
    embedder = ollama_backend.OllamaEmbedder(
        "example:latest",
        dimensions=2,
    )

    result = embedder.embed(["hello"])

    np.testing.assert_array_equal(result, [[3.0, 4.0]])
    assert client.embed_arguments == {
        "model": "example:latest",
        "input": ["hello"],
        "truncate": False,
        "dimensions": 2,
        "keep_alive": "30m",
    }


def test_resolve_model_explains_how_to_install_missing_model(monkeypatch):
    monkeypatch.setattr(
        ollama_backend.ollama,
        "Client",
        lambda **_: FakeClient(),
    )

    with pytest.raises(RuntimeError, match="ollama pull missing"):
        ollama_backend.resolve_model("missing")

