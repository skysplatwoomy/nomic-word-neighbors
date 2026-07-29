from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import INDEX_FORMAT_VERSION, MODEL_NAME, TASK_PREFIX
from .vocabulary import file_sha256, read_vocabulary, write_vocabulary


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class IndexPaths:
    data_dir: Path

    @property
    def vocabulary(self) -> Path:
        return self.data_dir / "vocabulary.txt"

    @property
    def embeddings(self) -> Path:
        return self.data_dir / "embeddings.npy"

    @property
    def partial_embeddings(self) -> Path:
        return self.data_dir / "embeddings.partial.npy"

    @property
    def metadata(self) -> Path:
        return self.data_dir / "metadata.json"

    @property
    def progress(self) -> Path:
        return self.data_dir / "progress.json"

    @property
    def settings(self) -> Path:
        return self.data_dir / "settings.json"


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def create_metadata(
    *,
    word_count: int,
    dimensions: int,
    completed: int,
    vocabulary_sha256: str,
    status: str,
) -> dict[str, object]:
    return {
        "format_version": INDEX_FORMAT_VERSION,
        "status": status,
        "model": MODEL_NAME,
        "task_prefix": TASK_PREFIX,
        "dimensions": dimensions,
        "word_count": word_count,
        "completed": completed,
        "dtype": "float32",
        "vocabulary_sha256": vocabulary_sha256,
        "vocabulary_source": (
            "wordfreq English large wordlist, then english-words Web2 fallback"
        ),
        "wordfreq_version": version("wordfreq"),
        "english_words_version": version("english-words"),
    }


def _validate_progress(
    progress: dict[str, object],
    *,
    word_count: int,
    vocabulary_sha256: str,
) -> tuple[int, int]:
    expected = {
        "format_version": INDEX_FORMAT_VERSION,
        "model": MODEL_NAME,
        "task_prefix": TASK_PREFIX,
        "word_count": word_count,
        "vocabulary_sha256": vocabulary_sha256,
        "dtype": "float32",
    }
    mismatches = [
        key for key, value in expected.items() if progress.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "The partial index is incompatible in: "
            + ", ".join(mismatches)
            + ". Remove the data directory or rebuild with --force."
        )
    dimensions = int(progress["dimensions"])
    completed = int(progress["completed"])
    if dimensions <= 0 or not 0 <= completed <= word_count:
        raise RuntimeError("The partial index progress values are invalid.")
    return dimensions, completed


def _validate_matrix_shape(
    matrix: np.ndarray, word_count: int, dimensions: int
) -> None:
    if matrix.dtype != np.float32 or matrix.shape != (word_count, dimensions):
        raise RuntimeError(
            f"Index matrix has dtype/shape {matrix.dtype}/{matrix.shape}; "
            f"expected float32/({word_count}, {dimensions})."
        )


def remove_index_files(paths: IndexPaths) -> None:
    for path in (
        paths.vocabulary,
        paths.embeddings,
        paths.partial_embeddings,
        paths.metadata,
        paths.progress,
    ):
        path.unlink(missing_ok=True)


def prepare_words(
    paths: IndexPaths,
    word_count: int,
    vocabulary_factory: Callable[[int], list[str]],
) -> list[str]:
    if paths.vocabulary.exists():
        words = read_vocabulary(paths.vocabulary)
        if len(words) != word_count:
            raise RuntimeError(
                f"Existing vocabulary has {len(words):,} words, but "
                f"{word_count:,} were requested. Rebuild with --force."
            )
        return words

    words = vocabulary_factory(word_count)
    write_vocabulary(paths.vocabulary, words)
    return words


def build_index(
    *,
    paths: IndexPaths,
    words: list[str],
    embedder: Embedder,
    batch_size: int,
    progress_callback: Callable[[int, int, int, float], None] | None = None,
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not words:
        raise ValueError("words must not be empty")
    if read_vocabulary(paths.vocabulary) != words:
        raise RuntimeError("The supplied words do not match vocabulary.txt.")

    word_count = len(words)
    vocabulary_hash = file_sha256(paths.vocabulary)

    if paths.embeddings.exists() and paths.metadata.exists():
        metadata = load_index_metadata(paths)
        if int(metadata["word_count"]) == word_count:
            return metadata
        raise RuntimeError(
            "A completed index with a different size already exists. "
            "Rebuild with --force."
        )

    paths.data_dir.mkdir(parents=True, exist_ok=True)
    matrix: np.memmap | None = None
    completed = 0
    dimensions = 0

    if paths.partial_embeddings.exists() or paths.progress.exists():
        if not (paths.partial_embeddings.exists() and paths.progress.exists()):
            raise RuntimeError(
                "Partial index files are incomplete. Rebuild with --force."
            )
        progress = read_json(paths.progress)
        dimensions, completed = _validate_progress(
            progress,
            word_count=word_count,
            vocabulary_sha256=vocabulary_hash,
        )
        matrix = np.lib.format.open_memmap(
            paths.partial_embeddings,
            mode="r+",
        )
        _validate_matrix_shape(matrix, word_count, dimensions)

    starting_completed = completed
    started = time.monotonic()
    while completed < word_count:
        end = min(completed + batch_size, word_count)
        prompts = [TASK_PREFIX + word for word in words[completed:end]]
        batch = np.asarray(embedder.embed(prompts), dtype=np.float32)
        if batch.ndim != 2 or batch.shape[0] != end - completed:
            raise RuntimeError(
                f"Embedding backend returned {batch.shape} for "
                f"{end - completed} inputs."
            )

        if matrix is None:
            dimensions = int(batch.shape[1])
            if dimensions <= 0:
                raise RuntimeError("Embedding backend returned zero dimensions.")
            matrix = np.lib.format.open_memmap(
                paths.partial_embeddings,
                mode="w+",
                dtype=np.float32,
                shape=(word_count, dimensions),
            )
        elif batch.shape[1] != dimensions:
            raise RuntimeError(
                f"Embedding dimensions changed from {dimensions} to "
                f"{batch.shape[1]}."
            )

        norms = np.linalg.norm(batch, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("Embedding backend returned a zero vector.")
        matrix[completed:end] = batch / norms
        matrix.flush()
        completed = end

        progress = create_metadata(
            word_count=word_count,
            dimensions=dimensions,
            completed=completed,
            vocabulary_sha256=vocabulary_hash,
            status="building",
        )
        atomic_write_json(paths.progress, progress)
        if progress_callback:
            progress_callback(
                completed,
                word_count,
                starting_completed,
                time.monotonic() - started,
            )

    if matrix is None:
        raise RuntimeError("Index creation completed without an embedding matrix.")
    matrix.flush()
    del matrix

    metadata = create_metadata(
        word_count=word_count,
        dimensions=dimensions,
        completed=word_count,
        vocabulary_sha256=vocabulary_hash,
        status="complete",
    )
    os.replace(paths.partial_embeddings, paths.embeddings)
    atomic_write_json(paths.metadata, metadata)
    paths.progress.unlink(missing_ok=True)
    return metadata


def load_index_metadata(paths: IndexPaths) -> dict[str, object]:
    if not paths.metadata.exists() or not paths.embeddings.exists():
        raise RuntimeError(
            f"No completed index found in {paths.data_dir}. "
            "Run build-word-index first."
        )
    metadata = read_json(paths.metadata)
    required = {
        "format_version": INDEX_FORMAT_VERSION,
        "status": "complete",
        "model": MODEL_NAME,
        "task_prefix": TASK_PREFIX,
        "dtype": "float32",
    }
    mismatches = [
        key for key, value in required.items() if metadata.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "Index metadata is incompatible in: " + ", ".join(mismatches)
        )
    if int(metadata["completed"]) != int(metadata["word_count"]):
        raise RuntimeError("Index metadata says the build is incomplete.")
    if file_sha256(paths.vocabulary) != metadata.get("vocabulary_sha256"):
        raise RuntimeError("vocabulary.txt does not match the completed index.")
    return metadata


def load_index(paths: IndexPaths) -> tuple[list[str], np.memmap, dict[str, object]]:
    metadata = load_index_metadata(paths)
    words = read_vocabulary(paths.vocabulary)
    matrix = np.load(paths.embeddings, mmap_mode="r")
    _validate_matrix_shape(
        matrix,
        int(metadata["word_count"]),
        int(metadata["dimensions"]),
    )
    if len(words) != int(metadata["word_count"]):
        raise RuntimeError("Vocabulary length does not match index metadata.")
    return words, matrix, metadata
