from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import INDEX_FORMAT_VERSION, MODEL_NAME, TASK_PREFIX
from .embedding_batches import ordered_embedding_batches
from .embedding_profile import EmbeddingProfile, legacy_nomic_profile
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
    def partial_vocabulary(self) -> Path:
        return self.data_dir / "vocabulary.partial.txt"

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
    profile: EmbeddingProfile | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "format_version": INDEX_FORMAT_VERSION,
        "status": status,
        "model": profile.model if profile is not None else MODEL_NAME,
        "task_prefix": (
            profile.index_template
            if profile is not None
            else TASK_PREFIX + "{text}"
        ),
        "dimensions": dimensions,
        "word_count": word_count,
        "completed": completed,
        "dtype": "float32",
        "vocabulary_sha256": vocabulary_sha256,
        "vocabulary_source": (
            "ordered sources as needed: wordfreq English large, "
            "english-words Web2, english-words GCIDE, and Kaikki English "
            "Wiktionary headwords/forms"
        ),
        "kaikki_source_url": (
            "https://kaikki.org/dictionary/English/"
            "kaikki.org-dictionary-English.jsonl.gz"
        ),
        "wordfreq_version": version("wordfreq"),
        "english_words_version": version("english-words"),
    }
    if profile is not None:
        metadata["embedding_profile"] = profile.to_metadata()
    return metadata


def _validate_progress(
    progress: dict[str, object],
    *,
    word_count: int,
    vocabulary_sha256: str,
    profile: EmbeddingProfile | None,
) -> tuple[int, int]:
    supported_versions = (
        {1, INDEX_FORMAT_VERSION}
        if profile is None
        else {INDEX_FORMAT_VERSION}
    )
    if progress.get("format_version") not in supported_versions:
        raise RuntimeError(
            "The partial index has an unsupported format. Rebuild with "
            "--force."
        )
    expected = {
        "word_count": word_count,
        "vocabulary_sha256": vocabulary_sha256,
        "dtype": "float32",
    }
    if profile is not None:
        expected["embedding_profile"] = profile.to_metadata()
    else:
        expected["model"] = MODEL_NAME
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
        paths.partial_vocabulary,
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
    if paths.partial_vocabulary.exists():
        words = read_vocabulary(paths.partial_vocabulary)
        if len(words) != word_count:
            raise RuntimeError(
                f"Partial vocabulary has {len(words):,} words, but "
                f"{word_count:,} were requested. Resume with the same "
                "size or rebuild with --force."
            )
        return words

    if paths.vocabulary.exists():
        existing_words = read_vocabulary(paths.vocabulary)
        if len(existing_words) == word_count:
            return existing_words
        if len(existing_words) > word_count:
            raise RuntimeError(
                f"Existing vocabulary has {len(existing_words):,} words, but "
                f"only {word_count:,} were requested. Keep the larger index "
                "or rebuild with --force."
            )
        if not (paths.embeddings.exists() and paths.metadata.exists()):
            raise RuntimeError(
                "An incomplete index cannot be resized. Resume with the "
                "same size or rebuild with --force."
            )

        words = vocabulary_factory(word_count)
        if words[: len(existing_words)] != existing_words:
            raise RuntimeError(
                "The expanded vocabulary is not compatible with the existing "
                "index prefix; rebuilding with --force is required."
            )
        write_vocabulary(paths.partial_vocabulary, words)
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
    profile: EmbeddingProfile | None = None,
    workers: int = 1,
    checkpoint_every: int = 10_000,
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not words:
        raise ValueError("words must not be empty")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    active_vocabulary = (
        paths.partial_vocabulary
        if paths.partial_vocabulary.exists()
        else paths.vocabulary
    )
    if read_vocabulary(active_vocabulary) != words:
        raise RuntimeError(
            f"The supplied words do not match {active_vocabulary.name}."
        )

    word_count = len(words)
    vocabulary_hash = file_sha256(active_vocabulary)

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
            profile=profile,
        )
        matrix = np.lib.format.open_memmap(
            paths.partial_embeddings,
            mode="r+",
        )
        _validate_matrix_shape(matrix, word_count, dimensions)
    elif paths.embeddings.exists() or paths.metadata.exists():
        if not (paths.embeddings.exists() and paths.metadata.exists()):
            raise RuntimeError(
                "Completed index files are incomplete. Rebuild with --force."
            )
        metadata = load_index_metadata(paths, expected_profile=profile)
        existing_count = int(metadata["word_count"])
        if existing_count == word_count:
            if paths.partial_vocabulary.exists():
                raise RuntimeError(
                    "Unexpected partial vocabulary beside a completed index."
                )
            return metadata
        if (
            existing_count > word_count
            or not paths.partial_vocabulary.exists()
        ):
            raise RuntimeError(
                "A completed index with a different size already exists. "
                "Use a larger --words value to extend it or --force to rebuild."
            )

        dimensions = int(metadata["dimensions"])
        existing_matrix = np.load(paths.embeddings, mmap_mode="r")
        _validate_matrix_shape(existing_matrix, existing_count, dimensions)
        matrix = np.lib.format.open_memmap(
            paths.partial_embeddings,
            mode="w+",
            dtype=np.float32,
            shape=(word_count, dimensions),
        )
        copy_batch = 16_384
        for start in range(0, existing_count, copy_batch):
            end = min(start + copy_batch, existing_count)
            matrix[start:end] = existing_matrix[start:end]
        matrix.flush()
        del existing_matrix
        completed = existing_count
        progress = create_metadata(
            word_count=word_count,
            dimensions=dimensions,
            completed=completed,
            vocabulary_sha256=vocabulary_hash,
            status="building",
            profile=profile,
        )
        atomic_write_json(paths.progress, progress)

    starting_completed = completed
    started = time.monotonic()

    def prompt_batches() -> Iterable[list[str]]:
        for start in range(completed, word_count, batch_size):
            end = min(start + batch_size, word_count)
            if profile is None:
                yield [TASK_PREFIX + word for word in words[start:end]]
            else:
                yield [
                    profile.format_index(word) for word in words[start:end]
                ]

    last_checkpoint = completed

    def save_checkpoint() -> None:
        nonlocal last_checkpoint
        if matrix is None:
            return
        matrix.flush()
        atomic_write_json(
            paths.progress,
            create_metadata(
                word_count=word_count,
                dimensions=dimensions,
                completed=completed,
                vocabulary_sha256=vocabulary_hash,
                status="building",
                profile=profile,
            ),
        )
        last_checkpoint = completed

    try:
        embedded_batches = ordered_embedding_batches(
            embedder,
            prompt_batches(),
            workers=workers,
        )
        for prompts, embedded in embedded_batches:
            batch = np.asarray(embedded, dtype=np.float32)
            end = completed + len(prompts)
            if batch.ndim != 2 or batch.shape[0] != end - completed:
                raise RuntimeError(
                    f"Embedding backend returned {batch.shape} for "
                    f"{end - completed} inputs."
                )

            if matrix is None:
                dimensions = int(batch.shape[1])
                if dimensions <= 0:
                    raise RuntimeError(
                        "Embedding backend returned zero dimensions."
                    )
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
            if (
                profile is not None
                and batch.shape[1] != profile.actual_dimensions
            ):
                raise RuntimeError(
                    "Embedding backend dimensions do not match the selected "
                    "profile."
                )

            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise RuntimeError("Embedding backend returned a zero vector.")
            matrix[completed:end] = batch / norms
            completed = end

            if (
                completed - last_checkpoint >= checkpoint_every
                or completed == word_count
            ):
                save_checkpoint()
            if progress_callback:
                progress_callback(
                    completed,
                    word_count,
                    starting_completed,
                    time.monotonic() - started,
                )
    except BaseException:
        save_checkpoint()
        raise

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
        profile=profile,
    )
    os.replace(paths.partial_embeddings, paths.embeddings)
    if paths.partial_vocabulary.exists():
        os.replace(paths.partial_vocabulary, paths.vocabulary)
    atomic_write_json(paths.metadata, metadata)
    paths.progress.unlink(missing_ok=True)
    return metadata


def load_index_metadata(
    paths: IndexPaths,
    *,
    expected_profile: EmbeddingProfile | None = None,
) -> dict[str, object]:
    if not paths.metadata.exists() or not paths.embeddings.exists():
        raise RuntimeError(
            f"No completed index found in {paths.data_dir}. "
            "Run build-word-index first."
        )
    metadata = read_json(paths.metadata)
    if metadata.get("format_version") not in {1, INDEX_FORMAT_VERSION}:
        raise RuntimeError("Index metadata has an unsupported format.")
    required = {
        "status": "complete",
        "dtype": "float32",
    }
    mismatches = [
        key for key, value in required.items() if metadata.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "Index metadata is incompatible in: " + ", ".join(mismatches)
        )
    stored_profile = (
        EmbeddingProfile.from_metadata(metadata["embedding_profile"])
        if isinstance(metadata.get("embedding_profile"), dict)
        else legacy_nomic_profile(int(metadata["dimensions"]))
    )
    if (
        expected_profile is not None
        and stored_profile.fingerprint != expected_profile.fingerprint
    ):
        raise RuntimeError("Index metadata is incompatible in: embedding_profile")
    if int(metadata["completed"]) != int(metadata["word_count"]):
        raise RuntimeError("Index metadata says the build is incomplete.")
    if file_sha256(paths.vocabulary) != metadata.get("vocabulary_sha256"):
        raise RuntimeError("vocabulary.txt does not match the completed index.")
    return metadata


def load_index(
    paths: IndexPaths,
    *,
    expected_profile: EmbeddingProfile | None = None,
) -> tuple[list[str], np.memmap, dict[str, object]]:
    metadata = load_index_metadata(paths, expected_profile=expected_profile)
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
