from __future__ import annotations

import hashlib
import os
import shutil
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np
from usearch.index import Index

from .config import MODEL_NAME
from .index import atomic_write_json, read_json
from .semantic import (
    SEMANTIC_CATALOG_VERSION,
    SEMANTIC_PROMPT_VERSION,
    SemanticCatalog,
)
from .vocabulary import file_sha256

DEFINITION_INDEX_FORMAT_VERSION = 1
HNSW_CONNECTIVITY = 16
HNSW_EXPANSION_ADD = 128
HNSW_EXPANSION_SEARCH = 128
HNSW_CHECKPOINT_SIZE = 100_000


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def definition_path(data_dir: Path, name: str) -> Path:
    return data_dir / name


def definition_vectors_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_vectors.npy")


def definition_graph_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_search.usearch")


def definition_metadata_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_metadata.json")


def definition_progress_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_progress.json")


def _partial_vectors_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_vectors.partial.npy")


def _partial_graph_path(data_dir: Path) -> Path:
    return definition_path(data_dir, "definition_search.partial.usearch")


def remove_definition_index(data_dir: Path) -> None:
    for name in (
        "definition_catalog.json",
        "definition_catalog.npz",
        "definition_families.json",
        "definition_senses.jsonl",
        "definition_vectors.npy",
        "definition_vectors.partial.npy",
        "definition_search.usearch",
        "definition_search.partial.usearch",
        "definition_metadata.json",
        "definition_progress.json",
    ):
        definition_path(data_dir, name).unlink(missing_ok=True)


def _normalized_batch(
    embedder: Embedder,
    prompts: list[str],
) -> np.ndarray:
    batch = np.asarray(embedder.embed(prompts), dtype=np.float32)
    if batch.ndim != 2 or batch.shape[0] != len(prompts):
        raise RuntimeError(
            f"Embedding backend returned {batch.shape} for "
            f"{len(prompts)} definition prompts."
        )
    if batch.shape[1] <= 0:
        raise RuntimeError("Embedding backend returned zero dimensions.")
    norms = np.linalg.norm(batch, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError("Embedding backend returned a zero vector.")
    return batch / norms


def _prefix_sha256(path: Path, line_count: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for _ in range(line_count):
            line = source.readline()
            if not line:
                raise RuntimeError(
                    "The expanded definition catalog is shorter than its "
                    "existing index."
                )
            digest.update(line)
    return digest.hexdigest()


def _vector_progress(
    *,
    catalog: SemanticCatalog,
    dimensions: int,
    completed: int,
    senses_sha256: str,
) -> dict[str, object]:
    return {
        "format_version": DEFINITION_INDEX_FORMAT_VERSION,
        "stage": "vectors",
        "model": MODEL_NAME,
        "prompt_version": SEMANTIC_PROMPT_VERSION,
        "catalog_version": SEMANTIC_CATALOG_VERSION,
        "sense_count": catalog.sense_count,
        "dimensions": dimensions,
        "completed": completed,
        "dtype": "float16",
        "senses_sha256": senses_sha256,
    }


def _graph_progress(
    *,
    catalog: SemanticCatalog,
    dimensions: int,
    completed: int,
    senses_sha256: str,
) -> dict[str, object]:
    payload = _vector_progress(
        catalog=catalog,
        dimensions=dimensions,
        completed=completed,
        senses_sha256=senses_sha256,
    )
    payload["stage"] = "graph"
    return payload


def _validate_progress(
    progress: dict[str, object],
    *,
    catalog: SemanticCatalog,
    senses_sha256: str,
) -> tuple[str, int, int]:
    expected = {
        "format_version": DEFINITION_INDEX_FORMAT_VERSION,
        "model": MODEL_NAME,
        "prompt_version": SEMANTIC_PROMPT_VERSION,
        "catalog_version": SEMANTIC_CATALOG_VERSION,
        "sense_count": catalog.sense_count,
        "dtype": "float16",
        "senses_sha256": senses_sha256,
    }
    mismatches = [
        key for key, expected_value in expected.items()
        if progress.get(key) != expected_value
    ]
    if mismatches:
        raise RuntimeError(
            "Partial definition index is incompatible in: "
            + ", ".join(mismatches)
            + ". Rebuild with --force."
        )
    stage = str(progress["stage"])
    dimensions = int(progress["dimensions"])
    completed = int(progress["completed"])
    if stage not in {"vectors", "graph"}:
        raise RuntimeError("Definition progress has an invalid stage.")
    if dimensions <= 0 or not 0 <= completed <= catalog.sense_count:
        raise RuntimeError("Definition progress values are invalid.")
    return stage, dimensions, completed


def _validate_vector_matrix(
    matrix: np.ndarray,
    *,
    sense_count: int,
    dimensions: int,
) -> None:
    if matrix.dtype != np.float16 or matrix.shape != (
        sense_count,
        dimensions,
    ):
        raise RuntimeError(
            f"Definition matrix has dtype/shape {matrix.dtype}/{matrix.shape}; "
            f"expected float16/({sense_count}, {dimensions})."
        )


def _load_existing_metadata(data_dir: Path) -> dict[str, object] | None:
    path = definition_metadata_path(data_dir)
    if not path.exists():
        return None
    return read_json(path)


def build_definition_index(
    *,
    catalog: SemanticCatalog,
    embedder: Embedder,
    batch_size: int,
    progress_callback: (
        Callable[[str, int, int, int, float], None] | None
    ) = None,
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if catalog.sense_count <= 0:
        raise RuntimeError("No eligible definition senses were found.")

    data_dir = catalog.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    senses_path = definition_path(data_dir, "definition_senses.jsonl")
    senses_sha256 = file_sha256(senses_path)
    vectors_path = definition_vectors_path(data_dir)
    partial_vectors = _partial_vectors_path(data_dir)
    graph_path = definition_graph_path(data_dir)
    partial_graph = _partial_graph_path(data_dir)
    progress_path = definition_progress_path(data_dir)

    existing_metadata = _load_existing_metadata(data_dir)
    if existing_metadata is not None:
        existing_count = int(existing_metadata.get("sense_count", -1))
        if (
            existing_count == catalog.sense_count
            and existing_metadata.get("senses_sha256") == senses_sha256
            and vectors_path.exists()
            and graph_path.exists()
        ):
            load_definition_index(catalog)
            return existing_metadata

    dimensions = 0
    completed = 0
    matrix: np.memmap | None = None
    stage = "vectors"
    progress: dict[str, object] | None = None
    if progress_path.exists():
        progress = read_json(progress_path)
        stage, dimensions, completed = _validate_progress(
            progress,
            catalog=catalog,
            senses_sha256=senses_sha256,
        )
        if (
            stage == "vectors"
            and completed == catalog.sense_count
            and not partial_vectors.exists()
            and vectors_path.exists()
        ):
            completed_vectors = np.load(vectors_path, mmap_mode="r")
            _validate_vector_matrix(
                completed_vectors,
                sense_count=catalog.sense_count,
                dimensions=dimensions,
            )
            del completed_vectors
            stage = "graph"
            completed = 0
            atomic_write_json(
                progress_path,
                _graph_progress(
                    catalog=catalog,
                    dimensions=dimensions,
                    completed=0,
                    senses_sha256=senses_sha256,
                ),
            )

    if stage == "vectors":
        if progress is not None:
            if not partial_vectors.exists():
                raise RuntimeError(
                    "Definition vector progress exists without its matrix."
                )
            matrix = np.lib.format.open_memmap(
                partial_vectors,
                mode="r+",
            )
            _validate_vector_matrix(
                matrix,
                sense_count=catalog.sense_count,
                dimensions=dimensions,
            )
        elif existing_metadata is not None and vectors_path.exists():
            old_count = int(existing_metadata["sense_count"])
            old_dimensions = int(existing_metadata["dimensions"])
            old_hash = str(existing_metadata["senses_sha256"])
            if (
                0 < old_count < catalog.sense_count
                and _prefix_sha256(senses_path, old_count) == old_hash
            ):
                old_matrix = np.load(vectors_path, mmap_mode="r")
                _validate_vector_matrix(
                    old_matrix,
                    sense_count=old_count,
                    dimensions=old_dimensions,
                )
                dimensions = old_dimensions
                matrix = np.lib.format.open_memmap(
                    partial_vectors,
                    mode="w+",
                    dtype=np.float16,
                    shape=(catalog.sense_count, dimensions),
                )
                matrix[:old_count] = old_matrix
                matrix.flush()
                del old_matrix
                completed = old_count

        starting_completed = completed
        started = time.monotonic()
        prompts = catalog.iter_prompts(start=completed)
        while completed < catalog.sense_count:
            count = min(batch_size, catalog.sense_count - completed)
            prompt_batch = [next(prompts) for _ in range(count)]
            batch = _normalized_batch(embedder, prompt_batch)
            if matrix is None:
                dimensions = int(batch.shape[1])
                matrix = np.lib.format.open_memmap(
                    partial_vectors,
                    mode="w+",
                    dtype=np.float16,
                    shape=(catalog.sense_count, dimensions),
                )
            elif batch.shape[1] != dimensions:
                raise RuntimeError(
                    f"Definition embedding dimensions changed from "
                    f"{dimensions} to {batch.shape[1]}."
                )
            end = completed + count
            matrix[completed:end] = batch.astype(np.float16)
            matrix.flush()
            completed = end
            atomic_write_json(
                progress_path,
                _vector_progress(
                    catalog=catalog,
                    dimensions=dimensions,
                    completed=completed,
                    senses_sha256=senses_sha256,
                ),
            )
            if progress_callback:
                progress_callback(
                    "vectors",
                    completed,
                    catalog.sense_count,
                    starting_completed,
                    time.monotonic() - started,
                )

        if matrix is None:
            raise RuntimeError("Definition vector build produced no matrix.")
        matrix.flush()
        del matrix
        os.replace(partial_vectors, vectors_path)
        completed = 0
        atomic_write_json(
            progress_path,
            _graph_progress(
                catalog=catalog,
                dimensions=dimensions,
                completed=0,
                senses_sha256=senses_sha256,
            ),
        )

    vectors = np.load(vectors_path, mmap_mode="r")
    _validate_vector_matrix(
        vectors,
        sense_count=catalog.sense_count,
        dimensions=dimensions,
    )

    graph_completed = 0
    if progress_path.exists():
        graph_progress = read_json(progress_path)
        graph_stage, graph_dimensions, graph_completed = _validate_progress(
            graph_progress,
            catalog=catalog,
            senses_sha256=senses_sha256,
        )
        if graph_stage != "graph" or graph_dimensions != dimensions:
            raise RuntimeError("Definition graph progress is incompatible.")

    if (
        graph_completed == catalog.sense_count
        and graph_path.exists()
        and not partial_graph.exists()
    ):
        index = Index.restore(graph_path, view=False)
        if index is None:
            raise RuntimeError("Could not restore completed definition graph.")
    elif graph_completed and partial_graph.exists():
        index = Index.restore(partial_graph, view=False)
        if index is None:
            raise RuntimeError("Could not restore partial definition graph.")
    else:
        graph_completed = 0
        if (
            existing_metadata is not None
            and graph_path.exists()
            and int(existing_metadata.get("sense_count", -1))
            < catalog.sense_count
            and int(existing_metadata.get("dimensions", -1)) == dimensions
        ):
            old_count = int(existing_metadata["sense_count"])
            old_hash = str(existing_metadata["senses_sha256"])
            if _prefix_sha256(senses_path, old_count) == old_hash:
                shutil.copy2(graph_path, partial_graph)
                index = Index.restore(partial_graph, view=False)
                if index is None:
                    raise RuntimeError(
                        "Could not restore existing definition graph."
                    )
                graph_completed = old_count
            else:
                index = _new_index(dimensions)
        else:
            index = _new_index(dimensions)

    graph_start = graph_completed
    graph_started = time.monotonic()
    while graph_completed < catalog.sense_count:
        end = min(
            graph_completed + HNSW_CHECKPOINT_SIZE,
            catalog.sense_count,
        )
        keys = np.arange(graph_completed, end, dtype=np.uint64)
        index.add(
            keys,
            np.asarray(vectors[graph_completed:end], dtype=np.float32),
            copy=True,
        )
        graph_completed = end
        index.save(partial_graph)
        atomic_write_json(
            progress_path,
            _graph_progress(
                catalog=catalog,
                dimensions=dimensions,
                completed=graph_completed,
                senses_sha256=senses_sha256,
            ),
        )
        if progress_callback:
            progress_callback(
                "graph",
                graph_completed,
                catalog.sense_count,
                graph_start,
                time.monotonic() - graph_started,
            )

    index.save(partial_graph)
    os.replace(partial_graph, graph_path)
    metadata = {
        "format_version": DEFINITION_INDEX_FORMAT_VERSION,
        "status": "complete",
        "model": MODEL_NAME,
        "prompt_version": SEMANTIC_PROMPT_VERSION,
        "catalog_version": SEMANTIC_CATALOG_VERSION,
        "sense_count": catalog.sense_count,
        "family_count": len(catalog.families),
        "word_count": catalog.word_count,
        "dimensions": dimensions,
        "vector_dtype": "float16",
        "metric": "cosine",
        "senses_sha256": senses_sha256,
        "vectors_sha256": file_sha256(vectors_path),
        "hnsw_connectivity": HNSW_CONNECTIVITY,
        "hnsw_expansion_add": HNSW_EXPANSION_ADD,
        "hnsw_expansion_search": HNSW_EXPANSION_SEARCH,
        "usearch_version": version("usearch"),
    }
    atomic_write_json(definition_metadata_path(data_dir), metadata)
    progress_path.unlink(missing_ok=True)
    return metadata


def _new_index(dimensions: int) -> Index:
    return Index(
        ndim=dimensions,
        metric="cos",
        dtype="f16",
        connectivity=HNSW_CONNECTIVITY,
        expansion_add=HNSW_EXPANSION_ADD,
        expansion_search=HNSW_EXPANSION_SEARCH,
    )


def load_definition_index(
    catalog: SemanticCatalog,
) -> tuple[np.memmap, Index, dict[str, object]]:
    data_dir = catalog.data_dir
    required_paths = (
        definition_vectors_path(data_dir),
        definition_graph_path(data_dir),
        definition_metadata_path(data_dir),
    )
    if not all(path.exists() for path in required_paths):
        raise RuntimeError(
            "Definition index is missing. Run build-word-index or use "
            "--ranking word."
        )
    metadata = read_json(definition_metadata_path(data_dir))
    expected = {
        "format_version": DEFINITION_INDEX_FORMAT_VERSION,
        "status": "complete",
        "model": MODEL_NAME,
        "prompt_version": SEMANTIC_PROMPT_VERSION,
        "catalog_version": SEMANTIC_CATALOG_VERSION,
        "sense_count": catalog.sense_count,
        "word_count": catalog.word_count,
        "vector_dtype": "float16",
        "metric": "cosine",
    }
    mismatches = [
        key for key, expected_value in expected.items()
        if metadata.get(key) != expected_value
    ]
    if mismatches:
        raise RuntimeError(
            "Definition index is incompatible in: " + ", ".join(mismatches)
        )
    dimensions = int(metadata["dimensions"])
    if dimensions <= 0:
        raise RuntimeError("Definition index has invalid dimensions.")
    vectors = np.load(definition_vectors_path(data_dir), mmap_mode="r")
    _validate_vector_matrix(
        vectors,
        sense_count=catalog.sense_count,
        dimensions=dimensions,
    )
    if file_sha256(
        definition_path(data_dir, "definition_senses.jsonl")
    ) != metadata.get("senses_sha256"):
        raise RuntimeError("Definition sense catalog does not match its index.")
    graph = Index.restore(definition_graph_path(data_dir), view=True)
    if graph is None:
        raise RuntimeError("Could not load definition search graph.")
    if int(graph.ndim) != dimensions or len(graph) != catalog.sense_count:
        raise RuntimeError(
            "Definition graph dimensions or length do not match metadata."
        )
    return vectors, graph, metadata
