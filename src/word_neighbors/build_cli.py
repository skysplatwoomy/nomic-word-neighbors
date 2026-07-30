from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_INDEX_SIZE,
    MAX_VOCABULARY_SIZE,
)
from .definition_index import (
    build_definition_index,
    remove_definition_index,
)
from .index import (
    IndexPaths,
    build_index,
    prepare_words,
    read_json,
    remove_index_files,
)
from .embedding_profile import (
    DEFAULT_MODEL_NAME,
    PROMPT_PRESETS,
    EmbeddingProfile,
    resolve_prompt_preset,
)
from .index_registry import (
    profile_from_index_metadata,
    target_index_dir,
    write_active_index,
)
from .ollama_backend import OllamaEmbedder, resolve_model
from .semantic import (
    build_semantic_catalog,
    build_semantic_lexicon,
    load_semantic_catalog,
)
from .vocabulary import (
    KAIKKI_ENGLISH_URL,
    KAIKKI_FILENAME,
    download_with_resume,
    english_vocabulary,
    file_sha256,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a resumable embedding index of English words."
    )
    parser.add_argument(
        "--words",
        type=int,
        default=DEFAULT_INDEX_SIZE,
        help="number of words to index (default: 300000)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Ollama embedding model (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--prompt-preset",
        choices=PROMPT_PRESETS,
        default="auto",
        help="embedding prompt convention (default: auto)",
    )
    parser.add_argument(
        "--index-template",
        help="custom indexed-text template containing exactly one {text}",
    )
    parser.add_argument(
        "--query-template",
        help="custom query template containing exactly one {text}",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        help="optional reduced embedding dimensions supported by the model",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Ollama inputs per request (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"index directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument("--host", help="optional Ollama host URL")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="concurrent Ollama requests (default: 1)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10_000,
        help="vectors per durable checkpoint (default: 10000)",
    )
    parser.add_argument(
        "--graph-checkpoint-every",
        type=int,
        default=250_000,
        help="graph entries per durable checkpoint (default: 250000)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="discard an existing/partial index before building",
    )
    return parser.parse_args(argv)


def progress(
    completed: int,
    total: int,
    starting_completed: int,
    elapsed: float,
) -> None:
    processed = completed - starting_completed
    rate = processed / elapsed if elapsed > 0 else 0.0
    remaining = (total - completed) / rate if rate > 0 else 0.0
    print(
        f"{completed:>7,}/{total:,} words "
        f"({completed / total:6.2%}) | {rate:,.1f} words/s | "
        f"ETA {remaining / 60:,.1f} min",
        flush=True,
    )


def definition_progress(
    stage: str,
    completed: int,
    total: int,
    starting_completed: int,
    elapsed: float,
) -> None:
    processed = completed - starting_completed
    rate = processed / elapsed if elapsed > 0 else 0.0
    remaining = (total - completed) / rate if rate > 0 else 0.0
    noun = "vectors" if stage == "vectors" else "graph entries"
    print(
        f"Definitions ({stage}): {completed:>7,}/{total:,} {noun} "
        f"({completed / total:6.2%}) | {rate:,.1f}/s | "
        f"ETA {remaining / 60:,.1f} min",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0 < args.words <= MAX_VOCABULARY_SIZE:
        print(
            f"error: --words must be between 1 and {MAX_VOCABULARY_SIZE:,}",
            file=sys.stderr,
        )
        return 2
    if args.batch_size <= 0:
        print("error: --batch-size must be positive", file=sys.stderr)
        return 2
    if args.dimensions is not None and args.dimensions <= 0:
        print("error: --dimensions must be positive", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("error: --workers must be positive", file=sys.stderr)
        return 2
    if args.checkpoint_every <= 0:
        print("error: --checkpoint-every must be positive", file=sys.stderr)
        return 2
    if args.graph_checkpoint_every <= 0:
        print(
            "error: --graph-checkpoint-every must be positive",
            file=sys.stderr,
        )
        return 2

    root = args.data_dir.resolve()
    last_download_percent = -1
    timings: dict[str, float] = {}
    overall_started = time.monotonic()

    def download_progress(downloaded: int, total: int | None) -> None:
        nonlocal last_download_percent
        if total:
            percent = int(downloaded * 100 / total)
            if percent < last_download_percent + 5 and downloaded < total:
                return
            last_download_percent = percent
            print(
                f"Downloading Kaikki vocabulary source: "
                f"{downloaded / 1024 / 1024:,.0f}/"
                f"{total / 1024 / 1024:,.0f} MiB ({percent}%)",
                flush=True,
            )

    try:
        stage_started = time.monotonic()
        model, model_digest = resolve_model(args.model, host=args.host)
        preset, index_template, query_template = resolve_prompt_preset(
            model=model,
            preset=args.prompt_preset,
            index_template=args.index_template,
            query_template=args.query_template,
        )
        embedder = OllamaEmbedder(
            model,
            host=args.host,
            dimensions=args.dimensions,
        )
        probe = np.asarray(
            embedder.embed(
                [
                    index_template.format(text="example"),
                    index_template.format(
                        text=(
                            "part of speech: noun; labels: example; "
                            "definition: a representative probe"
                        )
                    ),
                ]
            ),
            dtype=np.float32,
        )
        if probe.ndim != 2 or probe.shape[0] != 2 or probe.shape[1] <= 0:
            raise RuntimeError(
                f"Ollama returned invalid probe dimensions {probe.shape}."
            )
        profile = EmbeddingProfile(
            provider="ollama",
            model=model,
            model_digest=model_digest,
            prompt_preset=preset,
            index_template=index_template,
            query_template=query_template,
            requested_dimensions=args.dimensions,
            actual_dimensions=int(probe.shape[1]),
        )
        timings["model probe"] = time.monotonic() - stage_started

        legacy_metadata_path = root / "metadata.json"
        legacy_profile = None
        if legacy_metadata_path.exists():
            legacy_metadata = read_json(legacy_metadata_path)
            if legacy_metadata.get("status") == "complete":
                legacy_profile = profile_from_index_metadata(
                    legacy_metadata
                )
        reuse_legacy = (
            legacy_profile is not None
            and profile.model == DEFAULT_MODEL_NAME
            and profile.prompt_preset == "nomic"
            and profile.requested_dimensions is None
            and profile.actual_dimensions
            == legacy_profile.actual_dimensions
            and legacy_profile.model_digest is None
        )
        data_dir = (
            root if reuse_legacy else target_index_dir(root, profile)
        )
        paths = IndexPaths(data_dir)
        build_profile = None if reuse_legacy else profile

        if args.force:
            remove_index_files(paths)
            remove_definition_index(paths.data_dir)
        stage_started = time.monotonic()
        words = prepare_words(
            paths,
            args.words,
            lambda size: english_vocabulary(
                size,
                sources_dir=root / "sources",
                download_callback=download_progress,
            ),
        )
        timings["vocabulary"] = time.monotonic() - stage_started
        print(
            f"Building {len(words):,}-word index with {model} "
            f"({profile.actual_dimensions}d, {preset}) in "
            f"{paths.data_dir}",
            flush=True,
        )
        stage_started = time.monotonic()
        metadata = build_index(
            paths=paths,
            words=words,
            embedder=embedder,
            batch_size=args.batch_size,
            progress_callback=progress,
            profile=build_profile,
            workers=args.workers,
            checkpoint_every=args.checkpoint_every,
        )
        timings["word vectors"] = time.monotonic() - stage_started
        sources_dir = root / "sources"
        kaikki_path = sources_dir / KAIKKI_FILENAME
        stage_started = time.monotonic()
        download_with_resume(
            KAIKKI_ENGLISH_URL,
            kaikki_path,
            progress_callback=download_progress,
        )
        timings["definition source"] = time.monotonic() - stage_started
        print("Preparing definition lexicon from Kaikki...", flush=True)
        stage_started = time.monotonic()
        lexicon_path = sources_dir / "kaikki-english-definitions.sqlite3"
        build_semantic_lexicon(
            kaikki_path,
            lexicon_path,
            progress_callback=lambda rows: print(
                f"Definition lexicon: {rows:,} source entries",
                flush=True,
            ),
        )
        print("Preparing deterministic definition catalog...", flush=True)
        vocabulary_sha256 = file_sha256(paths.vocabulary)
        root_catalog_metadata = root / "definition_catalog.json"
        if root_catalog_metadata.exists():
            try:
                root_catalog = read_json(root_catalog_metadata)
            except (OSError, ValueError):
                root_catalog = {}
        else:
            root_catalog = {}
        catalog_dir = (
            root
            if root_catalog.get("vocabulary_sha256") == vocabulary_sha256
            else root / "catalogs" / vocabulary_sha256[:16]
        )
        build_semantic_catalog(
            words=words,
            vocabulary_sha256=vocabulary_sha256,
            lexicon_path=lexicon_path,
            data_dir=catalog_dir,
        )
        catalog = load_semantic_catalog(catalog_dir)
        timings["lexicon and catalog"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        definition_metadata = build_definition_index(
            catalog=catalog,
            embedder=embedder,
            batch_size=args.batch_size,
            progress_callback=definition_progress,
            profile=build_profile,
            index_data_dir=paths.data_dir,
            workers=args.workers,
            checkpoint_every=args.checkpoint_every,
            graph_checkpoint_every=args.graph_checkpoint_every,
        )
        timings["definition vectors and graph"] = (
            time.monotonic() - stage_started
        )
        active_profile = legacy_profile if reuse_legacy else profile
        write_active_index(root, active_profile.index_id)
    except KeyboardInterrupt:
        print(
            "\nBuild interrupted. Completed batches were saved; run the same "
            "command to resume.",
            file=sys.stderr,
        )
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Index ready: {int(metadata['word_count']):,} words × "
        f"{int(metadata['dimensions'])} dimensions; "
        f"{int(definition_metadata['sense_count']):,} definition senses × "
        f"{int(definition_metadata['dimensions'])} dimensions"
    )
    print(
        "Stage timings: "
        + "; ".join(
            f"{name}={elapsed / 60:.1f} min"
            for name, elapsed in timings.items()
        )
        + f"; total={(time.monotonic() - overall_started) / 60:.1f} min"
    )
    print(f"Active index: {active_profile.index_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
