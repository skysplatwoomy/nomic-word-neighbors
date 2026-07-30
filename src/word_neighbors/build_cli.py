from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATA_DIR,
    DEFAULT_INDEX_SIZE,
    MAX_VOCABULARY_SIZE,
    MODEL_NAME,
)
from .definition_index import (
    build_definition_index,
    remove_definition_index,
)
from .index import IndexPaths, build_index, prepare_words, remove_index_files
from .ollama_backend import OllamaEmbedder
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
        description="Build a resumable Nomic embedding index of English words."
    )
    parser.add_argument(
        "--words",
        type=int,
        default=DEFAULT_INDEX_SIZE,
        help="number of words to index (default: 300000)",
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

    paths = IndexPaths(args.data_dir.resolve())
    last_download_percent = -1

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
        if args.force:
            remove_index_files(paths)
            remove_definition_index(paths.data_dir)
        words = prepare_words(
            paths,
            args.words,
            lambda size: english_vocabulary(
                size,
                sources_dir=paths.data_dir / "sources",
                download_callback=download_progress,
            ),
        )
        print(
            f"Building {len(words):,}-word index with {MODEL_NAME} in "
            f"{paths.data_dir}",
            flush=True,
        )
        metadata = build_index(
            paths=paths,
            words=words,
            embedder=OllamaEmbedder(MODEL_NAME, host=args.host),
            batch_size=args.batch_size,
            progress_callback=progress,
        )
        sources_dir = paths.data_dir / "sources"
        kaikki_path = sources_dir / KAIKKI_FILENAME
        download_with_resume(
            KAIKKI_ENGLISH_URL,
            kaikki_path,
            progress_callback=download_progress,
        )
        print("Preparing definition lexicon from Kaikki...", flush=True)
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
        build_semantic_catalog(
            words=words,
            vocabulary_sha256=file_sha256(paths.vocabulary),
            lexicon_path=lexicon_path,
            data_dir=paths.data_dir,
        )
        catalog = load_semantic_catalog(paths.data_dir)
        definition_metadata = build_definition_index(
            catalog=catalog,
            embedder=OllamaEmbedder(MODEL_NAME, host=args.host),
            batch_size=args.batch_size,
            progress_callback=definition_progress,
        )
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
