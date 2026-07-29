from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_TOP_K,
    MODEL_NAME,
    TASK_PREFIX,
    VOCABULARY_MODES,
)
from .index import IndexPaths, load_index
from .ollama_backend import OllamaEmbedder
from .search import nearest_words
from .settings import Settings, load_settings, save_settings

VALID_QUERY = re.compile(r"[a-z]+")
EXIT_COMMANDS = {"/quit", "/exit"}
CONFIG_COMMAND = "/config"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find semantically similar English words with Nomic."
    )
    parser.add_argument("word", nargs="?", help="word to query; omit for interactive mode")
    parser.add_argument(
        "--vocab",
        choices=VOCABULARY_MODES,
        default=None,
        help="temporary search breadth override (default: saved setting or 100k)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help=(
            "temporary result-count override "
            f"(default: saved setting or {DEFAULT_TOP_K})"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"index directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument("--host", help="optional Ollama host URL")
    return parser.parse_args(argv)


def normalize_query(value: str) -> str:
    word = value.strip().lower()
    if VALID_QUERY.fullmatch(word) is None:
        raise ValueError("enter one word containing only the letters a-z")
    return word


def configure_session(
    vocabulary_mode: str,
    top_k: int,
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> tuple[str, int]:
    mode_choices = "/".join(VOCABULARY_MODES)
    while True:
        raw_mode = input_func(
            f"vocabulary [{mode_choices}] "
            f"(current: {vocabulary_mode}, Enter to keep)> "
        ).strip().lower()
        if not raw_mode:
            break
        if raw_mode in VOCABULARY_MODES:
            vocabulary_mode = raw_mode
            break
        output_func(f"error: choose {', '.join(VOCABULARY_MODES)}")

    while True:
        raw_top = input_func(
            f"words to show (current: {top_k}, Enter to keep)> "
        ).strip()
        if not raw_top:
            break
        try:
            candidate = int(raw_top)
        except ValueError:
            candidate = 0
        if candidate > 0:
            top_k = candidate
            break
        output_func("error: enter a positive whole number")

    return vocabulary_mode, top_k


def print_neighbors(
    *,
    word: str,
    vocabulary_size: int,
    top_k: int,
    words: list[str],
    embeddings,
    embedder: OllamaEmbedder,
) -> None:
    started = time.perf_counter()
    query_vector = embedder.embed([TASK_PREFIX + word])[0]
    neighbors = nearest_words(
        words=words,
        embeddings=embeddings,
        query_vector=query_vector,
        vocabulary_size=vocabulary_size,
        top_k=top_k,
        query_word=word,
    )
    response_time = time.perf_counter() - started
    print(
        f"\n{top_k} closest words to '{word}' "
        f"({vocabulary_size:,}-word vocabulary, {response_time:.3f}s):"
    )
    for rank, neighbor in enumerate(neighbors, start=1):
        print(f"{rank:>2}. {neighbor.word:<24} {neighbor.score:.4f}")
    print()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.top is not None and args.top <= 0:
        print("error: --top must be positive", file=sys.stderr)
        return 2

    paths = IndexPaths(args.data_dir.resolve())
    try:
        persisted = load_settings(paths.settings)
    except RuntimeError as exc:
        print(f"warning: {exc}; using defaults", file=sys.stderr)
        persisted = Settings()

    vocabulary_mode = args.vocab or persisted.vocabulary_mode
    vocabulary_size = VOCABULARY_MODES[vocabulary_mode]
    top_k = args.top if args.top is not None else persisted.top_k
    try:
        words, embeddings, metadata = load_index(paths)
        if int(metadata["word_count"]) < vocabulary_size:
            raise RuntimeError(
                f"The index contains {int(metadata['word_count']):,} words, "
                f"but --vocab {args.vocab} requires {vocabulary_size:,}."
            )
        embedder = OllamaEmbedder(MODEL_NAME, host=args.host)

        if args.word is not None:
            word = normalize_query(args.word)
            print_neighbors(
                word=word,
                vocabulary_size=vocabulary_size,
                top_k=top_k,
                words=words,
                embeddings=embeddings,
                embedder=embedder,
            )
            return 0

        print(
            f"Nomic word neighbors ({vocabulary_mode} vocabulary, top {top_k}). "
            "Commands: /config, /quit, /exit"
        )
        while True:
            try:
                raw = input("word> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            command = raw.strip().lower()
            if command in EXIT_COMMANDS:
                return 0
            if command == CONFIG_COMMAND:
                try:
                    new_mode, new_top_k = configure_session(
                        vocabulary_mode,
                        top_k,
                    )
                    new_vocabulary_size = VOCABULARY_MODES[new_mode]
                    if int(metadata["word_count"]) < new_vocabulary_size:
                        raise RuntimeError(
                            f"The index contains "
                            f"{int(metadata['word_count']):,} words, but "
                            f"{new_mode} requires {new_vocabulary_size:,}."
                        )
                    save_settings(
                        paths.settings,
                        Settings(
                            vocabulary_mode=new_mode,
                            top_k=new_top_k,
                        ),
                    )
                    vocabulary_mode = new_mode
                    vocabulary_size = new_vocabulary_size
                    top_k = new_top_k
                    print(
                        "Configuration saved: "
                        f"vocabulary={vocabulary_mode}, top={top_k}"
                    )
                except (EOFError, KeyboardInterrupt):
                    print("\nConfiguration unchanged.")
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"error: {exc}", file=sys.stderr)
                continue
            if not raw.strip():
                continue
            try:
                word = normalize_query(raw)
                print_neighbors(
                    word=word,
                    vocabulary_size=vocabulary_size,
                    top_k=top_k,
                    words=words,
                    embeddings=embeddings,
                    embedder=embedder,
                )
            except (RuntimeError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
