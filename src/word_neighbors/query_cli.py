from __future__ import annotations

import argparse
import re
import sys
import textwrap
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
from .definition_index import load_definition_index
from .index import IndexPaths, load_index
from .ollama_backend import OllamaEmbedder
from .search import nearest_words
from .semantic import load_semantic_catalog
from .semantic_search import nearest_semantic_words, sense_excerpt
from .settings import (
    RANKING_MODES,
    Settings,
    load_settings,
    save_settings,
)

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
        "--ranking",
        choices=RANKING_MODES,
        default=None,
        help="temporary ranking override (word, definition, or hybrid)",
    )
    details = parser.add_mutually_exclusive_group()
    details.add_argument(
        "--details",
        dest="show_details",
        action="store_true",
        help="show the matched candidate definition",
    )
    details.add_argument(
        "--no-details",
        dest="show_details",
        action="store_false",
        help="hide matched candidate definitions",
    )
    parser.set_defaults(show_details=None)
    sense_balance = parser.add_mutually_exclusive_group()
    sense_balance.add_argument(
        "--balance-senses",
        dest="balance_senses",
        action="store_true",
        help="spread semantic results evenly across query senses",
    )
    sense_balance.add_argument(
        "--no-balance-senses",
        dest="balance_senses",
        action="store_false",
        help="rank semantic results in one global score order",
    )
    parser.set_defaults(balance_senses=None)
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
    ranking_mode: str,
    show_details: bool,
    balance_senses: bool,
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> tuple[str, int, str, bool, bool]:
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

    while True:
        raw_ranking = input_func(
            f"ranking [{'/'.join(RANKING_MODES)}] "
            f"(current: {ranking_mode}, Enter to keep)> "
        ).strip().lower()
        if not raw_ranking:
            break
        if raw_ranking in RANKING_MODES:
            ranking_mode = raw_ranking
            break
        output_func(f"error: choose {', '.join(RANKING_MODES)}")

    while True:
        current_details = "on" if show_details else "off"
        raw_details = input_func(
            f"definition details [on/off] "
            f"(current: {current_details}, Enter to keep)> "
        ).strip().lower()
        if not raw_details:
            break
        if raw_details in {"on", "yes", "true", "1"}:
            show_details = True
            break
        if raw_details in {"off", "no", "false", "0"}:
            show_details = False
            break
        output_func("error: choose on or off")

    while True:
        current_balance = "on" if balance_senses else "off"
        raw_balance = input_func(
            f"sense-balanced results [on/off] "
            f"(current: {current_balance}, Enter to keep)> "
        ).strip().lower()
        if not raw_balance:
            break
        if raw_balance in {"on", "yes", "true", "1"}:
            balance_senses = True
            break
        if raw_balance in {"off", "no", "false", "0"}:
            balance_senses = False
            break
        output_func("error: choose on or off")

    return (
        vocabulary_mode,
        top_k,
        ranking_mode,
        show_details,
        balance_senses,
    )


def print_neighbors(
    *,
    word: str,
    vocabulary_size: int,
    top_k: int,
    words: list[str],
    embeddings,
    embedder: OllamaEmbedder,
    ranking_mode: str = "word",
    show_details: bool = False,
    balance_senses: bool = True,
    catalog=None,
    definition_vectors=None,
    definition_graph=None,
    word_id_by_value=None,
) -> None:
    started = time.perf_counter()
    query_vector = embedder.embed([TASK_PREFIX + word])[0]
    if ranking_mode == "word":
        neighbors = nearest_words(
            words=words,
            embeddings=embeddings,
            query_vector=query_vector,
            vocabulary_size=vocabulary_size,
            top_k=top_k,
            query_word=word,
        )
    else:
        if (
            catalog is None
            or definition_vectors is None
            or definition_graph is None
        ):
            raise RuntimeError(
                "Definition index is missing. Run build-word-index or use "
                "--ranking word."
            )
        neighbors = nearest_semantic_words(
            words=words,
            word_embeddings=embeddings,
            raw_query_vector=query_vector,
            vocabulary_size=vocabulary_size,
            top_k=top_k,
            query_word=word,
            ranking_mode=ranking_mode,
            catalog=catalog,
            definition_vectors=definition_vectors,
            graph=definition_graph,
            word_id_by_value=word_id_by_value,
            balance_senses=balance_senses,
        )
    response_time = time.perf_counter() - started
    balance_label = (
        f", sense balance {'on' if balance_senses else 'off'}"
        if ranking_mode != "word"
        else ""
    )
    print(
        f"\n{top_k} closest words to '{word}' "
        f"({vocabulary_size:,}-word vocabulary, {ranking_mode}"
        f"{balance_label}, "
        f"{response_time:.3f}s):"
    )
    sense_records = {}
    if ranking_mode != "word" and show_details:
        sense_ids = [
            sense_id
            for neighbor in neighbors
            for sense_id in (
                neighbor.query_sense_id,
                neighbor.candidate_sense_id,
            )
            if sense_id is not None
        ]
        sense_records = catalog.read_senses(sense_ids)

    for rank, neighbor in enumerate(neighbors, start=1):
        line = f"{rank:>2}. {neighbor.word:<24} {neighbor.score:.4f}"
        if ranking_mode != "word" and show_details:
            if neighbor.query_fallback:
                query_label = "raw-word fallback"
            else:
                query_label = sense_excerpt(
                    sense_records[neighbor.query_sense_id]
                )
            line += f"  [query sense: {query_label}]"
        print(line)
        if (
            ranking_mode != "word"
            and show_details
            and neighbor.candidate_sense_id is not None
        ):
            candidate = sense_records[neighbor.candidate_sense_id]
            detail = f"candidate sense: {candidate.label} — {candidate.gloss}"
            print(
                textwrap.fill(
                    detail,
                    width=88,
                    initial_indent="    ",
                    subsequent_indent="    ",
                )
            )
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
    ranking_mode = args.ranking or persisted.ranking_mode
    show_details = (
        args.show_details
        if args.show_details is not None
        else persisted.show_details
    )
    balance_senses = (
        args.balance_senses
        if args.balance_senses is not None
        else persisted.balance_senses
    )
    try:
        words, embeddings, metadata = load_index(paths)
        word_id_by_value = {
            indexed_word: index
            for index, indexed_word in enumerate(words)
        }
        if int(metadata["word_count"]) < vocabulary_size:
            raise RuntimeError(
                f"The index contains {int(metadata['word_count']):,} words, "
                f"but --vocab {args.vocab} requires {vocabulary_size:,}."
            )
        embedder = OllamaEmbedder(MODEL_NAME, host=args.host)
        catalog = None
        definition_vectors = None
        definition_graph = None
        if ranking_mode != "word":
            catalog = load_semantic_catalog(paths.data_dir)
            (
                definition_vectors,
                definition_graph,
                _,
            ) = load_definition_index(catalog)

        if args.word is not None:
            word = normalize_query(args.word)
            print_neighbors(
                word=word,
                vocabulary_size=vocabulary_size,
                top_k=top_k,
                words=words,
                embeddings=embeddings,
                embedder=embedder,
                ranking_mode=ranking_mode,
                show_details=show_details,
                balance_senses=balance_senses,
                catalog=catalog,
                definition_vectors=definition_vectors,
                definition_graph=definition_graph,
                word_id_by_value=word_id_by_value,
            )
            return 0

        print(
            f"Nomic word neighbors ({vocabulary_mode} vocabulary, top {top_k}, "
            f"{ranking_mode} ranking, "
            f"sense balance {'on' if balance_senses else 'off'}). "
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
                    (
                        new_mode,
                        new_top_k,
                        new_ranking_mode,
                        new_show_details,
                        new_balance_senses,
                    ) = configure_session(
                        vocabulary_mode,
                        top_k,
                        ranking_mode,
                        show_details,
                        balance_senses,
                    )
                    new_vocabulary_size = VOCABULARY_MODES[new_mode]
                    if int(metadata["word_count"]) < new_vocabulary_size:
                        raise RuntimeError(
                            f"The index contains "
                            f"{int(metadata['word_count']):,} words, but "
                            f"{new_mode} requires {new_vocabulary_size:,}."
                        )
                    if new_ranking_mode != "word" and catalog is None:
                        catalog = load_semantic_catalog(paths.data_dir)
                        (
                            definition_vectors,
                            definition_graph,
                            _,
                        ) = load_definition_index(catalog)
                    save_settings(
                        paths.settings,
                        Settings(
                            vocabulary_mode=new_mode,
                            top_k=new_top_k,
                            ranking_mode=new_ranking_mode,
                            show_details=new_show_details,
                            balance_senses=new_balance_senses,
                        ),
                    )
                    vocabulary_mode = new_mode
                    vocabulary_size = new_vocabulary_size
                    top_k = new_top_k
                    ranking_mode = new_ranking_mode
                    show_details = new_show_details
                    balance_senses = new_balance_senses
                    print(
                        "Configuration saved: "
                        f"vocabulary={vocabulary_mode}, top={top_k}, "
                        f"ranking={ranking_mode}, "
                        f"details={'on' if show_details else 'off'}, "
                        "sense_balance="
                        f"{'on' if balance_senses else 'off'}"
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
                    ranking_mode=ranking_mode,
                    show_details=show_details,
                    balance_senses=balance_senses,
                    catalog=catalog,
                    definition_vectors=definition_vectors,
                    definition_graph=definition_graph,
                    word_id_by_value=word_id_by_value,
                )
            except (RuntimeError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
