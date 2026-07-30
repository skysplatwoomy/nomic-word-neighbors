from __future__ import annotations

import argparse
import re
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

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
from .semantic import (
    SenseRecord,
    load_semantic_catalog,
    normalize_text,
)
from .semantic_search import nearest_semantic_words, sense_excerpt
from .settings import (
    DEFINITION_DETAIL_MODES,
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
        dest="definition_details",
        action="store_const",
        const="on",
        help="show the matched candidate definition",
    )
    details.add_argument(
        "--no-details",
        dest="definition_details",
        action="store_const",
        const="off",
        help="hide matched candidate definitions",
    )
    details.add_argument(
        "--short-details",
        dest="definition_details",
        action="store_const",
        const="short",
        help="number query definitions and use short inline references",
    )
    parser.set_defaults(definition_details=None)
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


def indexed_query_sense_ids(
    word: str,
    *,
    catalog,
    word_id_by_value: dict[str, int],
) -> np.ndarray:
    word_id = word_id_by_value.get(word)
    if word_id is None:
        return np.empty(0, dtype=np.int32)
    return catalog.sense_ids_for_word(word_id)


def prompt_for_query_definition(
    word: str,
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> tuple[SenseRecord, ...] | None:
    output_func(
        f"No indexed dictionary definition was found for '{word}'."
    )
    try:
        gloss = normalize_text(
            input_func("definition (blank to cancel)> ")
        )
        if not gloss:
            return None
        part_of_speech = normalize_text(
            input_func("part of speech (optional)> ")
        )
        raw_labels = input_func(
            "semantic labels (comma-separated, optional)> "
        )
    except (EOFError, KeyboardInterrupt):
        output_func("")
        return None

    labels: list[str] = []
    for raw_label in raw_labels.split(","):
        label = normalize_text(raw_label)
        if label and label not in labels:
            labels.append(label)
    return (
        SenseRecord(
            sense_id=-1,
            family_id=-1,
            part_of_speech=part_of_speech or "unknown",
            labels=tuple(labels),
            gloss=gloss,
        ),
    )


def configure_session(
    vocabulary_mode: str,
    top_k: int,
    ranking_mode: str,
    definition_details: str,
    balance_senses: bool,
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> tuple[str, int, str, str, bool]:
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
        raw_details = input_func(
            f"definition details [{'/'.join(DEFINITION_DETAIL_MODES)}] "
            f"(current: {definition_details}, Enter to keep)> "
        ).strip().lower()
        if not raw_details:
            break
        aliases = {
            "yes": "on",
            "true": "on",
            "1": "on",
            "no": "off",
            "false": "off",
            "0": "off",
        }
        raw_details = aliases.get(raw_details, raw_details)
        if raw_details in DEFINITION_DETAIL_MODES:
            definition_details = raw_details
            break
        output_func(
            "error: choose " + ", ".join(DEFINITION_DETAIL_MODES)
        )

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
        definition_details,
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
    definition_details: str = "off",
    balance_senses: bool = True,
    supplied_query_senses: tuple[SenseRecord, ...] = (),
    catalog=None,
    definition_vectors=None,
    definition_graph=None,
    word_id_by_value=None,
) -> None:
    started = time.perf_counter()
    query_prompts = [
        TASK_PREFIX + word,
        *(sense.prompt for sense in supplied_query_senses),
    ]
    embedded_queries = np.asarray(embedder.embed(query_prompts))
    query_vector = embedded_queries[0]
    supplied_query_vectors = (
        embedded_queries[1:] if supplied_query_senses else None
    )
    supplied_query_sense_ids = (
        np.asarray(
            [sense.sense_id for sense in supplied_query_senses],
            dtype=np.int64,
        )
        if supplied_query_senses
        else None
    )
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
            supplied_query_vectors=supplied_query_vectors,
            supplied_query_sense_ids=supplied_query_sense_ids,
        )
    response_time = time.perf_counter() - started
    balance_label = (
        f", sense balance {'on' if balance_senses else 'off'}"
        if ranking_mode != "word"
        else ""
    )
    details_enabled = (
        ranking_mode != "word" and definition_details != "off"
    )
    sense_records = {
        sense.sense_id: sense for sense in supplied_query_senses
    }
    query_definition_ids: list[int] = [
        sense.sense_id for sense in supplied_query_senses
    ]
    if (
        details_enabled
        and not query_definition_ids
        and catalog is not None
        and word_id_by_value is not None
    ):
        word_id = word_id_by_value.get(word)
        if word_id is not None:
            query_definition_ids = [
                int(sense_id)
                for sense_id in catalog.sense_ids_for_word(word_id)
            ]
    if details_enabled:
        sense_ids = {
            sense_id
            for neighbor in neighbors
            for sense_id in (
                neighbor.query_sense_id,
                neighbor.candidate_sense_id,
            )
            if sense_id is not None and sense_id >= 0
        }
        sense_ids.update(
            sense_id
            for sense_id in query_definition_ids
            if sense_id >= 0
        )
        sense_records.update(catalog.read_senses(sense_ids))

    definition_numbers = {
        sense_id: number
        for number, sense_id in enumerate(query_definition_ids, start=1)
    }
    if definition_details == "short" and query_definition_ids:
        print()
        for sense_id in query_definition_ids:
            record = sense_records[sense_id]
            definition = (
                f"{record.label} — {record.gloss}"
                if record.label
                else record.gloss
            )
            print(
                f"definition {definition_numbers[sense_id]}: {definition}"
            )

    print(
        f"\n{top_k} closest words to '{word}' "
        f"({vocabulary_size:,}-word vocabulary, {ranking_mode}"
        f"{balance_label}, "
        f"{response_time:.3f}s):"
    )

    for rank, neighbor in enumerate(neighbors, start=1):
        line = f"{rank:>2}. {neighbor.word:<24} {neighbor.score:.4f}"
        if details_enabled:
            if neighbor.query_fallback:
                query_label = "raw-word fallback"
            elif definition_details == "short":
                query_label = (
                    f"definition "
                    f"{definition_numbers[neighbor.query_sense_id]}"
                )
            else:
                query_label = sense_excerpt(
                    sense_records[neighbor.query_sense_id]
                )
            line += f"  [query sense: {query_label}]"
        print(line)
        if (
            details_enabled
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
    definition_details = (
        args.definition_details
        if args.definition_details is not None
        else persisted.definition_details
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
            supplied_query_senses: tuple[SenseRecord, ...] = ()
            if (
                ranking_mode == "definition"
                and not len(
                    indexed_query_sense_ids(
                        word,
                        catalog=catalog,
                        word_id_by_value=word_id_by_value,
                    )
                )
            ):
                prompted = prompt_for_query_definition(
                    word,
                    input_func=input,
                    output_func=print,
                )
                if prompted is None:
                    return 0
                supplied_query_senses = prompted
            print_neighbors(
                word=word,
                vocabulary_size=vocabulary_size,
                top_k=top_k,
                words=words,
                embeddings=embeddings,
                embedder=embedder,
                ranking_mode=ranking_mode,
                definition_details=definition_details,
                balance_senses=balance_senses,
                supplied_query_senses=supplied_query_senses,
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
                        new_definition_details,
                        new_balance_senses,
                    ) = configure_session(
                        vocabulary_mode,
                        top_k,
                        ranking_mode,
                        definition_details,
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
                            definition_details=new_definition_details,
                            balance_senses=new_balance_senses,
                        ),
                    )
                    vocabulary_mode = new_mode
                    vocabulary_size = new_vocabulary_size
                    top_k = new_top_k
                    ranking_mode = new_ranking_mode
                    definition_details = new_definition_details
                    balance_senses = new_balance_senses
                    print(
                        "Configuration saved: "
                        f"vocabulary={vocabulary_mode}, top={top_k}, "
                        f"ranking={ranking_mode}, "
                        f"details={definition_details}, "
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
                supplied_query_senses = ()
                if (
                    ranking_mode == "definition"
                    and not len(
                        indexed_query_sense_ids(
                            word,
                            catalog=catalog,
                            word_id_by_value=word_id_by_value,
                        )
                    )
                ):
                    prompted = prompt_for_query_definition(
                        word,
                        input_func=input,
                        output_func=print,
                    )
                    if prompted is None:
                        continue
                    supplied_query_senses = prompted
                print_neighbors(
                    word=word,
                    vocabulary_size=vocabulary_size,
                    top_k=top_k,
                    words=words,
                    embeddings=embeddings,
                    embedder=embedder,
                    ranking_mode=ranking_mode,
                    definition_details=definition_details,
                    balance_senses=balance_senses,
                    supplied_query_senses=supplied_query_senses,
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
