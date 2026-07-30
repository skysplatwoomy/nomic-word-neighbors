from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_TOP_K,
    TASK_PREFIX,
    VOCABULARY_MODES,
)
from .embedding_profile import EmbeddingProfile
from .definition_index import load_definition_index
from .index import IndexPaths, load_index
from .index_registry import (
    InstalledIndex,
    catalog_dir_for_index,
    discover_indexes,
    resolve_index,
    write_active_index,
)
from .ollama_backend import OllamaEmbedder
from .ollama_backend import resolve_model
from .search import nearest_words
from .semantic import (
    SenseRecord,
    load_semantic_catalog,
    normalize_text,
)
from .semantic_search import nearest_semantic_words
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
        description="Find semantically similar English words locally."
    )
    parser.add_argument("word", nargs="?", help="word to query; omit for interactive mode")
    parser.add_argument(
        "--vocab",
        choices=VOCABULARY_MODES,
        default=None,
        help="temporary search breadth override (default: saved setting or 100k)",
    )
    parser.add_argument(
        "--index",
        help="temporary index id or unambiguous model name override",
    )
    parser.add_argument(
        "--list-indexes",
        action="store_true",
        help="list installed model indexes and exit",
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
    profile: EmbeddingProfile | None = None,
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
    runtime_query_senses = supplied_query_senses
    if (
        ranking_mode != "word"
        and not runtime_query_senses
        and profile is not None
        and not profile.symmetric
        and catalog is not None
        and word_id_by_value is not None
    ):
        word_id = word_id_by_value.get(word)
        if word_id is not None:
            sense_ids = catalog.sense_ids_for_word(word_id)
            records = catalog.read_senses(sense_ids)
            runtime_query_senses = tuple(
                records[int(sense_id)] for sense_id in sense_ids
            )
    query_prompts = [
        (
            profile.format_query(word)
            if profile is not None
            else TASK_PREFIX + word
        ),
        *(
            (
                profile.format_query(sense.text)
                if profile is not None
                else sense.prompt
            )
            for sense in runtime_query_senses
        ),
    ]
    embedded_queries = np.asarray(embedder.embed(query_prompts))
    query_vector = embedded_queries[0]
    supplied_query_vectors = (
        embedded_queries[1:] if runtime_query_senses else None
    )
    supplied_query_sense_ids = (
        np.asarray(
            [sense.sense_id for sense in runtime_query_senses],
            dtype=np.int64,
        )
        if runtime_query_senses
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
        sense.sense_id: sense for sense in runtime_query_senses
    }
    query_definition_ids: list[int] = [
        sense.sense_id for sense in runtime_query_senses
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
                query_sense = sense_records[neighbor.query_sense_id]
                query_label = (
                    f"{query_sense.label} · {query_sense.gloss}"
                    if query_sense.label
                    else query_sense.gloss
                )
            query_label = " ".join(query_label.split())
            line += f"  [query sense: {query_label}]"
        print(line)
        if (
            details_enabled
            and neighbor.candidate_sense_id is not None
        ):
            candidate = sense_records[neighbor.candidate_sense_id]
            detail = " ".join(
                f"candidate sense: {candidate.label} — {candidate.gloss}".split()
            )
            print(f"    {detail}")
    print()


def choose_index(
    current: InstalledIndex,
    installed: list[InstalledIndex],
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> InstalledIndex:
    output_func("installed indexes:")
    for number, item in enumerate(installed, start=1):
        marker = "*" if item.index_id == current.index_id else " "
        output_func(
            f"  {number}. {marker} {item.profile.model} | "
            f"{item.profile.actual_dimensions}d | "
            f"{item.profile.prompt_preset} | "
            f"{item.word_count:,} words | {item.index_id}"
        )
    while True:
        raw = input_func(
            f"index [1-{len(installed)}] "
            f"(current: {current.profile.model}, Enter to keep)> "
        ).strip()
        if not raw:
            return current
        try:
            selected = int(raw)
        except ValueError:
            selected = 0
        if 1 <= selected <= len(installed):
            return installed[selected - 1]
        output_func(f"error: choose a number from 1 to {len(installed)}")


def load_runtime(index: InstalledIndex, host: str | None):
    expected_profile = index.profile
    model, digest = resolve_model(index.profile.model, host=host)
    if index.profile.model_digest is not None and (
        model != index.profile.model or digest != index.profile.model_digest
    ):
        raise RuntimeError(
            f"Ollama model '{index.profile.model}' no longer matches the "
            "digest used to build this index. Rebuild it as a new profile."
        )
    paths = IndexPaths(index.data_dir)
    words, embeddings, metadata = load_index(
        paths,
        expected_profile=expected_profile,
    )
    catalog = load_semantic_catalog(catalog_dir_for_index(index))
    definition_vectors, definition_graph, _ = load_definition_index(
        catalog,
        index_data_dir=index.data_dir,
        expected_profile=expected_profile,
    )
    embedder = OllamaEmbedder(
        model,
        host=host,
        dimensions=index.profile.requested_dimensions,
    )
    word_id_by_value = {
        indexed_word: word_id for word_id, indexed_word in enumerate(words)
    }
    return (
        paths,
        words,
        embeddings,
        metadata,
        catalog,
        definition_vectors,
        definition_graph,
        embedder,
        word_id_by_value,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.top is not None and args.top <= 0:
        print("error: --top must be positive", file=sys.stderr)
        return 2

    root = args.data_dir.resolve()
    try:
        installed_indexes = discover_indexes(root)
        if args.list_indexes:
            if not installed_indexes:
                print(f"No completed indexes found in {root}.")
                return 0
            try:
                active_id = resolve_index(root).index_id
            except RuntimeError:
                active_id = None
            for item in installed_indexes:
                marker = "*" if item.index_id == active_id else " "
                print(
                    f"{marker} {item.index_id} | {item.profile.model} | "
                    f"{item.profile.actual_dimensions}d | "
                    f"{item.profile.prompt_preset} | "
                    f"{item.word_count:,} words"
                )
            return 0

        selected_index = resolve_index(root, args.index)
        (
            paths,
            words,
            embeddings,
            metadata,
            catalog,
            definition_vectors,
            definition_graph,
            embedder,
            word_id_by_value,
        ) = load_runtime(selected_index, args.host)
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

        def validate_vocabulary_size(
            size: int,
            index_metadata=None,
        ) -> None:
            checked_metadata = (
                metadata if index_metadata is None else index_metadata
            )
            if int(checked_metadata["word_count"]) < size:
                raise RuntimeError(
                    "The index contains "
                    f"{int(checked_metadata['word_count']):,} "
                    f"words, but the selected mode requires {size:,}."
                )

        validate_vocabulary_size(vocabulary_size)

        def query(word: str) -> bool:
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
                    return False
                supplied_query_senses = prompted
            print_neighbors(
                word=word,
                vocabulary_size=vocabulary_size,
                top_k=top_k,
                words=words,
                embeddings=embeddings,
                embedder=embedder,
                profile=selected_index.profile,
                ranking_mode=ranking_mode,
                definition_details=definition_details,
                balance_senses=balance_senses,
                supplied_query_senses=supplied_query_senses,
                catalog=catalog,
                definition_vectors=definition_vectors,
                definition_graph=definition_graph,
                word_id_by_value=word_id_by_value,
            )
            return True

        if args.word is not None:
            query(normalize_query(args.word))
            return 0

        print(
            f"Word neighbors using {selected_index.profile.model} "
            f"({vocabulary_mode} vocabulary, top {top_k}, "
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
                    chosen = choose_index(
                        selected_index,
                        discover_indexes(root),
                        input_func=input,
                        output_func=print,
                    )
                    candidate_runtime = (
                        (
                            paths,
                            words,
                            embeddings,
                            metadata,
                            catalog,
                            definition_vectors,
                            definition_graph,
                            embedder,
                            word_id_by_value,
                        )
                        if chosen.index_id == selected_index.index_id
                        else load_runtime(chosen, args.host)
                    )
                    (
                        candidate_paths,
                        _candidate_words,
                        _candidate_embeddings,
                        candidate_metadata,
                        _candidate_catalog,
                        _candidate_definition_vectors,
                        _candidate_definition_graph,
                        _candidate_embedder,
                        _candidate_word_ids,
                    ) = candidate_runtime
                    if chosen.index_id != selected_index.index_id:
                        try:
                            chosen_settings = load_settings(
                                candidate_paths.settings
                            )
                        except RuntimeError:
                            chosen_settings = Settings()
                        candidate_vocabulary_mode = (
                            chosen_settings.vocabulary_mode
                        )
                        candidate_top_k = chosen_settings.top_k
                        candidate_ranking_mode = chosen_settings.ranking_mode
                        candidate_definition_details = (
                            chosen_settings.definition_details
                        )
                        candidate_balance_senses = (
                            chosen_settings.balance_senses
                        )
                    else:
                        candidate_vocabulary_mode = vocabulary_mode
                        candidate_top_k = top_k
                        candidate_ranking_mode = ranking_mode
                        candidate_definition_details = definition_details
                        candidate_balance_senses = balance_senses
                    (
                        new_mode,
                        new_top_k,
                        new_ranking_mode,
                        new_definition_details,
                        new_balance_senses,
                    ) = configure_session(
                        candidate_vocabulary_mode,
                        candidate_top_k,
                        candidate_ranking_mode,
                        candidate_definition_details,
                        candidate_balance_senses,
                        input_func=input,
                        output_func=print,
                    )
                    new_vocabulary_size = VOCABULARY_MODES[new_mode]
                    validate_vocabulary_size(
                        new_vocabulary_size,
                        candidate_metadata,
                    )
                    save_settings(
                        candidate_paths.settings,
                        Settings(
                            vocabulary_mode=new_mode,
                            top_k=new_top_k,
                            ranking_mode=new_ranking_mode,
                            definition_details=new_definition_details,
                            balance_senses=new_balance_senses,
                        ),
                    )
                    write_active_index(root, chosen.index_id)
                    if chosen.index_id != selected_index.index_id:
                        (
                            paths,
                            words,
                            embeddings,
                            metadata,
                            catalog,
                            definition_vectors,
                            definition_graph,
                            embedder,
                            word_id_by_value,
                        ) = candidate_runtime
                        selected_index = chosen
                    vocabulary_mode = new_mode
                    vocabulary_size = new_vocabulary_size
                    top_k = new_top_k
                    ranking_mode = new_ranking_mode
                    definition_details = new_definition_details
                    balance_senses = new_balance_senses
                    print(
                        "Configuration saved: "
                        f"index={selected_index.index_id}, "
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
                query(normalize_query(raw))
            except (RuntimeError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
