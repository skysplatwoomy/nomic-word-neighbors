from __future__ import annotations

import gzip
import json
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .index import atomic_write_json, read_json
from .vocabulary import file_sha256

SEMANTIC_PROMPT_VERSION = 1
SEMANTIC_CATALOG_VERSION = 1
SEMANTIC_LEXICON_VERSION = 1
ASCII_WORD = re.compile(r"[a-z]+")
RELATION_TAGS = {"form-of", "alt-of"}
REGISTER_LABELS = {
    "archaic",
    "dated",
    "dialectal",
    "figurative",
    "formal",
    "historical",
    "informal",
    "nonstandard",
    "obsolete",
    "offensive",
    "rare",
    "regional",
    "slang",
    "technical",
    "vulgar",
}


@dataclass(frozen=True)
class SenseRecord:
    sense_id: int
    family_id: int
    part_of_speech: str
    labels: tuple[str, ...]
    gloss: str

    @property
    def label(self) -> str:
        components = [self.part_of_speech, *self.labels]
        return " · ".join(component for component in components if component)

    @property
    def prompt(self) -> str:
        return semantic_prompt(
            self.part_of_speech,
            self.labels,
            self.gloss,
        )

    @property
    def text(self) -> str:
        return semantic_text(
            self.part_of_speech,
            self.labels,
            self.gloss,
        )


@dataclass(frozen=True)
class SemanticCatalog:
    data_dir: Path
    word_count: int
    families: tuple[str, ...]
    sense_count: int
    word_family_offsets: np.ndarray
    word_family_ids: np.ndarray
    family_word_offsets: np.ndarray
    family_word_ids: np.ndarray
    word_sense_offsets: np.ndarray
    word_sense_ids: np.ndarray
    family_sense_offsets: np.ndarray
    family_sense_ids: np.ndarray
    sense_family_ids: np.ndarray
    sense_line_offsets: np.ndarray

    def family_ids_for_word(self, word_index: int) -> np.ndarray:
        return _slice_csr(
            self.word_family_offsets,
            self.word_family_ids,
            word_index,
        )

    def word_ids_for_family(self, family_id: int) -> np.ndarray:
        return _slice_csr(
            self.family_word_offsets,
            self.family_word_ids,
            family_id,
        )

    def sense_ids_for_word(self, word_index: int) -> np.ndarray:
        return _slice_csr(
            self.word_sense_offsets,
            self.word_sense_ids,
            word_index,
        )

    def sense_ids_for_family(self, family_id: int) -> np.ndarray:
        return _slice_csr(
            self.family_sense_offsets,
            self.family_sense_ids,
            family_id,
        )

    def read_senses(self, sense_ids: Iterable[int]) -> dict[int, SenseRecord]:
        requested = sorted(set(int(value) for value in sense_ids))
        records: dict[int, SenseRecord] = {}
        path = self.data_dir / "definition_senses.jsonl"
        with path.open("rb") as source:
            for sense_id in requested:
                if not 0 <= sense_id < self.sense_count:
                    raise IndexError(f"Invalid sense id {sense_id}")
                source.seek(int(self.sense_line_offsets[sense_id]))
                payload = json.loads(source.readline())
                records[sense_id] = SenseRecord(
                    sense_id=sense_id,
                    family_id=int(payload["family_id"]),
                    part_of_speech=str(payload["part_of_speech"]),
                    labels=tuple(payload["labels"]),
                    gloss=str(payload["gloss"]),
                )
        return records

    def iter_texts(self, start: int = 0) -> Iterable[str]:
        path = self.data_dir / "definition_senses.jsonl"
        with path.open("rb") as source:
            if start:
                source.seek(int(self.sense_line_offsets[start]))
            for line in source:
                payload = json.loads(line)
                yield semantic_text(
                    str(payload["part_of_speech"]),
                    tuple(payload["labels"]),
                    str(payload["gloss"]),
                )

    def iter_prompts(self, start: int = 0) -> Iterable[str]:
        for text in self.iter_texts(start=start):
            yield "clustering: " + text


def _slice_csr(
    offsets: np.ndarray,
    values: np.ndarray,
    index: int,
) -> np.ndarray:
    if not 0 <= index < len(offsets) - 1:
        raise IndexError(index)
    return values[int(offsets[index]) : int(offsets[index + 1])]


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def semantic_labels(sense: dict[str, object]) -> tuple[str, ...]:
    labels: list[str] = []
    topics = [
        normalize_text(topic)
        for topic in (sense.get("topics") or [])
        if isinstance(topic, str) and normalize_text(topic)
    ]
    for topic in topics[-3:]:
        if topic not in labels:
            labels.append(topic)

    qualifier = sense.get("qualifier")
    if isinstance(qualifier, str):
        cleaned = normalize_text(qualifier)
        if cleaned and cleaned not in labels:
            labels.append(cleaned)

    tags = {
        tag
        for tag in (sense.get("tags") or [])
        if isinstance(tag, str)
    }
    for tag in sorted(tags.intersection(REGISTER_LABELS)):
        if tag not in labels:
            labels.append(tag)
    return tuple(labels)


def semantic_text(
    part_of_speech: str,
    labels: tuple[str, ...],
    gloss: str,
) -> str:
    components = [f"part of speech: {normalize_text(part_of_speech)}"]
    if labels:
        components.append("labels: " + ", ".join(labels))
    components.append("definition: " + normalize_text(gloss))
    return "; ".join(components)


def semantic_prompt(
    part_of_speech: str,
    labels: tuple[str, ...],
    gloss: str,
) -> str:
    return "clustering: " + semantic_text(part_of_speech, labels, gloss)


def _relation_targets(sense: dict[str, object]) -> list[str]:
    targets: list[str] = []
    for field in ("form_of", "alt_of"):
        for target in sense.get(field) or []:
            if not isinstance(target, dict):
                continue
            word = target.get("word")
            if (
                isinstance(word, str)
                and word == word.lower()
                and ASCII_WORD.fullmatch(word)
                and word not in targets
            ):
                targets.append(word)
    return targets


def build_semantic_lexicon(
    kaikki_path: Path,
    database_path: Path,
    *,
    progress_callback: Callable[[int], None] | None = None,
) -> dict[str, object]:
    source_hash = file_sha256(kaikki_path)
    if database_path.exists():
        try:
            with sqlite3.connect(database_path) as connection:
                metadata = dict(
                    connection.execute("SELECT key, value FROM metadata")
                )
            if (
                int(metadata.get("format_version", "0"))
                == SEMANTIC_LEXICON_VERSION
                and metadata.get("source_sha256") == source_hash
            ):
                return {
                    "format_version": SEMANTIC_LEXICON_VERSION,
                    "source_sha256": source_hash,
                    "sense_count": int(metadata["sense_count"]),
                    "relation_count": int(metadata["relation_count"]),
                }
        except (KeyError, sqlite3.Error, ValueError):
            pass

    database_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = database_path.with_suffix(database_path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE senses (
                id INTEGER PRIMARY KEY,
                word TEXT NOT NULL,
                part_of_speech TEXT NOT NULL,
                labels TEXT NOT NULL,
                gloss TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                UNIQUE(word, part_of_speech, labels, gloss)
            );
            CREATE TABLE relations (
                word TEXT NOT NULL,
                target TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                UNIQUE(word, target)
            );
            """
        )
        sense_batch: list[tuple[str, str, str, str, int]] = []
        relation_batch: list[tuple[str, str, int]] = []
        source_order = 0
        with gzip.open(kaikki_path, "rt", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                row = json.loads(line)
                word = row.get("word")
                if not isinstance(word, str):
                    continue
                part_of_speech = normalize_text(str(row.get("pos") or "unknown"))
                for sense in row.get("senses") or []:
                    if not isinstance(sense, dict):
                        continue
                    glosses = [
                        normalize_text(gloss)
                        for gloss in (sense.get("glosses") or [])
                        if isinstance(gloss, str) and normalize_text(gloss)
                    ]
                    if not glosses:
                        continue
                    tags = {
                        tag
                        for tag in (sense.get("tags") or [])
                        if isinstance(tag, str)
                    }
                    targets = _relation_targets(sense)
                    if tags.intersection(RELATION_TAGS) or targets:
                        for target in targets:
                            relation_batch.append(
                                (word, target, source_order)
                            )
                    else:
                        labels = json.dumps(
                            semantic_labels(sense),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        sense_batch.append(
                            (
                                word,
                                part_of_speech,
                                labels,
                                glosses[-1],
                                source_order,
                            )
                        )
                    source_order += 1

                if len(sense_batch) >= 5_000:
                    connection.executemany(
                        """
                        INSERT OR IGNORE INTO senses
                        (word, part_of_speech, labels, gloss, source_order)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        sense_batch,
                    )
                    sense_batch.clear()
                if len(relation_batch) >= 5_000:
                    connection.executemany(
                        """
                        INSERT OR IGNORE INTO relations
                        (word, target, source_order)
                        VALUES (?, ?, ?)
                        """,
                        relation_batch,
                    )
                    relation_batch.clear()
                if progress_callback and line_number % 50_000 == 0:
                    progress_callback(line_number)

        if sense_batch:
            connection.executemany(
                """
                INSERT OR IGNORE INTO senses
                (word, part_of_speech, labels, gloss, source_order)
                VALUES (?, ?, ?, ?, ?)
                """,
                sense_batch,
            )
        if relation_batch:
            connection.executemany(
                """
                INSERT OR IGNORE INTO relations
                (word, target, source_order)
                VALUES (?, ?, ?)
                """,
                relation_batch,
            )
        connection.executescript(
            """
            CREATE INDEX senses_word ON senses(word);
            CREATE INDEX relations_word ON relations(word);
            """
        )
        sense_count = int(
            connection.execute("SELECT COUNT(*) FROM senses").fetchone()[0]
        )
        relation_count = int(
            connection.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        )
        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [
                ("format_version", str(SEMANTIC_LEXICON_VERSION)),
                ("source_sha256", source_hash),
                ("sense_count", str(sense_count)),
                ("relation_count", str(relation_count)),
            ],
        )
        connection.commit()
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    else:
        connection.close()
        os.replace(temporary, database_path)

    return {
        "format_version": SEMANTIC_LEXICON_VERSION,
        "source_sha256": source_hash,
        "sense_count": sense_count,
        "relation_count": relation_count,
    }


def _lists_to_csr(rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(len(rows) + 1, dtype=np.int64)
    offsets[0] = 0
    for index, row in enumerate(rows, start=1):
        offsets[index] = offsets[index - 1] + len(row)
    values = np.empty(int(offsets[-1]), dtype=np.int32)
    cursor = 0
    for row in rows:
        end = cursor + len(row)
        values[cursor:end] = row
        cursor = end
    return offsets, values


def build_semantic_catalog(
    *,
    words: list[str],
    vocabulary_sha256: str,
    lexicon_path: Path,
    data_dir: Path,
) -> dict[str, object]:
    metadata_path = data_dir / "definition_catalog.json"
    arrays_path = data_dir / "definition_catalog.npz"
    senses_path = data_dir / "definition_senses.jsonl"
    families_path = data_dir / "definition_families.json"
    with sqlite3.connect(lexicon_path) as connection:
        lexicon_metadata = dict(
            connection.execute("SELECT key, value FROM metadata")
        )
    lexicon_source_sha256 = lexicon_metadata.get("source_sha256")
    if not lexicon_source_sha256:
        raise RuntimeError("Definition lexicon is missing its source hash.")
    if all(
        path.exists()
        for path in (metadata_path, arrays_path, senses_path, families_path)
    ):
        metadata = read_json(metadata_path)
        if (
            metadata.get("format_version") == SEMANTIC_CATALOG_VERSION
            and metadata.get("prompt_version") == SEMANTIC_PROMPT_VERSION
            and metadata.get("vocabulary_sha256") == vocabulary_sha256
            and metadata.get("lexicon_source_sha256")
            == lexicon_source_sha256
            and int(metadata.get("word_count", -1)) == len(words)
        ):
            return metadata

    with sqlite3.connect(lexicon_path) as connection:
        direct_words = {
            str(row[0])
            for row in connection.execute("SELECT DISTINCT word FROM senses")
        }
        relations: dict[str, list[str]] = defaultdict(list)
        for word, target in connection.execute(
            "SELECT word, target FROM relations ORDER BY source_order"
        ):
            if target not in relations[word]:
                relations[str(word)].append(str(target))

        resolved_cache: dict[str, tuple[str, ...]] = {}

        def resolve(
            word: str,
            visiting: frozenset[str],
        ) -> tuple[str, ...]:
            cached = resolved_cache.get(word)
            if cached is not None:
                return cached
            if word in visiting:
                return (word,) if word in direct_words else ()
            resolved: list[str] = []
            if word in direct_words:
                resolved.append(word)
            for target in relations.get(word, []):
                for family in resolve(target, visiting | {word}):
                    if family not in resolved:
                        resolved.append(family)
            if not resolved:
                resolved.append(word)
            result = tuple(resolved)
            resolved_cache[word] = result
            return result

        word_families = [list(resolve(word, frozenset())) for word in words]
        relevant_families = {
            family for families in word_families for family in families
        }
        source_senses: dict[
            str, list[tuple[int, str, tuple[str, ...], str]]
        ] = defaultdict(list)
        for row in connection.execute(
            """
            SELECT id, word, part_of_speech, labels, gloss
            FROM senses ORDER BY source_order, id
            """
        ):
            source_id, word, part_of_speech, labels_json, gloss = row
            if word in relevant_families:
                source_senses[str(word)].append(
                    (
                        int(source_id),
                        str(part_of_speech),
                        tuple(json.loads(labels_json)),
                        str(gloss),
                    )
                )

    family_names: list[str] = []
    family_id_by_name: dict[str, int] = {}
    family_senses: list[list[int]] = []
    sense_payloads: list[dict[str, object]] = []
    sense_family_ids: list[int] = []
    word_family_rows: list[list[int]] = []

    for families in word_families:
        ids: list[int] = []
        for family in families:
            family_id = family_id_by_name.get(family)
            if family_id is None:
                family_id = len(family_names)
                family_id_by_name[family] = family_id
                family_names.append(family)
                sense_ids: list[int] = []
                for _, part_of_speech, labels, gloss in source_senses.get(
                    family, []
                ):
                    sense_id = len(sense_payloads)
                    sense_ids.append(sense_id)
                    sense_family_ids.append(family_id)
                    sense_payloads.append(
                        {
                            "sense_id": sense_id,
                            "family_id": family_id,
                            "part_of_speech": part_of_speech,
                            "labels": labels,
                            "gloss": gloss,
                        }
                    )
                family_senses.append(sense_ids)
            if family_id not in ids:
                ids.append(family_id)
        word_family_rows.append(ids)

    family_word_rows: list[list[int]] = [
        [] for _ in range(len(family_names))
    ]
    word_sense_rows: list[list[int]] = []
    for word_id, family_ids in enumerate(word_family_rows):
        senses: list[int] = []
        for family_id in family_ids:
            family_word_rows[family_id].append(word_id)
            for sense_id in family_senses[family_id]:
                if sense_id not in senses:
                    senses.append(sense_id)
        word_sense_rows.append(senses)

    word_family_offsets, word_family_ids = _lists_to_csr(word_family_rows)
    family_word_offsets, family_word_ids = _lists_to_csr(family_word_rows)
    word_sense_offsets, word_sense_ids = _lists_to_csr(word_sense_rows)
    family_sense_offsets, family_sense_ids = _lists_to_csr(family_senses)

    data_dir.mkdir(parents=True, exist_ok=True)
    senses_tmp = senses_path.with_suffix(senses_path.suffix + ".tmp")
    line_offsets = np.empty(len(sense_payloads) + 1, dtype=np.uint64)
    with senses_tmp.open("wb") as output:
        for index, payload in enumerate(sense_payloads):
            line_offsets[index] = output.tell()
            output.write(
                (
                    json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")
            )
        line_offsets[len(sense_payloads)] = output.tell()
    os.replace(senses_tmp, senses_path)

    arrays_tmp = arrays_path.with_suffix(".tmp.npz")
    np.savez(
        arrays_tmp,
        word_family_offsets=word_family_offsets,
        word_family_ids=word_family_ids,
        family_word_offsets=family_word_offsets,
        family_word_ids=family_word_ids,
        word_sense_offsets=word_sense_offsets,
        word_sense_ids=word_sense_ids,
        family_sense_offsets=family_sense_offsets,
        family_sense_ids=family_sense_ids,
        sense_family_ids=np.asarray(sense_family_ids, dtype=np.int32),
        sense_line_offsets=line_offsets,
    )
    os.replace(arrays_tmp, arrays_path)

    families_tmp = families_path.with_suffix(".tmp")
    families_tmp.write_text(
        json.dumps(family_names, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(families_tmp, families_path)

    metadata = {
        "format_version": SEMANTIC_CATALOG_VERSION,
        "prompt_version": SEMANTIC_PROMPT_VERSION,
        "word_count": len(words),
        "family_count": len(family_names),
        "sense_count": len(sense_payloads),
        "vocabulary_sha256": vocabulary_sha256,
        "lexicon_source_sha256": lexicon_source_sha256,
        "senses_sha256": file_sha256(senses_path),
    }
    atomic_write_json(metadata_path, metadata)
    return metadata


def load_semantic_catalog(data_dir: Path) -> SemanticCatalog:
    metadata_path = data_dir / "definition_catalog.json"
    if not metadata_path.exists():
        raise RuntimeError(
            "Definition index is missing. Run build-word-index or use "
            "--ranking word."
        )
    metadata = read_json(metadata_path)
    if metadata.get("format_version") != SEMANTIC_CATALOG_VERSION:
        raise RuntimeError("Definition catalog format is incompatible.")
    arrays = np.load(data_dir / "definition_catalog.npz")
    families = tuple(
        json.loads(
            (data_dir / "definition_families.json").read_text(encoding="utf-8")
        )
    )
    return SemanticCatalog(
        data_dir=data_dir,
        word_count=int(metadata["word_count"]),
        families=families,
        sense_count=int(metadata["sense_count"]),
        word_family_offsets=arrays["word_family_offsets"],
        word_family_ids=arrays["word_family_ids"],
        family_word_offsets=arrays["family_word_offsets"],
        family_word_ids=arrays["family_word_ids"],
        word_sense_offsets=arrays["word_sense_offsets"],
        word_sense_ids=arrays["word_sense_ids"],
        family_sense_offsets=arrays["family_sense_offsets"],
        family_sense_ids=arrays["family_sense_ids"],
        sense_family_ids=arrays["sense_family_ids"],
        sense_line_offsets=arrays["sense_line_offsets"],
    )
