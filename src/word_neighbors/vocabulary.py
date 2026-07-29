from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Callable

import httpx
from english_words import get_english_words_set
from wordfreq import iter_wordlist

ASCII_WORD = re.compile(r"[a-z]+")
KAIKKI_ENGLISH_URL = (
    "https://kaikki.org/dictionary/English/"
    "kaikki.org-dictionary-English.jsonl.gz"
)
KAIKKI_FILENAME = "kaikki.org-dictionary-English.jsonl.gz"
EXCLUDED_FORM_TAGS = {
    "class",
    "inflection-template",
    "romanization",
    "table-tags",
}


def collect_vocabulary(tokens: Iterable[str], target_size: int) -> list[str]:
    """Keep unique, already-lowercase ASCII words in source order."""
    if target_size <= 0:
        raise ValueError("target_size must be positive")

    words: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        word = token.strip()
        if (
            word != word.lower()
            or ASCII_WORD.fullmatch(word) is None
            or word in seen
        ):
            continue
        seen.add(word)
        words.append(word)
        if len(words) == target_size:
            return words

    raise RuntimeError(
        f"The English word source supplied only {len(words):,} eligible words; "
        f"{target_size:,} were requested."
    )


def download_with_resume(
    url: str,
    destination: Path,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> None:
    if destination.exists():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    downloaded = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}

    with httpx.stream(
        "GET",
        url,
        headers=headers,
        follow_redirects=True,
        timeout=None,
    ) as response:
        if response.status_code == 416:
            remote_size = response.headers.get("content-range", "").rsplit(
                "/", 1
            )[-1]
            if downloaded and remote_size.isdigit() and downloaded == int(remote_size):
                partial.replace(destination)
                return
        response.raise_for_status()
        if downloaded and response.status_code != 206:
            downloaded = 0
            mode = "wb"
        else:
            mode = "ab" if downloaded else "wb"

        remaining = response.headers.get("content-length")
        total = downloaded + int(remaining) if remaining else None
        with partial.open(mode) as output:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if progress_callback:
                    progress_callback(downloaded, total)

    partial.replace(destination)


def iter_kaikki_words(path: Path) -> Iterable[str]:
    deferred_forms: list[str] = []
    deferred_seen: set[str] = set()

    try:
        source = gzip.open(path, "rt", encoding="utf-8")
        with source:
            for line_number, line in enumerate(source, start=1):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid Kaikki JSON on line {line_number}: {exc}"
                    ) from exc

                word = entry.get("word")
                if isinstance(word, str):
                    yield word.strip()

                for form in entry.get("forms") or []:
                    value = form.get("form")
                    tags = set(form.get("tags") or [])
                    if (
                        isinstance(value, str)
                        and value not in deferred_seen
                        and not tags.intersection(EXCLUDED_FORM_TAGS)
                    ):
                        deferred_seen.add(value)
                        deferred_forms.append(value.strip())
    except (OSError, EOFError) as exc:
        raise RuntimeError(f"Could not read Kaikki source {path}: {exc}") from exc

    yield from deferred_forms


def english_vocabulary(
    target_size: int,
    *,
    sources_dir: Path | None = None,
    download_callback: Callable[[int, int | None], None] | None = None,
) -> list[str]:
    # Preserve this source order: existing 300k indexes are a prefix of the
    # larger modes and can therefore be extended without recomputing vectors.
    web2_fallback = sorted(
        get_english_words_set(["web2"], lower=True, alpha=True)
    )
    gcide_fallback = sorted(
        get_english_words_set(["gcide"], lower=True, alpha=True)
    )
    sources: list[Iterable[str]] = [
        iter_wordlist("en", wordlist="large"),
        web2_fallback,
        gcide_fallback,
    ]

    if target_size > 480_728:
        if sources_dir is None:
            raise RuntimeError(
                "A sources directory is required for vocabularies above "
                "480,728 words."
            )
        kaikki_path = sources_dir / KAIKKI_FILENAME
        download_with_resume(
            KAIKKI_ENGLISH_URL,
            kaikki_path,
            progress_callback=download_callback,
        )
        sources.append(iter_kaikki_words(kaikki_path))

    return collect_vocabulary(
        itertools.chain.from_iterable(sources),
        target_size,
    )


def write_vocabulary(path: Path, words: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(f"{word}\n" for word in words), encoding="utf-8")
    temporary.replace(path)


def read_vocabulary(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
