from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Iterable
from pathlib import Path

from english_words import get_english_words_set
from wordfreq import iter_wordlist

ASCII_WORD = re.compile(r"[a-z]+")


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


def english_vocabulary(target_size: int) -> list[str]:
    # wordfreq gives useful frequency order but currently has fewer than 300k
    # lowercase ASCII entries. The alphabetically sorted Web2 dictionary fills
    # only the broad tail while keeping the 50k/100k modes frequency-focused.
    dictionary_fallback = sorted(
        get_english_words_set(["web2"], lower=True, alpha=True)
    )
    return collect_vocabulary(
        itertools.chain(
            iter_wordlist("en", wordlist="large"),
            dictionary_fallback,
        ),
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
