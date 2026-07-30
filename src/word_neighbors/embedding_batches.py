from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def ordered_embedding_batches(
    embedder: Embedder,
    batches: Iterable[list[str]],
    *,
    workers: int,
) -> Iterator[tuple[list[str], np.ndarray]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if workers == 1:
        for prompts in batches:
            yield prompts, np.asarray(embedder.embed(prompts))
        return

    iterator = iter(batches)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: list[tuple[list[str], Future[np.ndarray]]] = []
        for _ in range(workers):
            try:
                prompts = next(iterator)
            except StopIteration:
                break
            pending.append((prompts, pool.submit(embedder.embed, prompts)))

        while pending:
            prompts, future = pending.pop(0)
            yield prompts, np.asarray(future.result())
            try:
                next_prompts = next(iterator)
            except StopIteration:
                continue
            pending.append(
                (
                    next_prompts,
                    pool.submit(embedder.embed, next_prompts),
                )
            )
