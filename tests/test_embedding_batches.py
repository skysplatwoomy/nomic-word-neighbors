import threading
import time

import numpy as np

from word_neighbors.embedding_batches import ordered_embedding_batches


class OutOfOrderEmbedder:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.peak_active = 0

    def embed(self, texts):
        with self.lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            if texts[0] == "first":
                time.sleep(0.03)
            return np.asarray([[float(len(text))] for text in texts])
        finally:
            with self.lock:
                self.active -= 1


def test_parallel_embedding_batches_are_bounded_and_yielded_in_order():
    embedder = OutOfOrderEmbedder()
    batches = [["first"], ["b"], ["third"], ["d"]]

    results = list(
        ordered_embedding_batches(embedder, batches, workers=2)
    )

    assert [prompts for prompts, _ in results] == batches
    assert embedder.peak_active == 2

