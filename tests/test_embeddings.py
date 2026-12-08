"""Tests for the embedding models. They use a tiny fake encoder,
so nothing is downloaded and they run in a second."""

import numpy as np

from intent_bench.models.embeddings import CachedEncoder, EmbeddingClassifier


class FakeEncoder:
    """Turns a sentence into letter counts. Crude, but similar sentences get similar vectors."""

    model_name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        vectors = np.zeros((len(texts), 26))
        for row, text in enumerate(texts):
            for ch in text.lower():
                if "a" <= ch <= "z":
                    vectors[row, ord(ch) - ord("a")] += 1
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


TEXTS = [
    "wake me up at seven", "set an alarm for seven", "alarm at seven tomorrow",
    "what's the weather", "is the weather sunny", "weather forecast today",
]
LABELS = ["alarm_set"] * 3 + ["weather_query"] * 3


def test_logreg_head_learns_tiny_dataset():
    model = EmbeddingClassifier(FakeEncoder(), head="logreg").fit(TEXTS, LABELS)
    assert model.predict(["set alarm for seven", "weather today"]) == ["alarm_set", "weather_query"]


def test_knn_head_learns_tiny_dataset():
    model = EmbeddingClassifier(FakeEncoder(), head="knn", k=3).fit(TEXTS, LABELS)
    assert model.predict(["set alarm for seven", "weather today"]) == ["alarm_set", "weather_query"]


def test_cache_reuses_saved_embeddings(tmp_path):
    fake = FakeEncoder()
    encoder = CachedEncoder(fake, cache_dir=tmp_path)
    big_batch = [f"sentence number {i}" for i in range(150)]

    first = encoder.encode(big_batch)
    second = encoder.encode(big_batch)

    assert fake.calls == 1  # second call came from disk
    assert np.allclose(first, second)
    assert len(list(tmp_path.glob("*.npy"))) == 1


def test_small_batches_are_not_cached(tmp_path):
    fake = FakeEncoder()
    encoder = CachedEncoder(fake, cache_dir=tmp_path)
    encoder.encode(["one request"])
    encoder.encode(["one request"])
    assert fake.calls == 2
    assert not list(tmp_path.glob("*.npy"))
