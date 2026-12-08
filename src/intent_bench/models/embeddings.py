"""Step 4: multilingual sentence embeddings + a simple classifier on top.

The encoder turns every sentence into a vector. English and German sentences
with the same meaning end up close together, so the same recipe works for
both languages. On top of the vectors we try two classifiers:
  - "logreg": logistic regression
  - "knn":    k nearest neighbours (vote among the k=10 most similar training sentences)
"""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache"


class SentenceEncoder:
    """Wraps a sentence-transformers model. Loaded only when first used."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import, so do it lazily

            self._model = SentenceTransformer(self.model_name, device="cpu")
        # E5 models expect a "query: " prefix in front of every input
        if "e5" in self.model_name:
            texts = [f"query: {t}" for t in texts]
        return self._model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500)


class CachedEncoder:
    """Saves embeddings of big batches (the dataset splits) to data/cache/*.npy.

    Encoding 11k training sentences takes minutes on a CPU, so the second run
    loads them from disk instead. Small batches (single requests, used to
    measure latency) are never cached, so the latency numbers stay honest.
    """

    MIN_BATCH_TO_CACHE = 100

    def __init__(self, encoder, cache_dir: Path = CACHE_DIR):
        self.encoder = encoder
        self.cache_dir = cache_dir

    def encode(self, texts: list[str]) -> np.ndarray:
        if len(texts) < self.MIN_BATCH_TO_CACHE:
            return self.encoder.encode(texts)
        name = getattr(self.encoder, "model_name", type(self.encoder).__name__).replace("/", "_")
        key = hashlib.sha1("\n".join(texts).encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"{name}__{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.encoder.encode(texts)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors


class EmbeddingClassifier:
    def __init__(self, encoder, head: str = "logreg", k: int = 10):
        self.encoder = encoder
        if head == "logreg":
            self.classifier = LogisticRegression(C=10.0, max_iter=2000)
        elif head == "knn":
            self.classifier = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
        else:
            raise ValueError(f"head must be 'logreg' or 'knn', got {head!r}")

    def fit(self, texts: list[str], labels: list[str]) -> "EmbeddingClassifier":
        self.classifier.fit(self.encoder.encode(texts), labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.classifier.predict(self.encoder.encode(texts)))
