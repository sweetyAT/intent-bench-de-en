"""Step 3: the simplest baseline, TF-IDF features + logistic regression."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class TfidfClassifier:
    def __init__(self, C: float = 10.0):
        self.pipeline = make_pipeline(
            # character 2-5 grams (inside word boundaries); they help with
            # German compound words ("Schlafzimmerlicht") and typos
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            LogisticRegression(C=C, max_iter=2000),
        )

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfClassifier":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.pipeline.predict(texts))
