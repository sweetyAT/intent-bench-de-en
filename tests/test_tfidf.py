from intent_bench.models.tfidf import TfidfClassifier

TEXTS = [
    "wake me up at seven", "set an alarm for six", "alarm at five tomorrow",
    "what's the weather", "will it rain today", "is it sunny outside",
]
LABELS = ["alarm_set"] * 3 + ["weather_query"] * 3


def test_tfidf_learns_a_tiny_dataset():
    model = TfidfClassifier().fit(TEXTS, LABELS)
    assert model.predict(["set an alarm please", "will it be sunny"]) == ["alarm_set", "weather_query"]


def test_tfidf_returns_one_prediction_per_text():
    model = TfidfClassifier().fit(TEXTS, LABELS)
    assert len(model.predict(["a", "b", "c"])) == 3
