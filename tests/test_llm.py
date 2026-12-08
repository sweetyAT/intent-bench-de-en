"""Tests for the LLM classifier. They use a fake API client, so no key is needed
and nothing is sent anywhere."""

import json
from types import SimpleNamespace

from intent_bench.models.llm import LLMClassifier, parse_answer


class FakeClient:
    """Answers like the chat API: 'alarm' sentences -> alarm_set, the rest -> weather_query."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)
        self.last_system = None

    def create(self, messages, **kwargs):
        self.calls += 1
        self.last_system = messages[0]["content"]
        lines = messages[1]["content"].splitlines()
        answer = {line.split(".")[0]: "alarm_set" if "alarm" in line else "weather_query" for line in lines}
        message = SimpleNamespace(content=json.dumps(answer))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


TEXTS = ["set an alarm", "wake me up at seven", "is it sunny", "weather today"]
LABELS = ["alarm_set", "alarm_set", "weather_query", "weather_query"]


def test_batches_and_order(tmp_path):
    client = FakeClient()
    model = LLMClassifier(client=client, batch_size=2, cache_dir=tmp_path).fit(TEXTS, LABELS)
    preds = model.predict(["alarm at six", "rain tomorrow?", "alarm please"])
    assert preds == ["alarm_set", "weather_query", "alarm_set"]
    assert client.calls == 2  # 3 sentences in batches of 2


def test_answers_are_cached(tmp_path):
    client = FakeClient()
    model = LLMClassifier(client=client, cache_dir=tmp_path).fit(TEXTS, LABELS)
    model.predict(["alarm at six"])
    model.predict(["alarm at six"])
    assert client.calls == 1


def test_few_shot_prompt_has_examples(tmp_path):
    client = FakeClient()
    model = LLMClassifier(mode="few", client=client, cache_dir=tmp_path).fit(TEXTS, LABELS)
    model.predict(["alarm at six"])
    assert "Examples:" in client.last_system
    assert "-> alarm_set" in client.last_system


def test_parse_answer_handles_extra_text():
    assert parse_answer('Sure! {"1": "alarm_set"} done') == {"1": "alarm_set"}
    assert parse_answer("no json here") == {}
