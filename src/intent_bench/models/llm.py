"""Step 5: an LLM as the classifier, zero-shot and few-shot (Groq API).

The LLM gets the list of the 60 intent names and must pick one per sentence.
  - "zero": only the intent names
  - "few":  plus one example training sentence per intent (same language as the test)

To stay inside the free Groq limits we send many sentences per request and
save every answered batch to data/cache/, so a run that hits the daily limit
can simply be started again and continues where it stopped.
"""

import hashlib
import json
import random
from pathlib import Path

DEFAULT_MODEL = "openai/gpt-oss-20b"
CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache" / "llm"

INSTRUCTIONS = """You classify voice-assistant requests into intents.
The requests can be in English or German. Pick exactly one intent per request,
from this list (copy the name exactly):

{intents}
{examples}
Answer with a JSON object that maps each request number to its intent,
for example {{"1": "alarm_set", "2": "weather_query"}}."""


class LLMClassifier:
    def __init__(self, mode: str = "zero", model_name: str = DEFAULT_MODEL, client=None,
                 batch_size: int = 25, examples_per_intent: int = 1, seed: int = 0,
                 cache_dir: Path = CACHE_DIR):
        if mode not in ("zero", "few"):
            raise ValueError(f"mode must be 'zero' or 'few', got {mode!r}")
        self.mode = mode
        self.model_name = model_name
        self.batch_size = batch_size
        self.examples_per_intent = examples_per_intent
        self.seed = seed
        self.cache_dir = cache_dir
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from groq import Groq  # reads GROQ_API_KEY from the environment (.env)

            self._client = Groq(max_retries=8)  # the SDK waits and retries on rate limits
        return self._client

    def fit(self, texts: list[str], labels: list[str]) -> "LLMClassifier":
        """Nothing is trained: we only remember the intents (and pick examples for few-shot)."""
        self.intents = sorted(set(labels))
        examples = ""
        if self.mode == "few":
            rng = random.Random(self.seed)
            by_intent = {}
            for text, label in zip(texts, labels):
                by_intent.setdefault(label, []).append(text)
            lines = [f'"{t}" -> {intent}' for intent in self.intents
                     for t in rng.sample(by_intent[intent], self.examples_per_intent)]
            examples = "\nExamples:\n" + "\n".join(lines) + "\n"
        # Same text at the start of every request, so the API can cache it
        self.system_prompt = INSTRUCTIONS.format(intents="\n".join(self.intents), examples=examples)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        preds = []
        for start in range(0, len(texts), self.batch_size):
            preds += self._predict_batch(texts[start:start + self.batch_size])
        return preds

    def _predict_batch(self, texts: list[str]) -> list[str]:
        user = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, start=1))
        key = hashlib.sha1(f"{self.model_name}\n{self.system_prompt}\n{user}".encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            answer = json.loads(path.read_text(encoding="utf-8"))
        else:
            answer = self._ask(user, json_mode=True)
            if not answer:  # JSON mode failed now and then; try again as plain text
                answer = self._ask(user, json_mode=False)
            if answer:  # never cache a failure, so a rerun tries that batch again
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        # A missing or made-up intent simply counts as a wrong answer
        return [str(answer.get(str(i), "none")).strip() for i in range(1, len(texts) + 1)]

    def _ask(self, user: str, json_mode: bool) -> dict:
        from groq import BadRequestError

        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0,
                reasoning_effort="low",
                messages=[{"role": "system", "content": self.system_prompt},
                          {"role": "user", "content": user}],
                **extra,
            )
        except BadRequestError as err:  # e.g. "json_validate_failed"
            print(f"  request failed ({err.status_code}), {'retrying' if json_mode else 'giving up'}")
            return {}
        return parse_answer(response.choices[0].message.content)


def parse_answer(content: str) -> dict:
    """Read the JSON answer; if the model wrapped it in extra text, take the {...} part."""
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        content = content or ""
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            return {}
        try:
            return json.loads(content[start:end + 1])
        except json.JSONDecodeError:
            return {}
