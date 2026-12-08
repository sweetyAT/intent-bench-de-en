"""Train and evaluate models in English and German.

Run it with:
    python -m intent_bench.run                      # all models
    python -m intent_bench.run tfidf e5-knn         # only some models

Writes results/<model>__<locale>.json for every run, then rebuilds
results/summary.md from all result files that exist.

The LLM models (llm-zero, llm-few) call the Groq API and need GROQ_API_KEY
in the .env file. minilm-ft fine-tunes a transformer and takes a while on a CPU.
"""

import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from intent_bench.data import LOCALES, load_massive
from intent_bench.metrics import accuracy, macro_f1, mcnemar
from intent_bench.models.embeddings import CachedEncoder, EmbeddingClassifier, SentenceEncoder
from intent_bench.models.finetune import FineTunedClassifier
from intent_bench.models.llm import LLMClassifier
from intent_bench.models.tfidf import TfidfClassifier

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # GROQ_API_KEY for the LLM models

RESULTS_DIR = ROOT / "results"
LATENCY_SAMPLES = 100  # single-sentence requests used to measure latency

# One shared encoder, so the model is loaded only once per run
_e5 = CachedEncoder(SentenceEncoder("intfloat/multilingual-e5-small"))

MODELS = {
    "tfidf": lambda: TfidfClassifier(),
    "e5-logreg": lambda: EmbeddingClassifier(_e5, head="logreg"),
    "e5-knn": lambda: EmbeddingClassifier(_e5, head="knn"),
    # Cross-lingual: trained on English only, tested on German (see TRAIN_LOCALE)
    "e5-logreg-xling": lambda: EmbeddingClassifier(_e5, head="logreg"),
    "llm-zero": lambda: LLMClassifier(mode="zero"),
    "llm-few": lambda: LLMClassifier(mode="few"),
    "minilm-ft": lambda: FineTunedClassifier(),
}

# Models trained on a different language than the one they are tested on
TRAIN_LOCALE = {"e5-logreg-xling": "en-US"}
TEST_LOCALES = {"e5-logreg-xling": ["de-DE"]}  # its en-US run would just be e5-logreg

# The LLM API is slow and rate-limited, so the LLMs see 1,000 test sentences
# (the same ids in both languages, so the paired test still works) and we
# skip the one-sentence-per-request latency measurement for them.
LLM_MODELS = {"llm-zero", "llm-few"}
LLM_TEST_SIZE = 1000


def sample_test_ids(ids: list[str], n: int = LLM_TEST_SIZE, seed: int = 0) -> set[str]:
    """Pick n test ids at random, but always the same ones (fixed seed, sorted input)."""
    return set(random.Random(seed).sample(sorted(ids), n))


def evaluate(model_name: str, locale: str) -> dict:
    train_locale = TRAIN_LOCALE.get(model_name, locale)
    train = load_massive(train_locale)["train"]
    test = load_massive(locale)["test"]
    if model_name in LLM_MODELS:
        test = test[test["id"].isin(sample_test_ids(test["id"].tolist()))].reset_index(drop=True)
    texts, gold = test["text"].tolist(), test["intent"].tolist()

    start = time.perf_counter()
    model = MODELS[model_name]().fit(train["text"].tolist(), train["intent"].tolist())
    train_seconds = time.perf_counter() - start

    preds = model.predict(texts)

    # Latency like in production: one sentence per request
    ms_per_request = None
    if model_name not in LLM_MODELS:
        model.predict(texts[:1])  # warm-up, so loading the encoder is not timed
        start = time.perf_counter()
        for text in texts[:LATENCY_SAMPLES]:
            model.predict([text])
        ms_per_request = round(1000 * (time.perf_counter() - start) / LATENCY_SAMPLES, 2)

    return {
        "model": model_name,
        "locale": locale,
        "train_locale": train_locale,
        "n_test": len(texts),
        "accuracy": accuracy(gold, preds),
        "macro_f1": macro_f1(gold, preds),
        "train_seconds": round(train_seconds, 2),
        "ms_per_request": ms_per_request,
        # keep every prediction so we can do the paired test
        "predictions": [{"id": i, "gold": g, "pred": p} for i, g, p in zip(test["id"], gold, preds)],
    }


def language_gap(en: dict, de: dict) -> dict:
    """Compare English and German on the same test ids (McNemar)."""
    en_ok = {p["id"]: p["gold"] == p["pred"] for p in en["predictions"]}
    de_ok = {p["id"]: p["gold"] == p["pred"] for p in de["predictions"]}
    ids = sorted(en_ok.keys() & de_ok.keys())
    test = mcnemar([en_ok[i] for i in ids], [de_ok[i] for i in ids])
    return {"gap": en["accuracy"] - de["accuracy"], "n": len(ids), **test}


def build_summary(results_dir: Path = RESULTS_DIR) -> str:
    results = {}
    for path in sorted(results_dir.glob("*__*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        results[(r["model"], r["locale"])] = r

    lines = [
        "# Results",
        "",
        "| Model | Trained on | Tested on | n test | Accuracy | Macro-F1 | ms/request |",
        "|---|---|---|---|---|---|---|",
    ]
    # English first, then German, for each model
    for key in sorted(results, key=lambda mk: (mk[0], mk[1] != "en-US")):
        r = results[key]
        ms = r.get("ms_per_request") or "-"  # older result files and the LLMs don't have it
        n = len(r["predictions"])
        lines.append(f"| {r['model']} | {r.get('train_locale', r['locale'])} | {r['locale']} | {n} | "
                     f"{r['accuracy']:.3f} | {r['macro_f1']:.3f} | {ms} |")

    lines += ["", "## English vs German (paired by test id)", "",
              "| Model | EN - DE accuracy | McNemar p | only EN right | only DE right |",
              "|---|---|---|---|---|"]
    for model in sorted({m for m, _ in results}):
        if (model, "en-US") in results and (model, "de-DE") in results:
            g = language_gap(results[(model, "en-US")], results[(model, "de-DE")])
            lines.append(f"| {model} | {g['gap'] * 100:+.1f} pts | {g['p_value']:.4f} | "
                         f"{g['a_only_correct']} | {g['b_only_correct']} |")

    # Cross-lingual: German test set, trained on German vs trained on English only
    if ("e5-logreg", "de-DE") in results and ("e5-logreg-xling", "de-DE") in results:
        g = language_gap(results[("e5-logreg", "de-DE")], results[("e5-logreg-xling", "de-DE")])
        lines += ["", "## Cross-lingual: German test, trained on German vs English (paired)", "",
                  "| Model | DE-trained - EN-trained accuracy | McNemar p | only DE-trained right | only EN-trained right |",
                  "|---|---|---|---|---|",
                  f"| e5-logreg | {g['gap'] * 100:+.1f} pts | {g['p_value']:.4f} | "
                  f"{g['a_only_correct']} | {g['b_only_correct']} |"]
    return "\n".join(lines) + "\n"


def main(model_names: list[str]) -> None:
    unknown = [m for m in model_names if m not in MODELS]
    if unknown:
        sys.exit(f"Unknown model(s) {unknown}. Choose from {list(MODELS)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    for model_name in model_names:
        for locale in TEST_LOCALES.get(model_name, LOCALES):
            print(f"Training {model_name} on {TRAIN_LOCALE.get(model_name, locale)}, testing on {locale} ...")
            res = evaluate(model_name, locale)
            out = RESULTS_DIR / f"{model_name}__{locale}.json"
            out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  accuracy {res['accuracy']:.3f}, macro-F1 {res['macro_f1']:.3f}, "
                  f"{res['ms_per_request']} ms/request -> {out.name}")

    summary = build_summary()
    (RESULTS_DIR / "summary.md").write_text(summary, encoding="utf-8")
    print()
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
