"""Streamlit demo: type a request in English or German and see which intent
the trained models predict.

Run it with (from the project folder, .venv active):
    streamlit run app.py

The first start trains the models (about 2 minutes) and saves them to
data/cache/app/, so every later start takes a few seconds.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from intent_bench.data import load_massive
from intent_bench.models.embeddings import CachedEncoder, EmbeddingClassifier, SentenceEncoder
from intent_bench.models.tfidf import TfidfClassifier
from intent_bench.run import language_gap

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "data" / "cache" / "app"
LANGUAGES = {"English": "en-US", "Deutsch": "de-DE"}
MODEL_LABELS = {"tfidf": "TF-IDF (char n-grams)", "e5-logreg": "multilingual-e5 + logreg"}

st.set_page_config(page_title="Intent Bench: German vs English", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner=False)
def get_encoder():
    return CachedEncoder(SentenceEncoder("intfloat/multilingual-e5-small"))


@st.cache_resource(show_spinner="Loading models (the first start trains them, about 2 minutes) ...")
def get_models(locale: str) -> dict:
    """Train once per language, then load the saved models from disk."""
    encoder = get_encoder()
    path = MODEL_DIR / f"{locale}.joblib"
    if path.exists():
        saved = joblib.load(path)
    else:
        train = load_massive(locale)["train"]
        texts, labels = train["text"].tolist(), train["intent"].tolist()
        tfidf = TfidfClassifier().fit(texts, labels)
        e5 = EmbeddingClassifier(encoder, head="logreg").fit(texts, labels)
        # Save only the sklearn parts; the encoder is loaded fresh each start
        saved = {"tfidf": tfidf.pipeline, "e5-logreg": e5.classifier}
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(saved, path)
    encoder.encode(["warm up"])  # load the e5 model now, under the spinner
    return {
        "tfidf": lambda text: saved["tfidf"].predict_proba([text])[0],
        "e5-logreg": lambda text: saved["e5-logreg"].predict_proba(encoder.encode([text]))[0],
        "classes": {name: list(saved[name].classes_) for name in MODEL_LABELS},
    }


def top_intents(probs, classes, k: int = 3) -> pd.DataFrame:
    order = probs.argsort()[::-1][:k]
    return pd.DataFrame({"intent": [classes[i] for i in order], "confidence": [float(probs[i]) for i in order]})


@st.cache_data
def results_table() -> pd.DataFrame:
    results = {}
    for path in RESULTS_DIR.glob("*__*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("train_locale", r["locale"]) == r["locale"]:  # skip the cross-lingual run here
            results[(r["model"], r["locale"])] = r
    rows = []
    for model in sorted({m for m, _ in results}):
        if (model, "en-US") in results and (model, "de-DE") in results:
            en, de = results[(model, "en-US")], results[(model, "de-DE")]
            g = language_gap(en, de)
            rows.append({"Model": model, "English": en["accuracy"], "German": de["accuracy"],
                         "Gap (pts)": g["gap"] * 100, "McNemar p": g["p_value"],
                         "Test sentences": g["n"]})
    return pd.DataFrame(rows).sort_values("German", ascending=False)


st.title("💬 Intent Bench")
st.caption("Voice-assistant intent classification on MASSIVE (60 intents): does German cost accuracy?")

demo, results = st.tabs(["Try it", "English vs German results"])

with demo:
    language = st.radio("Language", list(LANGUAGES), horizontal=True)
    locale = LANGUAGES[language]
    placeholder = "wake me up at seven tomorrow" if locale == "en-US" else "weck mich morgen um sieben"
    text = st.text_input("Type a request", placeholder=placeholder)
    text = text.strip() or placeholder

    models = get_models(locale)
    columns = st.columns(len(MODEL_LABELS))
    for column, (name, label) in zip(columns, MODEL_LABELS.items()):
        table = top_intents(models[name](text), models["classes"][name])
        with column:
            st.markdown(f"**{label}**")
            st.metric("Predicted intent", table["intent"][0], f"{table['confidence'][0]:.0%} confident",
                      delta_color="off", delta_arrow="off")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"confidence": st.column_config.ProgressColumn(
                             "confidence", min_value=0.0, max_value=1.0, format="percent")})
    st.caption(f"Models trained on the {language} MASSIVE training set (11,514 sentences).")

with results:
    st.markdown("Accuracy on the same test sentences in both languages. "
                "A McNemar p below 0.05 means the gap is not chance.")
    st.dataframe(
        results_table(), hide_index=True, width="stretch",
        column_config={
            "English": st.column_config.NumberColumn(format="%.3f"),
            "German": st.column_config.NumberColumn(format="%.3f"),
            "Gap (pts)": st.column_config.NumberColumn(format="%+.1f"),
            "McNemar p": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption("The LLM rows use 1,000 test sentences; all others use the full 2,974. "
               "Full tables: results/summary.md")
