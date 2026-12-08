# Intent classification benchmark: German vs English

Same task, two languages: classify voice-assistant requests from the
[MASSIVE](https://github.com/alexa/massive) dataset (60 intents) in English
(en-US) and German (de-DE). MASSIVE has the same test sentences in both
languages, so we compare them sentence by sentence (paired McNemar test).

## Headline finding

**German costs the multilingual neural models about 4 to 6 accuracy points, but
not a simple character TF-IDF model.** The trained e5 classifier is the best
model in English (0.862) and drops to 0.819 in German, a gap that is very
significant (McNemar p < 0.0001). The LLM shows the same drop (0.809 to 0.759,
p < 0.0001), and so does the fine-tuned MiniLM (0.829 to 0.771, p < 0.0001). TF-IDF on character n-grams barely changes (0.839 to 0.830,
p = 0.14) and is the best German model we tested. Character n-grams seem to
handle German compound words, which the subword models handle less well.

Two more results:

- **Training data in the target language matters most.** e5 trained on English
  and tested on German reaches 0.700, which is 12 points below the same model
  trained on German (p < 0.0001). Cross-lingual transfer works, but it is no
  substitute for German training data.
- **A small LLM without training is not better than a trained classifier.**
  openai/gpt-oss-20b (Groq, temperature 0) gets 0.809 zero-shot and 0.821
  few-shot in English. On the same 1,000 test sentences, the trained e5
  classifier gets 0.857 in English and 0.804 in German. The LLM is also much
  slower and costs per request.

## Results

| Model | Trained on | Tested on | n test | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| tfidf (char 2-5 grams + logreg) | en-US | en-US | 2974 | 0.839 | 0.815 |
| tfidf | de-DE | de-DE | 2974 | **0.830** | **0.813** |
| e5-logreg (multilingual-e5-small) | en-US | en-US | 2974 | **0.862** | **0.820** |
| e5-logreg | de-DE | de-DE | 2974 | 0.819 | 0.769 |
| e5-knn | en-US | en-US | 2974 | 0.820 | 0.791 |
| e5-knn | de-DE | de-DE | 2974 | 0.769 | 0.718 |
| e5-logreg-xling (cross-lingual) | en-US | de-DE | 2974 | 0.700 | 0.605 |
| minilm-ft (fine-tuned, 3 epochs) | en-US | en-US | 2974 | 0.829 | 0.678 |
| minilm-ft | de-DE | de-DE | 2974 | 0.771 | 0.596 |
| llm-zero (gpt-oss-20b) | - | en-US | 1000 | 0.809 | 0.790 |
| llm-zero | - | de-DE | 1000 | 0.759 | 0.738 |
| llm-few (1 example per intent) | - | en-US | 1000 | 0.821 | 0.810 |
| llm-few | - | de-DE | 1000 | pending (Groq daily limit) | |

The full tables, with latency and the paired tests, are in
[results/summary.md](results/summary.md).

Notes:

- The LLMs see 1,000 randomly chosen test sentences (fixed seed, the same ids in
  both languages) to stay inside the free Groq limits. Their accuracy has a
  margin of error of about ±2.5 points.
- The fine-tuned MiniLM has a good accuracy but a low macro-F1: after 3 epochs
  on a CPU its training loss is still falling (0.88 EN, 1.03 DE) and it misses
  many rare intents. More epochs would likely help.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m intent_bench.run tfidf e5-logreg e5-knn e5-logreg-xling
```

The LLM models need a `.env` file in the project root with `GROQ_API_KEY=...`
(it is in `.gitignore`). Answered batches are saved in `data/cache/llm/`, so if
the daily limit is reached, running the command again continues where it stopped:

```powershell
python -m intent_bench.run llm-zero llm-few
```

`minilm-ft` fine-tunes a transformer and takes about 25 minutes per language on a CPU.
