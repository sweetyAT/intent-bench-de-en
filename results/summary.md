# Results

| Model | Trained on | Tested on | n test | Accuracy | Macro-F1 | ms/request |
|---|---|---|---|---|---|---|
| e5-knn | en-US | en-US | 2974 | 0.820 | 0.791 | 34.36 |
| e5-knn | de-DE | de-DE | 2974 | 0.769 | 0.718 | 35.04 |
| e5-logreg | en-US | en-US | 2974 | 0.862 | 0.820 | 19.8 |
| e5-logreg | de-DE | de-DE | 2974 | 0.819 | 0.769 | 19.7 |
| e5-logreg-xling | en-US | de-DE | 2974 | 0.700 | 0.605 | 21.3 |
| llm-few | en-US | en-US | 1000 | 0.821 | 0.810 | - |
| llm-zero | en-US | en-US | 1000 | 0.809 | 0.790 | - |
| llm-zero | de-DE | de-DE | 1000 | 0.759 | 0.738 | - |
| minilm-ft | en-US | en-US | 2974 | 0.829 | 0.678 | 21.39 |
| minilm-ft | de-DE | de-DE | 2974 | 0.771 | 0.596 | 14.82 |
| tfidf | en-US | en-US | 2974 | 0.839 | 0.815 | - |
| tfidf | de-DE | de-DE | 2974 | 0.830 | 0.813 | - |

## English vs German (paired by test id)

| Model | EN - DE accuracy | McNemar p | only EN right | only DE right |
|---|---|---|---|---|
| e5-knn | +5.1 pts | 0.0000 | 283 | 132 |
| e5-logreg | +4.3 pts | 0.0000 | 225 | 98 |
| llm-zero | +5.0 pts | 0.0000 | 82 | 32 |
| minilm-ft | +5.8 pts | 0.0000 | 233 | 61 |
| tfidf | +0.9 pts | 0.1418 | 183 | 155 |

## Cross-lingual: German test, trained on German vs English (paired)

| Model | DE-trained - EN-trained accuracy | McNemar p | only DE-trained right | only EN-trained right |
|---|---|---|---|---|
| e5-logreg | +12.0 pts | 0.0000 | 444 | 88 |
