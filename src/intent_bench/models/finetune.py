"""Step 6: fine-tune a small multilingual transformer end to end (on the CPU).

Unlike the embedding models (frozen encoder + classifier on top), here every
weight of the encoder is updated for our 60 intents. We use a small model,
multilingual MiniLM (12 layers, 384 dims), so a few epochs fit on a laptop CPU.
"""

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class FineTunedClassifier:
    def __init__(self, model_name: str = DEFAULT_MODEL, epochs: int = 3, batch_size: int = 32,
                 lr: float = 5e-5, max_length: int = 64, seed: int = 0):
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_length = max_length
        self.seed = seed

    def fit(self, texts: list[str], labels: list[str]) -> "FineTunedClassifier":
        import torch  # slow imports, so do them lazily
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        torch.manual_seed(self.seed)
        self.labels = sorted(set(labels))
        label_id = {label: i for i, label in enumerate(self.labels)}
        y = torch.tensor([label_id[label] for label in labels])

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=len(self.labels))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        steps_per_epoch = (len(texts) + self.batch_size - 1) // self.batch_size
        total_steps = self.epochs * steps_per_epoch
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        rng = np.random.default_rng(self.seed)
        self.model.train()
        for epoch in range(self.epochs):
            order = rng.permutation(len(texts))
            total_loss = 0.0
            for start in range(0, len(texts), self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt")
                loss = self.model(**batch, labels=y[idx]).loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total_loss += loss.item()
            print(f"  epoch {epoch + 1}/{self.epochs}: mean loss {total_loss / steps_per_epoch:.3f}")
        self.model.eval()
        return self

    def predict(self, texts: list[str]) -> list[str]:
        import torch

        preds = []
        with torch.no_grad():
            for start in range(0, len(texts), 128):
                batch = self.tokenizer(texts[start:start + 128], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt")
                preds += self.model(**batch).logits.argmax(dim=-1).tolist()
        return [self.labels[i] for i in preds]
