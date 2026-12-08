"""Step 2: download MASSIVE 1.1 and load the en-US / de-DE splits.

Run it with:  python -m intent_bench.data
"""

import json
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
LOCALES = ["en-US", "de-DE"]

# Project root = two folders up from this file (src/intent_bench/data.py)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def download_massive(data_dir: Path = DATA_DIR) -> Path:
    """Download the MASSIVE tarball once (about 40 MB) and return its path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / "amazon-massive-dataset-1.1.tar.gz"
    if not tar_path.exists():
        print(f"Downloading MASSIVE to {tar_path} ...")
        urllib.request.urlretrieve(MASSIVE_URL, tar_path)
    return tar_path


def extract_locale(locale: str, data_dir: Path = DATA_DIR) -> Path:
    """Extract one language file (e.g. de-DE.jsonl) from the tarball."""
    out_path = data_dir / f"{locale}.jsonl"
    if out_path.exists():
        return out_path
    tar_path = download_massive(data_dir)
    with tarfile.open(tar_path) as tar:
        member = tar.extractfile(f"1.1/data/{locale}.jsonl")
        out_path.write_bytes(member.read())
    return out_path


def load_massive(locale: str, data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Return {"train": df, "dev": df, "test": df} with columns id, text, intent."""
    if locale not in LOCALES:
        raise ValueError(f"locale must be one of {LOCALES}, got {locale!r}")
    path = extract_locale(locale, data_dir)
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows)[["id", "partition", "utt", "intent"]]
    df = df.rename(columns={"utt": "text"})
    return {
        split: df[df["partition"] == split].drop(columns="partition").reset_index(drop=True)
        for split in ["train", "dev", "test"]
    }


if __name__ == "__main__":
    for locale in LOCALES:
        splits = load_massive(locale)
        sizes = {name: len(df) for name, df in splits.items()}
        n_intents = splits["train"]["intent"].nunique()
        print(f"{locale}: {sizes}, {n_intents} intents")
    # Expected for both: train 11514, dev 2033, test 2974, 60 intents
    print(splits["test"].head())
