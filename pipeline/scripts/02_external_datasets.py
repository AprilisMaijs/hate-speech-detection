"""
02_external_datasets.py
Download and normalise three English hate-speech datasets to the common 3-class scheme:
  0 = neutral / neither
  1 = offensive
  2 = hate_speech
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import pandas as pd

log = logging.getLogger(__name__)


# ── Davidson et al. 2017 ──────────────────────────────────────────────────────

DAVIDSON_URL = (
    "https://raw.githubusercontent.com/t-davidson/"
    "hate-speech-and-offensive-language/master/data/labeled_data.csv"
)
# Original labels: 0=hate_speech, 1=offensive, 2=neither
# Mapping → our scheme: 0→2, 1→1, 2→0
DAVIDSON_MAP = {0: 2, 1: 1, 2: 0}


def load_davidson() -> pd.DataFrame:
    log.info("  Downloading Davidson 2017 ...")
    df = pd.read_csv(DAVIDSON_URL, encoding="utf-8")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"tweet": "text", "class": "orig_label"})
    df = df[["text", "orig_label"]].dropna()
    df["label"] = df["orig_label"].astype(int).map(DAVIDSON_MAP)
    df["source_language"] = "en"
    df = df[["text", "label", "source_language"]].drop_duplicates(subset=["text"])
    if len(df) > config.EXT_MAX_ROWS:
        df = df.sample(config.EXT_MAX_ROWS, random_state=config.RANDOM_SEED)
    log.info(f"    Davidson: {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df.reset_index(drop=True)


# ── OLID (tweet_eval / offensive) ────────────────────────────────────────────
# Original labels: 0=not-offensive, 1=offensive
# Mapping → our scheme: 0→0, 1→1   (no hate class)

def load_olid() -> pd.DataFrame:
    log.info("  Loading OLID (tweet_eval/offensive) ...")
    from datasets import load_dataset
    ds = load_dataset("tweet_eval", "offensive", trust_remote_code=True)
    rows = []
    for split in ["train", "validation", "test"]:
        if split in ds:
            for item in ds[split]:
                rows.append({"text": item["text"], "orig_label": item["label"]})
    df = pd.DataFrame(rows).dropna()
    df["label"] = df["orig_label"].astype(int)   # 0→0, 1→1  already aligned
    df["source_language"] = "en"
    df = df[["text", "label", "source_language"]].drop_duplicates(subset=["text"])
    if len(df) > config.EXT_MAX_ROWS:
        df = df.sample(config.EXT_MAX_ROWS, random_state=config.RANDOM_SEED)
    log.info(f"    OLID: {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df.reset_index(drop=True)


# ── TweetEval Hate ────────────────────────────────────────────────────────────
# Original labels: 0=non-hate, 1=hate
# Mapping → our scheme: 0→0, 1→2   (no offensive class)

def load_tweeteval_hate() -> pd.DataFrame:
    log.info("  Loading TweetEval hate ...")
    from datasets import load_dataset
    ds = load_dataset("tweet_eval", "hate", trust_remote_code=True)
    rows = []
    for split in ["train", "validation", "test"]:
        if split in ds:
            for item in ds[split]:
                rows.append({"text": item["text"], "orig_label": item["label"]})
    df = pd.DataFrame(rows).dropna()
    # 0→0 (neutral), 1→2 (hate_speech)
    df["label"] = df["orig_label"].astype(int).map({0: 0, 1: 2})
    df["source_language"] = "en"
    df = df[["text", "label", "source_language"]].drop_duplicates(subset=["text"])
    if len(df) > config.EXT_MAX_ROWS:
        df = df.sample(config.EXT_MAX_ROWS, random_state=config.RANDOM_SEED)
    log.info(f"    TweetEval-hate: {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df.reset_index(drop=True)


def main():
    config.EXT_DIR.mkdir(parents=True, exist_ok=True)

    loaders = [
        ("davidson2017", load_davidson),
        ("olid",         load_olid),
        ("tweeteval_hate", load_tweeteval_hate),
    ]

    for name, loader in loaders:
        out_path = config.EXT_DIR / f"{name}_mapped.csv"
        if out_path.exists():
            log.info(f"  {name}: already exists, skipping.")
            continue
        try:
            df = loader()
            df.to_csv(out_path, index=False, encoding="utf-8")
            log.info(f"  Saved: {out_path}")
        except Exception as e:
            log.error(f"  Failed to load {name}: {e}")
            raise

    log.info("External datasets ready.")


if __name__ == "__main__":
    _log_path = config.PIPELINE_DIR / "logs" / (Path(__file__).stem + ".log")
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(_log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    try:
        main()
        log.info("DONE")
    except Exception:
        log.error("FAILED\n" + traceback.format_exc())
        sys.exit(1)
