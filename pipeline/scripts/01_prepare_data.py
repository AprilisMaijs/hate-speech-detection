"""
01_prepare_data.py
Read the labeled source CSV, clean it, and produce stratified train/val/test splits.
SOURCE CSV IS NEVER MODIFIED.
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv

import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)


def main():
    # ── 1. Load source (read-only) ─────────────────────────────────────────
    log.info(f"Reading source: {config.SOURCE_CSV}")
    if not config.SOURCE_CSV.exists():
        raise FileNotFoundError(f"Source not found: {config.SOURCE_CSV}")

    df = load_csv(config.SOURCE_CSV, required_cols=["text", "label"])
    log.info(f"  Total rows in source: {len(df)}")

    # ── 2. Filter to labeled rows ──────────────────────────────────────────
    df = df[df["label"].notna()].copy()
    log.info(f"  Labeled rows: {len(df)}")

    # ── 3. Cast label and verify ───────────────────────────────────────────
    df["label"] = df["label"].astype(int)
    invalid = df[~df["label"].isin([0, 1, 2])]
    if len(invalid):
        log.warning(f"  Dropping {len(invalid)} rows with invalid labels: {invalid['label'].unique().tolist()}")
        df = df[df["label"].isin([0, 1, 2])].copy()

    # ── 4. Keep only text + label (drop other columns) ────────────────────
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]

    # ── 5. Remove exact-text duplicates (keep first) ───────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    log.info(f"  After dedup: {len(df)} rows (removed {before - len(df)})")

    # ── 6. Save clean dataset ──────────────────────────────────────────────
    df.to_csv(config.CLEAN_CSV, index=False, encoding="utf-8")
    log.info(f"  Clean dataset saved: {config.CLEAN_CSV}")

    # ── 7. Class distribution ─────────────────────────────────────────────
    log.info("  Class distribution (full):")
    for label, name in config.LABEL_NAMES.items():
        n = (df["label"] == label).sum()
        log.info(f"    {label} ({name}): {n} ({100*n/len(df):.1f}%)")

    # ── 8. Stratified train/val/test split ────────────────────────────────
    train_df, tmp_df = train_test_split(
        df,
        test_size=config.VAL_RATIO + config.TEST_RATIO,
        stratify=df["label"],
        random_state=config.RANDOM_SEED,
    )
    val_df, test_df = train_test_split(
        tmp_df,
        test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO),
        stratify=tmp_df["label"],
        random_state=config.RANDOM_SEED,
    )

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    # ── 9. Save splits ────────────────────────────────────────────────────
    train_df.to_csv(config.TRAIN_CSV, index=False, encoding="utf-8")
    val_df.to_csv(config.VAL_CSV,     index=False, encoding="utf-8")
    test_df.to_csv(config.TEST_CSV,   index=False, encoding="utf-8")

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        log.info(f"  {name}: {len(split_df)} rows")
        for label, lname in config.LABEL_NAMES.items():
            n = (split_df["label"] == label).sum()
            log.info(f"    {label} ({lname}): {n}")

    log.info("Data preparation complete.")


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
