"""
05_augment.py
Augment the LV training set by back-translating minority classes (LV→EN→LV)
until each class has at least AUG_TARGET_PER_CLASS samples.
Uses MarianMT (no external API required).
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv

import pandas as pd
import torch

log = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_mt(model_name: str):
    from transformers import MarianMTModel, MarianTokenizer
    log.info(f"  Loading {model_name} ...")
    tok   = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(DEVICE)
    model.eval()
    return tok, model


def translate_texts(texts: list, tok, model, batch_size: int = 16, max_len: int = 256) -> list:
    """Translate a list of texts in batches."""
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        with torch.no_grad():
            enc = tok(batch, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(DEVICE)
            out = model.generate(**enc, max_length=max_len)
        results.extend(tok.batch_decode(out, skip_special_tokens=True))
    return results


def back_translate(texts: list, lv_en_tok, lv_en_model, en_lv_tok, en_lv_model) -> list:
    """LV → EN → LV back-translation."""
    en_texts = translate_texts(texts, lv_en_tok, lv_en_model)
    lv_texts = translate_texts(en_texts, en_lv_tok, en_lv_model)
    return lv_texts


def main():
    if not config.TRAIN_CSV.exists():
        raise FileNotFoundError(f"Train CSV not found: {config.TRAIN_CSV}. Run 01_prepare_data.py first.")

    if config.TRAIN_AUG_CSV.exists():
        log.info("lv_train_augmented.csv already exists — skipping augmentation.")
        return

    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    train_df["label"] = train_df["label"].astype(int)

    counts = train_df["label"].value_counts().to_dict()
    log.info(f"  Train class counts: {counts}")
    log.info(f"  Augmentation target per class: {config.AUG_TARGET_PER_CLASS}")

    # Load MT models once
    lv_en_tok, lv_en_model = load_mt(config.MT_LV_EN)
    en_lv_tok, en_lv_model = load_mt(config.MT_EN_LV)

    aug_rows = []

    for label in [1, 2]:   # offensive and hate_speech
        current = counts.get(label, 0)
        needed  = max(0, config.AUG_TARGET_PER_CLASS - current)
        if needed == 0:
            log.info(f"  Label {label}: {current} >= {config.AUG_TARGET_PER_CLASS}, no augmentation needed.")
            continue

        log.info(f"  Label {label}: {current} samples, need {needed} more.")
        pool = train_df[train_df["label"] == label]["text"].tolist()

        # Cycle through pool until we have enough
        generated = 0
        cycle = 0
        while generated < needed:
            cycle_texts = []
            for t in pool:
                if generated + len(cycle_texts) >= needed:
                    break
                cycle_texts.append(t)

            log.info(f"    Back-translating cycle {cycle+1}: {len(cycle_texts)} texts ...")
            bt_texts = back_translate(cycle_texts, lv_en_tok, lv_en_model, en_lv_tok, en_lv_model)

            for orig, bt in zip(cycle_texts, bt_texts):
                if bt.strip() and bt.strip() != orig.strip():
                    aug_rows.append({
                        "text":             bt,
                        "label":            label,
                        "augmentation_type": "backtrans",
                    })
                    generated += 1
                    if generated >= needed:
                        break
            cycle += 1
            if cycle > 20:  # safety limit
                log.warning(f"  Safety limit reached for label {label}")
                break

        log.info(f"  Label {label}: generated {generated} augmented samples.")

    # Tag original rows
    train_df["augmentation_type"] = "original"

    # Combine
    if aug_rows:
        aug_df = pd.DataFrame(aug_rows)
        result = pd.concat([train_df, aug_df], ignore_index=True)
    else:
        result = train_df.copy()

    result = result.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    result.to_csv(config.TRAIN_AUG_CSV, index=False, encoding="utf-8")

    final_counts = result["label"].value_counts().sort_index().to_dict()
    log.info(f"  Augmented train: {len(result)} rows | {final_counts}")
    log.info(f"  Saved: {config.TRAIN_AUG_CSV}")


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
