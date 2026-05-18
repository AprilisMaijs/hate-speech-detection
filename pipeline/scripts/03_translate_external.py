"""
03_translate_external.py
Translate external English datasets → Latvian using MarianMT.
Also translates the native LV train set → English (needed for augmentation step).
Checkpoint-based: safe to interrupt and resume.
"""
import json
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


# ── MarianMT translation helper ───────────────────────────────────────────────

def load_mt_model(model_name: str):
    from transformers import MarianMTModel, MarianTokenizer
    log.info(f"  Loading MT model: {model_name}")
    tok   = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(DEVICE)
    model.eval()
    return tok, model


def translate_batch(texts: list, tok, model, max_len: int = 256) -> list:
    with torch.no_grad():
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(DEVICE)
        out = model.generate(**enc, max_length=max_len)
    return tok.batch_decode(out, skip_special_tokens=True)


def translate_df(
    df: pd.DataFrame,
    text_col: str,
    tok,
    model,
    ckpt_path: Path,
    batch_size: int = 16,
) -> list:
    """Translate texts in df[text_col], using checkpoint for resume."""
    texts = df[text_col].astype(str).tolist()
    n     = len(texts)

    # Load checkpoint
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        translated = ckpt.get("translated", [])
        log.info(f"    Resuming from checkpoint: {len(translated)}/{n} done")
    else:
        translated = []

    start = len(translated)
    for i in range(start, n, batch_size):
        batch = texts[i: i + batch_size]
        batch_out = translate_batch(batch, tok, model)
        translated.extend(batch_out)

        # Save checkpoint every batch
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump({"translated": translated}, f, ensure_ascii=False)

        if (i // batch_size) % 10 == 0:
            log.info(f"    Translated {len(translated)}/{n}")

    return translated


# ── Jobs ──────────────────────────────────────────────────────────────────────

def run_en_to_lv():
    """Translate external EN datasets to LV."""
    tok, model = load_mt_model(config.MT_EN_LV)

    datasets = ["davidson2017", "olid", "tweeteval_hate"]
    for name in datasets:
        src_path = config.EXT_DIR / f"{name}_mapped.csv"
        out_path = config.TRANS_DIR / f"{name}_lv.csv"
        ckpt     = config.CKPT_DIR / f"ext_{name}_en_lv.json"

        if not src_path.exists():
            log.warning(f"  {src_path} not found — run 02_external_datasets.py first")
            continue
        if out_path.exists():
            log.info(f"  {name}_lv already exists, skipping.")
            continue

        log.info(f"  Translating {name} EN→LV ...")
        df = load_csv(src_path, required_cols=["text", "label"])
        translations = translate_df(df, "text", tok, model, ckpt, config.MT_BATCH_SIZE)

        out = pd.DataFrame({
            "text":          translations,
            "original_text": df["text"].tolist(),
            "label":         df["label"].tolist(),
            "source_language": "lv_translated",
        })
        out.to_csv(out_path, index=False, encoding="utf-8")

        # 50-row spot-check
        spot = out.sample(min(50, len(out)), random_state=42)
        spot.to_csv(config.TRANS_DIR / f"{name}_lv_sample.csv", index=False, encoding="utf-8")
        log.info(f"    Saved: {out_path} ({len(out)} rows)")


def run_lv_to_en():
    """Translate native LV train set to English (for augmentation input)."""
    out_path = config.TRANS_DIR / "lv_train_marian_en.csv"
    ckpt     = config.CKPT_DIR / "lv_train_marian_en.json"

    if out_path.exists():
        log.info("  lv_train_marian_en already exists, skipping.")
        return

    if not config.TRAIN_CSV.exists():
        log.warning("  lv_train.csv not found — run 01_prepare_data.py first")
        return

    tok, model = load_mt_model(config.MT_LV_EN)
    df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    log.info(f"  Translating LV train ({len(df)} rows) → EN ...")

    translations = translate_df(df, "text", tok, model, ckpt, config.MT_BATCH_SIZE)

    out = pd.DataFrame({
        "text":          df["text"].tolist(),
        "text_en":       translations,
        "label":         df["label"].tolist(),
    })
    out.to_csv(out_path, index=False, encoding="utf-8")
    log.info(f"    Saved: {out_path}")


def main():
    config.TRANS_DIR.mkdir(parents=True, exist_ok=True)
    config.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=== EN → LV (external datasets) ===")
    run_en_to_lv()

    log.info("=== LV → EN (native train, for augmentation) ===")
    run_lv_to_en()

    log.info("Translation complete.")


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
