"""
04_translate_lv_google.py
Translate the native LV train and test sets to English using Google Translate
(via the free deep_translator library — no API key required).

Features:
  - Checkpoint-based: interrupt and resume safely
  - Rate limiting: 0.3s per request, exponential backoff on errors
  - Splits texts longer than 4900 chars on sentence boundaries
  - Output columns: text (original LV), text_en (English), label

Install: pip install deep-translator
"""
import json
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv

import pandas as pd

log = logging.getLogger(__name__)

MAX_CHARS   = 4900
SLEEP_OK    = 0.3    # seconds between successful requests
SLEEP_ERR   = 5.0    # initial back-off on error
MAX_RETRIES = 5


def split_text(text: str, max_chars: int = MAX_CHARS) -> list:
    """Split text longer than max_chars on sentence boundaries."""
    if len(text) <= max_chars:
        return [text]
    # Try splitting on ". " then on " "
    parts, current = [], ""
    for sentence in text.replace("! ", ".\n").replace("? ", ".\n").split("\n"):
        if len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                parts.append(current)
            current = sentence[:max_chars]
    if current:
        parts.append(current)
    return parts or [text[:max_chars]]


def translate_one(text: str, translator) -> str:
    """Translate a single text, splitting if too long, with retry logic."""
    parts = split_text(str(text))
    translated_parts = []
    for part in parts:
        if not part.strip():
            translated_parts.append("")
            continue
        last_exc = None
        for attempt in range(MAX_RETRIES):
            try:
                result = translator.translate(part)
                translated_parts.append(result if result else part)
                time.sleep(SLEEP_OK)
                break
            except Exception as exc:
                last_exc = exc
                wait = SLEEP_ERR * (2 ** attempt)
                log.warning(f"    Translation error (attempt {attempt+1}): {exc} — waiting {wait:.1f}s")
                time.sleep(wait)
        else:
            log.error(f"    All {MAX_RETRIES} retries failed: {last_exc} — keeping original")
            translated_parts.append(part)
    return " ".join(translated_parts)


def translate_file(src_path: Path, out_path: Path, ckpt_path: Path):
    """Translate all rows in src_path, saving progress to ckpt_path."""
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        raise ImportError(
            "deep-translator not installed. Run:  pip install deep-translator"
        )

    translator = GoogleTranslator(source="lv", target="en")

    df = load_csv(src_path, required_cols=["text", "label"])
    texts  = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    n      = len(texts)

    # Load checkpoint
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        translated = ckpt.get("translated", [])
        log.info(f"  Resuming from checkpoint: {len(translated)}/{n}")
    else:
        translated = []

    for i in range(len(translated), n):
        result = translate_one(texts[i], translator)
        translated.append(result)

        # Save checkpoint every 50 rows
        if (i + 1) % 50 == 0 or i == n - 1:
            with open(ckpt_path, "w", encoding="utf-8") as f:
                json.dump({"translated": translated}, f, ensure_ascii=False)
            log.info(f"  Progress: {i+1}/{n}")

    out_df = pd.DataFrame({
        "text":    texts,
        "text_en": translated,
        "label":   labels,
    })
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    log.info(f"  Saved: {out_path} ({len(out_df)} rows)")


def main():
    config.TRANS_DIR.mkdir(parents=True, exist_ok=True)
    config.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = [
        (config.TRAIN_CSV, config.TRANS_DIR / "lv_train_en.csv",
         config.CKPT_DIR / "lv_train_google.json"),
        (config.TEST_CSV,  config.TRANS_DIR / "lv_test_en.csv",
         config.CKPT_DIR / "lv_test_google.json"),
    ]

    for src, out, ckpt in jobs:
        if not src.exists():
            log.warning(f"  {src} not found — run 01_prepare_data.py first")
            continue
        if out.exists():
            log.info(f"  {out.name} already exists, skipping.")
            continue
        log.info(f"  Translating {src.name} → {out.name} ...")
        translate_file(src, out, ckpt)

    log.info("Google Translate step complete.")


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
