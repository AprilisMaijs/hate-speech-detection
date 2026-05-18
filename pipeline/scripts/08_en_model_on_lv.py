"""
08_en_model_on_lv.py
Run a pre-trained English hate-speech model on the Google-translated LV test set.
No fine-tuning — pure zero-shot inference on English translations of LV text.

Model: Hate-speech-CNERG/bert-base-uncased-hatexplain
  Labels: normal (0), offensive (1), hatespeech (2)
  This matches our 3-class scheme exactly.

Requires: 04_translate_lv_google.py to have produced lv_test_en.csv
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv, compute_metrics_dict, save_results, append_run_log

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

log = logging.getLogger(__name__)

EN_MODEL = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"


def infer(texts: list, tokenizer, model, batch_size: int = 64) -> list:
    """Run batch inference and return predicted class indices."""
    all_preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [str(t) for t in texts[i: i + batch_size]]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(DEVICE)
            logits = model(**enc).logits
            preds  = torch.argmax(logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
    return all_preds


def main():
    out_path = config.RESULTS_DIR / "en_model_on_lv_translated.json"
    if out_path.exists():
        log.info("en_model_on_lv_translated.json already exists — skipping.")
        return

    test_en_path = config.TRANS_DIR / "lv_test_en.csv"
    if not test_en_path.exists():
        raise FileNotFoundError(
            f"{test_en_path} not found. Run 04_translate_lv_google.py first."
        )

    log.info(f"  Loading translated test set: {test_en_path}")
    df = load_csv(test_en_path, required_cols=["text_en", "label"])
    df["label"] = df["label"].astype(int)

    log.info(f"  Loading EN model: {EN_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(EN_MODEL)
    model     = AutoModelForSequenceClassification.from_pretrained(EN_MODEL).to(DEVICE)

    # Inspect the model's label mapping
    id2label = model.config.id2label
    log.info(f"  Model id2label: {id2label}")

    # Map model label IDs → our scheme {0=neutral, 1=offensive, 2=hate_speech}
    # HateXplain labels: 0=normal, 1=offensive, 2=hatespeech — already aligned.
    # If the model uses a different order, remap here.
    label_remap = {}
    for model_id, model_lbl in id2label.items():
        lbl_lower = str(model_lbl).lower().strip()
        if "normal" in lbl_lower or "non" in lbl_lower or lbl_lower == "0":
            label_remap[int(model_id)] = 0
        elif "offensive" in lbl_lower or lbl_lower == "1":
            label_remap[int(model_id)] = 1
        elif "hate" in lbl_lower or lbl_lower == "2":
            label_remap[int(model_id)] = 2
        else:
            label_remap[int(model_id)] = 0   # fallback
    log.info(f"  Label remap (model_id → our_label): {label_remap}")

    texts  = df["text_en"].tolist()
    labels = df["label"].tolist()

    log.info(f"  Running inference on {len(texts)} translated texts ...")
    raw_preds = infer(texts, tokenizer, model)
    preds     = [label_remap.get(p, p) for p in raw_preds]

    metrics = compute_metrics_dict(labels, preds)
    log.info(f"  Test macro-F1: {metrics['macro_f1']:.4f}")
    log.info(f"  F1 neutral={metrics['f1_neutral']:.4f}  "
             f"offensive={metrics['f1_offensive']:.4f}  "
             f"hate={metrics['f1_hate']:.4f}")

    result = {
        "run_name":   "en_model_on_lv_translated",
        "model":      EN_MODEL,
        "train_data": "None (zero-shot on Google-translated LV test set)",
        "hyperparameters": {
            "translation": "Google Translate (LV→EN)",
            "label_remap": label_remap,
        },
        "best_val_macro_f1": None,
        "val":  None,
        "test": metrics,
    }

    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)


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
