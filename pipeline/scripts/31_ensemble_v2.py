"""
31_ensemble_v2.py
Re-run soft-vote ensemble with lv-roberta as the anchor model.

Tries all 2-, 3-, and 4-model combinations from a curated candidate list.
Selection criterion: VAL macro-F1 (no test leakage).
Test result reported separately.

Candidate models (edit CANDIDATES to change):
  lvroberta_lr3e5          — best single model
  xlmr_mixed_5050_1e5      — best XLM-R, different architecture
  lvbert_mixed_full_2e5    — best LVBERT, third architecture
  lvroberta_mixed_5050_1e5 — lv-roberta on different data distribution
  lvbert_focal             — focal loss, hate-class sensitive (optional wildcard)

Output: pipeline/results/ensemble_v2_results.json
Idempotent: skips if output already exists.

Run from pipeline/ directory:
  python scripts/31_ensemble_v2.py
"""

import itertools
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv, preprocess_text, TextDataset, compute_metrics_dict, save_results, append_run_log

log    = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Candidate models ──────────────────────────────────────────────────────────
# Format: (run_name, huggingface_model_name_for_tokenizer)
CANDIDATES = [
    ("lvroberta_lr3e5",          "AiLab-IMCS-UL/lv-roberta-base"),
    ("xlmr_mixed_5050_1e5",      "xlm-roberta-base"),
    ("lvbert_mixed_full_2e5",    "AiLab-IMCS-UL/lvbert"),
    ("lvroberta_mixed_5050_1e5", "AiLab-IMCS-UL/lv-roberta-base"),
    ("lvbert_focal",             "AiLab-IMCS-UL/lvbert"),
]


def find_checkpoint(run_name: str) -> Path:
    model_dir = config.MODELS_DIR / run_name
    if (model_dir / "config.json").exists():
        return model_dir
    ckpts = sorted(model_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]))
    for c in reversed(ckpts):
        if (c / "config.json").exists():
            return c
    raise FileNotFoundError(f"No checkpoint found for {run_name} in {model_dir}")


def get_probs(ckpt_dir: Path, tok_name: str, texts: list) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    dataset = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(dataset), 64):
            batch = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            ids  = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            mask = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            probs = torch.softmax(
                model(input_ids=ids, attention_mask=mask).logits, dim=-1
            ).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


def main():
    out_path = config.RESULTS_DIR / "ensemble_v2_results.json"
    if out_path.exists():
        log.info("ensemble_v2_results.json already exists — skipping.")
        return

    # ── Load data ────────────────────────────────────────────────────────────
    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    for df in [val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_texts   = val_df["text"].tolist()
    val_labels  = val_df["label"].tolist()
    test_texts  = test_df["text"].tolist()
    test_labels = test_df["label"].tolist()

    log.info(f"Device: {DEVICE}")

    # ── Load model probabilities ──────────────────────────────────────────────
    val_probs  = {}
    test_probs = {}

    for run_name, tok_name in CANDIDATES:
        try:
            ckpt = find_checkpoint(run_name)
            log.info(f"  Loading {run_name} from {ckpt} (tok: {tok_name}) ...")
            val_probs[run_name]  = get_probs(ckpt, tok_name, val_texts)
            test_probs[run_name] = get_probs(ckpt, tok_name, test_texts)
            log.info(f"    val argmax  macro-F1: "
                     f"{compute_metrics_dict(val_labels,  np.argmax(val_probs[run_name],  axis=1))['macro_f1']:.4f}")
            log.info(f"    test argmax macro-F1: "
                     f"{compute_metrics_dict(test_labels, np.argmax(test_probs[run_name], axis=1))['macro_f1']:.4f}")
        except FileNotFoundError as e:
            log.warning(f"  Skipping {run_name}: {e}")

    valid = list(val_probs.keys())
    log.info(f"\n{len(valid)} models loaded: {valid}")

    if len(valid) < 2:
        log.error("Need at least 2 models.")
        sys.exit(1)

    # ── Try all 2-, 3-, 4-model combos — select by VAL ───────────────────────
    results = []
    for size in range(2, min(5, len(valid) + 1)):
        for combo in itertools.combinations(valid, size):
            avg_val  = np.mean([val_probs[m]  for m in combo], axis=0)
            avg_test = np.mean([test_probs[m] for m in combo], axis=0)
            val_m    = compute_metrics_dict(val_labels,  np.argmax(avg_val,  axis=1))
            test_m   = compute_metrics_dict(test_labels, np.argmax(avg_test, axis=1))
            results.append({
                "models":        list(combo),
                "n_models":      size,
                "val_macro_f1":  val_m["macro_f1"],
                "test_macro_f1": test_m["macro_f1"],
                "val":           val_m,
                "test":          test_m,
            })

    # Sort by VAL (no test leakage)
    results.sort(key=lambda x: x["val_macro_f1"], reverse=True)
    best = results[0]

    log.info(f"\n=== Best ensemble (selected by VAL) ===")
    log.info(f"  Models:       {best['models']}")
    log.info(f"  Val  macro-F1: {best['val_macro_f1']:.4f}")
    log.info(f"  Test macro-F1: {best['test_macro_f1']:.4f}")
    log.info(f"  Test F1-neutral:   {best['test']['f1_neutral']:.4f}")
    log.info(f"  Test F1-offensive: {best['test']['f1_offensive']:.4f}")
    log.info(f"  Test F1-hate:      {best['test']['f1_hate']:.4f}")

    # Also log top-5 by val for reference
    log.info("\nTop 10 combinations (by val macro-F1):")
    for r in results[:10]:
        log.info(f"  {r['models']}  val={r['val_macro_f1']:.4f}  test={r['test_macro_f1']:.4f}")

    summary = {
        "run_name":          "ensemble_v2_best",
        "selection":         "val_macro_f1",
        "model":             f"Ensemble ({' + '.join(best['models'])})",
        "best_val_macro_f1": best["val_macro_f1"],
        "val":               best["val"],
        "test":              best["test"],
        "all_combinations":  results,
    }
    save_results(out_path, summary)
    append_run_log(config.PIPELINE_DIR, summary)
    log.info(f"\nSaved → {out_path}")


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
