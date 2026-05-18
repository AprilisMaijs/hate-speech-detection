"""
25_temperature_scaling.py
Temperature scaling for ensemble calibration (Guo et al., 2017).

Motivation: individual models may be over-confident (predicted probabilities
near 0 or 1 even when wrong). Dividing logits by a temperature T > 1 softens
the distribution before softmax, producing better-calibrated probabilities.
Better calibration → better ensemble averaging at class boundaries.

Process per model:
  1. Get raw logits on the validation set.
  2. Optimise temperature T by minimising cross-entropy loss (NLL) on val logits/labels.
  3. Apply the calibrated temperatures when averaging for the ensemble.
  4. Evaluate the calibrated ensemble on the test set.

Also reports Expected Calibration Error (ECE) before and after scaling.
"""
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, TextDataset,
    compute_metrics_dict, save_results, append_run_log,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

log = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_tok_name(model_dir: Path) -> str:
    run_name = model_dir.parent.name if model_dir.name.startswith("checkpoint-") else model_dir.name
    run_name = run_name.lower()
    if run_name.startswith("xlmr"):     return config.XLMR_MODEL
    if run_name.startswith("mbert"):    return config.MBERT_MODEL
    if run_name.startswith("mdeberta"): return config.MDEBERTA_MODEL
    return config.LVBERT_MODEL


def get_logits(model_dir: Path, texts: list) -> np.ndarray:
    """Return raw logits (before softmax), shape (n, 3)."""
    tok_name  = _infer_tok_name(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    dataset   = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)
    all_logits = []
    with torch.no_grad():
        for i in range(0, len(dataset), 64):
            batch     = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            input_ids = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            attn_mask = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            b_in      = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in batch[0]:
                b_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]).to(DEVICE)
            logits = model(**b_in).logits.cpu().numpy()
            all_logits.append(logits)
    return np.vstack(all_logits)


def fit_temperature(logits: np.ndarray, labels: list) -> float:
    """Find temperature T ∈ [0.1, 10] that minimises NLL on val set."""
    y = np.array(labels)

    def nll(T):
        scaled = logits / T
        # Numerically stable softmax via scipy/numpy
        probs = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return log_loss(y, probs)

    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(result.x)


def ece(probs: np.ndarray, labels: list, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width bins)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct     = (predictions == np.array(labels)).astype(float)

    ece_val = 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        acc  = correct[mask].mean()
        conf = confidences[mask].mean()
        ece_val += mask.sum() * abs(acc - conf)
    return float(ece_val / len(labels))


def _all_candidate_dirs() -> list:
    dirs = []
    for d in sorted(config.MODELS_DIR.iterdir()):
        if not d.is_dir() or d.name.endswith("_stage1") or d.name == "tfidf":
            continue
        if any(d.name.startswith(p) for p in
               ["lvbert_hier", "lvbert_dapt", "lvbert_pseudo"]):
            continue
        cfg_path = d / "config.json"
        if not cfg_path.exists():
            ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            match = next((c for c in reversed(ckpts) if (c / "config.json").exists()), None)
            if match is None:
                continue
            d = match
            cfg_path = d / "config.json"
        try:
            c = json.loads(cfg_path.read_text(encoding="utf-8"))
            if (c.get("num_labels") or len(c.get("id2label", {}))) == 3:
                dirs.append(d)
        except Exception:
            continue
    return dirs


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    out_path = config.RESULTS_DIR / "temperature_scaling.json"
    if out_path.exists():
        log.info("temperature_scaling.json already exists — skipping.")
        return

    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    for df in [val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    val_texts   = val_df["text"].tolist()
    test_texts  = test_df["text"].tolist()

    model_dirs = _all_candidate_dirs()
    log.info(f"  {len(model_dirs)} candidate models found.")

    model_info   = {}   # name → {"T": float, "val_logits": np.ndarray, "test_logits": np.ndarray}
    uncal_val_probs  = []
    uncal_test_probs = []
    cal_val_probs    = []
    cal_test_probs   = []

    for md in model_dirs:
        rname = md.parent.name if md.name.startswith("checkpoint-") else md.name
        try:
            log.info(f"  Processing {rname} ...")
            val_logits  = get_logits(md, val_texts)
            test_logits = get_logits(md, test_texts)

            # Uncalibrated probs
            def softmax(x):
                e = np.exp(x - x.max(axis=1, keepdims=True))
                return e / e.sum(axis=1, keepdims=True)

            val_probs_uncal  = softmax(val_logits)
            test_probs_uncal = softmax(test_logits)
            uncal_val_probs.append(val_probs_uncal)
            uncal_test_probs.append(test_probs_uncal)

            # Fit temperature on val logits
            T = fit_temperature(val_logits, val_labels)
            log.info(f"    {rname}: T = {T:.4f}")

            val_probs_cal  = softmax(val_logits  / T)
            test_probs_cal = softmax(test_logits / T)
            cal_val_probs.append(val_probs_cal)
            cal_test_probs.append(test_probs_cal)

            model_info[rname] = {
                "temperature": round(T, 4),
                "val_ece_before":  round(ece(val_probs_uncal,  val_labels),  4),
                "val_ece_after":   round(ece(val_probs_cal,    val_labels),  4),
                "test_ece_before": round(ece(test_probs_uncal, test_labels), 4),
                "test_ece_after":  round(ece(test_probs_cal,   test_labels), 4),
            }

        except Exception as e:
            log.warning(f"  Skipping {rname}: {e}")

    if not cal_val_probs:
        log.error("No models processed.")
        return

    # ── Uncalibrated ensemble (baseline) ─────────────────────────────────────
    uncal_val_avg  = np.mean(uncal_val_probs,  axis=0)
    uncal_test_avg = np.mean(uncal_test_probs, axis=0)
    baseline_val_m  = compute_metrics_dict(val_labels,  np.argmax(uncal_val_avg,  axis=-1))
    baseline_test_m = compute_metrics_dict(test_labels, np.argmax(uncal_test_avg, axis=-1))
    baseline_val_ece  = ece(uncal_val_avg,  val_labels)
    baseline_test_ece = ece(uncal_test_avg, test_labels)

    log.info(f"\n  Uncalibrated ensemble: val macro-F1={baseline_val_m['macro_f1']:.4f} "
             f"test macro-F1={baseline_test_m['macro_f1']:.4f}")
    log.info(f"  Uncalibrated ensemble ECE: val={baseline_val_ece:.4f}  test={baseline_test_ece:.4f}")

    # ── Calibrated ensemble ───────────────────────────────────────────────────
    cal_val_avg  = np.mean(cal_val_probs,  axis=0)
    cal_test_avg = np.mean(cal_test_probs, axis=0)
    cal_val_m  = compute_metrics_dict(val_labels,  np.argmax(cal_val_avg,  axis=-1))
    cal_test_m = compute_metrics_dict(test_labels, np.argmax(cal_test_avg, axis=-1))
    cal_val_ece  = ece(cal_val_avg,  val_labels)
    cal_test_ece = ece(cal_test_avg, test_labels)

    log.info(f"  Calibrated ensemble:   val macro-F1={cal_val_m['macro_f1']:.4f} "
             f"test macro-F1={cal_test_m['macro_f1']:.4f}")
    log.info(f"  Calibrated ensemble ECE: val={cal_val_ece:.4f}  test={cal_test_ece:.4f}")
    log.info(f"  Δ macro-F1: {cal_test_m['macro_f1'] - baseline_test_m['macro_f1']:+.4f}")
    log.info(f"  Δ ECE (test): {cal_test_ece - baseline_test_ece:+.4f}")

    result = {
        "run_name":   "temperature_scaling",
        "model":      f"Temperature-scaled ensemble ({len(cal_val_probs)} models)",
        "train_data": "LV train (inference only — temperatures tuned on val)",
        "n_models":   len(cal_val_probs),
        "per_model":  model_info,
        "baseline_uncalibrated": {
            "val_macro_f1":  baseline_val_m["macro_f1"],
            "val_ece":       round(baseline_val_ece,  4),
            "test_macro_f1": baseline_test_m["macro_f1"],
            "test_ece":      round(baseline_test_ece, 4),
            "val":           baseline_val_m,
            "test":          baseline_test_m,
        },
        "calibrated": {
            "val_macro_f1":  cal_val_m["macro_f1"],
            "val_ece":       round(cal_val_ece,  4),
            "test_macro_f1": cal_test_m["macro_f1"],
            "test_ece":      round(cal_test_ece, 4),
            "val":           cal_val_m,
            "test":          cal_test_m,
        },
        "delta_macro_f1": round(cal_test_m["macro_f1"] - baseline_test_m["macro_f1"], 4),
        "delta_ece":      round(cal_test_ece - baseline_test_ece, 4),
        "best_val_macro_f1": cal_val_m["macro_f1"],
        "val":               cal_val_m,
        "test":              cal_test_m,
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
