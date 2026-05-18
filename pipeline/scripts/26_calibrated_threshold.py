"""
26_calibrated_threshold.py
Threshold tuning applied on top of the temperature-scaled ensemble.

Loads the per-model temperatures already fitted in 25_temperature_scaling.json,
reapplies them to get calibrated softmax probabilities, then grid-searches
decision thresholds τ_offensive and τ_hate on the val set — identical logic
to script 20 but starting from calibrated rather than raw probabilities.

Decision rule (same as 20):
  if   p_hate      >= τ_hate      → predict hate (2)
  elif p_offensive >= τ_offensive → predict offensive (1)
  else                            → predict neutral (0)

Grid: τ_hate, τ_offensive ∈ [0.10, 0.55], step 0.05.
Reports test results for the best val threshold pair.
"""
import itertools
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, TextDataset,
    compute_metrics_dict, save_results, append_run_log,
)

import torch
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
    """Return raw logits (n, 3)."""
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
            all_logits.append(model(**b_in).logits.cpu().numpy())
    return np.vstack(all_logits)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def threshold_predict(probs: np.ndarray, tau_off: float, tau_hate: float) -> np.ndarray:
    preds = np.zeros(len(probs), dtype=int)
    preds[probs[:, 1] >= tau_off]  = 1
    preds[probs[:, 2] >= tau_hate] = 2
    return preds


def load_temperatures() -> dict:
    """Load per-model temperatures from 25_temperature_scaling.json."""
    ts_path = config.RESULTS_DIR / "temperature_scaling.json"
    if not ts_path.exists():
        log.warning("temperature_scaling.json not found — using T=1.0 for all models.")
        return {}
    data = json.loads(ts_path.read_text(encoding="utf-8"))
    return {name: info["temperature"] for name, info in data.get("per_model", {}).items()}


def all_candidate_dirs() -> list:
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
    out_path = config.RESULTS_DIR / "calibrated_threshold.json"
    if out_path.exists():
        log.info("calibrated_threshold.json already exists — skipping.")
        return

    temperatures = load_temperatures()
    log.info(f"  Loaded temperatures for {len(temperatures)} models.")

    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    for df in [val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    val_texts   = val_df["text"].tolist()
    test_texts  = test_df["text"].tolist()

    model_dirs = all_candidate_dirs()
    log.info(f"  {len(model_dirs)} candidate models found.")

    # Collect calibrated softmax probs for every model
    val_cal_probs  = []
    test_cal_probs = []
    models_used    = []

    for md in model_dirs:
        rname = md.parent.name if md.name.startswith("checkpoint-") else md.name
        try:
            log.info(f"  Loading {rname} ...")
            val_logits  = get_logits(md, val_texts)
            test_logits = get_logits(md, test_texts)

            T = temperatures.get(rname, 1.0)
            if T != 1.0:
                log.info(f"    T={T:.4f}")

            val_cal_probs.append(softmax(val_logits   / T))
            test_cal_probs.append(softmax(test_logits / T))
            models_used.append(rname)
        except Exception as e:
            log.warning(f"  Skipping {rname}: {e}")

    if not val_cal_probs:
        log.error("No models loaded.")
        return

    log.info(f"  {len(models_used)} models loaded successfully.")

    # Average calibrated probabilities
    val_avg  = np.mean(val_cal_probs,  axis=0)   # (n_val, 3)
    test_avg = np.mean(test_cal_probs, axis=0)   # (n_test, 3)

    # Baseline: calibrated ensemble, argmax (= result from script 25)
    baseline_val_m  = compute_metrics_dict(val_labels,  np.argmax(val_avg,  axis=-1))
    baseline_test_m = compute_metrics_dict(test_labels, np.argmax(test_avg, axis=-1))
    log.info(f"  Calibrated ensemble (argmax): "
             f"val={baseline_val_m['macro_f1']:.4f}  test={baseline_test_m['macro_f1']:.4f}")

    # Grid search thresholds on val
    thresholds  = np.arange(0.10, 0.56, 0.05).tolist()
    best_val_f1 = -1
    best_tau_off, best_tau_hate = 0.5, 0.5
    grid_results = []

    for tau_off, tau_hate in itertools.product(thresholds, thresholds):
        val_preds = threshold_predict(val_avg, tau_off, tau_hate)
        val_m     = compute_metrics_dict(val_labels, val_preds)
        grid_results.append({
            "tau_offensive": round(tau_off,  2),
            "tau_hate":      round(tau_hate, 2),
            "val_macro_f1":  val_m["macro_f1"],
            "val_f1_hate":   val_m["f1_hate"],
        })
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1   = val_m["macro_f1"]
            best_tau_off  = tau_off
            best_tau_hate = tau_hate

    log.info(f"  Best thresholds: τ_offensive={best_tau_off:.2f}  τ_hate={best_tau_hate:.2f}  "
             f"(val macro-F1={best_val_f1:.4f})")

    # Evaluate on test
    test_preds = threshold_predict(test_avg, best_tau_off, best_tau_hate)
    best_val_m  = compute_metrics_dict(val_labels,  threshold_predict(val_avg, best_tau_off, best_tau_hate))
    best_test_m = compute_metrics_dict(test_labels, test_preds)

    log.info(f"  Calibrated + tuned thresholds: "
             f"test macro-F1={best_test_m['macro_f1']:.4f}  "
             f"F1-hate={best_test_m['f1_hate']:.4f}")
    log.info(f"  Δ vs calibrated argmax: {best_test_m['macro_f1'] - baseline_test_m['macro_f1']:+.4f}")

    grid_results.sort(key=lambda x: x["val_macro_f1"], reverse=True)

    result = {
        "run_name":    "calibrated_threshold",
        "model":       f"Temperature-scaled ensemble ({len(models_used)} models) + threshold tuning",
        "train_data":  "LV train (inference only)",
        "n_models":    len(models_used),
        "tau_offensive": round(best_tau_off,  2),
        "tau_hate":      round(best_tau_hate, 2),
        "calibrated_argmax_val_macro_f1":  baseline_val_m["macro_f1"],
        "calibrated_argmax_test_macro_f1": baseline_test_m["macro_f1"],
        "best_val_macro_f1": best_val_m["macro_f1"],
        "val":               best_val_m,
        "test":              best_test_m,
        "top_grid_results":  grid_results[:20],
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
