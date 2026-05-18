"""
20_threshold_tuning.py
Per-class decision threshold optimisation on the best ensemble.

Instead of argmax(softmax), tune thresholds τ_1 (offensive) and τ_2 (hate)
on the validation set to maximise macro-F1, then evaluate on test.

Decision rule:
  if   p_hate      >= τ_hate      → predict hate (2)
  elif p_offensive >= τ_offensive → predict offensive (1)
  else                            → predict neutral (0)

Grid search over τ_hate ∈ [0.10, 0.55] and τ_offensive ∈ [0.10, 0.55],
step 0.05.  Best thresholds are selected by val macro-F1.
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


# ── Helpers ──────────────────────────────────────────────────────────────────

def _infer_tok_name(model_dir: Path) -> str:
    run_name = model_dir.parent.name if model_dir.name.startswith("checkpoint-") else model_dir.name
    run_name = run_name.lower()
    if run_name.startswith("xlmr"):   return config.XLMR_MODEL
    if run_name.startswith("mbert"):  return config.MBERT_MODEL
    if run_name.startswith("mdeberta"): return config.MDEBERTA_MODEL
    return config.LVBERT_MODEL


def get_softmax_probs(model_dir: Path, texts: list) -> np.ndarray:
    tok_name  = _infer_tok_name(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    dataset = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(dataset), 64):
            batch       = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            input_ids   = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            attn_mask   = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            batch_in    = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in batch[0]:
                batch_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]).to(DEVICE)
            probs = torch.softmax(model(**batch_in).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


def threshold_predict(probs: np.ndarray, tau_offensive: float, tau_hate: float) -> np.ndarray:
    """Apply cascaded threshold rule.  probs shape: (n, 3)."""
    preds = np.zeros(len(probs), dtype=int)          # default neutral
    preds[probs[:, 1] >= tau_offensive] = 1           # offensive
    preds[probs[:, 2] >= tau_hate]      = 2           # hate (overrides offensive)
    return preds


def load_best_ensemble_models() -> list:
    """Return list of model dir Paths from the best ensemble, or all available."""
    ensemble_json = config.RESULTS_DIR / "ensemble_results.json"
    if ensemble_json.exists():
        data = json.loads(ensemble_json.read_text(encoding="utf-8"))
        model_names = data.get("all_combinations", [{}])[0].get("models") or \
                      data.get("model", "").replace("Ensemble (", "").replace(")", "").split("+")
        # Try to resolve names to actual paths
        dirs = []
        for name in model_names:
            name = name.strip()
            d = config.MODELS_DIR / name
            if d.exists():
                dirs.append(d)
        if dirs:
            log.info(f"  Using best ensemble models from ensemble_results.json: {[d.name for d in dirs]}")
            return dirs
    # Fall back: use all available models
    log.info("  ensemble_results.json not found or unresolvable — loading all available models.")
    return _all_candidate_dirs()


def _all_candidate_dirs() -> list:
    dirs = []
    for d in sorted(config.MODELS_DIR.iterdir()):
        if not d.is_dir() or d.name.endswith("_stage1") or d.name == "tfidf":
            continue
        cfg_path = d / "config.json"
        if not cfg_path.exists():
            ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            cfg_path = next((c / "config.json" for c in reversed(ckpts) if (c / "config.json").exists()), None)
            if cfg_path is None:
                continue
            d = cfg_path.parent
        try:
            c = json.loads(cfg_path.read_text(encoding="utf-8"))
            if (c.get("num_labels") or len(c.get("id2label", {}))) == 3:
                dirs.append(d)
        except Exception:
            continue
    return dirs


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    out_path = config.RESULTS_DIR / "threshold_tuning.json"
    if out_path.exists():
        log.info("threshold_tuning.json already exists — skipping.")
        return

    # Load data
    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    for df in [val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    # Get ensemble average softmax probabilities
    model_dirs = load_best_ensemble_models()
    if not model_dirs:
        log.error("No models found. Run 17_ensemble.py first.")
        return

    log.info(f"  Computing softmax probs from {len(model_dirs)} models ...")
    val_probs_list  = []
    test_probs_list = []
    for md in model_dirs:
        try:
            val_probs_list.append(get_softmax_probs(md, val_df["text"].tolist()))
            test_probs_list.append(get_softmax_probs(md, test_df["text"].tolist()))
            log.info(f"    Loaded: {md.name}")
        except Exception as e:
            log.warning(f"    Skipping {md.name}: {e}")

    if not val_probs_list:
        log.error("Could not load any models.")
        return

    val_avg  = np.mean(val_probs_list, axis=0)   # (n_val, 3)
    test_avg = np.mean(test_probs_list, axis=0)  # (n_test, 3)

    # Baseline: argmax (no threshold tuning)
    baseline_val_preds  = np.argmax(val_avg,  axis=-1)
    baseline_test_preds = np.argmax(test_avg, axis=-1)
    baseline_val_m  = compute_metrics_dict(val_labels,  baseline_val_preds)
    baseline_test_m = compute_metrics_dict(test_labels, baseline_test_preds)
    log.info(f"  Baseline (argmax): val macro-F1={baseline_val_m['macro_f1']:.4f} "
             f"test macro-F1={baseline_test_m['macro_f1']:.4f}")

    # Grid search
    thresholds = np.arange(0.10, 0.56, 0.05).tolist()
    best_val_f1 = -1
    best_tau_off, best_tau_hate = 0.5, 0.5
    grid_results = []

    for tau_off, tau_hate in itertools.product(thresholds, thresholds):
        val_preds = threshold_predict(val_avg, tau_off, tau_hate)
        val_m     = compute_metrics_dict(val_labels, val_preds)
        grid_results.append({
            "tau_offensive": round(tau_off, 2),
            "tau_hate":      round(tau_hate, 2),
            "val_macro_f1":  val_m["macro_f1"],
            "val_f1_hate":   val_m["f1_hate"],
        })
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1    = val_m["macro_f1"]
            best_tau_off   = tau_off
            best_tau_hate  = tau_hate

    log.info(f"  Best thresholds: τ_offensive={best_tau_off:.2f}  τ_hate={best_tau_hate:.2f} "
             f"(val macro-F1={best_val_f1:.4f})")

    # Evaluate best thresholds on test
    best_val_preds  = threshold_predict(val_avg,  best_tau_off, best_tau_hate)
    best_test_preds = threshold_predict(test_avg, best_tau_off, best_tau_hate)
    best_val_m  = compute_metrics_dict(val_labels,  best_val_preds)
    best_test_m = compute_metrics_dict(test_labels, best_test_preds)

    log.info(f"  Tuned thresholds: test macro-F1={best_test_m['macro_f1']:.4f} "
             f"F1-hate={best_test_m['f1_hate']:.4f}")

    # Sort grid results by val macro-F1 for inspection
    grid_results.sort(key=lambda x: x["val_macro_f1"], reverse=True)

    result = {
        "run_name":               "threshold_tuning",
        "model":                  f"Ensemble ({len(model_dirs)} models) + threshold tuning",
        "train_data":             "LV train (inference only)",
        "tau_offensive":          round(best_tau_off, 2),
        "tau_hate":               round(best_tau_hate, 2),
        "baseline_val_macro_f1":  baseline_val_m["macro_f1"],
        "baseline_test_macro_f1": baseline_test_m["macro_f1"],
        "best_val_macro_f1":      best_val_m["macro_f1"],
        "val":                    best_val_m,
        "test":                   best_test_m,
        "top_grid_results":       grid_results[:20],
    }

    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  Δ vs baseline: test macro-F1 "
             f"{best_test_m['macro_f1'] - baseline_test_m['macro_f1']:+.4f}")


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
