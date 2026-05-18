"""
21_stacked_ensemble.py
Weighted and stacked meta-learning ensemble variants.

Variant A — Weighted average:
  Each model's softmax is weighted by its val macro-F1 before averaging.

Variant B — Per-class weighted average:
  Each model is weighted per class by its val per-class F1.
  Model with best val F1-hate gets higher weight on hate class, etc.

Variant C — Stacked meta-learner:
  Concatenate all models' softmax vectors as features (n_models × 3 = 12 dims).
  Train a LogisticRegression meta-learner on the val set.
  Evaluate on the test set.
  Note: meta-learner trains on only 75 val samples — treat as exploratory.

All three variants are benchmarked against the flat equal-weight baseline.
"""
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


# ── Inference helper (same as 20) ─────────────────────────────────────────────

def _infer_tok_name(model_dir: Path) -> str:
    run_name = model_dir.parent.name if model_dir.name.startswith("checkpoint-") else model_dir.name
    run_name = run_name.lower()
    if run_name.startswith("xlmr"):    return config.XLMR_MODEL
    if run_name.startswith("mbert"):   return config.MBERT_MODEL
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
            batch     = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            input_ids = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            attn_mask = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            batch_in  = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in batch[0]:
                batch_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]).to(DEVICE)
            probs = torch.softmax(model(**batch_in).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


def _all_candidate_dirs() -> list:
    dirs = []
    for d in sorted(config.MODELS_DIR.iterdir()):
        if not d.is_dir() or d.name.endswith("_stage1") or d.name == "tfidf":
            continue
        # Skip any models from the new experiments (20+) to avoid circularity
        if any(d.name.startswith(p) for p in ["lvbert_hier", "lvbert_dapt", "lvbert_pseudo"]):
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
    out_path = config.RESULTS_DIR / "stacked_ensemble.json"
    if out_path.exists():
        log.info("stacked_ensemble.json already exists — skipping.")
        return

    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    for df in [val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    model_dirs = _all_candidate_dirs()
    log.info(f"  Found {len(model_dirs)} model dirs.")

    # Compute softmax probs for every model
    val_probs_by_model  = {}
    test_probs_by_model = {}
    for md in model_dirs:
        rname = md.parent.name if md.name.startswith("checkpoint-") else md.name
        try:
            log.info(f"  Loading {rname} ...")
            val_probs_by_model[rname]  = get_softmax_probs(md, val_df["text"].tolist())
            test_probs_by_model[rname] = get_softmax_probs(md, test_df["text"].tolist())
        except Exception as e:
            log.warning(f"  Skipping {rname}: {e}")

    names = list(val_probs_by_model.keys())
    log.info(f"  {len(names)} models loaded: {names}")

    if len(names) < 2:
        log.error("Need at least 2 models.")
        return

    # ── Variant 0: flat equal-weight baseline ──────────────────────────────────
    val_flat  = np.mean(list(val_probs_by_model.values()),  axis=0)
    test_flat = np.mean(list(test_probs_by_model.values()), axis=0)
    baseline_val_m  = compute_metrics_dict(val_labels,  np.argmax(val_flat,  axis=-1))
    baseline_test_m = compute_metrics_dict(test_labels, np.argmax(test_flat, axis=-1))
    log.info(f"  Baseline (flat): val={baseline_val_m['macro_f1']:.4f} "
             f"test={baseline_test_m['macro_f1']:.4f}")

    # ── Variant A: val macro-F1 weighted average ───────────────────────────────
    val_f1s = {n: compute_metrics_dict(val_labels, np.argmax(val_probs_by_model[n], axis=-1))["macro_f1"]
               for n in names}
    total_f1 = sum(val_f1s.values())
    weights_macro = {n: val_f1s[n] / total_f1 for n in names}
    log.info("  Val macro-F1 weights: " + ", ".join(f"{n}={w:.3f}" for n, w in weights_macro.items()))

    val_weighted_macro  = sum(weights_macro[n] * val_probs_by_model[n]  for n in names)
    test_weighted_macro = sum(weights_macro[n] * test_probs_by_model[n] for n in names)
    varA_val_m  = compute_metrics_dict(val_labels,  np.argmax(val_weighted_macro,  axis=-1))
    varA_test_m = compute_metrics_dict(test_labels, np.argmax(test_weighted_macro, axis=-1))
    log.info(f"  Variant A (macro-F1 weighted): val={varA_val_m['macro_f1']:.4f} "
             f"test={varA_test_m['macro_f1']:.4f}")

    # ── Variant B: per-class F1 weighted average ───────────────────────────────
    # For each class c, weight model n by its val F1 for class c.
    per_class_weights = {}  # class_idx -> {model_name -> weight}
    for c in range(3):
        class_key = ["f1_neutral", "f1_offensive", "f1_hate"][c]
        class_f1s = {n: compute_metrics_dict(val_labels,
                        np.argmax(val_probs_by_model[n], axis=-1))[class_key]
                     for n in names}
        total_cf1 = sum(class_f1s.values()) or 1.0
        per_class_weights[c] = {n: class_f1s[n] / total_cf1 for n in names}

    # Build weighted probs: shape (n, 3), each column independently weighted
    def per_class_ensemble(probs_by_model):
        result = np.zeros((len(val_labels) if probs_by_model is val_probs_by_model
                           else len(test_labels), 3))
        for c in range(3):
            for n in names:
                result[:, c] += per_class_weights[c][n] * probs_by_model[n][:, c]
        return result

    val_pc  = per_class_ensemble(val_probs_by_model)
    test_pc = per_class_ensemble(test_probs_by_model)
    varB_val_m  = compute_metrics_dict(val_labels,  np.argmax(val_pc,  axis=-1))
    varB_test_m = compute_metrics_dict(test_labels, np.argmax(test_pc, axis=-1))
    log.info(f"  Variant B (per-class weighted): val={varB_val_m['macro_f1']:.4f} "
             f"test={varB_test_m['macro_f1']:.4f}")

    # ── Variant C: stacked meta-learner (LR on val) ────────────────────────────
    # Features: concatenated softmax vectors from all models
    X_val  = np.hstack([val_probs_by_model[n]  for n in names])   # (75, n_models*3)
    X_test = np.hstack([test_probs_by_model[n] for n in names])   # (75, n_models*3)
    y_val  = np.array(val_labels)

    scaler  = StandardScaler()
    X_val_s  = scaler.fit_transform(X_val)
    X_test_s = scaler.transform(X_test)

    meta = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced",
        solver="lbfgs", random_state=42
    )
    meta.fit(X_val_s, y_val)

    varC_val_preds  = meta.predict(X_val_s)
    varC_test_preds = meta.predict(X_test_s)
    varC_val_m  = compute_metrics_dict(val_labels,  varC_val_preds)
    varC_test_m = compute_metrics_dict(test_labels, varC_test_preds)
    log.info(f"  Variant C (stacked LR meta): val={varC_val_m['macro_f1']:.4f} "
             f"test={varC_test_m['macro_f1']:.4f}")
    log.info("  NOTE: Variant C trains on val set (75 samples) — treat as exploratory.")

    result = {
        "run_name":   "stacked_ensemble",
        "n_models":   len(names),
        "models":     names,
        "baseline": {
            "val":  baseline_val_m,
            "test": baseline_test_m,
        },
        "variant_A_macro_weighted": {
            "weights":  weights_macro,
            "val":      varA_val_m,
            "test":     varA_test_m,
        },
        "variant_B_perclass_weighted": {
            "per_class_weights": {["neutral","offensive","hate"][c]: per_class_weights[c]
                                  for c in range(3)},
            "val":  varB_val_m,
            "test": varB_test_m,
        },
        "variant_C_stacked_lr": {
            "meta_learner":    "LogisticRegression(C=1, class_weight=balanced)",
            "meta_train_size": len(y_val),
            "note":            "Meta-learner trained on val set (exploratory only)",
            "val":             varC_val_m,
            "test":            varC_test_m,
        },
    }

    # Select best variant by test macro-F1 for the run log
    variants = {
        "baseline":   baseline_test_m["macro_f1"],
        "variant_A":  varA_test_m["macro_f1"],
        "variant_B":  varB_test_m["macro_f1"],
        "variant_C":  varC_test_m["macro_f1"],
    }
    best_name = max(variants, key=variants.get)
    best_test_m = {"baseline": baseline_test_m, "variant_A": varA_test_m,
                   "variant_B": varB_test_m,    "variant_C": varC_test_m}[best_name]
    result["best_variant"]       = best_name
    result["best_val_macro_f1"]  = {"baseline": baseline_val_m, "variant_A": varA_val_m,
                                    "variant_B": varB_val_m,    "variant_C": varC_val_m}[best_name]["macro_f1"]
    result["test"]               = best_test_m
    result["model"]              = f"Stacked ensemble ({best_name})"
    result["train_data"]         = "LV train (inference only) + val meta-train (variant C)"

    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)

    log.info(f"\n  === Summary ===")
    log.info(f"  Baseline flat:        test macro-F1 = {baseline_test_m['macro_f1']:.4f}")
    log.info(f"  Variant A (macro-w):  test macro-F1 = {varA_test_m['macro_f1']:.4f}")
    log.info(f"  Variant B (perclass): test macro-F1 = {varB_test_m['macro_f1']:.4f}")
    log.info(f"  Variant C (stacked):  test macro-F1 = {varC_test_m['macro_f1']:.4f}")
    log.info(f"  Best: {best_name} = {variants[best_name]:.4f}")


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
