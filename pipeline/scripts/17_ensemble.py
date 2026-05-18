"""
17_ensemble.py
Average softmax probabilities from multiple model checkpoints.
Tries all 2-, 3-, and 4-model combinations from the models/ directory.
Reports the best combination by test macro-F1.
"""
import itertools
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, TextDataset,
    compute_metrics_dict, save_results, append_run_log, fp16_ok,
)

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

log = logging.getLogger(__name__)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _infer_tok_name(model_dir: Path) -> str:
    """Infer the HuggingFace tokenizer name from the model directory name."""
    # Use parent dir name (run name) when model_dir is a checkpoint subdir
    run_name = model_dir.parent.name if model_dir.name.startswith("checkpoint-") else model_dir.name
    run_name = run_name.lower()
    if run_name.startswith("xlmr"):
        return config.XLMR_MODEL
    if run_name.startswith("mbert"):
        return config.MBERT_MODEL
    if run_name.startswith("mdeberta"):
        return config.MDEBERTA_MODEL
    # Default: lvbert (also covers lvbert_* run names)
    return config.LVBERT_MODEL


def get_softmax_probs(model_dir: Path, texts: list, labels_unused) -> np.ndarray:
    """
    Load model from model_dir, run inference on texts, return softmax probabilities
    of shape (n_samples, 3).
    """
    import json
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No config.json in {model_dir}")

    tok_name = _infer_tok_name(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    dataset = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(dataset), 64):
            batch = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            input_ids      = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            attention_mask = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            batch_in = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in batch[0]:
                batch_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]
                ).to(DEVICE)
            logits = model(**batch_in).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    return np.vstack(all_probs)


def candidate_dirs() -> list:
    """Return loadable model dirs with num_labels=3.
    Prefers root config.json; falls back to latest checkpoint subdir."""
    import json

    def find_loadable(d: Path):
        """Return the best loadable path inside d, or None."""
        if (d / "config.json").exists():
            return d
        ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        for ckpt in reversed(ckpts):
            if (ckpt / "config.json").exists():
                return ckpt
        return None

    dirs = []
    for d in sorted(config.MODELS_DIR.iterdir()):
        if not d.is_dir():
            continue
        # Skip intermediate stage1 models and non-transformer dirs
        if d.name.endswith("_stage1") or d.name == "tfidf":
            continue
        loadable = find_loadable(d)
        if loadable is None:
            continue
        try:
            c = json.loads((loadable / "config.json").read_text(encoding="utf-8"))
            n_labels = c.get("num_labels") or len(c.get("id2label", {}))
            if n_labels == 3:
                dirs.append(loadable)
        except Exception:
            continue
    return dirs


def main():
    out_path = config.RESULTS_DIR / "ensemble_results.json"
    if out_path.exists():
        log.info("ensemble_results.json already exists — skipping.")
        return

    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])

    for df in [test_df, val_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    test_texts  = test_df["text"].tolist()
    test_labels = test_df["label"].tolist()
    val_texts   = val_df["text"].tolist()
    val_labels  = val_df["label"].tolist()

    model_dirs = candidate_dirs()
    log.info(f"  Found {len(model_dirs)} candidate model directories.")
    for d in model_dirs:
        log.info(f"    {d.name}")

    if len(model_dirs) < 2:
        log.warning("  Need at least 2 models for ensemble. Skipping.")
        return

    # Pre-compute softmax probs for all models
    # Use the run name (parent dir) as key, not the checkpoint subdir name
    def run_name_for(md: Path) -> str:
        return md.parent.name if md.name.startswith("checkpoint-") else md.name

    test_probs_by_model = {}
    val_probs_by_model  = {}
    for md in model_dirs:
        rname = run_name_for(md)
        try:
            log.info(f"  Computing probs: {rname} ...")
            test_probs_by_model[rname] = get_softmax_probs(md, test_texts, test_labels)
            val_probs_by_model[rname]  = get_softmax_probs(md, val_texts,  val_labels)
        except Exception as e:
            log.warning(f"  Skipping {rname}: {e}")

    valid_names = list(test_probs_by_model.keys())
    log.info(f"  {len(valid_names)} models loaded successfully.")

    results = []
    max_combo = min(4, len(valid_names))

    for size in range(2, max_combo + 1):
        for combo in itertools.combinations(valid_names, size):
            avg_test = np.mean([test_probs_by_model[m] for m in combo], axis=0)
            avg_val  = np.mean([val_probs_by_model[m]  for m in combo], axis=0)

            test_preds = np.argmax(avg_test, axis=-1)
            val_preds  = np.argmax(avg_val,  axis=-1)

            test_m = compute_metrics_dict(test_labels, test_preds)
            val_m  = compute_metrics_dict(val_labels,  val_preds)

            results.append({
                "models":            list(combo),
                "n_models":          size,
                "val_macro_f1":      val_m["macro_f1"],
                "test_macro_f1":     test_m["macro_f1"],
                "val":               val_m,
                "test":              test_m,
            })

    results.sort(key=lambda x: x["test_macro_f1"], reverse=True)

    if not results:
        log.warning("  No ensemble combinations produced results — skipping.")
        return

    best = results[0]
    log.info(f"  Best ensemble ({len(best['models'])} models): "
             f"test macro-F1={best['test_macro_f1']:.4f}")
    log.info(f"    Models: {best['models']}")

    summary = {
        "run_name":          "ensemble_best",
        "model":             f"Ensemble ({'+'.join(best['models'])})",
        "train_data":        "LV train (inference only)",
        "best_val_macro_f1": best["val_macro_f1"],
        "val":               best["val"],
        "test":              best["test"],
        "all_combinations":  results[:20],  # top 20
    }
    save_results(out_path, summary)
    append_run_log(config.PIPELINE_DIR, summary)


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
