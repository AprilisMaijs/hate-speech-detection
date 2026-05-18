"""
24_pseudo_labeling.py
Self-training / pseudo-labeling with the best ensemble.

Process:
  1. Run the ensemble on all 47,555 unlabeled Delfi rows.
  2. Select high-confidence pseudo-labels:
       - All models in the ensemble agree on the same class.
       - Ensemble average max(softmax) >= CONFIDENCE_THRESHOLD.
  3. Combine pseudo-labeled examples with the original 700 training examples.
  4. Retrain LVBERT from scratch on the expanded dataset (same hyperparams as
     lvbert_default) and evaluate on the held-out test set.

Evaluated at two confidence thresholds:
  - 0.90 (higher precision pseudo-labels, fewer examples)
  - 0.85 (more examples, potentially noisier)

The DAPT checkpoint (from script 23) is used as the base model if available,
otherwise falls back to the original LVBERT.
"""
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, get_class_weights,
    TextDataset, run_transformer_config,
    save_results, append_run_log, fp16_ok,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

log = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIDENCE_THRESHOLDS = [0.90, 0.85]


# ── Inference helpers ─────────────────────────────────────────────────────────

def _infer_tok_name(model_dir: Path) -> str:
    run_name = model_dir.parent.name if model_dir.name.startswith("checkpoint-") else model_dir.name
    run_name = run_name.lower()
    if run_name.startswith("xlmr"):    return config.XLMR_MODEL
    if run_name.startswith("mbert"):   return config.MBERT_MODEL
    if run_name.startswith("mdeberta"): return config.MDEBERTA_MODEL
    return config.LVBERT_MODEL


def batch_softmax_probs(model_dir: Path, texts: list, batch_size: int = 64) -> np.ndarray:
    """Returns (n, 3) softmax probabilities for all texts. Streams in batches."""
    tok_name  = _infer_tok_name(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    dataset   = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)
    all_probs = []
    n = len(dataset)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end   = min(start + batch_size, n)
            batch = [dataset[j] for j in range(start, end)]
            input_ids = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            attn_mask = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            b_in      = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in batch[0]:
                b_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]).to(DEVICE)
            probs = torch.softmax(model(**b_in).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            if (start // batch_size) % 50 == 0:
                log.info(f"    ... {end}/{n} processed")
    return np.vstack(all_probs)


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
    all_done = all(
        (config.RESULTS_DIR / f"pseudo_labeling_t{str(t).replace('.', '')}.json").exists()
        for t in CONFIDENCE_THRESHOLDS
    )
    if all_done:
        log.info("All pseudo-labeling results exist — skipping.")
        return

    # ── Load unlabeled data ────────────────────────────────────────────────────
    source_df    = load_csv(config.SOURCE_CSV)
    unlabeled_df = source_df[source_df["label"].isna()].copy().reset_index(drop=True)
    log.info(f"  Unlabeled rows: {len(unlabeled_df)}")

    unlabeled_texts = unlabeled_df["text"].astype(str).apply(preprocess_text).tolist()

    # ── Collect ensemble probs over unlabeled data ─────────────────────────────
    model_dirs = _all_candidate_dirs()
    log.info(f"  Ensemble: {len(model_dirs)} models → {[d.name for d in model_dirs]}")

    all_model_probs = []   # list of (n_unlabeled, 3) arrays
    for md in model_dirs:
        rname = md.parent.name if md.name.startswith("checkpoint-") else md.name
        log.info(f"  Running inference: {rname} on {len(unlabeled_texts)} examples ...")
        try:
            probs = batch_softmax_probs(md, unlabeled_texts)
            all_model_probs.append(probs)
            log.info(f"    Done: {rname}")
        except Exception as e:
            log.warning(f"    Skipping {rname}: {e}")

    if not all_model_probs:
        log.error("No models could run inference.")
        return

    ensemble_avg = np.mean(all_model_probs, axis=0)   # (n_unlabeled, 3)
    ensemble_cls = np.argmax(ensemble_avg, axis=-1)    # (n_unlabeled,)
    ensemble_conf = np.max(ensemble_avg, axis=-1)      # (n_unlabeled,)

    # Agreement: all models predict the same class
    individual_preds = [np.argmax(p, axis=-1) for p in all_model_probs]
    all_agree = np.all(
        np.stack(individual_preds, axis=0) == ensemble_cls[None, :],
        axis=0
    )  # (n_unlabeled,)

    log.info(f"  Unlabeled examples where all models agree: {all_agree.sum()} / {len(unlabeled_texts)}")

    # ── Load original labeled training data ────────────────────────────────────
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    # Choose base model: prefer DAPT checkpoint if available
    dapt_dir = config.MODELS_DIR / "lvbert_dapt_pretrained"
    if (dapt_dir / "config.json").exists():
        base_model = str(dapt_dir)
        log.info(f"  Using DAPT checkpoint as base: {dapt_dir}")
    else:
        base_model = config.LVBERT_MODEL
        log.info(f"  Using original LVBERT as base.")

    # ── For each confidence threshold ──────────────────────────────────────────
    for threshold in CONFIDENCE_THRESHOLDS:
        tag      = str(threshold).replace(".", "")
        out_path = config.RESULTS_DIR / f"pseudo_labeling_t{tag}.json"
        if out_path.exists():
            log.info(f"  Threshold {threshold}: already done — skipping.")
            continue

        # Select pseudo-labeled examples
        mask = all_agree & (ensemble_conf >= threshold)
        n_pseudo = mask.sum()
        log.info(f"\n  Threshold {threshold}: {n_pseudo} pseudo-labeled examples selected")
        if n_pseudo == 0:
            log.warning(f"  No examples pass threshold {threshold} — skipping.")
            continue

        pseudo_texts  = [unlabeled_texts[i] for i in range(len(unlabeled_texts)) if mask[i]]
        pseudo_labels = [int(ensemble_cls[i]) for i in range(len(unlabeled_texts)) if mask[i]]
        pseudo_confs  = [float(ensemble_conf[i]) for i in range(len(unlabeled_texts)) if mask[i]]

        from collections import Counter
        label_counts = Counter(pseudo_labels)
        log.info(f"  Pseudo-label distribution: {dict(sorted(label_counts.items()))}")
        log.info(f"  Mean confidence: {np.mean(pseudo_confs):.3f}")

        # Combine with original training data
        orig_texts  = train_df["text"].tolist()
        orig_labels = train_df["label"].tolist()
        combined_texts  = orig_texts  + pseudo_texts
        combined_labels = orig_labels + pseudo_labels

        log.info(f"  Combined training set: {len(orig_texts)} original + {n_pseudo} pseudo = {len(combined_texts)} total")

        # Build datasets
        tokenizer    = AutoTokenizer.from_pretrained(config.LVBERT_MODEL)
        class_weights = get_class_weights(combined_labels)
        steps_per_epoch = max(1, len(combined_texts) // config.TRAIN_BATCH_SIZE)
        eval_steps      = max(1, steps_per_epoch // 2)

        train_ds = TextDataset(combined_texts,            combined_labels, tokenizer, config.MAX_SEQ_LEN)
        val_ds   = TextDataset(val_df["text"].tolist(),   val_df["label"].tolist(),   tokenizer, config.MAX_SEQ_LEN)
        test_ds  = TextDataset(test_df["text"].tolist(),  test_df["label"].tolist(),  tokenizer, config.MAX_SEQ_LEN)

        run_name = f"lvbert_pseudo_t{tag}"
        result = run_transformer_config(
            model_name=base_model,
            run_name=run_name,
            train_data=f"LV train ({len(orig_texts)}) + pseudo ({n_pseudo}, threshold={threshold})",
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            val_labels=val_df["label"].tolist(),
            test_labels=test_df["label"].tolist(),
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=2e-5,
            epochs=5,
            warmup_ratio=0.10,
            patience=3,
            eval_steps=eval_steps,
            use_fp16=fp16_ok(),
            extra_hyperparams={
                "confidence_threshold": threshold,
                "n_pseudo":             int(n_pseudo),
                "pseudo_label_dist":    {str(k): v for k, v in label_counts.items()},
                "base_model":           base_model,
                "require_all_agree":    True,
            },
        )

        log.info(f"  Threshold {threshold}: val={result['best_val_macro_f1']:.4f} "
                 f"test={result['test']['macro_f1']:.4f} "
                 f"F1-hate={result['test']['f1_hate']:.4f}")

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
