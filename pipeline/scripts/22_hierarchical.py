"""
22_hierarchical.py
Two-stage hierarchical classification with LVBERT.

Stage A — binary: neutral (0) vs. harmful (1)
  Trained on all 700 training examples.
  Labels remapped: 0 → 0 (neutral), 1 or 2 → 1 (harmful).

Stage B — binary: offensive (0) vs. hate_speech (1)
  Trained only on the 140 harmful examples (offensive + hate) from the training set.
  Labels remapped: 1 → 0 (offensive), 2 → 1 (hate_speech).

Inference:
  1. Run Stage A on every example.
  2. If Stage A predicts neutral → final label = 0.
  3. If Stage A predicts harmful → run Stage B → final label = 1 or 2.

This decomposes the 3-class problem into two easier binary problems.
Stage B training has a less severe class imbalance (50/90 ≈ 36% hate vs 14% in joint).

Also evaluates a "oracle upper bound": what would accuracy be if Stage A were perfect?
"""
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    EarlyStoppingCallback,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text,
    TextDataset, WeightedTrainer, make_training_args,
    compute_metrics_dict, save_results, append_run_log,
    fp16_ok, hf_compute_metrics,
)


def get_binary_class_weights(labels: list) -> list:
    """Return balanced class weights for exactly 2 classes (0 and 1)."""
    arr = np.array(labels)
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=arr)
    return weights.tolist()

log = logging.getLogger(__name__)


# ── Training helper for 2-class models ───────────────────────────────────────

def train_binary_model(
    run_name: str,
    train_texts, train_labels,
    val_texts,   val_labels,
    lr: float = 2e-5,
    epochs: int = 5,
    patience: int = 3,
) -> Path:
    """Fine-tune LVBERT for binary classification. Returns model_dir path."""
    model_dir = config.MODELS_DIR / run_name
    # idempotency
    if (model_dir / "config.json").exists():
        log.info(f"  {run_name}: checkpoint exists — reusing.")
        return model_dir

    tokenizer = AutoTokenizer.from_pretrained(config.LVBERT_MODEL)
    use_fp16  = fp16_ok()

    class_weights = get_binary_class_weights(train_labels)
    log.info(f"  {run_name}: class_weights={class_weights}")

    steps_per_epoch = max(1, len(train_texts) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    train_ds = TextDataset(train_texts, train_labels, tokenizer, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_texts,   val_labels,   tokenizer, config.MAX_SEQ_LEN)

    model = AutoModelForSequenceClassification.from_pretrained(
        config.LVBERT_MODEL, num_labels=2, ignore_mismatched_sizes=True
    )
    args = make_training_args(model_dir, lr, epochs, 0.10, eval_steps, use_fp16)
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    return model_dir


def predict_binary(model_dir: Path, texts: list) -> tuple:
    """Return (predictions, softmax_probs) for a 2-class model."""
    tokenizer = AutoTokenizer.from_pretrained(config.LVBERT_MODEL)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=2, ignore_mismatched_sizes=True
    ).to("cuda" if torch.cuda.is_available() else "cpu").eval()

    device  = next(model.parameters()).device
    dataset = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(dataset), 64):
            batch     = [dataset[j] for j in range(i, min(i + 64, len(dataset)))]
            input_ids = torch.stack([b["input_ids"]      for b in batch]).to(device)
            attn_mask = torch.stack([b["attention_mask"] for b in batch]).to(device)
            batch_in  = {"input_ids": input_ids, "attention_mask": attn_mask}
            if "token_type_ids" in batch[0]:
                batch_in["token_type_ids"] = torch.stack(
                    [b["token_type_ids"] for b in batch]).to(device)
            probs = torch.softmax(model(**batch_in).logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    probs_arr = np.vstack(all_probs)
    preds     = np.argmax(probs_arr, axis=-1)
    return preds, probs_arr


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    out_path = config.RESULTS_DIR / "hierarchical.json"
    if out_path.exists():
        log.info("hierarchical.json already exists — skipping.")
        return

    # Load data
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    # ── Stage A labels: 0=neutral, 1=harmful (offensive or hate) ──────────────
    train_A = train_df["label"].apply(lambda l: 0 if l == 0 else 1).tolist()
    val_A   = val_df["label"].apply(lambda l: 0 if l == 0 else 1).tolist()
    test_A  = test_df["label"].apply(lambda l: 0 if l == 0 else 1).tolist()

    log.info(f"  Stage A train: {train_A.count(0)} neutral, {train_A.count(1)} harmful")

    # ── Stage B labels: harmful examples only; 0=offensive, 1=hate ────────────
    harm_train = train_df[train_df["label"].isin([1, 2])].copy()
    harm_val   = val_df[val_df["label"].isin([1, 2])].copy()

    train_B_texts  = harm_train["text"].tolist()
    train_B_labels = [0 if l == 1 else 1 for l in harm_train["label"].tolist()]
    val_B_texts    = harm_val["text"].tolist()
    val_B_labels   = [0 if l == 1 else 1 for l in harm_val["label"].tolist()]

    log.info(f"  Stage B train: {train_B_labels.count(0)} offensive, {train_B_labels.count(1)} hate")
    log.info(f"  Stage B val:   {val_B_labels.count(0)} offensive, {val_B_labels.count(1)} hate")

    # ── Train Stage A ──────────────────────────────────────────────────────────
    log.info("\n  === Training Stage A (neutral vs. harmful) ===")
    model_dir_A = train_binary_model(
        "lvbert_hier_stage_a",
        train_df["text"].tolist(), train_A,
        val_df["text"].tolist(),   val_A,
    )

    # ── Train Stage B ──────────────────────────────────────────────────────────
    log.info("\n  === Training Stage B (offensive vs. hate) ===")
    model_dir_B = train_binary_model(
        "lvbert_hier_stage_b",
        train_B_texts, train_B_labels,
        val_B_texts,   val_B_labels,
    )

    # ── Inference on val and test ──────────────────────────────────────────────
    for split_name, df, true_labels_3class, true_A in [
        ("val",  val_df,  val_df["label"].tolist(),  val_A),
        ("test", test_df, test_df["label"].tolist(), test_A),
    ]:
        texts = df["text"].tolist()

        # Stage A
        preds_A, probs_A = predict_binary(model_dir_A, texts)
        stageA_m = compute_metrics_dict(true_A, preds_A.tolist())
        log.info(f"  Stage A {split_name}: binary F1-macro={stageA_m['macro_f1']:.4f} "
                 f"accuracy={stageA_m['accuracy']:.4f}")

        # Stage B on ALL examples (then we'll gate by Stage A)
        preds_B, probs_B = predict_binary(model_dir_B, texts)

        # Combine: if Stage A says neutral → 0, else Stage B → 1 or 2
        final_preds = []
        for i in range(len(texts)):
            if preds_A[i] == 0:
                final_preds.append(0)               # neutral
            else:
                final_preds.append(1 + preds_B[i])  # 0→1 (offensive), 1→2 (hate)

        final_m = compute_metrics_dict(true_labels_3class, final_preds)
        log.info(f"  Hierarchical {split_name}: macro-F1={final_m['macro_f1']:.4f} "
                 f"F1-neutral={final_m['f1_neutral']:.4f} "
                 f"F1-offensive={final_m['f1_offensive']:.4f} "
                 f"F1-hate={final_m['f1_hate']:.4f}")

        # Oracle: what if Stage A were perfect?
        oracle_preds = []
        for i in range(len(texts)):
            if true_A[i] == 0:
                oracle_preds.append(0)
            else:
                oracle_preds.append(1 + preds_B[i])
        oracle_m = compute_metrics_dict(true_labels_3class, oracle_preds)
        log.info(f"  Oracle (perfect Stage A) {split_name}: macro-F1={oracle_m['macro_f1']:.4f}")

        if split_name == "val":
            val_stageA_m, val_final_m, val_oracle_m = stageA_m, final_m, oracle_m
            val_preds_final = final_preds
        else:
            test_stageA_m, test_final_m, test_oracle_m = stageA_m, final_m, oracle_m
            test_preds_final = final_preds

    result = {
        "run_name":       "hierarchical",
        "model":          "LVBERT 2-stage hierarchical (Stage A: neutral/harmful, Stage B: offensive/hate)",
        "train_data":     f"Stage A: lv_train ({len(train_df)} rows) | Stage B: harmful subset ({len(harm_train)} rows)",
        "stage_a": {
            "model": config.LVBERT_MODEL,
            "task":  "binary: neutral vs. harmful",
            "val":   val_stageA_m,
            "test":  test_stageA_m,
        },
        "stage_b": {
            "model":      config.LVBERT_MODEL,
            "task":       "binary: offensive vs. hate",
            "train_size": len(train_B_texts),
            "note":       "Trained on harmful-only subset",
        },
        "best_val_macro_f1": val_final_m["macro_f1"],
        "val":               val_final_m,
        "test":              test_final_m,
        "oracle_upper_bound": {
            "description": "Performance if Stage A were perfect (no neutral/harmful errors)",
            "val":         val_oracle_m,
            "test":        test_oracle_m,
        },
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
