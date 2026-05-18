"""
15_train_twostage.py
Two-stage curriculum learning:
  Stage 1: Pre-train on all translated external data (~3 epochs).
  Stage 2: Continue from Stage 1 checkpoint, fine-tune on native LV (~5 epochs).
Both LVBERT and XLM-R.
[OPTIONAL — enabled by default in run_all.py]
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, get_class_weights, TextDataset,
    WeightedTrainer, hf_compute_metrics, make_training_args,
    compute_metrics_dict, save_results, append_run_log, fp16_ok,
)

import numpy as np
import pandas as pd
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, EarlyStoppingCallback,
)

log = logging.getLogger(__name__)

MODELS = [
    ("lvbert", config.LVBERT_MODEL),
    ("xlmr",   config.XLMR_MODEL),
]


def load_translated_pool() -> pd.DataFrame:
    sources = ["davidson2017_lv.csv", "olid_lv.csv", "tweeteval_hate_lv.csv"]
    frames = []
    for fname in sources:
        p = config.TRANS_DIR / fname
        if not p.exists():
            log.warning(f"  {fname} not found, skipping source.")
            continue
        df = load_csv(p, required_cols=["text", "label"])
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
        frames.append(df[["text", "label"]])
    if not frames:
        raise FileNotFoundError("No translated files found. Run 03_translate_external.py first.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])


def run_twostage(model_key: str, model_name: str,
                 native_df, val_df, test_df,
                 trans_pool: pd.DataFrame,
                 val_labels, test_labels, use_fp16):

    run_name = f"{model_key}_twostage"
    out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
    if out_path.exists():
        log.info(f"  {run_name}: already done, skipping.")
        return

    log.info(f"  === {run_name} ===")
    stage1_dir = config.MODELS_DIR / f"{run_name}_stage1"
    stage2_dir = config.MODELS_DIR / run_name

    tok = AutoTokenizer.from_pretrained(model_name)

    class_weights_trans  = get_class_weights(trans_pool["label"].tolist())
    class_weights_native = get_class_weights(native_df["label"].tolist())

    val_ds  = TextDataset(val_df["text"],  val_df["label"],  tok, config.MAX_SEQ_LEN)
    test_ds = TextDataset(test_df["text"], test_df["label"], tok, config.MAX_SEQ_LEN)

    # ── Stage 1: translated data ───────────────────────────────────────────
    log.info(f"  Stage 1: training on {len(trans_pool)} translated samples ...")
    s1_steps = max(1, len(trans_pool) // config.TRAIN_BATCH_SIZE // 2)
    trans_ds = TextDataset(trans_pool["text"], trans_pool["label"], tok, config.MAX_SEQ_LEN)

    model_s1 = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, ignore_mismatched_sizes=True
    )
    args_s1 = make_training_args(stage1_dir, lr=2e-5, epochs=3,
                                  warmup_ratio=0.10, eval_steps=s1_steps, use_fp16=use_fp16)
    trainer_s1 = WeightedTrainer(
        class_weights=class_weights_trans,
        model=model_s1, args=args_s1,
        train_dataset=trans_ds, eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer_s1.train()
    # Explicitly save model + tokenizer so Stage 2 can load from stage1_dir root
    trainer_s1.save_model(str(stage1_dir))
    tok.save_pretrained(str(stage1_dir))
    log.info("  Stage 1 complete.")

    # ── Stage 2: native LV fine-tuning ────────────────────────────────────
    log.info(f"  Stage 2: fine-tuning on {len(native_df)} native LV samples ...")
    s2_steps = max(1, len(native_df) // config.TRAIN_BATCH_SIZE // 2)
    native_ds = TextDataset(native_df["text"], native_df["label"], tok, config.MAX_SEQ_LEN)

    # Load best Stage 1 model
    model_s2 = AutoModelForSequenceClassification.from_pretrained(
        str(stage1_dir), num_labels=3, ignore_mismatched_sizes=True
    )
    args_s2 = make_training_args(stage2_dir, lr=1e-5, epochs=5,
                                  warmup_ratio=0.10, eval_steps=s2_steps, use_fp16=use_fp16)
    trainer_s2 = WeightedTrainer(
        class_weights=class_weights_native,
        model=model_s2, args=args_s2,
        train_dataset=native_ds, eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer_s2.train()
    log.info("  Stage 2 complete.")

    # ── Evaluate ──────────────────────────────────────────────────────────
    val_out  = trainer_s2.predict(val_ds)
    test_out = trainer_s2.predict(test_ds)
    val_preds  = np.argmax(val_out.predictions,  axis=-1)
    test_preds = np.argmax(test_out.predictions, axis=-1)

    val_m  = compute_metrics_dict(val_labels,  val_preds)
    test_m = compute_metrics_dict(test_labels, test_preds)

    result = {
        "run_name":    run_name,
        "model":       model_name,
        "train_data":  f"Stage1: translated ({len(trans_pool)}), Stage2: native ({len(native_df)})",
        "hyperparameters": {"stage1_lr": 2e-5, "stage1_epochs": 3,
                            "stage2_lr": 1e-5, "stage2_epochs": 5},
        "best_val_macro_f1": val_m["macro_f1"],
        "val":  val_m,
        "test": test_m,
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  {run_name} → val={val_m['macro_f1']:.4f} test={test_m['macro_f1']:.4f}")


def main():
    native_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df    = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df   = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [native_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    trans_pool  = load_translated_pool()
    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    for model_key, model_name in MODELS:
        run_twostage(model_key, model_name, native_df, val_df, test_df,
                     trans_pool, val_labels, test_labels, use_fp16)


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
