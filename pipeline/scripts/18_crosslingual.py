"""
18_crosslingual.py
Cross-lingual transfer experiments:
  - Zero-shot: train on English-only data, eval on LV test set.
  - Few-shot curve: add 16/32/64/128 LV samples after EN pre-training.
[OPTIONAL — disabled by default in run_all.py; scored 0.29 previously]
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

MODEL_NAME = config.XLMR_MODEL
FEWSHOT_SIZES = [16, 32, 64, 128]


def load_en_train() -> pd.DataFrame:
    """Load and combine all external English datasets as the EN training set."""
    sources = [
        config.EXT_DIR / "davidson2017_mapped.csv",
        config.EXT_DIR / "olid_mapped.csv",
        config.EXT_DIR / "tweeteval_hate_mapped.csv",
    ]
    frames = []
    for p in sources:
        if not p.exists():
            log.warning(f"  {p.name} not found.")
            continue
        df = load_csv(p, required_cols=["text", "label"])
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
        frames.append(df[["text", "label"]].sample(
            min(5000, len(df)), random_state=config.RANDOM_SEED
        ))
    if not frames:
        raise FileNotFoundError("No external EN datasets. Run 02_external_datasets.py first.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])


def train_and_eval(run_name, train_df, val_df, test_df, tok,
                   val_labels, test_labels, use_fp16,
                   lr=2e-5, epochs=5, warmup=0.10, patience=3):
    """Train one config and return result dict."""
    class_weights = get_class_weights(train_df["label"].tolist())
    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    train_ds = TextDataset(train_df["text"], train_df["label"], tok, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_df["text"],   val_df["label"],   tok, config.MAX_SEQ_LEN)
    test_ds  = TextDataset(test_df["text"],  test_df["label"],  tok, config.MAX_SEQ_LEN)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True
    )
    args = make_training_args(
        config.MODELS_DIR / run_name, lr, epochs, warmup, eval_steps, use_fp16
    )
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()

    val_out  = trainer.predict(val_ds)
    test_out = trainer.predict(test_ds)
    val_preds  = np.argmax(val_out.predictions,  axis=-1)
    test_preds = np.argmax(test_out.predictions, axis=-1)

    return {
        "run_name":          run_name,
        "model":             MODEL_NAME,
        "train_data":        f"{run_name} ({len(train_df)} rows)",
        "hyperparameters":   {"lr": lr, "epochs": epochs},
        "best_val_macro_f1": compute_metrics_dict(val_labels, val_preds)["macro_f1"],
        "val":               compute_metrics_dict(val_labels,  val_preds),
        "test":              compute_metrics_dict(test_labels, test_preds),
    }


def main():
    val_df  = load_csv(config.VAL_CSV,  required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    lv_train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])

    for df in [val_df, test_df, lv_train_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    en_train = load_en_train()
    log.info(f"  EN training pool: {len(en_train)} rows")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ── Zero-shot: EN only ────────────────────────────────────────────────
    zs_path = config.RESULTS_DIR / "sweep_xlmr_en_zeroshot.json"
    if not zs_path.exists():
        log.info("  === Zero-shot: XLM-R trained on EN, eval on LV ===")
        result = train_and_eval("xlmr_en_zeroshot", en_train, val_df, test_df,
                                tok, val_labels, test_labels, use_fp16)
        save_results(zs_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  Zero-shot test macro-F1: {result['test']['macro_f1']:.4f}")
    else:
        log.info("  Zero-shot: already done, skipping.")

    # ── Few-shot curve ────────────────────────────────────────────────────
    fewshot_results = []
    for n in FEWSHOT_SIZES:
        run_name = f"xlmr_fewshot_{n}"
        fs_path  = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if fs_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === Few-shot n={n}: EN train + {n} LV samples ===")
        lv_few = lv_train_df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(n // 3 + 1, len(g)), random_state=config.RANDOM_SEED)
        ).sample(frac=1, random_state=config.RANDOM_SEED).head(n)

        mixed = pd.concat([en_train, lv_few], ignore_index=True)
        result = train_and_eval(run_name, mixed, val_df, test_df,
                                tok, val_labels, test_labels, use_fp16,
                                lr=1e-5, epochs=5, patience=3)
        save_results(fs_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        fewshot_results.append({"n_lv": n, "test_macro_f1": result["test"]["macro_f1"]})
        log.info(f"  n={n} test macro-F1: {result['test']['macro_f1']:.4f}")

    if fewshot_results:
        save_results(config.RESULTS_DIR / "xlmr_fewshot_curve.json", fewshot_results)

    log.info("Cross-lingual experiments complete.")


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
