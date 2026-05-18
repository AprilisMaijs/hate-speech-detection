"""
13_train_augmented.py
Fine-tune LVBERT and XLM-R on the back-translated augmented training set.
Requires: 05_augment.py to have produced lv_train_augmented.csv.
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, get_class_weights, TextDataset,
    run_transformer_config, save_results, append_run_log, fp16_ok,
)

from transformers import AutoTokenizer

log = logging.getLogger(__name__)

# Each entry: (model_key, model_name, run_name, lr, epochs, warmup, patience)
CONFIGS = [
    ("lvbert", config.LVBERT_MODEL, "lvbert_aug_default", 2e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "lvbert_aug_lr3e5",   3e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "xlmr_aug_default",   2e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "xlmr_aug_lr1e5",     1e-5, 10, 0.20, 5),
]


def main():
    if not config.TRAIN_AUG_CSV.exists():
        raise FileNotFoundError(
            f"{config.TRAIN_AUG_CSV} not found. Run 05_augment.py first."
        )

    aug_df  = load_csv(config.TRAIN_AUG_CSV, required_cols=["text", "label"])
    val_df  = load_csv(config.VAL_CSV,        required_cols=["text", "label"])
    test_df = load_csv(config.TEST_CSV,       required_cols=["text", "label"])

    for df in [aug_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    log.info(f"  Augmented train: {len(aug_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    log.info(f"  Augmented label counts: {aug_df['label'].value_counts().sort_index().to_dict()}")

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    class_weights = get_class_weights(aug_df["label"].tolist())
    log.info(f"  Class weights (augmented): {class_weights}")

    steps_per_epoch = max(1, len(aug_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    # Cache tokenized datasets per model
    _ds_cache = {}

    for model_key, model_name, run_name, lr, epochs, warmup, patience in CONFIGS:
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        if model_key not in _ds_cache:
            log.info(f"  Tokenizing for {model_name} ...")
            tok = AutoTokenizer.from_pretrained(model_name)
            _ds_cache[model_key] = (
                tok,
                TextDataset(aug_df["text"],  aug_df["label"],  tok, config.MAX_SEQ_LEN),
                TextDataset(val_df["text"],  val_df["label"],   tok, config.MAX_SEQ_LEN),
                TextDataset(test_df["text"], test_df["label"],  tok, config.MAX_SEQ_LEN),
            )

        tok, train_ds, val_ds, test_ds = _ds_cache[model_key]

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} ===")
        result = run_transformer_config(
            model_name=model_name, run_name=run_name,
            train_data=f"lv_train_augmented ({len(aug_df)} rows)",
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            val_labels=val_labels, test_labels=test_labels,
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=lr, epochs=epochs, warmup_ratio=warmup, patience=patience,
            eval_steps=eval_steps, use_fp16=use_fp16,
        )
        save_results(out_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  {run_name} → val={result['best_val_macro_f1']:.4f} "
                 f"test={result['test']['macro_f1']:.4f}")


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
