"""
12_train_mdeberta.py
Fine-tune microsoft/mdeberta-v3-base on the native LV training set.
[OPTIONAL — disabled by default in run_all.py; scored 0.25 on 500-sample run]
Configs: default (lr=2e-5), lr1e5 (lr=1e-5).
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

MODEL_NAME = config.MDEBERTA_MODEL

CONFIGS = [
    ("mdeberta_default", 2e-5, 5,  0.10, 3, False),
    ("mdeberta_lr1e5",   1e-5, 10, 0.20, 5, False),
]


def main():
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    tokenizer     = AutoTokenizer.from_pretrained(MODEL_NAME)
    use_fp16      = fp16_ok()
    class_weights = get_class_weights(train_df["label"].tolist())

    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    train_ds = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds  = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    train_desc  = f"lv_train ({len(train_df)} rows)"

    for run_name, lr, epochs, warmup, patience, freeze in CONFIGS:
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} ===")
        result = run_transformer_config(
            model_name=MODEL_NAME, run_name=run_name, train_data=train_desc,
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            val_labels=val_labels, test_labels=test_labels,
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=lr, epochs=epochs, warmup_ratio=warmup, patience=patience,
            eval_steps=eval_steps, use_fp16=use_fp16, freeze_encoder=freeze,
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
