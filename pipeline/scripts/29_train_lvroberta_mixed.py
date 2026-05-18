"""
29_train_lvroberta_mixed.py
Mixed training sweep for lv-roberta-base only.

lv-roberta achieved 0.6639 macro-F1 on native data (best single model),
beating xlmr_mixed_5050_1e5 (0.6361) which required 15k translated examples.
This script tests all three mixing regimes × three learning rates to see how
far lv-roberta can go with translated data.

Configs (7 runs):
  5050  × lr ∈ {1e-5, 2e-5, 3e-5}
  8020  × lr ∈ {1e-5, 2e-5}
  full  × lr ∈ {1e-5, 2e-5}

lr=3e-5 included for 5050 because it was the best native config.

Outputs: results/sweep_lvroberta_mixed_*.json
Models:  models/lvroberta_mixed_*/
Idempotent: skips any run whose output JSON already exists.

Run from pipeline/ directory:
  python scripts/29_train_lvroberta_mixed.py
"""
import logging
import sys
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    TextDataset,
    append_run_log,
    fp16_ok,
    get_class_weights,
    load_csv,
    preprocess_text,
    run_transformer_config,
    save_results,
)
from transformers import AutoTokenizer

log = logging.getLogger(__name__)

MODEL_KEY  = "lvroberta"
MODEL_NAME = "AiLab-IMCS-UL/lv-roberta-base"

# (ratio_name, native_frac, lr, epochs, warmup, patience)
CONFIGS = [
    ("5050", 0.50, 1e-5, 10, 0.20, 5),
    ("5050", 0.50, 2e-5,  5, 0.10, 3),
    ("5050", 0.50, 3e-5,  5, 0.10, 3),
    ("8020", 0.80, 1e-5, 10, 0.20, 5),
    ("8020", 0.80, 2e-5,  5, 0.10, 3),
    ("full", 1.00, 1e-5, 10, 0.20, 5),
    ("full", 1.00, 2e-5,  5, 0.10, 3),
]


def load_translated_pool() -> pd.DataFrame:
    sources = ["davidson2017_lv.csv", "olid_lv.csv", "tweeteval_hate_lv.csv"]
    frames = []
    for fname in sources:
        p = config.TRANS_DIR / fname
        if not p.exists():
            log.warning(f"  {fname} not found — skipping.")
            continue
        df = load_csv(p, required_cols=["text", "label"])
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
        frames.append(df[["text", "label"]])
    if not frames:
        raise FileNotFoundError(
            "No translated files found in data/translated/. Run 03_translate_external.py first."
        )
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
    log.info(f"  Translated pool: {len(combined)} rows "
             f"(label dist: {combined['label'].value_counts().sort_index().to_dict()})")
    return combined


def build_mixed(native_df: pd.DataFrame, trans_pool: pd.DataFrame,
                native_frac: float, ratio_name: str) -> pd.DataFrame:
    if ratio_name == "full":
        mixed = pd.concat([native_df, trans_pool], ignore_index=True)
    else:
        trans_n = max(1, int(len(native_df) * (1 - native_frac) / native_frac))
        trans_n = min(trans_n, len(trans_pool))
        trans_sample = trans_pool.sample(trans_n, random_state=config.RANDOM_SEED)
        mixed = pd.concat([native_df, trans_sample], ignore_index=True)
    return mixed.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)


def main():
    # ── Load data ────────────────────────────────────────────────────────────────
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    log.info(f"  Native train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    trans_pool  = load_translated_pool()
    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    # Tokenizer shared across all runs
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    val_ds    = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)

    log.info(f"  Model: {MODEL_NAME}")
    log.info(f"  Configs to run: {len(CONFIGS)}")

    for ratio, native_frac, lr, epochs, warmup, patience in CONFIGS:
        lr_str   = f"{lr:.0e}".replace("e-0", "e").replace("e-", "e")
        run_name = f"{MODEL_KEY}_mixed_{ratio}_{lr_str}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"

        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        mixed_df = build_mixed(train_df, trans_pool, native_frac, ratio)
        log.info(f"\n  === {run_name} ===")
        log.info(f"  mixed train={len(mixed_df)} lr={lr} epochs={epochs}")
        log.info(f"  label dist: {mixed_df['label'].value_counts().sort_index().to_dict()}")

        class_weights   = get_class_weights(mixed_df["label"].tolist())
        steps_per_epoch = max(1, len(mixed_df) // config.TRAIN_BATCH_SIZE)
        eval_steps      = max(1, steps_per_epoch // 2)

        train_ds = TextDataset(mixed_df["text"], mixed_df["label"], tokenizer, config.MAX_SEQ_LEN)

        result = run_transformer_config(
            model_name=MODEL_NAME,
            run_name=run_name,
            train_data=f"mixed_{ratio} ({len(mixed_df)} rows)",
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

    log.info("\nAll lv-roberta mixed configs done.")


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
