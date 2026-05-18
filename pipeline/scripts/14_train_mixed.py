"""
14_train_mixed.py
Train LVBERT and XLM-R on mixtures of native LV data and translated external EN data.
Mixing ratios: 50/50, 80/20 (more native), full (native + all translated).
Val and test always remain LV-only.
Requires: 03_translate_external.py outputs.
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

import pandas as pd
from transformers import AutoTokenizer

log = logging.getLogger(__name__)

# (model_key, model_name, ratio_name, native_frac, lr, epochs, warmup, patience)
CONFIGS = [
    # LVBERT
    ("lvbert", config.LVBERT_MODEL, "5050",  0.50, 2e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "5050",  0.50, 3e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "8020",  0.80, 2e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "8020",  0.80, 3e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "full",  1.00, 2e-5, 5,  0.10, 3),
    ("lvbert", config.LVBERT_MODEL, "full",  1.00, 3e-5, 5,  0.10, 3),
    # XLM-R
    ("xlmr",   config.XLMR_MODEL,  "5050",  0.50, 2e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "5050",  0.50, 1e-5, 10, 0.20, 5),
    ("xlmr",   config.XLMR_MODEL,  "8020",  0.80, 2e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "8020",  0.80, 1e-5, 10, 0.20, 5),
    ("xlmr",   config.XLMR_MODEL,  "full",  1.00, 2e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "full",  1.00, 1e-5, 10, 0.20, 5),
]


def load_translated_pool() -> pd.DataFrame:
    """Load all translated external datasets and return combined DataFrame."""
    sources = ["davidson2017_lv.csv", "olid_lv.csv", "tweeteval_hate_lv.csv"]
    frames = []
    for fname in sources:
        p = config.TRANS_DIR / fname
        if not p.exists():
            log.warning(f"  {fname} not found — skipping this source.")
            continue
        df = load_csv(p, required_cols=["text", "label"])
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
        frames.append(df[["text", "label"]])
    if not frames:
        raise FileNotFoundError(
            "No translated files found in data/translated/. Run 03_translate_external.py first."
        )
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])


def build_mixed(native_df: pd.DataFrame, trans_pool: pd.DataFrame, native_frac: float,
                ratio_name: str) -> pd.DataFrame:
    """
    Construct a mixed training set.
    native_frac: proportion of the training samples that should be native LV.
    For "full" ratio, use all native + all translated.
    """
    native_n = len(native_df)
    if ratio_name == "full":
        # all native + all translated
        mixed = pd.concat([native_df, trans_pool], ignore_index=True)
    else:
        # Sample translated so that native is native_frac of total
        trans_n = max(1, int(native_n * (1 - native_frac) / native_frac))
        trans_n = min(trans_n, len(trans_pool))
        trans_sample = trans_pool.sample(trans_n, random_state=config.RANDOM_SEED)
        mixed = pd.concat([native_df, trans_sample], ignore_index=True)

    mixed = mixed.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    return mixed


def lr_tag(lr: float) -> str:
    return f"lr{str(lr).replace('0.', '').replace('-', '')[:3]}" if lr != 2e-5 else "default"


def main():
    if not config.TRAIN_CSV.exists():
        raise FileNotFoundError(f"{config.TRAIN_CSV} not found. Run 01_prepare_data.py first.")

    native_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df    = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df   = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [native_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    trans_pool = load_translated_pool()
    log.info(f"  Native train: {len(native_df)} | Translated pool: {len(trans_pool)}")

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    _ds_cache = {}

    for model_key, model_name, ratio, native_frac, lr, epochs, warmup, patience in CONFIGS:
        lr_str   = f"{lr:.0e}".replace("e-0", "e").replace("e-", "e")
        run_name = f"{model_key}_mixed_{ratio}_{lr_str}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        mixed_df = build_mixed(native_df, trans_pool, native_frac, ratio)
        log.info(f"  {run_name}: mixed train={len(mixed_df)} "
                 f"(label dist={mixed_df['label'].value_counts().sort_index().to_dict()})")

        class_weights = get_class_weights(mixed_df["label"].tolist())

        steps_per_epoch = max(1, len(mixed_df) // config.TRAIN_BATCH_SIZE)
        eval_steps      = max(1, steps_per_epoch // 2)

        # Tokenize (cache tokenizer per model)
        tok_key = model_key
        if tok_key not in _ds_cache:
            _ds_cache[tok_key] = AutoTokenizer.from_pretrained(model_name)
        tok = _ds_cache[tok_key]

        train_ds = TextDataset(mixed_df["text"], mixed_df["label"], tok, config.MAX_SEQ_LEN)
        val_ds   = TextDataset(val_df["text"],   val_df["label"],   tok, config.MAX_SEQ_LEN)
        test_ds  = TextDataset(test_df["text"],  test_df["label"],  tok, config.MAX_SEQ_LEN)

        result = run_transformer_config(
            model_name=model_name, run_name=run_name,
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
