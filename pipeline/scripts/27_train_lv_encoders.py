"""
27_train_lv_encoders.py
Full training sweep for two new Latvian-specific encoder models released March 2025:
  - AiLab-IMCS-UL/lv-roberta-base
  - AiLab-IMCS-UL/lv-deberta-base

Mirrors EXACTLY the configs run for LVBERT and XLM-R across all training regimes:
  1. Native-only sweep  : lr ∈ {1e-5, 2e-5, 3e-5} + frozen head
  2. Augmented training : lr ∈ {2e-5, 3e-5}
  3. Mixed training     : ratios {5050, 8020, full} × lr ∈ {1e-5, 2e-5}
  4. Two-stage curriculum (translated → native fine-tune)
  5. Focal loss         : lr=2e-5

Outputs: results/sweep_lv{roberta,deberta}_*.json
Models:  models/lv{roberta,deberta}_*/

Run standalone:
  python scripts/27_train_lv_encoders.py

Idempotent: skips any run whose output JSON already exists.
"""
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    TextDataset,
    WeightedTrainer,
    append_run_log,
    compute_metrics_dict,
    fp16_ok,
    get_class_weights,
    hf_compute_metrics,
    load_csv,
    make_training_args,
    preprocess_text,
    run_transformer_config,
    save_results,
)

log = logging.getLogger(__name__)

# ── Model registry ────────────────────────────────────────────────────────────

MODELS = [
    ("lvroberta",  "AiLab-IMCS-UL/lv-roberta-base"),
    ("lvdeberta",  "AiLab-IMCS-UL/lv-deberta-base"),
]

FOCAL_GAMMA = 2.0


# ── Focal loss trainer (same as script 16) ────────────────────────────────────

class FocalLossTrainer(Trainer):
    """HuggingFace Trainer using Focal Loss (γ=2, α=class weights)."""

    def __init__(self, class_weights: list, gamma: float = 2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._alpha = torch.tensor(class_weights, dtype=torch.float)
        self._gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits

        alpha     = self._alpha.to(logits.device)
        log_probs = F.log_softmax(logits, dim=-1)
        probs     = torch.exp(log_probs)

        labels_flat = labels.view(-1)
        log_p = log_probs.view(-1, logits.size(-1))
        p     = probs.view(-1, logits.size(-1))

        p_t   = p.gather(1, labels_flat.unsqueeze(1)).squeeze(1)
        focal = (1 - p_t) ** self._gamma

        alpha_t = alpha[labels_flat]
        ce_loss = F.nll_loss(log_p, labels_flat, reduction="none")
        loss    = (alpha_t * focal * ce_loss).mean()

        return (loss, outputs) if return_outputs else loss


# ── Translated data helpers (same as scripts 14/15) ───────────────────────────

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
        log.warning("  No translated files found — mixed/twostage configs will be skipped.")
        return pd.DataFrame(columns=["text", "label"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])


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


# ── Training sections ─────────────────────────────────────────────────────────

def run_native_sweep(model_key, model_name,
                     train_df, val_df, test_df,
                     class_weights, val_labels, test_labels,
                     eval_steps, use_fp16):
    """Configs 1–4: native-only, lr sweep + frozen."""
    configs = [
        # run_suffix,  lr,    epochs, warmup, patience, freeze
        ("default",   2e-5,  5,      0.10,   3,        False),
        ("lr1e5",     1e-5,  10,     0.20,   5,        False),
        ("lr3e5",     3e-5,  5,      0.10,   3,        False),
        ("frozen",    1e-3,  10,     0.00,   5,        True),
    ]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds  = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds    = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    train_desc = f"lv_train ({len(train_df)} rows)"

    for suffix, lr, epochs, warmup, patience, freeze in configs:
        run_name = f"{model_key}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} freeze={freeze} ===")
        result = run_transformer_config(
            model_name=model_name, run_name=run_name, train_data=train_desc,
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            val_labels=val_labels, test_labels=test_labels,
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=lr, epochs=epochs, warmup_ratio=warmup, patience=patience,
            eval_steps=eval_steps, use_fp16=use_fp16,
            freeze_encoder=freeze,
        )
        save_results(out_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  {run_name} → val={result['best_val_macro_f1']:.4f} "
                 f"test={result['test']['macro_f1']:.4f}")


def run_augmented(model_key, model_name,
                  aug_df, val_df, test_df,
                  val_labels, test_labels,
                  eval_steps, use_fp16):
    """Configs 5–6: augmented training set, lr ∈ {2e-5, 3e-5}."""
    configs = [
        ("aug_default", 2e-5, 5,  0.10, 3),
        ("aug_lr3e5",   3e-5, 5,  0.10, 3),
    ]

    class_weights = get_class_weights(aug_df["label"].tolist())
    tokenizer     = AutoTokenizer.from_pretrained(model_name)
    train_ds      = TextDataset(aug_df["text"],  aug_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    val_ds        = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    test_ds       = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)
    train_desc    = f"lv_train_augmented ({len(aug_df)} rows)"

    for suffix, lr, epochs, warmup, patience in configs:
        run_name = f"{model_key}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} ===")
        result = run_transformer_config(
            model_name=model_name, run_name=run_name, train_data=train_desc,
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


def run_mixed(model_key, model_name,
              native_df, val_df, test_df,
              trans_pool, val_labels, test_labels, use_fp16):
    """Configs 7–12: mixed training, ratios {5050, 8020, full} × lr ∈ {1e-5, 2e-5}."""
    # Use both lr=2e-5 (LVBERT convention) and lr=1e-5 (XLM-R convention)
    # since we don't know a priori which is optimal for these new models
    configs = [
        # ratio_name, native_frac, lr,    epochs, warmup, patience
        ("5050",      0.50,        2e-5,  5,      0.10,   3),
        ("5050",      0.50,        1e-5,  10,     0.20,   5),
        ("8020",      0.80,        2e-5,  5,      0.10,   3),
        ("8020",      0.80,        1e-5,  10,     0.20,   5),
        ("full",      1.00,        2e-5,  5,      0.10,   3),
        ("full",      1.00,        1e-5,  10,     0.20,   5),
    ]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    val_ds    = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)

    for ratio, native_frac, lr, epochs, warmup, patience in configs:
        lr_str   = f"{lr:.0e}".replace("e-0", "e").replace("e-", "e")
        run_name = f"{model_key}_mixed_{ratio}_{lr_str}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        mixed_df = build_mixed(native_df, trans_pool, native_frac, ratio)
        log.info(f"  === {run_name} | mixed={len(mixed_df)} lr={lr} ===")
        log.info(f"      label dist: {mixed_df['label'].value_counts().sort_index().to_dict()}")

        class_weights   = get_class_weights(mixed_df["label"].tolist())
        steps_per_epoch = max(1, len(mixed_df) // config.TRAIN_BATCH_SIZE)
        eval_steps      = max(1, steps_per_epoch // 2)

        train_ds = TextDataset(mixed_df["text"], mixed_df["label"], tokenizer, config.MAX_SEQ_LEN)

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


def run_twostage(model_key, model_name,
                 native_df, val_df, test_df,
                 trans_pool, val_labels, test_labels, use_fp16):
    """Config 13: two-stage curriculum (translated Stage 1 → native Stage 2)."""
    run_name  = f"{model_key}_twostage"
    out_path  = config.RESULTS_DIR / f"sweep_{run_name}.json"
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

    # Stage 1: translated data
    log.info(f"  Stage 1: {len(trans_pool)} translated samples ...")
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
    trainer_s1.save_model(str(stage1_dir))
    tok.save_pretrained(str(stage1_dir))
    log.info("  Stage 1 complete.")

    # Stage 2: native LV fine-tuning from Stage 1 checkpoint
    log.info(f"  Stage 2: {len(native_df)} native LV samples ...")
    s2_steps  = max(1, len(native_df) // config.TRAIN_BATCH_SIZE // 2)
    native_ds = TextDataset(native_df["text"], native_df["label"], tok, config.MAX_SEQ_LEN)
    model_s2  = AutoModelForSequenceClassification.from_pretrained(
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

    val_out    = trainer_s2.predict(val_ds)
    test_out   = trainer_s2.predict(test_ds)
    val_preds  = np.argmax(val_out.predictions,  axis=-1)
    test_preds = np.argmax(test_out.predictions, axis=-1)
    val_m      = compute_metrics_dict(val_labels,  val_preds)
    test_m     = compute_metrics_dict(test_labels, test_preds)

    result = {
        "run_name":          run_name,
        "model":             model_name,
        "train_data":        f"Stage1: translated ({len(trans_pool)}), Stage2: native ({len(native_df)})",
        "hyperparameters":   {"stage1_lr": 2e-5, "stage1_epochs": 3,
                              "stage2_lr": 1e-5, "stage2_epochs": 5},
        "best_val_macro_f1": val_m["macro_f1"],
        "val":               val_m,
        "test":              test_m,
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  {run_name} → val={val_m['macro_f1']:.4f} test={test_m['macro_f1']:.4f}")


def run_focal(model_key, model_name,
              train_df, val_df, test_df,
              class_weights, val_labels, test_labels,
              eval_steps, use_fp16):
    """Config 14: focal loss, lr=2e-5 (primary) and lr=1e-5 (secondary)."""
    configs = [
        ("focal",      2e-5, 5,  0.10, 3),
        ("focal_lr1e5", 1e-5, 10, 0.20, 5),
    ]

    tok      = AutoTokenizer.from_pretrained(model_name)
    train_ds = TextDataset(train_df["text"], train_df["label"], tok, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_df["text"],   val_df["label"],   tok, config.MAX_SEQ_LEN)
    test_ds  = TextDataset(test_df["text"],  test_df["label"],  tok, config.MAX_SEQ_LEN)

    for suffix, lr, epochs, warmup, patience in configs:
        run_name = f"{model_key}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} gamma={FOCAL_GAMMA} ===")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, ignore_mismatched_sizes=True
        )
        args = make_training_args(
            config.MODELS_DIR / run_name, lr, epochs, warmup, eval_steps, use_fp16
        )
        trainer = FocalLossTrainer(
            class_weights=class_weights, gamma=FOCAL_GAMMA,
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=hf_compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
        )
        trainer.train()

        val_out    = trainer.predict(val_ds)
        test_out   = trainer.predict(test_ds)
        val_preds  = np.argmax(val_out.predictions,  axis=-1)
        test_preds = np.argmax(test_out.predictions, axis=-1)
        val_m      = compute_metrics_dict(val_labels,  val_preds)
        test_m     = compute_metrics_dict(test_labels, test_preds)

        result = {
            "run_name":          run_name,
            "model":             model_name,
            "train_data":        f"lv_train ({len(train_df)} rows)",
            "hyperparameters":   {"lr": lr, "epochs": epochs, "warmup_ratio": warmup,
                                  "patience": patience, "gamma": FOCAL_GAMMA,
                                  "alpha": class_weights},
            "best_val_macro_f1": val_m["macro_f1"],
            "val":               val_m,
            "test":              test_m,
        }
        save_results(out_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  {run_name} → val={val_m['macro_f1']:.4f} test={test_m['macro_f1']:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load data
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    log.info(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    if config.TRAIN_AUG_CSV.exists():
        aug_df = load_csv(config.TRAIN_AUG_CSV, required_cols=["text", "label"])
        aug_df["label"] = aug_df["label"].astype(int)
        aug_df["text"]  = aug_df["text"].astype(str).apply(preprocess_text)
        log.info(f"  Augmented train: {len(aug_df)}")
    else:
        aug_df = None
        log.warning(f"  {config.TRAIN_AUG_CSV} not found — augmented configs will be skipped.")

    trans_pool = load_translated_pool()
    log.info(f"  Translated pool: {len(trans_pool)}")

    val_labels    = val_df["label"].tolist()
    test_labels   = test_df["label"].tolist()
    class_weights = get_class_weights(train_df["label"].tolist())
    use_fp16      = fp16_ok()

    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    log.info(f"  Class weights: {class_weights}")
    log.info(f"  eval_steps={eval_steps}")

    total_configs_per_model = 15   # 4 native + 2 aug + 6 mixed + 1 twostage + 2 focal
    log.info(f"  Running {total_configs_per_model} configs × {len(MODELS)} models = "
             f"{total_configs_per_model * len(MODELS)} total runs")

    for model_key, model_name in MODELS:
        log.info(f"\n{'='*60}")
        log.info(f"  MODEL: {model_name}  (key={model_key})")
        log.info(f"{'='*60}")

        # 1. Native-only sweep (4 configs)
        log.info(f"\n  --- {model_key}: native-only sweep ---")
        run_native_sweep(
            model_key, model_name,
            train_df, val_df, test_df,
            class_weights, val_labels, test_labels,
            eval_steps, use_fp16,
        )

        # 2. Augmented (2 configs)
        if aug_df is not None:
            log.info(f"\n  --- {model_key}: augmented training ---")
            run_augmented(
                model_key, model_name,
                aug_df, val_df, test_df,
                val_labels, test_labels,
                eval_steps, use_fp16,
            )
        else:
            log.warning(f"\n  --- {model_key}: augmented training SKIPPED (no aug data) ---")

        # 3. Mixed training (6 configs)
        if len(trans_pool) > 0:
            log.info(f"\n  --- {model_key}: mixed training ---")
            run_mixed(
                model_key, model_name,
                train_df, val_df, test_df,
                trans_pool, val_labels, test_labels, use_fp16,
            )
        else:
            log.warning(f"\n  --- {model_key}: mixed training SKIPPED (no translated data) ---")

        # 4. Two-stage curriculum (1 config)
        if len(trans_pool) > 0:
            log.info(f"\n  --- {model_key}: two-stage curriculum ---")
            run_twostage(
                model_key, model_name,
                train_df, val_df, test_df,
                trans_pool, val_labels, test_labels, use_fp16,
            )
        else:
            log.warning(f"\n  --- {model_key}: two-stage curriculum SKIPPED (no translated data) ---")

        # 5. Focal loss (2 configs: lr=2e-5 and lr=1e-5)
        log.info(f"\n  --- {model_key}: focal loss ---")
        run_focal(
            model_key, model_name,
            train_df, val_df, test_df,
            class_weights, val_labels, test_labels,
            eval_steps, use_fp16,
        )

        log.info(f"\n  {model_key} COMPLETE.")

    log.info("\nAll models done.")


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
