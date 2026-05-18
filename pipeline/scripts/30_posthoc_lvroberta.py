"""
30_posthoc_lvroberta.py
All post-hoc experiments applied to lv-roberta-base (lr=3e-5), the best single model.

Experiments (all idempotent — skip if output JSON exists):
  1. Threshold tuning          — grid search on raw softmax outputs (no training)
  2. Temperature scaling       — single-model calibration, reports ECE (no training)
  3. Calibrated threshold      — temperature scaling + threshold tuning (no training)
  4. DAPT → fine-tune          — MLM on 47k Delfi texts, fine-tune at lr=3e-5 and lr=1e-5
  5. Pseudo-labeling           — lv-roberta as teacher (τ=0.90 and τ=0.85), retrain

Outputs (all in pipeline/results/):
  lvroberta_threshold.json
  lvroberta_temperature.json
  lvroberta_calibrated_threshold.json
  lvroberta_dapt_finetuned_lr3e5.json
  lvroberta_dapt_finetuned_lr1e5.json
  lvroberta_pseudo_t090.json
  lvroberta_pseudo_t085.json

Run from pipeline/ directory:
  python scripts/30_posthoc_lvroberta.py
"""

import itertools
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch.utils.data import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    TextDataset,
    append_run_log,
    compute_metrics_dict,
    fp16_ok,
    get_class_weights,
    load_csv,
    preprocess_text,
    run_transformer_config,
    save_results,
)

log    = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME  = "AiLab-IMCS-UL/lv-roberta-base"
MODEL_KEY   = "lvroberta"
BASE_RUN    = "lvroberta_lr3e5"       # best single model

CONFIDENCE_THRESHOLDS = [0.90, 0.85]


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def find_checkpoint(run_name: str) -> Path:
    """Return best checkpoint directory for a given run."""
    model_dir = config.MODELS_DIR / run_name
    if (model_dir / "config.json").exists():
        return model_dir
    ckpts = sorted(model_dir.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[-1]))
    for c in reversed(ckpts):
        if (c / "config.json").exists():
            return c
    raise FileNotFoundError(
        f"No checkpoint found for {run_name} in {model_dir}. "
        "Run 27_train_lv_encoders.py first."
    )


def get_softmax_probs(ckpt_dir: Path, dataset: TextDataset) -> np.ndarray:
    """Returns (n, 3) softmax probabilities for the given dataset."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir), num_labels=3
    ).to(DEVICE).eval()

    all_probs = []
    with torch.no_grad():
        for i in range(len(dataset)):
            item = dataset[i]
            ids  = item["input_ids"].unsqueeze(0).to(DEVICE)
            mask = item["attention_mask"].unsqueeze(0).to(DEVICE)
            logits = model(input_ids=ids, attention_mask=mask).logits
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(all_probs)


def batch_probs(ckpt_dir: Path, texts: list, batch_size: int = 64) -> np.ndarray:
    """Batched softmax inference for large text lists."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir), num_labels=3
    ).to(DEVICE).eval()
    ds = TextDataset(texts, [0] * len(texts), tokenizer, config.MAX_SEQ_LEN)

    all_probs = []
    with torch.no_grad():
        for start in range(0, len(ds), batch_size):
            batch = [ds[j] for j in range(start, min(start + batch_size, len(ds)))]
            ids   = torch.stack([b["input_ids"]      for b in batch]).to(DEVICE)
            mask  = torch.stack([b["attention_mask"] for b in batch]).to(DEVICE)
            probs = torch.softmax(model(input_ids=ids, attention_mask=mask).logits,
                                  dim=-1).cpu().numpy()
            all_probs.append(probs)
            if (start // batch_size) % 20 == 0:
                log.info(f"    {min(start+batch_size, len(ds))}/{len(ds)}")
    return np.vstack(all_probs)


def apply_thresholds(probs: np.ndarray, tau_off: float, tau_hate: float) -> np.ndarray:
    preds = np.zeros(len(probs), dtype=int)
    preds[probs[:, 1] >= tau_off]  = 1
    preds[probs[:, 2] >= tau_hate] = 2
    return preds


def load_data():
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
    return train_df, val_df, test_df


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Threshold tuning on raw softmax
# ═══════════════════════════════════════════════════════════════════════════════

def run_threshold_tuning(ckpt_dir: Path, val_df, test_df):
    out_path = config.RESULTS_DIR / f"{MODEL_KEY}_threshold.json"
    if out_path.exists():
        log.info("  threshold tuning: already done, skipping.")
        return

    log.info("  === Threshold tuning (raw softmax) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    val_ds  = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    test_ds = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)

    val_probs  = get_softmax_probs(ckpt_dir, val_ds)
    test_probs = get_softmax_probs(ckpt_dir, test_ds)
    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    # Argmax baseline
    argmax_val  = compute_metrics_dict(val_labels,  np.argmax(val_probs,  axis=1))
    argmax_test = compute_metrics_dict(test_labels, np.argmax(test_probs, axis=1))
    log.info(f"  Argmax: val={argmax_val['macro_f1']:.4f} test={argmax_test['macro_f1']:.4f}")

    # Grid search on val
    taus = np.arange(0.10, 0.60, 0.05)
    best_val_f1, best_tau_off, best_tau_hate = -1, 0.5, 0.5
    for tau_off, tau_hate in itertools.product(taus, taus):
        preds = apply_thresholds(val_probs, tau_off, tau_hate)
        f1 = compute_metrics_dict(val_labels, preds)["macro_f1"]
        if f1 > best_val_f1:
            best_val_f1, best_tau_off, best_tau_hate = f1, tau_off, tau_hate

    test_preds = apply_thresholds(test_probs, best_tau_off, best_tau_hate)
    test_m     = compute_metrics_dict(test_labels, test_preds)
    log.info(f"  Best thresholds: τ_off={best_tau_off:.2f} τ_hate={best_tau_hate:.2f}")
    log.info(f"  Tuned: val={best_val_f1:.4f} test={test_m['macro_f1']:.4f}")

    result = {
        "run_name":          f"{MODEL_KEY}_threshold",
        "model":             MODEL_NAME,
        "base_run":          BASE_RUN,
        "best_val_macro_f1": best_val_f1,
        "tau_offensive":     float(best_tau_off),
        "tau_hate":          float(best_tau_hate),
        "argmax_baseline":   {"val": argmax_val, "test": argmax_test},
        "val":               compute_metrics_dict(val_labels,
                                 apply_thresholds(val_probs, best_tau_off, best_tau_hate)),
        "test":              test_m,
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Temperature scaling
# ═══════════════════════════════════════════════════════════════════════════════

def _ece(probs: np.ndarray, labels: list, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    preds       = probs.argmax(axis=1)
    correct     = (preds == np.array(labels)).astype(float)
    bins        = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() > 0:
            ece += mask.sum() / len(labels) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def run_temperature_scaling(ckpt_dir: Path, val_df, test_df):
    out_path = config.RESULTS_DIR / f"{MODEL_KEY}_temperature.json"
    if out_path.exists():
        log.info("  temperature scaling: already done, skipping.")
        return

    log.info("  === Temperature scaling ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    val_ds  = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
    test_ds = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)

    # Get raw logits (not softmax) for temperature scaling
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir), num_labels=3
    ).to(DEVICE).eval()

    def get_logits(ds):
        out = []
        with torch.no_grad():
            for i in range(len(ds)):
                item = ds[i]
                ids  = item["input_ids"].unsqueeze(0).to(DEVICE)
                mask = item["attention_mask"].unsqueeze(0).to(DEVICE)
                out.append(model(input_ids=ids, attention_mask=mask).logits.cpu().numpy())
        return np.vstack(out)

    val_logits  = get_logits(val_ds)
    test_logits = get_logits(test_ds)
    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    # Find optimal temperature on val set (minimise NLL)
    def nll(T):
        scaled = val_logits / T
        log_probs = torch.log_softmax(torch.tensor(scaled, dtype=torch.float32), dim=-1).numpy()
        return -np.mean(log_probs[np.arange(len(val_labels)), val_labels])

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    T   = float(res.x)

    val_probs_raw   = torch.softmax(torch.tensor(val_logits,  dtype=torch.float32), dim=-1).numpy()
    test_probs_raw  = torch.softmax(torch.tensor(test_logits, dtype=torch.float32), dim=-1).numpy()
    val_probs_cal   = torch.softmax(torch.tensor(val_logits  / T, dtype=torch.float32), dim=-1).numpy()
    test_probs_cal  = torch.softmax(torch.tensor(test_logits / T, dtype=torch.float32), dim=-1).numpy()

    val_m_raw  = compute_metrics_dict(val_labels,  np.argmax(val_probs_raw,  axis=1))
    test_m_raw = compute_metrics_dict(test_labels, np.argmax(test_probs_raw, axis=1))
    val_m_cal  = compute_metrics_dict(val_labels,  np.argmax(val_probs_cal,  axis=1))
    test_m_cal = compute_metrics_dict(test_labels, np.argmax(test_probs_cal, axis=1))

    log.info(f"  Temperature T={T:.4f}")
    log.info(f"  Before: val={val_m_raw['macro_f1']:.4f} test={test_m_raw['macro_f1']:.4f}")
    log.info(f"  After:  val={val_m_cal['macro_f1']:.4f} test={test_m_cal['macro_f1']:.4f}")
    log.info(f"  ECE before: val={_ece(val_probs_raw, val_labels):.4f} "
             f"test={_ece(test_probs_raw, test_labels):.4f}")
    log.info(f"  ECE after:  val={_ece(val_probs_cal, val_labels):.4f} "
             f"test={_ece(test_probs_cal, test_labels):.4f}")

    result = {
        "run_name":          f"{MODEL_KEY}_temperature",
        "model":             MODEL_NAME,
        "base_run":          BASE_RUN,
        "temperature":       T,
        "ece_before":        {"val": _ece(val_probs_raw, val_labels),
                              "test": _ece(test_probs_raw, test_labels)},
        "ece_after":         {"val": _ece(val_probs_cal, val_labels),
                              "test": _ece(test_probs_cal, test_labels)},
        "best_val_macro_f1": val_m_cal["macro_f1"],
        "uncalibrated":      {"val": val_m_raw, "test": test_m_raw},
        "val":               val_m_cal,
        "test":              test_m_cal,
        # Save calibrated probs for use in experiment 3
        "_val_probs_cal":    val_probs_cal.tolist(),
        "_test_probs_cal":   test_probs_cal.tolist(),
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Calibrated threshold (temperature scaling + threshold grid search)
# ═══════════════════════════════════════════════════════════════════════════════

def run_calibrated_threshold(val_df, test_df):
    out_path  = config.RESULTS_DIR / f"{MODEL_KEY}_calibrated_threshold.json"
    temp_path = config.RESULTS_DIR / f"{MODEL_KEY}_temperature.json"
    if out_path.exists():
        log.info("  calibrated threshold: already done, skipping.")
        return
    if not temp_path.exists():
        log.warning("  calibrated threshold: temperature scaling results not found — skipping.")
        return

    log.info("  === Calibrated threshold (temp scaling + grid search) ===")
    temp_data = json.loads(temp_path.read_text())
    val_probs  = np.array(temp_data["_val_probs_cal"])
    test_probs = np.array(temp_data["_test_probs_cal"])
    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()

    taus = np.arange(0.10, 0.60, 0.05)
    best_val_f1, best_tau_off, best_tau_hate = -1, 0.5, 0.5
    for tau_off, tau_hate in itertools.product(taus, taus):
        preds = apply_thresholds(val_probs, tau_off, tau_hate)
        f1 = compute_metrics_dict(val_labels, preds)["macro_f1"]
        if f1 > best_val_f1:
            best_val_f1, best_tau_off, best_tau_hate = f1, tau_off, tau_hate

    test_preds = apply_thresholds(test_probs, best_tau_off, best_tau_hate)
    test_m     = compute_metrics_dict(test_labels, test_preds)
    log.info(f"  τ_off={best_tau_off:.2f} τ_hate={best_tau_hate:.2f}")
    log.info(f"  val={best_val_f1:.4f} test={test_m['macro_f1']:.4f}")

    result = {
        "run_name":          f"{MODEL_KEY}_calibrated_threshold",
        "model":             MODEL_NAME,
        "base_run":          BASE_RUN,
        "temperature":       temp_data["temperature"],
        "tau_offensive":     float(best_tau_off),
        "tau_hate":          float(best_tau_hate),
        "best_val_macro_f1": best_val_f1,
        "val":               compute_metrics_dict(val_labels,
                                 apply_thresholds(val_probs, best_tau_off, best_tau_hate)),
        "test":              test_m,
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  Saved → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DAPT → fine-tune
# ═══════════════════════════════════════════════════════════════════════════════

class MLMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        enc = tokenizer([str(t) for t in texts], truncation=True,
                        padding="max_length", max_length=max_length,
                        return_tensors=None)
        self.input_ids      = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self): return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids":      torch.tensor(self.input_ids[idx],      dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx],  dtype=torch.long),
        }


def run_dapt(train_df, val_df, test_df):
    dapt_dir = config.MODELS_DIR / "lvroberta_dapt_pretrained"
    done_lrs = []
    for lr, tag in [(3e-5, "lr3e5"), (1e-5, "lr1e5")]:
        if (config.RESULTS_DIR / f"{MODEL_KEY}_dapt_finetuned_{tag}.json").exists():
            done_lrs.append(tag)
    if len(done_lrs) == 2:
        log.info("  DAPT: all fine-tune results exist, skipping.")
        return

    # Step 1: MLM pre-training (idempotent)
    if not (dapt_dir / "config.json").exists():
        log.info("  === DAPT Step 1: MLM pre-training on Delfi unlabeled texts ===")
        source = config.SOURCE_CSV if hasattr(config, "SOURCE_CSV") else \
                 config.PIPELINE_DIR.parent / "lv_flagged_for_labeling.csv"
        raw_df = pd.read_csv(source)
        # Unlabeled rows: no label annotation (NaN label or 'label' col missing)
        label_col = "label" if "label" in raw_df.columns else None
        if label_col:
            unlabeled = raw_df[raw_df[label_col].isna()]["text"].dropna().astype(str).tolist()
        else:
            unlabeled = raw_df["text"].dropna().astype(str).tolist()
        unlabeled = [preprocess_text(t) for t in unlabeled]
        log.info(f"  Unlabeled texts: {len(unlabeled)}")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model     = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
        ds        = MLMDataset(unlabeled, tokenizer, config.MAX_SEQ_LEN)
        collator  = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True,
                                                    mlm_probability=0.15)
        args = TrainingArguments(
            output_dir=str(dapt_dir),
            num_train_epochs=3,
            per_device_train_batch_size=32,
            learning_rate=5e-5,
            warmup_ratio=0.06,
            weight_decay=0.01,
            save_strategy="epoch",
            logging_steps=200,
            fp16=fp16_ok(),
            bf16=False,
            seed=42,
            dataloader_num_workers=0,
            report_to="none",
            save_total_limit=1,
            load_best_model_at_end=False,
        )
        Trainer(model=model, args=args, train_dataset=ds,
                data_collator=collator).train()
        model.save_pretrained(str(dapt_dir))
        tokenizer.save_pretrained(str(dapt_dir))
        log.info(f"  DAPT checkpoint saved → {dapt_dir}")
    else:
        log.info(f"  DAPT checkpoint exists at {dapt_dir} — skipping pre-training.")

    # Step 2: Fine-tune from DAPT checkpoint
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    class_weights   = get_class_weights(train_df["label"].tolist())
    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)
    train_ds = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds  = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    for lr, tag, epochs, warmup, patience in [
        (3e-5, "lr3e5",  5,  0.10, 3),
        (1e-5, "lr1e5",  10, 0.20, 5),
    ]:
        run_name = f"{MODEL_KEY}_dapt_finetuned_{tag}"
        out_path = config.RESULTS_DIR / f"{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === DAPT Step 2: fine-tune at lr={lr} ===")
        result = run_transformer_config(
            model_name=str(dapt_dir),
            run_name=run_name,
            train_data=f"lv_train ({len(train_df)} rows) from DAPT checkpoint",
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            val_labels=val_df["label"].tolist(),
            test_labels=test_df["label"].tolist(),
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=lr, epochs=epochs, warmup_ratio=warmup, patience=patience,
            eval_steps=eval_steps, use_fp16=fp16_ok(),
        )
        save_results(out_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  {run_name} → val={result['best_val_macro_f1']:.4f} "
                 f"test={result['test']['macro_f1']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Pseudo-labeling (lv-roberta as teacher)
# ═══════════════════════════════════════════════════════════════════════════════

def run_pseudo_labeling(ckpt_dir: Path, train_df, val_df, test_df):
    all_done = all(
        (config.RESULTS_DIR / f"{MODEL_KEY}_pseudo_t{str(t).replace('.','')}.json").exists()
        for t in CONFIDENCE_THRESHOLDS
    )
    if all_done:
        log.info("  pseudo-labeling: all results exist, skipping.")
        return

    log.info("  === Pseudo-labeling (lv-roberta teacher) ===")
    source = config.SOURCE_CSV if hasattr(config, "SOURCE_CSV") else \
             config.PIPELINE_DIR.parent / "lv_flagged_for_labeling.csv"
    raw_df = pd.read_csv(source)
    label_col = "label" if "label" in raw_df.columns else None
    if label_col:
        unlabeled_texts = (raw_df[raw_df[label_col].isna()]["text"]
                           .dropna().astype(str).apply(preprocess_text).tolist())
    else:
        unlabeled_texts = raw_df["text"].dropna().astype(str).apply(preprocess_text).tolist()
    log.info(f"  Unlabeled pool: {len(unlabeled_texts)} rows")

    log.info("  Running teacher inference ...")
    probs = batch_probs(ckpt_dir, unlabeled_texts)
    max_conf = probs.max(axis=1)
    pseudo_preds = probs.argmax(axis=1)

    for threshold in CONFIDENCE_THRESHOLDS:
        tag      = str(threshold).replace(".", "")
        run_name = f"{MODEL_KEY}_pseudo_t{tag}"
        out_path = config.RESULTS_DIR / f"{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        mask     = max_conf >= threshold
        n_pseudo = mask.sum()
        log.info(f"  τ={threshold}: {n_pseudo} high-confidence pseudo-labels "
                 f"(label dist: {dict(zip(*np.unique(pseudo_preds[mask], return_counts=True)))})")

        if n_pseudo == 0:
            log.warning(f"  No examples above τ={threshold} — skipping.")
            continue

        pseudo_df = pd.DataFrame({
            "text":  [unlabeled_texts[i] for i in np.where(mask)[0]],
            "label": pseudo_preds[mask].tolist(),
        })
        expanded_df = pd.concat([train_df[["text","label"]], pseudo_df],
                                ignore_index=True).sample(
            frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

        log.info(f"  Expanded train: {len(expanded_df)} rows")
        class_weights   = get_class_weights(expanded_df["label"].tolist())
        steps_per_epoch = max(1, len(expanded_df) // config.TRAIN_BATCH_SIZE)
        eval_steps      = max(1, steps_per_epoch // 2)
        tokenizer       = AutoTokenizer.from_pretrained(MODEL_NAME)
        train_ds = TextDataset(expanded_df["text"], expanded_df["label"],
                               tokenizer, config.MAX_SEQ_LEN)
        val_ds   = TextDataset(val_df["text"],  val_df["label"],  tokenizer, config.MAX_SEQ_LEN)
        test_ds  = TextDataset(test_df["text"], test_df["label"], tokenizer, config.MAX_SEQ_LEN)

        result = run_transformer_config(
            model_name=MODEL_NAME,
            run_name=run_name,
            train_data=f"lv_train ({len(train_df)}) + {n_pseudo} pseudo-labels (τ={threshold})",
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
            val_labels=val_df["label"].tolist(),
            test_labels=test_df["label"].tolist(),
            class_weights=class_weights,
            output_dir=config.MODELS_DIR / run_name,
            lr=3e-5, epochs=5, warmup_ratio=0.10, patience=3,
            eval_steps=eval_steps, use_fp16=fp16_ok(),
        )
        result["n_pseudo_labels"] = int(n_pseudo)
        result["confidence_threshold"] = threshold
        save_results(out_path, result)
        append_run_log(config.PIPELINE_DIR, result)
        log.info(f"  {run_name} → val={result['best_val_macro_f1']:.4f} "
                 f"test={result['test']['macro_f1']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    train_df, val_df, test_df = load_data()
    ckpt_dir = find_checkpoint(BASE_RUN)
    log.info(f"  Base model: {BASE_RUN} → {ckpt_dir}")
    log.info(f"  Device: {DEVICE}")

    log.info("\n--- 1. Threshold tuning ---")
    run_threshold_tuning(ckpt_dir, val_df, test_df)

    log.info("\n--- 2. Temperature scaling ---")
    run_temperature_scaling(ckpt_dir, val_df, test_df)

    log.info("\n--- 3. Calibrated threshold ---")
    run_calibrated_threshold(val_df, test_df)

    log.info("\n--- 4. DAPT → fine-tune ---")
    run_dapt(train_df, val_df, test_df)

    log.info("\n--- 5. Pseudo-labeling ---")
    run_pseudo_labeling(ckpt_dir, train_df, val_df, test_df)

    log.info("\nAll post-hoc experiments done.")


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
