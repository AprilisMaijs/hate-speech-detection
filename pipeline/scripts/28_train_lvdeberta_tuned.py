"""
28_train_lvdeberta_tuned.py
Targeted hyperparameter search for AiLab-IMCS-UL/lv-deberta-base, which
underperformed in script 27 (best test macro-F1 = 0.52 vs. lv-roberta 0.66).

DeBERTa-v3 is known to require special treatment compared to BERT/RoBERTa:
  1. Much lower learning rates (5e-6, 2e-6) — the model is sensitive to LR
  2. Mean pooling over token embeddings instead of CLS-token pooling
     (DeBERTa uses RTD pre-training like ELECTRA; CLS is less informative)
  3. Layer-wise LR decay (LLRD) — lower LR for early layers, higher for top
  4. Combination of the above with focal loss

Configs (8 total):
  A. Low-LR sweep        : lr=5e-6, lr=2e-6  (standard CLS head, weighted CE)
  B. Mean-pooling        : lr=1e-5, lr=5e-6  (custom pooling head)
  C. LLRD                : base_lr=5e-5, decay=0.9  (per-layer optimizer groups)
  D. Mean-pool + focal   : lr=5e-6  (mean pooling + focal loss)
  E. LLRD + mean-pool    : base_lr=5e-5  (both tricks together)

Outputs:  results/sweep_lvdeberta_tuned_*.json
Models:   models/lvdeberta_tuned_*/

Run standalone:
  python3 scripts/28_train_lvdeberta_tuned.py

Idempotent: skips runs whose output JSON already exists.
"""
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    TextDataset,
    append_run_log,
    compute_metrics_dict,
    fp16_ok,
    get_class_weights,
    hf_compute_metrics,
    load_csv,
    make_training_args,
    preprocess_text,
    save_results,
)

log = logging.getLogger(__name__)

MODEL_NAME = "AiLab-IMCS-UL/lv-deberta-base"
MODEL_KEY  = "lvdeberta_tuned"
FOCAL_GAMMA = 2.0
LLRD_DECAY  = 0.9


# ── Mean-pooling classifier ───────────────────────────────────────────────────

class DebertaMeanPoolClassifier(nn.Module):
    """
    DeBERTa encoder with mean-pooled sequence representation instead of the
    default CLS-token ContextPooler. Mean pooling better suits DeBERTa's
    RTD pre-training objective (similar to ELECTRA).
    """

    def __init__(self, model_name: str, num_labels: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(model_name, ignore_mismatched_sizes=True)
        hidden_size     = self.encoder.config.hidden_size
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels
        # expose config so HF Trainer can introspect it
        self.config     = self.encoder.config

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None, **kwargs):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        hidden = outputs.last_hidden_state          # (B, L, H)
        mask   = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)            # (B, num_labels)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


# ── Trainers ──────────────────────────────────────────────────────────────────

class WeightedCETrainer(Trainer):
    """Weighted cross-entropy loss."""

    def __init__(self, class_weights: list, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._weights = torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        loss    = F.cross_entropy(logits, labels,
                                  weight=self._weights.to(logits.device))
        return (loss, outputs) if return_outputs else loss


class FocalLossTrainer(Trainer):
    """Focal loss (γ=2, α=class weights)."""

    def __init__(self, class_weights: list, gamma: float = 2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._alpha = torch.tensor(class_weights, dtype=torch.float)
        self._gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits

        alpha       = self._alpha.to(logits.device)
        log_probs   = F.log_softmax(logits, dim=-1)
        probs       = torch.exp(log_probs)
        labels_flat = labels.view(-1)
        log_p       = log_probs.view(-1, logits.size(-1))
        p           = probs.view(-1, logits.size(-1))
        p_t         = p.gather(1, labels_flat.unsqueeze(1)).squeeze(1)
        focal       = (1 - p_t) ** self._gamma
        alpha_t     = alpha[labels_flat]
        ce_loss     = F.nll_loss(log_p, labels_flat, reduction="none")
        loss        = (alpha_t * focal * ce_loss).mean()

        return (loss, outputs) if return_outputs else loss


class LLRDTrainer(Trainer):
    """
    Trainer that builds a per-layer-group AdamW optimizer implementing
    Layer-wise Learning Rate Decay (LLRD). Lower layers get smaller LR.
    Weighted cross-entropy loss.
    """

    def __init__(self, class_weights: list, base_lr: float,
                 decay: float = 0.9, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._weights = torch.tensor(class_weights, dtype=torch.float)
        self._base_lr = base_lr
        self._decay   = decay

    def create_optimizer(self):
        model      = self.model
        decay      = self._decay
        base_lr    = self._base_lr

        # Identify the number of transformer layers
        # DeBERTa-v3: model.deberta.encoder.layer (list)
        try:
            num_layers = model.config.num_hidden_layers
        except AttributeError:
            num_layers = 12  # safe default

        # Build named param groups
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        groups   = []

        def add_group(params, lr):
            wd_params  = [p for n, p in params if not any(nd in n for nd in no_decay)]
            nwd_params = [p for n, p in params if     any(nd in n for nd in no_decay)]
            if wd_params:
                groups.append({"params": wd_params,  "lr": lr, "weight_decay": 0.01})
            if nwd_params:
                groups.append({"params": nwd_params, "lr": lr, "weight_decay": 0.00})

        # Classifier / pooler — full base_lr
        add_group(
            [(n, p) for n, p in model.named_parameters()
             if any(k in n for k in ("classifier", "pooler"))],
            base_lr,
        )

        # Transformer layers — decaying LR from top to bottom
        for layer_idx in range(num_layers - 1, -1, -1):
            layer_lr = base_lr * (decay ** (num_layers - 1 - layer_idx))
            add_group(
                [(n, p) for n, p in model.named_parameters()
                 if f".layer.{layer_idx}." in n],
                layer_lr,
            )

        # Embeddings — smallest LR
        emb_lr = base_lr * (decay ** num_layers)
        add_group(
            [(n, p) for n, p in model.named_parameters() if "embeddings" in n],
            emb_lr,
        )

        self.optimizer = AdamW(groups)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        loss    = F.cross_entropy(logits, labels,
                                  weight=self._weights.to(logits.device))
        return (loss, outputs) if return_outputs else loss


# ── Shared evaluation helper ──────────────────────────────────────────────────

def evaluate(trainer: Trainer, val_ds, test_ds, val_labels, test_labels,
             run_name: str, model_name: str, train_data: str,
             hyperparams: dict, out_path: Path):
    val_out    = trainer.predict(val_ds)
    test_out   = trainer.predict(test_ds)
    val_preds  = np.argmax(val_out.predictions,  axis=-1)
    test_preds = np.argmax(test_out.predictions, axis=-1)

    val_m  = compute_metrics_dict(val_labels,  val_preds)
    test_m = compute_metrics_dict(test_labels, test_preds)

    result = {
        "run_name":          run_name,
        "model":             model_name,
        "train_data":        train_data,
        "hyperparameters":   hyperparams,
        "best_val_macro_f1": val_m["macro_f1"],
        "val":               val_m,
        "test":              test_m,
    }
    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)
    log.info(f"  {run_name} → val={val_m['macro_f1']:.4f} test={test_m['macro_f1']:.4f}")
    return result


# ── Config runners ────────────────────────────────────────────────────────────

def run_low_lr(train_df, val_df, test_df, class_weights,
               val_labels, test_labels, eval_steps, use_fp16):
    """Group A: standard CLS head with very low LR (5e-6, 2e-6)."""
    configs = [
        ("lr5e6", 5e-6, 15, 0.20, 5),
        ("lr2e6", 2e-6, 15, 0.20, 5),
    ]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds  = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds    = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    for suffix, lr, epochs, warmup, patience in configs:
        run_name = f"{MODEL_KEY}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} warmup={warmup} ===")
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)
        args  = make_training_args(config.MODELS_DIR / run_name,
                                   lr, epochs, warmup, eval_steps, use_fp16)
        trainer = WeightedCETrainer(
            class_weights=class_weights,
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=hf_compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
        )
        trainer.train()
        trainer.save_model(str(config.MODELS_DIR / run_name))
        AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(
            str(config.MODELS_DIR / run_name))

        evaluate(trainer, val_ds, test_ds, val_labels, test_labels,
                 run_name, MODEL_NAME, f"lv_train ({len(train_df)} rows)",
                 {"lr": lr, "epochs": epochs, "warmup_ratio": warmup,
                  "patience": patience, "pooling": "cls", "loss": "weighted_ce",
                  "class_weights": class_weights},
                 out_path)


def run_meanpool(train_df, val_df, test_df, class_weights,
                 val_labels, test_labels, eval_steps, use_fp16):
    """Group B: mean pooling over token embeddings, lr ∈ {1e-5, 5e-6}."""
    configs = [
        ("meanpool_lr1e5", 1e-5, 15, 0.20, 5),
        ("meanpool_lr5e6", 5e-6, 15, 0.20, 5),
    ]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds  = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds    = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    for suffix, lr, epochs, warmup, patience in configs:
        run_name = f"{MODEL_KEY}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} pooling=mean ===")
        model = DebertaMeanPoolClassifier(MODEL_NAME, num_labels=3)
        args  = make_training_args(config.MODELS_DIR / run_name,
                                   lr, epochs, warmup, eval_steps, use_fp16)
        trainer = WeightedCETrainer(
            class_weights=class_weights,
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=hf_compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
        )
        trainer.train()
        trainer.save_model(str(config.MODELS_DIR / run_name))
        tokenizer.save_pretrained(str(config.MODELS_DIR / run_name))

        evaluate(trainer, val_ds, test_ds, val_labels, test_labels,
                 run_name, MODEL_NAME, f"lv_train ({len(train_df)} rows)",
                 {"lr": lr, "epochs": epochs, "warmup_ratio": warmup,
                  "patience": patience, "pooling": "mean", "loss": "weighted_ce",
                  "class_weights": class_weights},
                 out_path)


def run_llrd(train_df, val_df, test_df, class_weights,
             val_labels, test_labels, eval_steps, use_fp16):
    """Group C: layer-wise LR decay (base_lr=5e-5, decay=0.9)."""
    configs = [
        # suffix,        base_lr, decay, epochs, warmup, patience, mean_pool
        ("llrd",         5e-5,    0.9,   15,     0.20,   5,        False),
        ("llrd_meanpool", 5e-5,   0.9,   15,     0.20,   5,        True),
    ]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds  = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds    = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    for suffix, base_lr, decay, epochs, warmup, patience, mean_pool in configs:
        run_name = f"{MODEL_KEY}_{suffix}"
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        pooling_str = "mean" if mean_pool else "cls"
        log.info(f"  === {run_name} | base_lr={base_lr} decay={decay} "
                 f"epochs={epochs} pooling={pooling_str} LLRD ===")

        if mean_pool:
            model = DebertaMeanPoolClassifier(MODEL_NAME, num_labels=3)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)

        args = make_training_args(config.MODELS_DIR / run_name,
                                  base_lr, epochs, warmup, eval_steps, use_fp16)
        trainer = LLRDTrainer(
            class_weights=class_weights,
            base_lr=base_lr, decay=decay,
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=val_ds,
            compute_metrics=hf_compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
        )
        trainer.train()
        trainer.save_model(str(config.MODELS_DIR / run_name))
        tokenizer.save_pretrained(str(config.MODELS_DIR / run_name))

        evaluate(trainer, val_ds, test_ds, val_labels, test_labels,
                 run_name, MODEL_NAME, f"lv_train ({len(train_df)} rows)",
                 {"base_lr": base_lr, "llrd_decay": decay, "epochs": epochs,
                  "warmup_ratio": warmup, "patience": patience,
                  "pooling": pooling_str, "loss": "weighted_ce",
                  "class_weights": class_weights},
                 out_path)


def run_focal_meanpool(train_df, val_df, test_df, class_weights,
                       val_labels, test_labels, eval_steps, use_fp16):
    """Group D: mean pooling + focal loss, lr=5e-6."""
    run_name = f"{MODEL_KEY}_meanpool_focal_lr5e6"
    out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
    if out_path.exists():
        log.info(f"  {run_name}: already done, skipping.")
        return

    lr, epochs, warmup, patience = 5e-6, 15, 0.20, 5
    log.info(f"  === {run_name} | lr={lr} epochs={epochs} pooling=mean focal ===")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds  = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds    = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds   = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    model = DebertaMeanPoolClassifier(MODEL_NAME, num_labels=3)
    args  = make_training_args(config.MODELS_DIR / run_name,
                               lr, epochs, warmup, eval_steps, use_fp16)
    trainer = FocalLossTrainer(
        class_weights=class_weights, gamma=FOCAL_GAMMA,
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()
    trainer.save_model(str(config.MODELS_DIR / run_name))
    tokenizer.save_pretrained(str(config.MODELS_DIR / run_name))

    evaluate(trainer, val_ds, test_ds, val_labels, test_labels,
             run_name, MODEL_NAME, f"lv_train ({len(train_df)} rows)",
             {"lr": lr, "epochs": epochs, "warmup_ratio": warmup,
              "patience": patience, "pooling": "mean",
              "loss": f"focal(gamma={FOCAL_GAMMA})",
              "class_weights": class_weights},
             out_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    log.info(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    class_weights = get_class_weights(train_df["label"].tolist())
    val_labels    = val_df["label"].tolist()
    test_labels   = test_df["label"].tolist()
    use_fp16      = fp16_ok()

    steps_per_epoch = max(1, len(train_df) // 16)
    eval_steps      = max(1, steps_per_epoch // 2)

    log.info(f"  Class weights: {class_weights}")
    log.info(f"  eval_steps={eval_steps} | fp16={use_fp16}")
    log.info(f"  Model: {MODEL_NAME}")
    log.info(f"  Running 7 configs for lv-deberta-base (targeted tuning)")

    # A: very low LR
    log.info("\n--- Group A: Low-LR sweep (5e-6, 2e-6) ---")
    run_low_lr(train_df, val_df, test_df, class_weights,
               val_labels, test_labels, eval_steps, use_fp16)

    # B: mean pooling
    log.info("\n--- Group B: Mean pooling (lr=1e-5, lr=5e-6) ---")
    run_meanpool(train_df, val_df, test_df, class_weights,
                 val_labels, test_labels, eval_steps, use_fp16)

    # C: LLRD (with and without mean pooling)
    log.info("\n--- Group C: LLRD (base_lr=5e-5, decay=0.9) ---")
    run_llrd(train_df, val_df, test_df, class_weights,
             val_labels, test_labels, eval_steps, use_fp16)

    # D: mean pool + focal
    log.info("\n--- Group D: Mean pooling + focal loss (lr=5e-6) ---")
    run_focal_meanpool(train_df, val_df, test_df, class_weights,
                       val_labels, test_labels, eval_steps, use_fp16)

    log.info("\nAll lv-deberta tuning configs complete.")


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
