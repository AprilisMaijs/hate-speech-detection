"""
Shared utilities for pipeline.
Imported by all training scripts via:  sys.path.insert(0, str(Path(__file__).parent.parent))
"""
import json
import re
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback


# ── Text preprocessing ────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Basic cleaning for Latvian social-media text."""
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)    # URLs
    text = re.sub(r"@\w+", " ", text)               # @mentions
    text = re.sub(r"#(\w+)", r"\1", text)            # keep hashtag word, drop #
    text = re.sub(r"\d+", " ", text)                 # numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Class weights ─────────────────────────────────────────────────────────────

def get_class_weights(labels) -> list:
    """Return balanced class weights as a list of 3 floats (one per label)."""
    arr = np.array([int(l) for l in labels])
    classes = np.unique(arr)
    weights = compute_class_weight("balanced", classes=classes, y=arr)
    full = np.ones(3, dtype=np.float32)
    for c, w in zip(classes, weights):
        full[int(c)] = float(w)
    return full.tolist()


# ── Evaluation metrics ────────────────────────────────────────────────────────

def compute_metrics_dict(labels, preds) -> dict:
    """Compute all evaluation metrics and return as a plain dict."""
    labels = [int(l) for l in labels]
    preds  = [int(p) for p in preds]
    per_f1 = f1_score(labels, preds, average=None, zero_division=0, labels=[0, 1, 2])
    return {
        "macro_f1":        round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_recall":    round(float(recall_score(labels, preds, average="macro", zero_division=0)), 4),
        "accuracy":        round(float(accuracy_score(labels, preds)), 4),
        "f1_neutral":      round(float(per_f1[0]), 4),
        "f1_offensive":    round(float(per_f1[1]), 4),
        "f1_hate":         round(float(per_f1[2]), 4),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def hf_compute_metrics(eval_pred):
    """Macro-F1 callback for HuggingFace Trainer (used for early stopping)."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def save_results(path, data: dict):
    """Save dict as UTF-8 JSON, creating parent dirs as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Saved → {p}")


def append_run_log(pipeline_dir: Path, data: dict):
    """Append one result record to results/run_log.jsonl."""
    log_path = pipeline_dir / "results" / "run_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def load_csv(path, required_cols=None):
    """Load a CSV with stripped column names and UTF-8 encoding."""
    import pandas as pd
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = df.columns.str.strip()
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns {missing} in {path}. Found: {df.columns.tolist()}")
    return df


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class TextDataset(torch.utils.data.Dataset):
    """Tokenises a list of texts and pairs them with integer labels."""

    def __init__(self, texts, labels, tokenizer, max_length: int):
        enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )
        self.input_ids      = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.token_type_ids = enc.get("token_type_ids", None)   # BERT-style only
        self.labels = [int(l) for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "input_ids":      torch.tensor(self.input_ids[idx],     dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels":         torch.tensor(self.labels[idx],         dtype=torch.long),
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = torch.tensor(self.token_type_ids[idx], dtype=torch.long)
        return item


# ── Weighted cross-entropy Trainer ────────────────────────────────────────────

class WeightedTrainer(Trainer):
    """HuggingFace Trainer with inverse-frequency weighted cross-entropy loss."""

    def __init__(self, class_weights: list, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cw = torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # pop keys not expected by the model
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits
        loss_fn = nn.CrossEntropyLoss(weight=self._cw.to(logits.device))
        loss    = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


# ── TrainingArguments factory ─────────────────────────────────────────────────

def make_training_args(
    output_dir,
    lr: float,
    epochs: int,
    warmup_ratio: float,
    eval_steps: int,
    use_fp16: bool,
) -> TrainingArguments:
    """Return standard TrainingArguments (Windows-safe: num_workers=0)."""
    common = dict(
        output_dir=str(output_dir),
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        warmup_ratio=warmup_ratio,
        weight_decay=0.01,
        save_steps=eval_steps,
        eval_steps=eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        fp16=use_fp16,
        bf16=False,
        seed=42,
        dataloader_num_workers=0,   # must be 0 on Windows
        report_to="none",
        logging_steps=eval_steps,
        save_total_limit=2,
    )
    # transformers >= 4.40 uses eval_strategy; older uses evaluation_strategy
    try:
        return TrainingArguments(**common, eval_strategy="steps", save_strategy="steps")
    except TypeError:
        return TrainingArguments(**common, evaluation_strategy="steps", save_strategy="steps")


# ── Full train + evaluate helper ──────────────────────────────────────────────

def run_transformer_config(
    model_name: str,
    run_name: str,
    train_data: str,
    train_ds,
    val_ds,
    test_ds,
    val_labels: list,
    test_labels: list,
    class_weights: list,
    output_dir: Path,
    lr: float,
    epochs: int,
    warmup_ratio: float,
    patience: int,
    eval_steps: int,
    use_fp16: bool,
    freeze_encoder: bool = False,
    extra_hyperparams: dict = None,
) -> dict:
    """
    Train one transformer config and return a fully-populated results dict.
    Saves the best checkpoint to output_dir.
    """
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )

    if freeze_encoder:
        for name, param in model.named_parameters():
            if "classifier" not in name and "pooler" not in name:
                param.requires_grad = False

    args = make_training_args(output_dir, lr, epochs, warmup_ratio, eval_steps, use_fp16)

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
    # Save final model + tokenizer to output_dir root so analysis can load it directly
    trainer.save_model(str(output_dir))
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(model_name).save_pretrained(str(output_dir))

    val_out  = trainer.predict(val_ds)
    test_out = trainer.predict(test_ds)
    val_preds  = np.argmax(val_out.predictions,  axis=-1)
    test_preds = np.argmax(test_out.predictions, axis=-1)

    val_metrics  = compute_metrics_dict(val_labels,  val_preds)
    test_metrics = compute_metrics_dict(test_labels, test_preds)

    hp = {"lr": lr, "warmup_ratio": warmup_ratio, "max_epochs": epochs,
          "patience": patience, "freeze_encoder": freeze_encoder,
          "class_weights": class_weights}
    if extra_hyperparams:
        hp.update(extra_hyperparams)

    return {
        "run_name":          run_name,
        "model":             model_name,
        "train_data":        train_data,
        "hyperparameters":   hp,
        "best_val_macro_f1": val_metrics["macro_f1"],
        "val":               val_metrics,
        "test":              test_metrics,
    }


# ── CUDA helpers ──────────────────────────────────────────────────────────────

def cuda_available() -> bool:
    return torch.cuda.is_available()


def fp16_ok() -> bool:
    """True when running on a CUDA GPU that supports fp16."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 7   # Volta and later
