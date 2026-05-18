"""
16_train_focal.py
Train LVBERT and XLM-R with Focal Loss (γ=2, α=class_weights).
Focal loss reduces relative loss for well-classified examples and focuses
training on hard examples — useful for class imbalance.
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, get_class_weights, TextDataset,
    hf_compute_metrics, make_training_args, compute_metrics_dict,
    save_results, append_run_log, fp16_ok,
)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, EarlyStoppingCallback,
)

log = logging.getLogger(__name__)

FOCAL_GAMMA = 2.0

CONFIGS = [
    ("lvbert", config.LVBERT_MODEL, "lvbert_focal", 2e-5, 5,  0.10, 3),
    ("xlmr",   config.XLMR_MODEL,  "xlmr_focal",   1e-5, 10, 0.20, 5),
]


class FocalLossTrainer(Trainer):
    """HuggingFace Trainer using Focal Loss."""

    def __init__(self, class_weights: list, gamma: float = 2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._alpha = torch.tensor(class_weights, dtype=torch.float)
        self._gamma = gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs.pop("num_items_in_batch", None)
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits

        alpha = self._alpha.to(logits.device)
        log_probs = F.log_softmax(logits, dim=-1)
        probs     = torch.exp(log_probs)

        # Gather true-class probs
        labels_flat = labels.view(-1)
        log_p = log_probs.view(-1, logits.size(-1))
        p     = probs.view(-1, logits.size(-1))

        # Per-sample focal weight
        p_t   = p.gather(1, labels_flat.unsqueeze(1)).squeeze(1)
        focal = (1 - p_t) ** self._gamma

        # Alpha weighting
        alpha_t = alpha[labels_flat]

        ce_loss = F.nll_loss(log_p, labels_flat, reduction="none")
        loss    = (alpha_t * focal * ce_loss).mean()

        return (loss, outputs) if return_outputs else loss


def main():
    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])

    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    class_weights = get_class_weights(train_df["label"].tolist())
    log.info(f"  Class weights (focal alpha): {class_weights}")

    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    val_labels  = val_df["label"].tolist()
    test_labels = test_df["label"].tolist()
    use_fp16    = fp16_ok()

    for model_key, model_name, run_name, lr, epochs, warmup, patience in CONFIGS:
        out_path = config.RESULTS_DIR / f"sweep_{run_name}.json"
        if out_path.exists():
            log.info(f"  {run_name}: already done, skipping.")
            continue

        log.info(f"  === {run_name} | lr={lr} epochs={epochs} gamma={FOCAL_GAMMA} ===")

        tok = AutoTokenizer.from_pretrained(model_name)
        train_ds = TextDataset(train_df["text"], train_df["label"], tok, config.MAX_SEQ_LEN)
        val_ds   = TextDataset(val_df["text"],   val_df["label"],   tok, config.MAX_SEQ_LEN)
        test_ds  = TextDataset(test_df["text"],  test_df["label"],  tok, config.MAX_SEQ_LEN)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, ignore_mismatched_sizes=True
        )
        args = make_training_args(
            config.MODELS_DIR / run_name, lr, epochs, warmup, eval_steps, use_fp16
        )
        trainer = FocalLossTrainer(
            class_weights=class_weights,
            gamma=FOCAL_GAMMA,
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

        val_m  = compute_metrics_dict(val_labels,  val_preds)
        test_m = compute_metrics_dict(test_labels, test_preds)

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
