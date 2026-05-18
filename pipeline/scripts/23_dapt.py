"""
23_dapt.py
Domain-Adaptive Pre-Training (DAPT) of LVBERT on unlabeled Delfi social media text.

Step 1 — MLM pre-training:
  Continue LVBERT's masked language model pre-training on the 47,555 unlabeled rows
  from lv_flagged_for_labeling.csv (all rows without a label annotation).
  Uses standard MLM with 15% masking probability.
  Saves the DAPT checkpoint to models/lvbert_dapt_pretrained/.

Step 2 — Fine-tuning:
  Fine-tune the DAPT checkpoint for hate speech classification using the same
  hyperparameters as the best baseline (lr=2e-5, weighted CE, max_length=128).
  Saves to models/lvbert_dapt_finetuned/.
  Evaluates on val and test sets.

Reference: Gururangan et al. (2020) "Don't Stop Pretraining".
"""
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import (
    load_csv, preprocess_text, get_class_weights,
    TextDataset, run_transformer_config,
    save_results, append_run_log, fp16_ok,
)

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments, Trainer,
)

log = logging.getLogger(__name__)


# ── MLM dataset ───────────────────────────────────────────────────────────────

class MLMDataset(Dataset):
    """Tokenises raw texts for MLM (no labels)."""

    def __init__(self, texts: list, tokenizer, max_length: int):
        enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None,
        )
        self.input_ids      = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids":      torch.tensor(self.input_ids[idx],      dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx],  dtype=torch.long),
        }


# ── Step 1: DAPT MLM pre-training ────────────────────────────────────────────

def run_dapt(unlabeled_texts: list, dapt_dir: Path):
    if (dapt_dir / "config.json").exists():
        log.info(f"  DAPT checkpoint exists at {dapt_dir} — skipping pre-training.")
        return

    log.info(f"  Starting DAPT on {len(unlabeled_texts)} unlabeled texts ...")
    tokenizer = AutoTokenizer.from_pretrained(config.LVBERT_MODEL)
    model     = AutoModelForMaskedLM.from_pretrained(config.LVBERT_MODEL)

    dataset = MLMDataset(unlabeled_texts, tokenizer, config.MAX_SEQ_LEN)
    log.info(f"  Dataset size: {len(dataset)} tokenised examples")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )

    use_fp16 = fp16_ok()
    args = TrainingArguments(
        output_dir=str(dapt_dir),
        num_train_epochs=3,
        per_device_train_batch_size=32,
        learning_rate=5e-5,
        warmup_ratio=0.06,
        weight_decay=0.01,
        save_strategy="epoch",
        logging_steps=200,
        fp16=use_fp16,
        bf16=False,
        seed=42,
        dataloader_num_workers=0,
        report_to="none",
        save_total_limit=1,
        load_best_model_at_end=False,  # no eval dataset for MLM
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(str(dapt_dir))
    tokenizer.save_pretrained(str(dapt_dir))
    log.info(f"  DAPT checkpoint saved to {dapt_dir}")


# ── Step 2: Fine-tune DAPT checkpoint ────────────────────────────────────────

def run_dapt_finetune(dapt_dir: Path) -> dict:
    finetuned_dir = config.MODELS_DIR / "lvbert_dapt_finetuned"

    train_df = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val_df   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test_df  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train_df, val_df, test_df]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)

    tokenizer = AutoTokenizer.from_pretrained(config.LVBERT_MODEL)

    class_weights = get_class_weights(train_df["label"].tolist())
    steps_per_epoch = max(1, len(train_df) // config.TRAIN_BATCH_SIZE)
    eval_steps      = max(1, steps_per_epoch // 2)

    train_ds = TextDataset(train_df["text"], train_df["label"], tokenizer, config.MAX_SEQ_LEN)
    val_ds   = TextDataset(val_df["text"],   val_df["label"],   tokenizer, config.MAX_SEQ_LEN)
    test_ds  = TextDataset(test_df["text"],  test_df["label"],  tokenizer, config.MAX_SEQ_LEN)

    # Use the DAPT checkpoint as starting point instead of the original LVBERT
    result = run_transformer_config(
        model_name=str(dapt_dir),       # load from local DAPT checkpoint
        run_name="lvbert_dapt_finetuned",
        train_data=f"lv_train ({len(train_df)} rows) from DAPT checkpoint",
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        val_labels=val_df["label"].tolist(),
        test_labels=test_df["label"].tolist(),
        class_weights=class_weights,
        output_dir=finetuned_dir,
        lr=2e-5,
        epochs=5,
        warmup_ratio=0.10,
        patience=3,
        eval_steps=eval_steps,
        use_fp16=fp16_ok(),
        extra_hyperparams={"dapt_base": str(dapt_dir),
                           "dapt_unlabeled_size": "47555"},
    )
    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    out_path = config.RESULTS_DIR / "dapt_finetuned.json"
    if out_path.exists():
        log.info("dapt_finetuned.json already exists — skipping.")
        return

    # Load unlabeled texts from the Delfi source CSV
    source_df = load_csv(config.SOURCE_CSV)
    # Rows where label is NaN are the unlabeled examples
    unlabeled_df = source_df[source_df["label"].isna()].copy()
    log.info(f"  Unlabeled rows available for DAPT: {len(unlabeled_df)}")

    unlabeled_texts = unlabeled_df["text"].astype(str).apply(preprocess_text).tolist()

    dapt_dir = config.MODELS_DIR / "lvbert_dapt_pretrained"

    # Step 1: MLM pre-training
    run_dapt(unlabeled_texts, dapt_dir)

    # Step 2: Fine-tune from DAPT checkpoint
    log.info("\n  === Fine-tuning DAPT checkpoint for classification ===")
    result = run_dapt_finetune(dapt_dir)

    log.info(f"\n  DAPT fine-tuned: val macro-F1={result['best_val_macro_f1']:.4f} "
             f"test macro-F1={result['test']['macro_f1']:.4f} "
             f"F1-hate={result['test']['f1_hate']:.4f}")

    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)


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
