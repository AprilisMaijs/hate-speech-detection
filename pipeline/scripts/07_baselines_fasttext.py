"""
07_baselines_fasttext.py
fastText supervised classification baseline with hyperparameter grid search.

Windows install: pip install fasttext-wheel
Linux/Mac:       pip install fasttext
"""
import logging
import sys
import traceback
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv, preprocess_text, compute_metrics_dict, save_results, append_run_log

log = logging.getLogger(__name__)


def to_fasttext_format(texts, labels) -> str:
    """Convert lists of texts and labels to fastText training format."""
    lines = []
    for t, l in zip(texts, labels):
        clean = preprocess_text(str(t)).replace("\n", " ").strip()
        lines.append(f"__label__{int(l)} {clean}")
    return "\n".join(lines)


def main():
    out_path = config.RESULTS_DIR / "baselines_fasttext.json"
    if out_path.exists():
        log.info("baselines_fasttext.json already exists — skipping.")
        return

    try:
        import fasttext
    except ImportError:
        log.warning(
            "fasttext not installed — skipping fastText baseline.\n"
            "  Windows: pip install fasttext-wheel\n"
            "  Linux/Mac: pip install fasttext\n"
            "  Writing placeholder result file."
        )
        save_results(out_path, {"run_name": "fasttext_best", "model": "fasttext",
                                "skipped": True, "reason": "fasttext not installed",
                                "test": {"macro_f1": None}})
        return

    train = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train, val, test]:
        df["label"] = df["label"].astype(int)

    y_val  = val["label"].tolist()
    y_test = test["label"].tolist()

    # Write temp files (fastText requires files on disk)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f_train:
        f_train.write(to_fasttext_format(train["text"], train["label"]))
        train_file = f_train.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f_val:
        f_val.write(to_fasttext_format(val["text"], val["label"]))
        val_file = f_val.name

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f_test:
        f_test.write(to_fasttext_format(test["text"], test["label"]))
        test_file = f_test.name

    # ── Hyperparameter grid ───────────────────────────────────────────────
    param_grid = [
        {"lr": lr, "epoch": ep}
        for lr  in [0.05, 0.1, 0.5, 1.0]
        for ep  in [25, 50, 100]
    ]

    best_val_f1  = -1.0
    best_params  = None
    best_model   = None
    all_results  = []

    model_dir = config.MODELS_DIR / "fasttext"
    model_dir.mkdir(parents=True, exist_ok=True)

    for params in param_grid:
        model = fasttext.train_supervised(
            input=train_file,
            lr=params["lr"],
            epoch=params["epoch"],
            wordNgrams=2,
            dim=300,
            loss="softmax",
            verbose=0,
        )
        val_preds = [int(model.predict(line)[0][0].replace("__label__", ""))
                     for line in open(val_file, encoding="utf-8").read().splitlines()
                     if line.strip()]
        # align lengths (fasttext skips empty lines)
        if len(val_preds) != len(y_val):
            log.warning(f"  Prediction count mismatch: {len(val_preds)} vs {len(y_val)}")
            continue

        val_f1 = compute_metrics_dict(y_val, val_preds)["macro_f1"]
        all_results.append({"params": params, "val_macro_f1": val_f1})
        log.info(f"  lr={params['lr']} ep={params['epoch']} → val macro-F1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_params = params
            best_model  = model

    # ── Evaluate best model on test ───────────────────────────────────────
    test_preds = [int(best_model.predict(line)[0][0].replace("__label__", ""))
                  for line in open(test_file, encoding="utf-8").read().splitlines()
                  if line.strip()]
    val_preds_best = [int(best_model.predict(line)[0][0].replace("__label__", ""))
                      for line in open(val_file, encoding="utf-8").read().splitlines()
                      if line.strip()]

    result = {
        "run_name":          "fasttext_best",
        "model":             "fasttext",
        "train_data":        f"lv_train ({len(train)} rows)",
        "hyperparameters":   {**best_params, "wordNgrams": 2, "dim": 300},
        "best_val_macro_f1": best_val_f1,
        "val":               compute_metrics_dict(y_val,  val_preds_best),
        "test":              compute_metrics_dict(y_test, test_preds),
        "grid_search":       all_results,
    }

    best_model.save_model(str(model_dir / "fasttext_best.bin"))
    log.info(f"  Best params: {best_params} | val macro-F1={best_val_f1:.4f}")
    log.info(f"  Test macro-F1: {result['test']['macro_f1']:.4f}")

    save_results(out_path, result)
    append_run_log(config.PIPELINE_DIR, result)

    # Cleanup temp files
    for f in [train_file, val_file, test_file]:
        try:
            Path(f).unlink()
        except Exception:
            pass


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
