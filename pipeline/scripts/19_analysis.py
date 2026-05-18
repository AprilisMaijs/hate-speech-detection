"""
19_analysis.py
Consolidate all results, perform error analysis, run significance tests,
and write the thesis-ready RESULTS.md.
"""
import json
import logging
import sys
import traceback
from pathlib import Path

matplotlib_imported = False
try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend (Windows/headless safe)
    import matplotlib.pyplot as plt
    import seaborn as sns
    matplotlib_imported = True
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv, preprocess_text, compute_metrics_dict

import numpy as np
import pandas as pd
from scipy.stats import chi2

log = logging.getLogger(__name__)


# ── 1. Load all result JSONs ──────────────────────────────────────────────────

def load_all_results() -> list:
    """Load run_log.jsonl + all sweep_*.json / baselines_*.json / ensemble_results.json."""
    records = []

    # Primary: run_log.jsonl
    log_path = config.RESULTS_DIR / "run_log.jsonl"
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass

    # Fallback: individual JSON files
    seen_run_names = {r.get("run_name") for r in records}
    for json_file in sorted(config.RESULTS_DIR.glob("*.json")):
        if json_file.name == "run_log.jsonl":
            continue
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            # Could be a dict (single run) or dict-of-dicts (tfidf)
            if isinstance(data, dict) and "run_name" in data:
                if data["run_name"] not in seen_run_names:
                    records.append(data)
                    seen_run_names.add(data["run_name"])
            elif isinstance(data, list):
                # ensemble_results.json style: list of result dicts
                for item in data:
                    if isinstance(item, dict) and "run_name" in item:
                        if item["run_name"] not in seen_run_names:
                            records.append(item)
                            seen_run_names.add(item["run_name"])
            elif isinstance(data, dict):
                # tfidf style: {model_name: result_dict, ...}
                for v in data.values():
                    if isinstance(v, dict) and "run_name" in v:
                        if v["run_name"] not in seen_run_names:
                            records.append(v)
                            seen_run_names.add(v["run_name"])
        except Exception as e:
            log.warning(f"  Could not parse {json_file.name}: {e}")

    # Deduplicate by run_name — keep the last occurrence (most recent re-run wins)
    seen: dict = {}
    for r in records:
        rn = r.get("run_name")
        if rn:
            seen[rn] = r
    return list(seen.values())


def record_to_row(r: dict) -> dict:
    test = r.get("test") or {}
    val  = r.get("val")  or {}
    return {
        "run_name":       r.get("run_name", ""),
        "model":          r.get("model", ""),
        "train_data":     r.get("train_data", ""),
        "lr":             r.get("hyperparameters", {}).get("lr", ""),
        "val_macro_f1":   val.get("macro_f1",  ""),
        "test_macro_f1":  test.get("macro_f1", ""),
        "f1_neutral":     test.get("f1_neutral", ""),
        "f1_offensive":   test.get("f1_offensive", ""),
        "f1_hate":        test.get("f1_hate", ""),
        "accuracy":       test.get("accuracy", ""),
    }


# ── 2. Consolidated CSV + MD ──────────────────────────────────────────────────

def write_consolidated(records: list):
    rows = [record_to_row(r) for r in records]
    df   = pd.DataFrame(rows)

    # Sort by test macro-F1 descending
    df["_sort_key"] = pd.to_numeric(df["test_macro_f1"], errors="coerce").fillna(-1)
    df = df.sort_values("_sort_key", ascending=False).drop(columns=["_sort_key"])
    df = df.reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    csv_path = config.RESULTS_DIR / "consolidated_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    log.info(f"  Saved: {csv_path}")

    # Markdown table
    md_path = config.RESULTS_DIR / "consolidated_results.md"
    try:
        from tabulate import tabulate
        md_content = tabulate(df.values.tolist(), headers=df.columns.tolist(), tablefmt="github")
    except ImportError:
        md_content = df.to_markdown(index=False)
    md_path.write_text("# Consolidated Results\n\n" + md_content + "\n", encoding="utf-8")
    log.info(f"  Saved: {md_path}")

    return df


# ── 3. Error analysis ─────────────────────────────────────────────────────────

def error_analysis(records: list):
    """Load the best model checkpoint and predict on the test set."""
    if not records:
        return

    # Find best model by test macro-F1 (prefer trained transformers)
    transformer_runs = [r for r in records if r.get("test") and
                        r.get("model", "") not in ("fasttext", "") and
                        "TF-IDF" not in r.get("model", "")]
    if not transformer_runs:
        log.info("  No transformer results for error analysis.")
        return

    best = max(transformer_runs, key=lambda r: r["test"].get("macro_f1", 0))
    log.info(f"  Best model for error analysis: {best['run_name']} "
             f"(test F1={best['test']['macro_f1']:.4f})")

    # Find a loadable model dir — prefer root config.json, fall back to latest checkpoint subdir
    def find_loadable_dir(run_name: str):
        d = config.MODELS_DIR / run_name
        if not d.exists():
            return None
        if (d / "config.json").exists():
            return d
        # Look for checkpoint subdirectories
        ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        for ckpt in reversed(ckpts):
            if (ckpt / "config.json").exists():
                return ckpt
        return None

    model_dir = None
    for candidate in transformer_runs:
        d = find_loadable_dir(candidate["run_name"])
        if d is not None:
            best = candidate
            model_dir = d
            break

    if model_dir is None:
        log.warning("  No loadable model dir found — skipping error analysis.")
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    test_df["label"] = test_df["label"].astype(int)
    test_df["text"]  = test_df["text"].astype(str).apply(preprocess_text)

    import json as _json
    cfg = _json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tok_name = cfg.get("_name_or_path", config.LVBERT_MODEL)

    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    model     = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=3, ignore_mismatched_sizes=True
    ).to(DEVICE).eval()

    all_probs, all_preds = [], []
    with torch.no_grad():
        for i in range(0, len(test_df), 64):
            batch_texts = test_df["text"].iloc[i: i + 64].tolist()
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                            truncation=True, max_length=config.MAX_SEQ_LEN).to(DEVICE)
            logits = model(**enc).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()
            preds  = np.argmax(probs, axis=-1)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())

    label_names = config.LABEL_NAMES
    error_dir = config.RESULTS_DIR / "errors"
    error_dir.mkdir(exist_ok=True)

    # Misclassified
    rows = []
    for idx, (true, pred, prob) in enumerate(
        zip(test_df["label"], all_preds, all_probs)
    ):
        if true != pred:
            rows.append({
                "index":         idx,
                "text":          test_df["text"].iloc[idx],
                "true_label":    true,
                "true_name":     label_names[true],
                "pred_label":    pred,
                "pred_name":     label_names[pred],
                "prob_neutral":  round(prob[0], 4),
                "prob_offensive": round(prob[1], 4),
                "prob_hate":     round(prob[2], 4),
            })

    if rows:
        err_df = pd.DataFrame(rows)
        err_df.to_csv(error_dir / "misclassified.csv", index=False, encoding="utf-8")
        log.info(f"  Misclassified: {len(rows)}/{len(test_df)} saved.")

    # Confusion matrix heatmap
    if matplotlib_imported:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(test_df["label"], all_preds, labels=[0, 1, 2])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    xticklabels=list(label_names.values()),
                    yticklabels=list(label_names.values()))
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — {best['run_name']}")
        plt.tight_layout()
        plt.savefig(error_dir / "confusion_matrix.png", dpi=150)
        plt.close()
        log.info(f"  Confusion matrix saved.")


# ── 4. McNemar significance tests ────────────────────────────────────────────

def mcnemar_test(preds_a, preds_b, labels):
    """McNemar's test. Returns chi2 stat and p-value."""
    b = sum(1 for a, b_, l in zip(preds_a, preds_b, labels) if a == l and b_ != l)
    c = sum(1 for a, b_, l in zip(preds_a, preds_b, labels) if a != l and b_ == l)
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2_stat = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_value   = 1 - chi2.cdf(chi2_stat, df=1)
    return float(chi2_stat), float(p_value)


def significance_tests(records: list):
    """Run McNemar's test between the top-5 models."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    transformer_runs = [r for r in records if r.get("test") and
                        r.get("model", "") not in ("fasttext", "") and
                        "TF-IDF" not in r.get("model", "")]
    transformer_runs.sort(key=lambda r: r["test"].get("macro_f1", 0), reverse=True)
    top5 = transformer_runs[:5]

    if len(top5) < 2:
        log.info("  Fewer than 2 transformer models — skipping significance tests.")
        return

    test_df = load_csv(config.TEST_CSV, required_cols=["text", "label"])
    test_df["label"] = test_df["label"].astype(int)
    test_df["text"]  = test_df["text"].astype(str).apply(preprocess_text)
    test_labels = test_df["label"].tolist()

    def find_loadable_dir(run_name):
        d = config.MODELS_DIR / run_name
        if not d.exists():
            return None
        if (d / "config.json").exists():
            return d
        ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        for ckpt in reversed(ckpts):
            if (ckpt / "config.json").exists():
                return ckpt
        return None

    def get_preds(run):
        model_dir = find_loadable_dir(run["run_name"])
        if model_dir is None:
            return None
        import json as _json
        cfg = _json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tok_name = cfg.get("_name_or_path", config.LVBERT_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(tok_name)
        model     = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), num_labels=3, ignore_mismatched_sizes=True
        ).to(DEVICE).eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(test_df), 64):
                batch = test_df["text"].iloc[i: i + 64].tolist()
                enc   = tokenizer(batch, return_tensors="pt", padding=True,
                                  truncation=True, max_length=config.MAX_SEQ_LEN).to(DEVICE)
                p = torch.argmax(model(**enc).logits, dim=-1).cpu().tolist()
                preds.extend(p)
        return preds

    preds_cache = {}
    for run in top5:
        try:
            p = get_preds(run)
            if p is not None:
                preds_cache[run["run_name"]] = p
        except Exception as e:
            log.warning(f"  Could not load {run['run_name']}: {e}")

    sig_results = []
    names = list(preds_cache.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            chi2_stat, p_val = mcnemar_test(
                preds_cache[names[i]], preds_cache[names[j]], test_labels
            )
            sig_results.append({
                "model_a": names[i], "model_b": names[j],
                "chi2": round(chi2_stat, 4), "p_value": round(p_val, 4),
                "significant_005": p_val < 0.05,
            })

    save_path = config.RESULTS_DIR / "significance_tests.json"
    json.dump(sig_results, open(save_path, "w", encoding="utf-8"), indent=2)
    log.info(f"  Significance tests saved: {save_path}")
    for r in sig_results:
        sig_str = "SIGNIFICANT" if r["significant_005"] else "not significant"
        log.info(f"    {r['model_a']} vs {r['model_b']}: p={r['p_value']:.4f} ({sig_str})")


# ── 5. Thesis-ready RESULTS.md ────────────────────────────────────────────────

def write_results_md(records: list, consolidated_df: pd.DataFrame):
    """Write a structured RESULTS.md ready to paste into the thesis."""
    lines = ["# Experiment Results — 1000-sample LV Hate Speech Dataset\n"]

    # Dataset stats
    if config.TRAIN_CSV.exists() and config.VAL_CSV.exists() and config.TEST_CSV.exists():
        tr = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
        vl = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
        te = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
        total = len(tr) + len(vl) + len(te)
        lines.append("## Dataset\n")
        lines.append(f"- Total labeled: {total} | Train: {len(tr)} | Val: {len(vl)} | Test: {len(te)}")
        for lbl, name in config.LABEL_NAMES.items():
            n = int((tr["label"].astype(int) == lbl).sum())
            lines.append(f"- Train {name}: {n} ({100*n/len(tr):.1f}%)")
        lines.append("")

    # Helper: format table
    def fmt_row(r):
        return (f"| {r.get('run_name','')} | {r.get('model','')} | "
                f"{r.get('val_macro_f1','—')} | {r.get('test_macro_f1','—')} | "
                f"{r.get('f1_neutral','—')} | {r.get('f1_offensive','—')} | "
                f"{r.get('f1_hate','—')} |")

    header = ("| Run | Model | Val F1 | Test F1 | F1-neutral | F1-offensive | F1-hate |\n"
              "|---|---|---|---|---|---|---|")

    # Baseline section — match on model field, not run name (avoids catching "lvbert_lr1e5" etc.)
    _BASELINE_MODELS = {"fasttext"}
    baseline_runs = [r for r in records if (
        r.get("model", "").lower() in _BASELINE_MODELS or
        "TF-IDF" in r.get("model", "") or
        r.get("run_name", "").startswith("fasttext")
    )]
    if baseline_runs:
        baseline_runs.sort(key=lambda r: r.get("test", {}).get("macro_f1", 0), reverse=True)
        lines.append("## Baseline Results\n")
        lines.append(header)
        for r in baseline_runs:
            lines.append(fmt_row(record_to_row(r)))
        lines.append("")

    # EN model on LV section
    en_lv_runs = [r for r in records if "en_model" in r.get("run_name", "")]
    if en_lv_runs:
        lines.append("## English Model on LV→EN Translations (Zero-Shot)\n")
        lines.append(header)
        for r in en_lv_runs:
            lines.append(fmt_row(record_to_row(r)))
        lines.append("")

    # Transformer section (exclude baselines and ensemble)
    transformer_runs = [r for r in records if r.get("model", "") not in ("fasttext", "") and
                        "TF-IDF" not in r.get("model", "") and
                        r.get("test") and
                        "en_model" not in r.get("run_name", "") and
                        "ensemble" not in r.get("run_name", "").lower()]
    if transformer_runs:
        transformer_runs.sort(key=lambda r: r["test"].get("macro_f1", 0), reverse=True)
        lines.append("## Fine-tuned Transformer Results (sorted by test macro-F1)\n")
        lines.append(header)
        for r in transformer_runs:
            lines.append(fmt_row(record_to_row(r)))
        lines.append("")

    # Ensemble section — show top-5 combos as a table
    ens_runs = [r for r in records if "ensemble" in r.get("run_name", "").lower()]
    if ens_runs:
        ens_runs.sort(key=lambda r: r.get("test", {}).get("macro_f1", 0), reverse=True)
        lines.append("## Ensemble Results (top 5 by test macro-F1)\n")
        lines.append(header)
        for r in ens_runs[:5]:
            lines.append(fmt_row(record_to_row(r)))
        lines.append("")
        best_ens = ens_runs[0]
        t = best_ens.get("test", {})
        lines.append(f"**Best ensemble:** {best_ens.get('run_name', '')} — "
                     f"models: {best_ens.get('model', '')} — "
                     f"test macro-F1: {t.get('macro_f1', '—')}\n")

    # Key findings
    lines.append("## Key Findings\n")
    all_test = [(r.get("run_name", ""), r.get("test", {}).get("macro_f1", 0))
                for r in records if r.get("test")]
    if all_test:
        best_name, best_f1 = max(all_test, key=lambda x: x[1])
        worst_name, worst_f1 = min(all_test, key=lambda x: x[1])
        lines.append(f"- Best model: **{best_name}** (test macro-F1 = {best_f1:.4f})")
        lines.append(f"- Worst model: {worst_name} (test macro-F1 = {worst_f1:.4f})")
        lines.append(f"- Range: {worst_f1:.4f} – {best_f1:.4f}")

    out_path = config.RESULTS_DIR / "RESULTS.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"  Saved thesis-ready: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("Loading all results ...")
    records = load_all_results()
    log.info(f"  Found {len(records)} result records.")

    log.info("Writing consolidated results ...")
    consolidated_df = write_consolidated(records)

    log.info("Running error analysis ...")
    error_analysis(records)

    log.info("Running significance tests ...")
    try:
        significance_tests(records)
    except Exception as e:
        log.warning(f"  Significance tests failed: {e} — continuing.")

    log.info("Writing RESULTS.md ...")
    write_results_md(records, consolidated_df)

    log.info("Analysis complete.")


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
