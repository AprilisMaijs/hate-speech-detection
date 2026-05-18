"""
Generate a single leaderboard CSV from all result JSON files.
Excludes: ensemble runs, post-hoc adjustments (calibration, temperature, threshold tuning).
"""
import json
import csv
import os
from pathlib import Path

BASE = Path(__file__).parent

# Files to skip (post-hoc and ensemble)
SKIP_FILES = {
    # post-hoc
    "calibrated_threshold.json",
    "lvroberta_calibrated_threshold.json",
    "lvroberta_threshold.json",
    "lvroberta_temperature.json",
    "temperature_scaling.json",
    # ensemble
    "ensemble_v2_results.json",
    "ensemble_results.json",
    "stacked_ensemble.json",
    # summaries / non-result files
    "run_summary.json",
    "significance_tests.json",
}

# Map model path/name to a clean label
def clean_model(model_str):
    m = model_str or ""
    if "lv-roberta-base" in m:
        return "lv-roberta-base"
    if "lv-deberta-base" in m:
        return "lv-deberta-base"
    if "lvbert" in m.lower() and "dapt" in m.lower():
        return "lvbert (DAPT ckpt)"
    if "lvbert" in m.lower() and "lv-roberta" not in m.lower():
        return "AiLab-IMCS-UL/lvbert"
    if "lvroberta" in m.lower() and "dapt" in m.lower():
        return "lv-roberta-base (DAPT ckpt)"
    if "xlm-roberta-base" in m:
        return "xlm-roberta-base"
    if "bert-base-multilingual-cased" in m:
        return "mBERT"
    if "hatexplain" in m.lower():
        return "HateXplain (bert-base-uncased)"
    if "TF-IDF" in m:
        return m
    return m

def model_family(model_str):
    m = model_str or ""
    if "TF-IDF" in m:
        return "TF-IDF Baseline"
    if "hatexplain" in m.lower():
        return "Zero-Shot (EN transfer)"
    if "bert-base-multilingual" in m:
        return "mBERT"
    # DAPT checkpoints: infer family from path tokens
    if "lvroberta_dapt" in m.lower() or ("lv-roberta" in m.lower() and "dapt" in m.lower()):
        return "lv-RoBERTa"
    if "lvbert_dapt" in m.lower() or ("lvbert" in m.lower() and "dapt" in m.lower()):
        return "LvBERT"
    if "lvbert" in m.lower() and "lv-roberta" not in m.lower():
        return "LvBERT"
    if "xlm-roberta" in m:
        return "XLM-RoBERTa"
    if "lv-roberta" in m:
        return "lv-RoBERTa"
    if "lv-deberta" in m:
        return "lv-DeBERTa"
    return "Other"

FAMILY_ORDER = [
    "TF-IDF Baseline",
    "Zero-Shot (EN transfer)",
    "mBERT",
    "LvBERT",
    "XLM-RoBERTa",
    "lv-RoBERTa",
    "lv-DeBERTa",
    "Other",
]

rows = []

# --- results_extracted/results (older pipeline: lvbert, xlmr, mbert, tfidf, zeroshot) ---
extracted_dir = BASE / "results_extracted" / "results"

# TF-IDF baselines (dict of classifiers)
tfidf_file = extracted_dir / "baselines_tfidf.json"
with open(tfidf_file) as f:
    tfidf_data = json.load(f)
for clf_name, d in tfidf_data.items():
    t = d.get("test", {})
    rows.append({
        "run_name": d.get("run_name", clf_name),
        "model": f"TF-IDF+{clf_name}",
        "family": "TF-IDF Baseline",
        "train_data": d.get("train_data", "lv_train"),
        "test_macro_f1": t.get("macro_f1"),
        "f1_neutral": t.get("f1_neutral"),
        "f1_offensive": t.get("f1_offensive"),
        "f1_hate": t.get("f1_hate"),
        "accuracy": t.get("accuracy"),
    })

# All other JSON files in results_extracted
for fpath in sorted(extracted_dir.glob("*.json")):
    if fpath.name in SKIP_FILES or fpath.name == "baselines_tfidf.json":
        continue
    with open(fpath) as f:
        d = json.load(f)
    # Skip if no test results
    t = d.get("test")
    if not t or not isinstance(t, dict):
        continue
    model_raw = d.get("model", "")
    rows.append({
        "run_name": d.get("run_name", fpath.stem),
        "model": clean_model(model_raw),
        "family": model_family(model_raw),
        "train_data": d.get("train_data", ""),
        "test_macro_f1": t.get("macro_f1"),
        "f1_neutral": t.get("f1_neutral"),
        "f1_offensive": t.get("f1_offensive"),
        "f1_hate": t.get("f1_hate"),
        "accuracy": t.get("accuracy"),
    })

# --- results/ (newer pipeline: lv-roberta, lv-deberta) ---
results_dir = BASE / "results"

# run_log.jsonl for lv-roberta and lv-deberta sweep runs
run_log = results_dir / "run_log.jsonl"
with open(run_log) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        t = d.get("test", {})
        model_raw = d.get("model", "")
        rows.append({
            "run_name": d.get("run_name", ""),
            "model": clean_model(model_raw),
            "family": model_family(model_raw),
            "train_data": d.get("train_data", "lv_train (700 rows)"),
            "test_macro_f1": t.get("macro_f1"),
            "f1_neutral": t.get("f1_neutral"),
            "f1_offensive": t.get("f1_offensive"),
            "f1_hate": t.get("f1_hate"),
            "accuracy": t.get("accuracy"),
        })

# Mixed training + DAPT + pseudo-label sweep JSONs for lv-roberta
NEWER_INCLUDE = {
    "sweep_lvroberta_mixed_5050_1e5.json",
    "sweep_lvroberta_mixed_5050_2e5.json",
    "sweep_lvroberta_mixed_5050_3e5.json",
    "sweep_lvroberta_mixed_8020_1e5.json",
    "sweep_lvroberta_mixed_8020_2e5.json",
    "sweep_lvroberta_mixed_full_1e5.json",
    "sweep_lvroberta_mixed_full_2e5.json",
    "lvroberta_dapt_finetuned_lr1e5.json",
    "lvroberta_dapt_finetuned_lr3e5.json",
    "lvroberta_pseudo_t085.json",
    "lvroberta_pseudo_t09.json",
}

for fname in NEWER_INCLUDE:
    fpath = results_dir / fname
    if not fpath.exists():
        print(f"WARNING: {fname} not found")
        continue
    with open(fpath) as f:
        d = json.load(f)
    t = d.get("test", {})
    model_raw = d.get("model", "")
    rows.append({
        "run_name": d.get("run_name", fpath.stem),
        "model": clean_model(model_raw),
        "family": model_family(model_raw),
        "train_data": d.get("train_data", ""),
        "test_macro_f1": t.get("macro_f1"),
        "f1_neutral": t.get("f1_neutral"),
        "f1_offensive": t.get("f1_offensive"),
        "f1_hate": t.get("f1_hate"),
        "accuracy": t.get("accuracy"),
    })

# Deduplicate by run_name (keep first occurrence)
seen = set()
deduped = []
for r in rows:
    if r["run_name"] not in seen:
        seen.add(r["run_name"])
        deduped.append(r)

# Sort: by family order, then by macro-F1 descending within family
family_rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
deduped.sort(key=lambda r: (
    family_rank.get(r["family"], 99),
    -(r["test_macro_f1"] or 0)
))

# Write CSV
out_path = BASE / "results" / "leaderboard.csv"
fieldnames = ["rank", "family", "run_name", "model", "train_data",
              "test_macro_f1", "f1_neutral", "f1_offensive", "f1_hate", "accuracy"]

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for i, r in enumerate(deduped, 1):
        writer.writerow({
            "rank": i,
            "family": r["family"],
            "run_name": r["run_name"],
            "model": r["model"],
            "train_data": r["train_data"],
            "test_macro_f1": round(r["test_macro_f1"], 4) if r["test_macro_f1"] is not None else "",
            "f1_neutral": round(r["f1_neutral"], 4) if r["f1_neutral"] is not None else "",
            "f1_offensive": round(r["f1_offensive"], 4) if r["f1_offensive"] is not None else "",
            "f1_hate": round(r["f1_hate"], 4) if r["f1_hate"] is not None else "",
            "accuracy": round(r["accuracy"], 4) if r["accuracy"] is not None else "",
        })

print(f"Written {len(deduped)} rows to {out_path}")
