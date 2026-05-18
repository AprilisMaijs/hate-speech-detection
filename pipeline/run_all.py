"""
run_all.py — Master pipeline script for pipeline.

Usage:
  python run_all.py                          # run all enabled steps
  python run_all.py --resume                 # skip steps whose output already exists
  python run_all.py --only 01_prepare_data   # run a single step by name
  python run_all.py --skip 10_train_xlmr --skip 12_train_mdeberta
  python run_all.py --continue-on-error      # don't stop on step failure
  python run_all.py --list                   # list all steps and their status
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).parent

# ── Step registry ─────────────────────────────────────────────────────────────
# (step_name, script_path_relative_to_PIPELINE_DIR, enabled_by_default, primary_output)
# primary_output: file that indicates the step is "done" for --resume mode

STEPS = [
    ("01_prepare_data",       "scripts/01_prepare_data.py",       True,  "data/lv_train.csv"),
    ("02_external_datasets",  "scripts/02_external_datasets.py",  True,  "data/external/davidson2017_mapped.csv"),
    ("03_translate_external", "scripts/03_translate_external.py", True,  "data/translated/davidson2017_lv.csv"),
    ("04_translate_lv_google","scripts/04_translate_lv_google.py",True,  "data/translated/lv_test_en.csv"),
    ("05_augment",            "scripts/05_augment.py",            True,  "data/lv_train_augmented.csv"),
    ("06_baselines_tfidf",    "scripts/06_baselines_tfidf.py",    True,  "results/baselines_tfidf.json"),
    ("07_baselines_fasttext", "scripts/07_baselines_fasttext.py", True,  "results/baselines_fasttext.json"),
    ("08_en_model_on_lv",     "scripts/08_en_model_on_lv.py",     True,  "results/en_model_on_lv_translated.json"),
    ("09_train_lvbert",       "scripts/09_train_lvbert.py",       True,  "results/sweep_lvbert_default.json"),
    ("10_train_xlmr",         "scripts/10_train_xlmr.py",         True,  "results/sweep_xlmr_default.json"),
    ("11_train_mbert",        "scripts/11_train_mbert.py",        True,  "results/sweep_mbert_default.json"),
    ("12_train_mdeberta",     "scripts/12_train_mdeberta.py",     False, "results/sweep_mdeberta_default.json"),  # DISABLED (scored 0.25)
    ("13_train_augmented",    "scripts/13_train_augmented.py",    True,  "results/sweep_lvbert_aug_default.json"),
    ("14_train_mixed",        "scripts/14_train_mixed.py",        True,  "results/sweep_lvbert_mixed_5050_2e-5.json"),
    ("15_train_twostage",     "scripts/15_train_twostage.py",     True,  "results/sweep_lvbert_twostage.json"),
    ("16_train_focal",        "scripts/16_train_focal.py",        True,  "results/sweep_lvbert_focal.json"),
    ("17_ensemble",           "scripts/17_ensemble.py",           True,  "results/ensemble_results.json"),
    ("18_crosslingual",       "scripts/18_crosslingual.py",       False, "results/sweep_xlmr_en_zeroshot.json"),  # DISABLED (scored 0.29)
    ("19_analysis",           "scripts/19_analysis.py",           True,  "results/RESULTS.md"),
    # ── Phase 3: further experimentation ──────────────────────────────────────
    ("20_threshold_tuning",   "scripts/20_threshold_tuning.py",   True,  "results/threshold_tuning.json"),
    ("21_stacked_ensemble",   "scripts/21_stacked_ensemble.py",   True,  "results/stacked_ensemble.json"),
    ("22_hierarchical",       "scripts/22_hierarchical.py",       True,  "results/hierarchical.json"),
    ("23_dapt",               "scripts/23_dapt.py",               True,  "results/dapt_finetuned.json"),
    ("24_pseudo_labeling",    "scripts/24_pseudo_labeling.py",    True,  "results/pseudo_labeling_t090.json"),
    ("25_temperature_scaling","scripts/25_temperature_scaling.py",True,  "results/temperature_scaling.json"),
    ("26_calibrated_threshold","scripts/26_calibrated_threshold.py",True,"results/calibrated_threshold.json"),
]


def fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_step(step_name: str, script_rel: str) -> bool:
    """Execute a single step. Returns True on success, False on failure."""
    script_path = PIPELINE_DIR / script_rel
    if not script_path.exists():
        print(f"  [ERROR] Script not found: {script_path}", flush=True)
        return False

    cmd = [sys.executable, str(script_path)]
    print(f"\n{'='*60}", flush=True)
    print(f"  STEP: {step_name}", flush=True)
    print(f"  CMD:  {' '.join(cmd)}", flush=True)
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PIPELINE_DIR))
    elapsed = time.time() - t0

    success = proc.returncode == 0
    status  = "OK" if success else f"FAILED (exit code {proc.returncode})"
    print(f"\n  [{status}] {step_name} — {fmt_time(elapsed)}", flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description="Run the hate-speech detection pipeline.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip steps whose primary output already exists.")
    parser.add_argument("--only", metavar="STEP", action="append", default=[],
                        help="Run only this step (can repeat). Disables all others.")
    parser.add_argument("--skip", metavar="STEP", action="append", default=[],
                        help="Skip this step (can repeat).")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Continue running subsequent steps even if one fails.")
    parser.add_argument("--list", action="store_true",
                        help="List all steps and enabled/disabled status, then exit.")
    args = parser.parse_args()

    # ── Resolve which steps to run ────────────────────────────────────────
    plan = []
    for step_name, script_rel, enabled_default, primary_output in STEPS:
        if args.only:
            run = step_name in args.only
        else:
            run = enabled_default and step_name not in args.skip

        output_exists = (PIPELINE_DIR / primary_output).exists()

        plan.append({
            "name":           step_name,
            "script":         script_rel,
            "will_run":       run,
            "output_exists":  output_exists,
            "primary_output": primary_output,
        })

    # ── --list mode ───────────────────────────────────────────────────────
    if args.list:
        print(f"\n{'Step':<28} {'Status':<12} {'Output exists'}")
        print("-" * 60)
        for p in plan:
            if not p["will_run"]:
                status = "DISABLED"
            elif args.resume and p["output_exists"]:
                status = "SKIP(resume)"
            else:
                status = "WILL RUN"
            exists_str = "yes" if p["output_exists"] else "no"
            print(f"  {p['name']:<26} {status:<14} {exists_str}")
        print()
        return

    # ── Execute ───────────────────────────────────────────────────────────
    results_log = {}
    total_start = time.time()
    failed_steps = []

    for p in plan:
        if not p["will_run"]:
            print(f"\n  [SKIP] {p['name']} (disabled)", flush=True)
            continue
        if args.resume and p["output_exists"]:
            print(f"\n  [SKIP] {p['name']} (output exists: {p['primary_output']})", flush=True)
            continue

        t0      = time.time()
        success = run_step(p["name"], p["script"])
        elapsed = time.time() - t0
        results_log[p["name"]] = {"success": success, "elapsed_s": round(elapsed)}

        if not success:
            failed_steps.append(p["name"])
            if not args.continue_on_error:
                print(f"\n  Pipeline stopped at {p['name']}. "
                      f"Use --continue-on-error to proceed anyway.", flush=True)
                break

    # ── Summary ───────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}", flush=True)
    print(f"  PIPELINE COMPLETE — total time: {fmt_time(total_elapsed)}", flush=True)
    print(f"{'='*60}", flush=True)

    for name, r in results_log.items():
        icon = "OK " if r["success"] else "ERR"
        print(f"  [{icon}] {name:<28} {fmt_time(r['elapsed_s'])}", flush=True)

    if failed_steps:
        print(f"\n  Failed steps: {failed_steps}", flush=True)
        sys.exit(1)
    else:
        print("\n  All steps completed successfully.", flush=True)

    # Save run summary
    summary_path = PIPELINE_DIR / "results" / "run_summary.json"
    summary_path.parent.mkdir(exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_elapsed_s": round(total_elapsed),
            "steps":           results_log,
            "failed":          failed_steps,
        }, f, indent=2)


if __name__ == "__main__":
    main()
