# Latvian Hate Speech Detection

Experiments for a Master's thesis on hate speech detection in Latvian, using 1,000 manually annotated comments and a range of approaches from TF-IDF baselines to fine-tuned Latvian and multilingual transformers.

**Dataset:** [AprilisMaijs/lv-hate-speech-1k](https://github.com/AprilisMaijs/lv-hate-speech-1k)

---

## Results

Best result per model family on the held-out test set (150 samples, macro-F1):

| Model | Macro-F1 | F1-neutral | F1-offensive | F1-hate |
|---|---|---|---|---|
| **lv-RoBERTa** (`lvroberta_lr3e5`) | **0.6639** | 0.8188 | 0.6304 | 0.5424 |
| XLM-RoBERTa (`xlmr_mixed_5050_1e5`) | 0.6361 | 0.8280 | 0.5618 | 0.5185 |
| TF-IDF + LogisticRegression | 0.6238 | 0.8375 | 0.6531 | 0.3810 |
| LvBERT (`lvbert_mixed_full_2e5`) | 0.6191 | 0.7206 | 0.6240 | 0.5128 |
| lv-DeBERTa (`lvdeberta_tuned_llrd_meanpool`) | 0.5625 | 0.7338 | 0.5854 | 0.3684 |
| mBERT (`mbert_default`) | 0.5221 | 0.7927 | 0.4946 | 0.2791 |
| HateXplain zero-shot (EN transfer) | 0.4354 | 0.7220 | 0.2985 | 0.2857 |

Full results for all 69 runs are in [`pipeline/results/leaderboard.csv`](pipeline/results/leaderboard.csv).

---

## Repository Structure

```
hate-speech-detection/
├── requirements.txt
└── pipeline/
    ├── config.py               # Paths, hyperparameter defaults, model IDs
    ├── utils.py                # Shared preprocessing, metrics, I/O helpers
    ├── run_all.py              # Master orchestration script
    ├── generate_leaderboard.py # Aggregate all result JSONs into leaderboard.csv
    ├── scripts/
    │   ├── 01_prepare_data.py         # Clean and split lv_flagged_for_labeling.csv
    │   ├── 02_external_datasets.py    # Download & map external EN hate speech datasets
    │   ├── 03_translate_external.py   # Translate external data EN→LV (MarianMT)
    │   ├── 04_translate_lv_google.py  # Translate LV test set LV→EN (Google Translate)
    │   ├── 05_augment.py              # Back-translation augmentation
    │   ├── 06_baselines_tfidf.py      # TF-IDF + sklearn classifiers
    │   ├── 07_baselines_fasttext.py   # FastText baseline
    │   ├── 08_en_model_on_lv.py       # English HateXplain model on translated LV
    │   ├── 09_train_lvbert.py         # LvBERT fine-tuning sweep
    │   ├── 10_train_xlmr.py           # XLM-RoBERTa fine-tuning sweep
    │   ├── 11_train_mbert.py          # mBERT fine-tuning sweep
    │   ├── 12_train_mdeberta.py       # mDeBERTa fine-tuning (disabled, underperformed)
    │   ├── 13_train_augmented.py      # Training on back-translated augmented data
    │   ├── 14_train_mixed.py          # Mixed native + translated training data
    │   ├── 15_train_twostage.py       # Two-stage training (translated then native)
    │   ├── 16_train_focal.py          # Focal loss for class imbalance
    │   ├── 17_ensemble.py             # Soft-voting ensemble
    │   ├── 18_crosslingual.py         # Cross-lingual transfer (disabled)
    │   ├── 19_analysis.py             # Error analysis and confusion matrices
    │   ├── 20_threshold_tuning.py     # Per-class threshold optimisation
    │   ├── 21_stacked_ensemble.py     # Stacked meta-learner ensemble
    │   ├── 22_hierarchical.py         # Hierarchical two-stage classifier
    │   ├── 23_dapt.py                 # Domain-adaptive pre-training
    │   ├── 24_pseudo_labeling.py      # Self-training with pseudo labels
    │   ├── 25_temperature_scaling.py  # Temperature calibration
    │   ├── 26_calibrated_threshold.py # Calibrated threshold selection
    │   ├── 27_train_lv_encoders.py    # lv-RoBERTa and lv-DeBERTa baseline sweep
    │   ├── 28_train_lvdeberta_tuned.py# lv-DeBERTa tuned sweep
    │   ├── 29_train_lvroberta_mixed.py# lv-RoBERTa mixed-data sweep
    │   ├── 30_posthoc_lvroberta.py    # Post-hoc tuning for best lv-RoBERTa runs
    │   └── 31_ensemble_v2.py          # Updated ensemble combining top runs
    ├── data/                   # Populated by scripts 01–05 (see below)
    ├── results/                # Per-run JSON result files + leaderboard.csv
    ├── models/                 # Fine-tuned checkpoints (see Model Weights below)
    └── logs/                   # Training logs
```

---

## Labeling Tool

`labeler.py` is the terminal CLI used to annotate the dataset. It requires no dependencies beyond the standard library.

```bash
python3 labeler.py                        # opens lv_flagged_for_labeling.csv by default
python3 labeler.py path/to/file.csv       # or specify a file
```

Controls: `j` = neutral, `k` = offensive, `l` = hate speech, `s` = skip, `u` = undo, `q` = save & quit.

---

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and a CUDA-capable GPU for transformer training. The pipeline was developed and run on an NVIDIA RTX 5070.

---

## Usage

### Starting from the dataset (recommended)

Download `lv_hate_speech_full.csv` from [lv-hate-speech-1k](https://github.com/AprilisMaijs/lv-hate-speech-1k) and run step 01 to generate the train/val/test splits, then continue from step 06:

```bash
cd pipeline
python run_all.py --only 01_prepare_data
python run_all.py --resume
```

### Running individual steps

```bash
cd pipeline
python run_all.py --only 06_baselines_tfidf
python run_all.py --only 27_train_lv_encoders
```

### Running from scratch (requires source data)

To reproduce the full pipeline including data preparation, place `lv_flagged_for_labeling.csv` in the parent directory of `pipeline/` and run:

The source file must be a CSV with the following columns:

| Column | Description |
|--------|-------------|
| `id` | Unique comment ID |
| `text` | Raw comment text (Latvian) |
| `year` | Year of publication |
| `keyword_flag` | 1 if flagged by keyword filter, 0 otherwise |
| `label` | Annotation label: 0 = neutral, 1 = offensive, 2 = hate speech |

Script `01_prepare_data.py` reads this file, cleans the text, and produces the 700/150/150 train/val/test split in `pipeline/data/`.

```bash
cd pipeline
python run_all.py
```

### Other options

```bash
python run_all.py --list                          # show all steps and their status
python run_all.py --skip 12_train_mdeberta        # skip specific steps
python run_all.py --continue-on-error             # don't stop on step failure
```

---

## Model Weights

Fine-tuned model checkpoints are available on HuggingFace Hub:

> **[AprilisMaijs/lv-hate-speech-detection](https://huggingface.co/AprilisMaijs/lv-hate-speech-detection)**

The best single model (`lv-roberta-base`, `lvroberta_lr3e5`) achieves macro-F1 = **0.6639** on the test set.

---

## Citation

```bibtex
@mastersthesis{kairis2026latvian,
  author    = {Kairis, Marts},
  title     = {Naida runas noteikšana latviešu valodā, izmantojot mašīnmācīšanās metodes},
  school    = {University of Latvia},
  year      = {2026},
  url       = {https://github.com/AprilisMaijs/hate-speech-detection}
}
```

---

## License

MIT License — see the repository's LICENSE file for details.
