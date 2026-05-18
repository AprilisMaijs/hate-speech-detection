"""
Shared configuration for pipeline (1000-sample run).
All paths use pathlib for Windows/Mac compatibility.
"""
from pathlib import Path

# ── Root directories ──────────────────────────────────────────────────────────
PIPELINE_DIR = Path(__file__).parent          # pipeline/
DATA_DIR     = PIPELINE_DIR / "data"
MODELS_DIR   = PIPELINE_DIR / "models"
RESULTS_DIR  = PIPELINE_DIR / "results"

# ── Data subdirectories ───────────────────────────────────────────────────────
EXT_DIR   = DATA_DIR / "external"            # downloaded external datasets
TRANS_DIR = DATA_DIR / "translated"          # MarianMT translated data
AUG_DIR   = DATA_DIR / "augmented"           # augmented training data
CKPT_DIR  = TRANS_DIR / "checkpoints"        # translation checkpoints

# ── Source dataset  (READ-ONLY — never written to) ────────────────────────────
SOURCE_CSV = PIPELINE_DIR.parent / "lv_flagged_for_labeling.csv"

# ── Processed data files ──────────────────────────────────────────────────────
CLEAN_CSV     = DATA_DIR / "dataset_clean.csv"
TRAIN_CSV     = DATA_DIR / "lv_train.csv"
VAL_CSV       = DATA_DIR / "lv_val.csv"
TEST_CSV      = DATA_DIR / "lv_test.csv"
TRAIN_AUG_CSV = DATA_DIR / "lv_train_augmented.csv"

# ── Label scheme ──────────────────────────────────────────────────────────────
LABEL_NAMES = {0: "neutral", 1: "offensive", 2: "hate_speech"}
NUM_LABELS  = 3

# ── Split sizes ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ── Training defaults ─────────────────────────────────────────────────────────
MAX_SEQ_LEN      = 128
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE  = 64
WEIGHT_DECAY     = 0.01

# ── HuggingFace model IDs ─────────────────────────────────────────────────────
LVBERT_MODEL   = "AiLab-IMCS-UL/lvbert"
XLMR_MODEL     = "xlm-roberta-base"
MBERT_MODEL    = "bert-base-multilingual-cased"
MDEBERTA_MODEL = "microsoft/mdeberta-v3-base"

# ── MarianMT translation models ───────────────────────────────────────────────
MT_EN_LV      = "Helsinki-NLP/opus-mt-tc-big-en-lv"
MT_LV_EN      = "Helsinki-NLP/opus-mt-tc-big-lv-en"
MT_BATCH_SIZE = 16

# ── Augmentation ──────────────────────────────────────────────────────────────
AUG_TARGET_PER_CLASS = 300   # minimum samples per class after augmentation

# ── External dataset row cap (rows used for translation) ──────────────────────
EXT_MAX_ROWS = 5000

# ── Create all output directories ─────────────────────────────────────────────
for _d in [DATA_DIR, MODELS_DIR, RESULTS_DIR, EXT_DIR, TRANS_DIR, AUG_DIR, CKPT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
