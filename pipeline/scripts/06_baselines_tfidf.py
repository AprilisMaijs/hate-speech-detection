"""
06_baselines_tfidf.py
TF-IDF + classical ML baselines: LogisticRegression, LinearSVM,
RandomForest, GradientBoosting, MultinomialNB.
Grid search applied to LR and SVM.
"""
import logging
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from utils import load_csv, preprocess_text, compute_metrics_dict, save_results, append_run_log

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import joblib

log = logging.getLogger(__name__)


def load_splits():
    train = load_csv(config.TRAIN_CSV, required_cols=["text", "label"])
    val   = load_csv(config.VAL_CSV,   required_cols=["text", "label"])
    test  = load_csv(config.TEST_CSV,  required_cols=["text", "label"])
    for df in [train, val, test]:
        df["label"] = df["label"].astype(int)
        df["text"]  = df["text"].astype(str).apply(preprocess_text)
    return train, val, test


def make_tfidf():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50_000,
        sublinear_tf=True,
        strip_accents=None,
        analyzer="char_wb",   # better for morphologically rich LV
        min_df=2,
    )


def evaluate(clf, X_val, y_val, X_test, y_test, clf_name: str) -> dict:
    val_preds  = clf.predict(X_val)
    test_preds = clf.predict(X_test)
    return {
        "run_name":  clf_name,
        "model":     "TF-IDF+" + clf_name,
        "train_data": f"lv_train ({len(y_val)+ len(y_test)} test rows, see split)",
        "hyperparameters": {},
        "val":  compute_metrics_dict(y_val,  val_preds),
        "test": compute_metrics_dict(y_test, test_preds),
        "best_val_macro_f1": compute_metrics_dict(y_val, val_preds)["macro_f1"],
    }


def main():
    out_path = config.RESULTS_DIR / "baselines_tfidf.json"
    if out_path.exists():
        log.info("baselines_tfidf.json already exists — skipping.")
        return

    train, val, test = load_splits()
    log.info(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    vectorizer = make_tfidf()
    X_train = vectorizer.fit_transform(train["text"])
    X_val   = vectorizer.transform(val["text"])
    X_test  = vectorizer.transform(test["text"])

    y_train = train["label"].values
    y_val   = val["label"].values
    y_test  = test["label"].values

    results = {}

    # ── Logistic Regression (grid search) ────────────────────────────────
    log.info("  Fitting LogisticRegression ...")
    lr_pipe  = Pipeline([("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])
    lr_grid  = {"clf__C": [0.01, 0.1, 1, 10], "clf__solver": ["lbfgs", "saga"]}
    lr_gs    = GridSearchCV(lr_pipe, lr_grid, scoring="f1_macro", cv=3, n_jobs=-1)
    lr_gs.fit(X_train, y_train)
    best_lr  = lr_gs.best_estimator_
    log.info(f"    Best LR params: {lr_gs.best_params_}")
    r = evaluate(best_lr, X_val, y_val, X_test, y_test, "LogisticRegression")
    r["hyperparameters"] = lr_gs.best_params_
    results["LogisticRegression"] = r
    append_run_log(config.PIPELINE_DIR, r)

    # ── LinearSVM (grid search) ───────────────────────────────────────────
    log.info("  Fitting LinearSVC ...")
    svm_pipe = Pipeline([("clf", LinearSVC(class_weight="balanced", max_iter=2000))])
    svm_grid = {"clf__C": [0.01, 0.1, 1, 10]}
    svm_gs   = GridSearchCV(svm_pipe, svm_grid, scoring="f1_macro", cv=3, n_jobs=-1)
    svm_gs.fit(X_train, y_train)
    best_svm = svm_gs.best_estimator_
    log.info(f"    Best SVM params: {svm_gs.best_params_}")
    r = evaluate(best_svm, X_val, y_val, X_test, y_test, "LinearSVC")
    r["hyperparameters"] = svm_gs.best_params_
    results["LinearSVC"] = r
    append_run_log(config.PIPELINE_DIR, r)

    # ── RandomForest ──────────────────────────────────────────────────────
    log.info("  Fitting RandomForest ...")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    r = evaluate(rf, X_val, y_val, X_test, y_test, "RandomForest")
    results["RandomForest"] = r
    append_run_log(config.PIPELINE_DIR, r)

    # ── GradientBoosting ─────────────────────────────────────────────────
    log.info("  Fitting GradientBoosting ...")
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)
    r = evaluate(gb, X_val, y_val, X_test, y_test, "GradientBoosting")
    results["GradientBoosting"] = r
    append_run_log(config.PIPELINE_DIR, r)

    # ── MultinomialNB (only for non-negative features) ────────────────────
    log.info("  Fitting MultinomialNB ...")
    from sklearn.preprocessing import MinMaxScaler
    from scipy.sparse import csr_matrix
    X_train_nn = csr_matrix(X_train.toarray().clip(min=0))
    X_val_nn   = csr_matrix(X_val.toarray().clip(min=0))
    X_test_nn  = csr_matrix(X_test.toarray().clip(min=0))
    nb = MultinomialNB()
    nb.fit(X_train_nn, y_train)
    r = evaluate(nb, X_val_nn, y_val, X_test_nn, y_test, "MultinomialNB")
    results["MultinomialNB"] = r
    append_run_log(config.PIPELINE_DIR, r)

    # ── Save vectorizer + best model ──────────────────────────────────────
    model_dir = config.MODELS_DIR / "tfidf"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": best_lr}, model_dir / "best_tfidf.pkl")
    log.info(f"  Saved best TF-IDF model to {model_dir}")

    # ── Summary & save ────────────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["test"]["macro_f1"])
    log.info(f"  Best TF-IDF model: {best_name} "
             f"(test macro-F1 = {results[best_name]['test']['macro_f1']:.4f})")

    save_results(out_path, results)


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
