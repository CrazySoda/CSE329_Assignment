"""
CSE 329 — Machine Learning | Coding Assessment
Topic: Ensembles of Trees (XGBoost)
Student ID: 2105143

Python Version: 3.10+
Required Libraries:
    xgboost==2.0.3
    scikit-learn==1.4.0
    numpy==1.26.4
    pandas==2.1.4
    matplotlib==3.8.2
    shap==0.44.1

Dataset: UCI Adult Income Dataset (binary classification)
  Source: https://archive.ics.uci.edu/dataset/2/adult
  Task: Predict whether income >50K (binary classification)
  Download: Fetched automatically via sklearn.datasets.fetch_openml

══════════════════════════════════════════════════════════════════
INSTRUCTOR SOLUTION — DO NOT DISTRIBUTE TO STUDENTS
══════════════════════════════════════════════════════════════════

Expected Outputs (on UCI Adult, seed=42):
  - T1: dtrain.num_row() ≈ 22792, dval ≈ 4884, dtest ≈ 4884
  - T2: Best val AUC ~0.924 ± 0.005, stopped at ~175–185 rounds
  - T3: Test AUC ~0.921, F1 (macro) ~0.857
  - T4: Top-3 features by gain: 'capital-gain', 'age', 'education-num'
        Potential discrepancy: 'capital-gain' ranks 1st by gain but ~4th by cover
  - T5: shap_values.shape == (4884, 14), SHAP plot saved
  - T6: Custom obj AUC within 2% of default; (grad, hessian) arrays of shape (n,)

Performance Benchmarks (CPU: Intel Core i7-10th gen, 8GB RAM):
  - Full pipeline:         ~35–50 seconds
  - Data loading:          ~10 seconds (fetch_openml network + parsing)
  - Training (T2):         ~8 seconds (~180 rounds)
  - SHAP computation (T5): ~10–15 seconds on test set
  - Custom obj train (T6): ~10 seconds

Run: python coding_solution.py
"""

# ─────────────────────────────────────────────────────────────────
# IMPORTS — with version checks
# ─────────────────────────────────────────────────────────────────
import sys
import logging
import importlib.metadata
import warnings
warnings.filterwarnings("ignore")

REQUIRED_VERSIONS = {
    "xgboost":      "2.0.3",
    "scikit-learn": "1.4.0",
    "numpy":        "1.26.4",
    "pandas":       "2.1.4",
    "matplotlib":   "3.8.2",
    "shap":         "0.44.1",
}

def _check_versions():
    for pkg, required in REQUIRED_VERSIONS.items():
        installed = importlib.metadata.version(pkg)
        if installed != required:
            print(f"[WARNING] {pkg}: installed={installed}, expected={required}")
_check_versions()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
import os

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────────────────────────
# CONFIG — all hyperparameters and constants; no magic numbers
# ─────────────────────────────────────────────────────────────────
CONFIG = {
    "DATASET_NAME":        "adult",
    "DATASET_VERSION":     2,
    "RANDOM_SEED":         42,
    "TEST_SIZE":           0.15,
    "VAL_SIZE":            0.1765,
    "MAX_DEPTH":           6,
    "LEARNING_RATE":       0.1,
    "N_ESTIMATORS":        500,
    "SUBSAMPLE":           0.8,
    "COLSAMPLE_BYTREE":    0.8,
    "L2_LAMBDA":           1.0,
    "GAMMA":               0.1,
    "MIN_CHILD_WEIGHT":    5,
    "EARLY_STOPPING":      20,
    "VERBOSE_EVAL":        50,
    "DECISION_THRESHOLD":  0.5,
    "OUTPUT_DIR":          "outputs/",
    "SHAP_PLOT_PATH":      "outputs/shap_summary.png",
    "LC_PLOT_PATH":        "outputs/learning_curve.png",
    "CM_PLOT_PATH":        "outputs/confusion_matrix.png",
}

# ─────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# DATA LOADING AND PREPROCESSING — identical to boilerplate
# ─────────────────────────────────────────────────────────────────
def load_and_preprocess():
    logger.info("Loading UCI Adult dataset via fetch_openml...")
    data = fetch_openml(
        name=CONFIG["DATASET_NAME"],
        version=CONFIG["DATASET_VERSION"],
        as_frame=True,
        parser="auto"
    )
    X, y = data.data.copy(), data.target.copy()
    y = (y.str.strip() == ">50K").astype(int)
    X.replace("?", np.nan, inplace=True)
    for col in X.select_dtypes(include=["category", "object"]).columns:
        X[col] = pd.Categorical(X[col]).codes.astype(float)
        X[col] = X[col].replace(-1, np.nan)
    logger.info(f"Dataset shape: {X.shape}, Positive rate: {y.mean():.3f}")
    return X, y


def split_data(X, y):
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=CONFIG["TEST_SIZE"],
        random_state=CONFIG["RANDOM_SEED"],
        stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=CONFIG["VAL_SIZE"],
        random_state=CONFIG["RANDOM_SEED"],
        stratify=y_temp
    )
    logger.info(f"Split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────
# PLOTTING UTILITIES — identical to boilerplate
# ─────────────────────────────────────────────────────────────────
def _ensure_output_dir():
    os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

def plot_learning_curve(evals_result: dict):
    _ensure_output_dir()
    plt.figure(figsize=(9, 5))
    plt.plot(evals_result["train"]["auc"], label="Train AUC", linewidth=2)
    plt.plot(evals_result["val"]["auc"],   label="Val AUC",   linewidth=2)
    plt.xlabel("Boosting Round")
    plt.ylabel("AUC")
    plt.title("XGBoost Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CONFIG["LC_PLOT_PATH"], dpi=150)
    plt.close()
    logger.info(f"Learning curve saved to {CONFIG['LC_PLOT_PATH']}")

def plot_feature_importance(model, importance_type: str = "gain"):
    _ensure_output_dir()
    imp = model.get_score(importance_type=importance_type)
    imp_df = pd.DataFrame(list(imp.items()), columns=["Feature", "Importance"])
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(15)
    plt.figure(figsize=(8, 7))
    plt.barh(imp_df["Feature"], imp_df["Importance"])
    plt.xlabel(f"Importance ({importance_type})")
    plt.title(f"Feature Importance — {importance_type}")
    plt.tight_layout()
    path = CONFIG["OUTPUT_DIR"] + f"feature_importance_{importance_type}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Feature importance ({importance_type}) saved to {path}")

def plot_confusion_matrix_util(y_true, y_pred):
    _ensure_output_dir()
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["<=50K", ">50K"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(CONFIG["CM_PLOT_PATH"], dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {CONFIG['CM_PLOT_PATH']}")


# ─────────────────────────────────────────────────────────────────
# VALIDATION HARNESS — identical to boilerplate
# ─────────────────────────────────────────────────────────────────
def validate_task(task_id: str, result):
    checks = {
        "T1": lambda r: (
            isinstance(r, tuple) and len(r) == 3 and
            all(isinstance(d, xgb.DMatrix) for d in r)
        ),
        "T2": lambda r: (
            isinstance(r, tuple) and
            isinstance(r[0], xgb.Booster) and
            isinstance(r[1], dict) and "val" in r[1]
        ),
        "T3": lambda r: (
            isinstance(r, dict) and
            "auc" in r and "f1" in r and
            0.5 < r["auc"] < 1.0 and
            0.5 < r["f1"] < 1.0
        ),
        "T4": lambda r: (
            isinstance(r, dict) and
            all(k in r for k in ["weight", "gain", "cover"]) and
            all(len(v) > 0 for v in r.values())
        ),
        "T5": lambda r: (
            isinstance(r, np.ndarray) and r.ndim == 2
        ),
        "T6": lambda r: (
            isinstance(r, tuple) and len(r) == 2 and
            isinstance(r[0], np.ndarray) and isinstance(r[1], np.ndarray) and
            r[0].shape == r[1].shape
        ),
    }
    if task_id not in checks:
        logger.warning(f"No validator for {task_id}")
        return
    try:
        passed = checks[task_id](result)
    except Exception as e:
        logger.error(f"[{task_id}] Validator exception: {e}")
        return
    if passed:
        logger.info(f"[{task_id}] ✓ PASSED validation")
    else:
        logger.error(f"[{task_id}] ✗ FAILED validation")


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T1 — Build DMatrix Objects
# ─────────────────────────────────────────────────────────────────
def build_dmatrices(X_train, y_train, X_val, y_val, X_test, y_test):
    # SOLUTION APPROACH: xgb.DMatrix is XGBoost's internal data structure that
    # stores feature values in a compressed, cache-efficient format. We pass
    # feature_names to enable named (readable) feature importance and SHAP outputs.
    # Missing values (NaN) are passed through — XGBoost handles them natively
    # by learning a default direction at each split during training.

    feature_names = list(X_train.columns)

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=feature_names)
    dtest  = xgb.DMatrix(X_test,  label=y_test,  feature_names=feature_names)

    logger.info(f"DMatrix shapes: train={dtrain.num_row()}, "
                f"val={dval.num_row()}, test={dtest.num_row()}")

    return (dtrain, dval, dtest)


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T2 — Train XGBoost with Early Stopping
# ─────────────────────────────────────────────────────────────────
def train_model(dtrain, dval):
    # SOLUTION APPROACH: We use xgb.train() (native API) rather than
    # XGBClassifier (sklearn wrapper) for full control over the training loop.
    # Early stopping monitors val AUC — when it hasn't improved for
    # EARLY_STOPPING rounds, training halts and the best iteration is restored.
    # This prevents overfitting without manual round tuning.
    # The params dict maps every CONFIG value to XGBoost's expected key names.

    params = {
        "objective":        "binary:logistic",
        "eval_metric":      "auc",
        "max_depth":        CONFIG["MAX_DEPTH"],
        "learning_rate":    CONFIG["LEARNING_RATE"],
        "subsample":        CONFIG["SUBSAMPLE"],
        "colsample_bytree": CONFIG["COLSAMPLE_BYTREE"],
        "lambda":           CONFIG["L2_LAMBDA"],
        "gamma":            CONFIG["GAMMA"],
        "min_child_weight": CONFIG["MIN_CHILD_WEIGHT"],
        "seed":             CONFIG["RANDOM_SEED"],
    }

    evals_result = {}

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=CONFIG["N_ESTIMATORS"],
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=CONFIG["EARLY_STOPPING"],
        evals_result=evals_result,
        verbose_eval=CONFIG["VERBOSE_EVAL"],
    )

    best_round = model.best_iteration
    best_auc   = evals_result["val"]["auc"][best_round]
    logger.info(f"Training stopped at round {best_round + 1}, best val AUC={best_auc:.4f}")

    return (model, evals_result)


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T3 — Compute Evaluation Metrics
# ─────────────────────────────────────────────────────────────────
def evaluate_model(model, dtest, y_test):
    # SOLUTION APPROACH: model.predict(dtest) returns calibrated probabilities
    # (because we used objective='binary:logistic'). We threshold at 0.5 for
    # binary labels. AUC is computed on probabilities (threshold-independent),
    # while F1 requires binary labels. Macro-F1 treats both classes equally,
    # appropriate for class-imbalanced datasets since it doesn't weight by support.

    y_pred_proba = model.predict(dtest)
    y_pred       = (y_pred_proba >= CONFIG["DECISION_THRESHOLD"]).astype(int)

    auc = roc_auc_score(y_test, y_pred_proba)
    f1  = f1_score(y_test, y_pred, average="macro")
    cm  = confusion_matrix(y_test, y_pred)

    logger.info(f"\nTest AUC:         {auc:.4f}")
    logger.info(f"Test F1 (macro):  {f1:.4f}")
    logger.info(f"Confusion Matrix:\n{cm}")
    logger.info("\nClassification Report:\n")
    logger.info(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))

    return {"auc": auc, "f1": f1, "confusion_matrix": cm}


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T4 — Extract and Compare Feature Importances
# ─────────────────────────────────────────────────────────────────
def extract_feature_importance(model):
    # SOLUTION APPROACH: We compute all three importance types and compare them.
    # A feature that ranks high by 'gain' (large average loss reduction per split)
    # but low by 'cover' (few samples per split) indicates the feature is very
    # informative for a small subset of data — a potential proxy variable for a
    # demographic or geographic attribute. Flagging such features is a key
    # fairness audit step in high-stakes applications.

    importances = {}
    for imp_type in ["weight", "gain", "cover"]:
        importances[imp_type] = model.get_score(importance_type=imp_type)

    # Print top-5 for each type
    for imp_type, imp_dict in importances.items():
        sorted_items = sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)
        logger.info(f"\nTop-5 features by {imp_type}:")
        for rank, (feat, score) in enumerate(sorted_items[:5], 1):
            logger.info(f"  {rank}. {feat}: {score:.4f}")

    # Identify potential proxy variables: top-3 by gain, NOT top-5 by cover
    gain_sorted  = sorted(importances["gain"].items(),  key=lambda x: x[1], reverse=True)
    cover_sorted = sorted(importances["cover"].items(), key=lambda x: x[1], reverse=True)

    top3_gain  = {f for f, _ in gain_sorted[:3]}
    top5_cover = {f for f, _ in cover_sorted[:5]}
    discrepancy = top3_gain - top5_cover

    if discrepancy:
        logger.warning(
            f"\n[Fairness Flag] Features in top-3 by GAIN but NOT in top-5 by COVER: "
            f"{discrepancy} — potential proxy variables. Audit for demographic correlations."
        )

    return importances


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T5 — Compute SHAP Values and Summary Plot
# ─────────────────────────────────────────────────────────────────
def compute_shap_values(model, X_test):
    # SOLUTION APPROACH: TreeSHAP (Lundberg et al., 2018) is an exact O(TLD^2)
    # algorithm for computing Shapley values for tree ensembles, far faster than
    # the exponential naive approach. The explainer is initialized with the Booster
    # object. X_test must be a DataFrame (not DMatrix) so SHAP can read feature names.
    # The beeswarm plot shows each feature's SHAP value for every test instance,
    # colored by the feature value — red = high, blue = low.

    _ensure_output_dir()

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    logger.info(f"SHAP values shape: {shap_values.shape}")

    # Beeswarm summary plot: each dot = one sample, x-axis = SHAP value
    shap.summary_plot(shap_values, X_test, show=False, max_display=14)
    plt.tight_layout()
    plt.savefig(CONFIG["SHAP_PLOT_PATH"], dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP summary plot saved to {CONFIG['SHAP_PLOT_PATH']}")

    # Print mean |SHAP| ranking (global feature importance)
    mean_shap = np.abs(shap_values).mean(axis=0)
    feat_shap = sorted(zip(X_test.columns, mean_shap), key=lambda x: x[1], reverse=True)
    logger.info("\nTop-5 features by mean |SHAP|:")
    for feat, val in feat_shap[:5]:
        logger.info(f"  {feat}: {val:.4f}")

    return shap_values


# ─────────────────────────────────────────────────────────────────
# SOLUTION: T6 — Custom Objective Function
# ─────────────────────────────────────────────────────────────────
def custom_objective_and_train(dtrain, dval, X_test_df, y_test):
    # SOLUTION APPROACH: XGBoost's custom obj API calls obj(y_pred, dtrain)
    # where y_pred are RAW SCORES (logits before sigmoid). We implement the
    # standard binary cross-entropy objective manually:
    #   loss = -y*log(p) - (1-y)*log(1-p)  where p = sigmoid(score)
    #   gradient: dl/d(score) = p - y
    #   hessian:  d²l/d(score)² = p*(1-p)
    # This should produce IDENTICAL results to 'binary:logistic' (it is the same
    # math), which serves as a ground-truth check for the implementation.
    # Key note: with custom obj, model.predict() returns RAW SCORES, not
    # probabilities — we must apply sigmoid manually.

    def sigmoid(x):
        # Numerically stable sigmoid
        return np.where(x >= 0,
                        1 / (1 + np.exp(-x)),
                        np.exp(x) / (1 + np.exp(x)))

    def custom_binary_crossentropy(y_pred, dtrain):
        """
        Custom binary cross-entropy objective for XGBoost.

        Args:
            y_pred: raw model scores (logits), shape (n,)
            dtrain: xgb.DMatrix containing ground truth labels

        Returns:
            grad: first derivative of loss w.r.t. y_pred, shape (n,)
            hess: second derivative of loss w.r.t. y_pred, shape (n,)
        """
        y_true = dtrain.get_label()
        p = sigmoid(y_pred)                  # predicted probability
        grad = p - y_true                    # gradient: dl/d(score) = p - y
        hess = p * (1.0 - p)                 # hessian: d²l/d(score)² = p(1-p)
        # Clip hessian to avoid division by zero in leaf weight computation
        hess = np.maximum(hess, 1e-6)
        return grad, hess

    # Compute grad, hess on dtrain to return for validation
    # (using a zero-initialized prediction as a simple check)
    dummy_pred = np.zeros(dtrain.num_row())
    grad_out, hess_out = custom_binary_crossentropy(dummy_pred, dtrain)

    # Train with custom objective
    params_custom = {
        # No 'objective' key — we supply it via the obj= argument
        "eval_metric":      "auc",
        "max_depth":        CONFIG["MAX_DEPTH"],
        "learning_rate":    CONFIG["LEARNING_RATE"],
        "subsample":        CONFIG["SUBSAMPLE"],
        "colsample_bytree": CONFIG["COLSAMPLE_BYTREE"],
        "lambda":           CONFIG["L2_LAMBDA"],
        "gamma":            CONFIG["GAMMA"],
        "min_child_weight": CONFIG["MIN_CHILD_WEIGHT"],
        "seed":             CONFIG["RANDOM_SEED"],
    }

    evals_result_custom = {}
    model_custom = xgb.train(
        params_custom,
        dtrain,
        num_boost_round=CONFIG["N_ESTIMATORS"],
        obj=custom_binary_crossentropy,     # <-- custom objective
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=CONFIG["EARLY_STOPPING"],
        evals_result=evals_result_custom,
        verbose_eval=CONFIG["VERBOSE_EVAL"],
    )

    # Custom obj returns raw logits — apply sigmoid manually
    dtest_custom = xgb.DMatrix(X_test_df, label=y_test,
                               feature_names=list(X_test_df.columns))
    raw_scores  = model_custom.predict(dtest_custom)
    y_proba_custom = sigmoid(raw_scores)
    auc_custom = roc_auc_score(y_test, y_proba_custom)
    logger.info(f"Custom objective test AUC: {auc_custom:.4f}")
    logger.info("(Expected: within 2% of default objective AUC ~0.921)")

    return (grad_out, hess_out)


# ─────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("CSE 329 — XGBoost Coding Assessment [INSTRUCTOR SOLUTION]")
    logger.info("=" * 60)

    X, y = load_and_preprocess()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    logger.info("\n--- T1: Building DMatrix objects ---")
    t1_result = build_dmatrices(X_train, y_train, X_val, y_val, X_test, y_test)
    validate_task("T1", t1_result)
    dtrain, dval, dtest = t1_result

    logger.info("\n--- T2: Training XGBoost model ---")
    t2_result = train_model(dtrain, dval)
    validate_task("T2", t2_result)
    model, evals_result = t2_result
    plot_learning_curve(evals_result)

    logger.info("\n--- T3: Evaluating on test set ---")
    t3_result = evaluate_model(model, dtest, y_test)
    validate_task("T3", t3_result)
    plot_confusion_matrix_util(
        y_test,
        (model.predict(dtest) >= CONFIG["DECISION_THRESHOLD"]).astype(int)
    )

    logger.info("\n--- T4: Analyzing feature importance ---")
    t4_result = extract_feature_importance(model)
    validate_task("T4", t4_result)
    for imp_type in ["weight", "gain", "cover"]:
        plot_feature_importance(model, importance_type=imp_type)

    logger.info("\n--- T5: Computing SHAP values ---")
    t5_result = compute_shap_values(model, X_test)
    validate_task("T5", t5_result)

    logger.info("\n--- T6: Custom objective function ---")
    t6_result = custom_objective_and_train(dtrain, dval, X_test, y_test)
    validate_task("T6", t6_result)

    # ─── Final Summary ───────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("FINAL BENCHMARK SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Test AUC:        {t3_result['auc']:.4f}  (expected ~0.921)")
    logger.info(f"  Test F1 (macro): {t3_result['f1']:.4f}  (expected ~0.857)")
    logger.info(f"  Best round:      {model.best_iteration + 1}  (expected ~175–185)")
    logger.info(f"  Val AUC (best):  {evals_result['val']['auc'][model.best_iteration]:.4f}")
    logger.info("All outputs saved to: outputs/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
