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
    optuna==3.5.0  (optional, for T6 bonus hyperparameter tuning)

Dataset: UCI Adult Income Dataset (binary classification)
  Source: https://archive.ics.uci.edu/dataset/2/adult
  Task: Predict whether income >50K (binary classification)
  Download: Fetched automatically via sklearn.datasets.fetch_openml

Run: python coding_boilerplate.py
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

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)


# ─────────────────────────────────────────────────────────────────
# CONFIG — all hyperparameters and constants here; no magic numbers
# ─────────────────────────────────────────────────────────────────
CONFIG = {
    # Data
    "DATASET_NAME":        "adult",
    "DATASET_VERSION":     2,
    "RANDOM_SEED":         42,
    "TEST_SIZE":           0.15,        # 15% for final test set
    "VAL_SIZE":            0.1765,      # 17.65% of remaining ≈ 15% of total

    # XGBoost training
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

    # Classification threshold
    "DECISION_THRESHOLD":  0.5,

    # Output paths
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
# DATA LOADING AND PREPROCESSING — pre-completed; do NOT modify
# ─────────────────────────────────────────────────────────────────
def load_and_preprocess():
    """
    Load UCI Adult dataset, encode features, and return clean DataFrames.
    XGBoost handles NaN natively — we encode '?' as NaN and let it flow through.
    """
    logger.info("Loading UCI Adult dataset via fetch_openml...")
    data = fetch_openml(
        name=CONFIG["DATASET_NAME"],
        version=CONFIG["DATASET_VERSION"],
        as_frame=True,
        parser="auto"
    )
    X, y = data.data.copy(), data.target.copy()

    # Binary target: >50K → 1, <=50K → 0
    y = (y.str.strip() == ">50K").astype(int)

    # Replace '?' with NaN (XGBoost supports native missing value handling)
    X.replace("?", np.nan, inplace=True)

    # Encode categorical columns as integer codes (-1 for NaN → XGBoost missing)
    for col in X.select_dtypes(include=["category", "object"]).columns:
        X[col] = pd.Categorical(X[col]).codes.astype(float)
        X[col] = X[col].replace(-1, np.nan)  # explicit NaN for missing

    logger.info(f"Dataset shape: {X.shape}, Positive rate: {y.mean():.3f}")
    return X, y


def split_data(X, y):
    """
    Stratified 70/15/15 train/val/test split.
    Stratification preserves class balance in all splits.
    """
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
    logger.info(
        f"Split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────────────────────────
# PLOTTING UTILITIES — pre-completed; do NOT modify
# ─────────────────────────────────────────────────────────────────
import os

def _ensure_output_dir():
    os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

def plot_learning_curve(evals_result: dict):
    """Plot train/val AUC over boosting rounds."""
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
    """Bar chart of top-15 features by specified importance type."""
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
    """Save confusion matrix as PNG."""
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
# VALIDATION HARNESS — call validate_task(id, result) to check work
# Pre-completed; do NOT modify
# ─────────────────────────────────────────────────────────────────
def validate_task(task_id: str, result):
    """
    Lightweight correctness checker for each TODO.
    Call after completing each task to verify your implementation.
    """
    checks = {
        "T1": lambda r: (
            isinstance(r, tuple) and len(r) == 3 and
            all(isinstance(d, xgb.DMatrix) for d in r)
        ),
        "T2": lambda r: (
            isinstance(r, tuple) and
            isinstance(r[0], xgb.Booster) and
            isinstance(r[1], dict) and
            "val" in r[1]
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
            isinstance(r, np.ndarray) and
            r.ndim == 2
        ),
        "T6": lambda r: (
            isinstance(r, tuple) and
            len(r) == 2 and
            isinstance(r[0], np.ndarray) and
            isinstance(r[1], np.ndarray) and
            r[0].shape == r[1].shape
        ),
    }
    if task_id not in checks:
        logger.warning(f"No validator defined for {task_id}")
        return
    try:
        passed = checks[task_id](result)
    except Exception as e:
        logger.error(f"[{task_id}] Validator raised exception: {e}")
        return
    if passed:
        logger.info(f"[{task_id}] ✓ PASSED validation")
    else:
        logger.error(
            f"[{task_id}] ✗ FAILED validation — check return type and values"
        )


# ─────────────────────────────────────────────────────────────────
# TODO SECTIONS — implement each function below
# ─────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────
# TODO [T1]: Build XGBoost DMatrix Objects
# Bloom's Level: Apply
# Difficulty: Easy | Expected lines: ~8
# Description:
#   XGBoost's native DMatrix format is memory-efficient and supports
#   missing values natively without imputation. Convert the pre-split
#   pandas DataFrames (X_train, y_train, X_val, y_val, X_test, y_test)
#   into xgb.DMatrix objects. Include feature names for interpretability.
#   Return a tuple: (dtrain, dval, dtest).
# Hints:
#   1. xgb.DMatrix(data, label=...) accepts pandas DataFrames directly.
#   2. Pass feature_names=list(X_train.columns) to enable named importance.
# Expected behavior: dtrain.num_row() == len(X_train), all three are
#   xgb.DMatrix instances. Call validate_task("T1", result) when done.
# ─────────────────────────────────────────────────────────────────
def build_dmatrices(X_train, y_train, X_val, y_val, X_test, y_test):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T1 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# TODO [T2]: Train XGBoost with Early Stopping
# Bloom's Level: Apply
# Difficulty: Easy–Medium | Expected lines: ~20
# Description:
#   Build a params dict from CONFIG values and train an XGBoost model
#   using xgb.train(). Enable early stopping based on validation AUC.
#   Store evaluation results in an evals_result dict for later plotting.
#   Return a tuple: (model, evals_result).
# Hints:
#   1. The params dict must include 'objective', 'eval_metric', 'max_depth',
#      'learning_rate', 'subsample', 'colsample_bytree', 'lambda', 'gamma',
#      'min_child_weight', 'seed' — all from CONFIG.
#   2. Pass evals=[(dtrain,'train'),(dval,'val')] and
#      early_stopping_rounds=CONFIG["EARLY_STOPPING"] to xgb.train().
# Expected behavior: Returns Booster; val AUC in evals_result is ~0.92.
#   Call validate_task("T2", result) when done.
# ─────────────────────────────────────────────────────────────────
def train_model(dtrain, dval):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T2 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# TODO [T3]: Compute Evaluation Metrics
# Bloom's Level: Apply
# Difficulty: Medium | Expected lines: ~15
# Description:
#   Evaluate the trained model on the test DMatrix. Compute three metrics:
#   (1) ROC-AUC using predicted probabilities, (2) macro-F1 using binary
#   predictions at CONFIG["DECISION_THRESHOLD"], (3) confusion matrix.
#   Print a formatted classification report. Return a dict with keys
#   'auc', 'f1', 'confusion_matrix'.
# Hints:
#   1. model.predict(dtest) returns probabilities in [0,1] — not class labels.
#   2. Apply threshold: y_pred = (proba >= CONFIG["DECISION_THRESHOLD"]).astype(int)
# Expected behavior: AUC ~0.921, F1 (macro) ~0.857.
#   Call validate_task("T3", result) when done.
# ─────────────────────────────────────────────────────────────────
def evaluate_model(model, dtest, y_test):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T3 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# TODO [T4]: Extract and Compare Feature Importances
# Bloom's Level: Analyze
# Difficulty: Medium | Expected lines: ~20
# Description:
#   XGBoost provides three types of feature importance: 'weight', 'gain',
#   and 'cover'. Compute all three, print the top-5 features for each type,
#   and identify any feature that ranks in the TOP 3 for 'gain' but NOT in
#   the top 5 for 'cover'. Such discrepancies signal high-information but
#   low-coverage features — potential proxy variable indicators.
#   Return a dict: {'weight': {feat: score, ...}, 'gain': ..., 'cover': ...}
# Hints:
#   1. model.get_score(importance_type='gain') returns {feature: score} dict.
#   2. Sort by value to find rank; set operations identify discrepancies.
# Expected behavior: top-3 by gain includes 'capital-gain' and 'age'.
#   Call validate_task("T4", result) when done.
# ─────────────────────────────────────────────────────────────────
def extract_feature_importance(model):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T4 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# TODO [T5]: Compute SHAP Values and Generate Summary Plot
# Bloom's Level: Analyze
# Difficulty: Medium–Hard | Expected lines: ~15
# Description:
#   SHAP (SHapley Additive exPlanations) provides model-agnostic, locally
#   accurate feature attributions. Use shap.TreeExplainer for XGBoost
#   (it uses the fast TreeSHAP algorithm). Compute SHAP values on X_test
#   (as a pandas DataFrame, not DMatrix). Generate and save a beeswarm
#   summary plot to CONFIG["SHAP_PLOT_PATH"]. Return the raw shap_values
#   numpy array of shape (n_test_samples, n_features).
# Hints:
#   1. shap.TreeExplainer(model) — model is the xgb.Booster object.
#   2. explainer.shap_values(X_test) expects a DataFrame, not DMatrix.
#      Pass show=False to shap.summary_plot() then plt.savefig() manually.
# Expected behavior: shap_values.shape == (len(X_test), n_features).
#   Call validate_task("T5", result) when done.
# ─────────────────────────────────────────────────────────────────
def compute_shap_values(model, X_test):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T5 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# TODO [T6]: Design a Custom Objective Function
# Bloom's Level: Create
# Difficulty: Hard | Expected lines: ~25
# Description:
#   XGBoost's custom objective API requires a function with signature:
#     custom_obj(y_pred, dtrain) -> (grad, hessian)
#   where y_pred are raw scores (before sigmoid), and dtrain is the DMatrix.
#   Implement a custom binary cross-entropy objective that MATCHES the
#   behavior of 'binary:logistic'. Then train a new model using your custom
#   objective (pass obj=custom_obj to xgb.train, with eval_metric='auc').
#   Return a tuple: (grad_array, hessian_array) computed on dtrain.
# Hints:
#   1. For binary cross-entropy, y_hat = sigmoid(y_pred) = 1/(1+exp(-y_pred)).
#      grad_i = y_hat_i - y_i; hess_i = y_hat_i * (1 - y_hat_i).
#   2. The custom obj function is passed as the 'obj' argument to xgb.train().
#      Note: when using custom obj, XGBoost outputs raw scores — apply sigmoid
#      manually to get probabilities: proba = 1/(1+np.exp(-model.predict(d))).
# Expected behavior: Custom obj AUC should be within 2% of default objective.
#   Call validate_task("T6", result) when done.
# ─────────────────────────────────────────────────────────────────
def custom_objective_and_train(dtrain, dval, X_test_df, y_test):
    # >>> YOUR CODE HERE <<<
    raise NotImplementedError("TODO T6 not yet implemented")
    # >>> END YOUR CODE <<<


# ─────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT — do NOT modify
# ─────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("CSE 329 — XGBoost Coding Assessment")
    logger.info("=" * 60)

    # --- Data preparation ---
    X, y = load_and_preprocess()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # --- T1: Build DMatrix ---
    logger.info("\n--- T1: Building DMatrix objects ---")
    t1_result = build_dmatrices(X_train, y_train, X_val, y_val, X_test, y_test)
    validate_task("T1", t1_result)
    dtrain, dval, dtest = t1_result

    # --- T2: Train model ---
    logger.info("\n--- T2: Training XGBoost model ---")
    t2_result = train_model(dtrain, dval)
    validate_task("T2", t2_result)
    model, evals_result = t2_result
    plot_learning_curve(evals_result)

    # --- T3: Evaluate ---
    logger.info("\n--- T3: Evaluating on test set ---")
    t3_result = evaluate_model(model, dtest, y_test)
    validate_task("T3", t3_result)
    plot_confusion_matrix_util(y_test, (model.predict(dtest) >= CONFIG["DECISION_THRESHOLD"]).astype(int))

    # --- T4: Feature importance ---
    logger.info("\n--- T4: Analyzing feature importance ---")
    t4_result = extract_feature_importance(model)
    validate_task("T4", t4_result)
    for imp_type in ["weight", "gain", "cover"]:
        plot_feature_importance(model, importance_type=imp_type)

    # --- T5: SHAP ---
    logger.info("\n--- T5: Computing SHAP values ---")
    t5_result = compute_shap_values(model, X_test)
    validate_task("T5", t5_result)

    # --- T6: Custom objective ---
    logger.info("\n--- T6: Custom objective function ---")
    t6_result = custom_objective_and_train(dtrain, dval, X_test, y_test)
    validate_task("T6", t6_result)

    logger.info("\n" + "=" * 60)
    logger.info("All tasks completed. Check outputs/ for saved plots.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
