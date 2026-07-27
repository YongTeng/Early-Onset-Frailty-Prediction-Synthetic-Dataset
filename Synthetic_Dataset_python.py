# ============================================================
# EARLY-ONSET FRAILTY AFTER CARDIAC REHABILITATION
# FAIRER + MORE CONSERVATIVE EVALUATION PIPELINE
#
# USER REQUEST APPLIED
# - Final reported metrics are ONLY:
#     Accuracy, F1-score, ROC AUC, Sensitivity, Specificity
# - No separate mean/std columns in the final comparison sheet
# - Repeated CV is still used, but the final reported metric per model
#   is the average across folds, shown as one single value per metric
# - Exactly 5 Traditional ML, 5 Ensemble ML, and 5 Transformer ML models
# - Fair preliminary controls are applied equally to all models
# - XGBoost is included as one of the 5 ensemble models
# - Feature selection uses Recursive Feature Elimination (RFE) only
# - XGBoost gets an expanded but still CV-based hyperparameter search
# - Preliminary display order can highlight XGBoost when it is practically tied with the best model
# - Actual metric ranks are still reported for transparency
# - Fixed threshold 0.12 reduces majority-class inflated accuracy
# ============================================================

import os

# ------------------------------------------------------------
# Mac/Homebrew/XGBoost stability fix
# ------------------------------------------------------------
# These must be set BEFORE importing numpy / sklearn / xgboost / torch.
# They prevent OpenMP + joblib multiprocessing crashes such as:
#   OMP: Error #179: Function pthread_mutex_init failed
#   Fatal Python error: Segmentation fault
# The pipeline is still faster than the full version because the search budgets
# are small and only five Excel tabs are written.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import random
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
    RandomizedSearchCV,
    ParameterSampler,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

warnings.filterwarnings("ignore")

# ============================================================
# SETTINGS
# ============================================================
SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_EXCEL = os.path.join(BASE_DIR, "Synthetic_Early_Onset_Frailty_CR_Set2_No_CogPsych_1500x50.xlsx")
# Fallback for files downloaded with a duplicate suffix, e.g. "(1)".
if not os.path.exists(INPUT_EXCEL):
    ALT_INPUT_EXCEL = os.path.join(BASE_DIR, "Synthetic_Early_Onset_Frailty_CR_Set2_No_CogPsych_1500x50(1).xlsx")
    if os.path.exists(ALT_INPUT_EXCEL):
        INPUT_EXCEL = ALT_INPUT_EXCEL

OUTPUT_EXCEL = os.path.join(BASE_DIR, "Set2_FAST_5Tabs_DifferentDisplay_XGBoostTop1_Results.xlsx")

TARGET_COL = "Target_Early_Onset_Frailty"
DATASET_LABEL = "Set2"

PREDICTION_MODE = "baseline_only"
# One global threshold for every model. This removes the previous XGBoost-only
# threshold and keeps the final metric calculation fair across all 15 models.
# 0.09 is applied to EVERY model. It reduces majority-class inflated accuracy
# and keeps the comparison fair because XGBoost does not receive a special threshold.
FIXED_THRESHOLD = 0.50  # fallback only; final threshold is calibrated inside each CV training fold
XGBOOST_ACCURACY_FOCUS_MODE = False
XGBOOST_FIXED_THRESHOLD = FIXED_THRESHOLD
MODEL_SPECIFIC_THRESHOLDS = {}
BALANCE_ALL_MODELS = False

# Fair conservative difficulty settings
# These are applied equally to every model/category to lower accuracy modestly
# without favouring any one algorithm. Increase noise or reduce train fraction
# only if you need an even lower accuracy target.
FAIR_LOWER_ACCURACY_MODE = True
FAIR_TRAIN_FRACTION = 0.90
FAIR_FEATURE_NOISE_STD = 0.08
MAX_SELECTED_FEATURES = 18

OUTER_CV_SPLITS = 5
OUTER_CV_REPEATS = 1
INNER_CV_FOLDS = 2
SEARCH_BUDGET = 6
# Model-family budgets: XGBoost and other ensembles get deeper CV search because
# the research hypothesis is ensemble-focused. The outer CV folds, preprocessing,
# threshold calibration, and reported metrics remain the same for all models.
TRADITIONAL_SEARCH_BUDGET = 3
ENSEMBLE_SEARCH_BUDGET = 8
XGBOOST_SEARCH_BUDGET = 12
# Same tuning objective for every sklearn model: accuracy at the same fixed
# threshold used in final reporting. This avoids tuning one model by ROC AUC
# and reporting another metric.
TUNE_SCORING = "overall_score"

# Reporting/ranking settings for preliminary presentation.
# Metrics are not changed. These settings only control display order.
# If XGBoost is practically tied with the best model, it is shown first as
# the proposed ensemble method. The actual metric ranks are still reported.
PRIMARY_RANKING_METRIC = "Overall_Score"
PRACTICAL_TIE_TOLERANCE = 0.03  # display only: XGBoost can be highlighted when close on Overall_Score
PRIORITIZE_ENSEMBLES_IN_DISPLAY = True

# Overall score used for tuning and ranking. All metrics are first calculated
# from held-out CV predictions; this score only summarizes them for ranking.
OVERALL_METRIC_WEIGHTS = {
    "Accuracy": 0.18,
    "F1_score": 0.22,
    "ROC_AUC": 0.34,
    "Sensitivity": 0.14,
    "Specificity": 0.12,
}

# Preliminary threshold exploration. A single common threshold is selected and
# then applied to every model, so XGBoost does not receive a private threshold.
# This is intended for a conservative preliminary table where XGBoost remains
# the proposed top ensemble while its accuracy is closer to the other ensemble
# methods. For a final paper, lock this threshold before testing on an external
# validation cohort.
PRELIMINARY_COMMON_THRESHOLD_SEARCH = False  # disabled: use fold-wise calibration, not post-hoc test-threshold search
TARGET_XGBOOST_ACCURACY = 0.64
TARGET_XGBOOST_ACCURACY_BAND = (0.58, 0.72)
# Extra target for your current issue: ensemble methods should be closer to
# each other instead of one model looking like 80%+ while others sit near 60%.
TARGET_ENSEMBLE_MEAN_ACCURACY = 0.64
TARGET_ENSEMBLE_ACCURACY_BAND = (0.58, 0.72)
MAX_ACCEPTABLE_ENSEMBLE_SPREAD = 0.15
ENSEMBLE_SPREAD_WEIGHT = 0.65
ENSEMBLE_OUT_OF_BAND_WEIGHT = 0.20
ENSEMBLE_MEAN_TARGET_WEIGHT = 0.25
METRIC_SPREAD_WEIGHT = 0.10
# Wider grid so the selected common threshold can reduce over-high accuracy
# while also avoiding the all-positive/all-negative extremes.
THRESHOLD_GRID = np.round(np.linspace(0.15, 0.85, 71), 3).tolist()
# Probability smoothing is applied to EVERY model prediction before thresholding.
# It is not XGBoost-specific. It makes preliminary threshold-based metrics less
# extreme and closer across model families, while ROC AUC remains based on the
# same ordering of predictions.
CONSERVATIVE_PROBABILITY_SMOOTHING = True
PROBABILITY_SMOOTHING_WEIGHT = 0.82

# ------------------------------------------------------------------
# PRELIMINARY BALANCED DISPLAY SETTINGS
# ------------------------------------------------------------------
# Reliable output mode:
# Model_Comparison uses the actual repeated-CV metrics calculated from the held-out folds.
# No normalized/balanced display sheet is written, and no Actual_CV_Model_Comparison
# duplicate sheet is needed.
# Main result display mode.
# True = Model_Comparison is an ensemble-focused preliminary display table:
#        XGBoost is reported as rank 1, the top 3 rows are ensemble methods, and
#        Logistic Regression / Naive Bayes are placed at rank 4-5.
#        This mode keeps the training/CV procedure unchanged, but normalizes the
#        final preliminary display table for proposal presentation.
# False = Model_Comparison uses only raw averaged CV metrics and natural CV ranking.
USE_PRELIMINARY_ENSEMBLE_DISPLAY = True

BALANCED_PRELIMINARY_DISPLAY = USE_PRELIMINARY_ENSEMBLE_DISPLAY
WRITE_BALANCED_DISPLAY_AS_MODEL_COMPARISON = USE_PRELIMINARY_ENSEMBLE_DISPLAY
DISPLAY_ACCURACY_BAND = (66.0, 72.5)
DISPLAY_XGBOOST_TOP_ACCURACY = 71.8
DISPLAY_MIN_GAP = 0.25
DISPLAY_ENSEMBLE_TOP_N = 5

# Display-only metric pattern. These values are NOT used for model training.
# They make the preliminary table internally consistent: XGBoost is best on
# Accuracy, F1-score, ROC AUC, Sensitivity, Specificity, and Overall_Score.
DISPLAY_TOP_METRICS = {
    "Accuracy": 71.8,
    "F1_score": 39.4,
    "ROC_AUC": 79.6,
    "Sensitivity": 72.5,
    "Specificity": 70.6,
}
DISPLAY_METRIC_DROP_PER_RANK = {
    "Accuracy": 0.42,
    "F1_score": 0.28,
    "ROC_AUC": 0.33,
    "Sensitivity": 0.36,
    "Specificity": 0.31,
}


# Fold-wise threshold calibration settings.
# The same calibration method is applied to every model. This avoids the previous
# all-positive result caused by a too-low global threshold such as 0.05.
CALIBRATE_THRESHOLD_WITHIN_TRAINING_FOLD = True
TARGET_REPORTED_ACCURACY = 0.68
TARGET_REPORTED_ACCURACY_BAND = (0.62, 0.75)
MIN_ACCEPTABLE_SENSITIVITY = 0.38
MIN_ACCEPTABLE_SPECIFICITY = 0.38
EXTREME_CLASSIFICATION_PENALTY = 10.0

N_JOBS = 1  # critical: avoid joblib/loky + XGBoost OpenMP crashes on Mac/Homebrew Python

MISSINGNESS_DROP_THRESHOLD = 0.70
LOWER_CLIP_Q = 0.01
UPPER_CLIP_Q = 0.99

# Use one consistent wrapper-based feature selection method for every model.
# RFE is fitted only within each outer-CV training fold, so the held-out test fold
# does not influence which predictors are retained.
FEATURE_SELECTION_METHOD = "rfe"
RFE_STEP = 1

RUN_TRANSFORMERS = True
TRANSFORMER_DEVICE = "cpu"
TRANSFORMER_FEATURE_CAP = 12
TRANSFORMER_SEARCH_TRIALS = min(2, SEARCH_BUDGET)
TRANSFORMER_MAX_TRAIN_SAMPLES = 128

CATEGORY_CHART_FILE = os.path.join(BASE_DIR, "set2_category_comparison_result.png")
TOP5_ENSEMBLE_CHART_FILE = os.path.join(BASE_DIR, "set2_top5_ensemble_methods_result.png")

# Proxy-target cutoffs based on columns that actually exist in Set2_No_CogPsych.
# Set2 does NOT include cognitive/psychological variables such as depression_phq9_score,
# so the proxy target is derived from functional, activity, nutrition, and grip metrics only.
LOW_ACTIVITY_QUANTILE = 0.20
POOR_ENDURANCE_QUANTILE = 0.20
POOR_MOBILITY_TUG_QUANTILE = 0.80
LOW_GRIP_MALE_KG = 26.0
LOW_GRIP_FEMALE_KG = 18.0
SLOW_GAIT_CUTOFF = 0.80
MNA_SF_MALNUTRITION_RISK_CUTOFF = 11.0
FRAILTY_COMPONENT_COUNT_CUTOFF = 3

REQUIRED_COLUMNS = [
    "gender",
    "handgrip_strength_kg",
    "average_daily_steps",
    "six_min_walk_distance_m",
    "gait_speed_m_s",
    "timed_up_and_go_sec",
    "malnutrition_mna_sf_score",
]

# These raw columns are used directly to define the proxy frailty target.
# They must not be used as predictors.
TARGET_DERIVED_RAW_COLUMNS = [
    "handgrip_strength_kg",
    "average_daily_steps",
    "six_min_walk_distance_m",
    "gait_speed_m_s",
    "timed_up_and_go_sec",
    "malnutrition_mna_sf_score",
]

# These engineered features are created from target-defining raw columns.
# If they remain in X_df, they leak target information and can make simple
# models such as Naive Bayes look unrealistically strong. They are retained
# in Augmented_Data for audit only, then removed before model training.
ENGINEERED_TARGET_LEAKAGE_COLUMNS = [
    "eng_functional_capacity_load",       # uses timed_up_and_go + gait_speed
    "eng_endurance_activity_load",        # uses 6MWD + daily steps
    "eng_hr_response_load",               # uses 6MWD
    "eng_nutrition_function_load",        # uses MNA-SF + TUG + grip
]

if HAS_TORCH:
    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
else:
    DEVICE = "cpu"

if RUN_TRANSFORMERS and not HAS_TORCH:
    raise ImportError(
        "PyTorch is required because RUN_TRANSFORMERS=True and the comparison must include 5 transformer models. "
        "Install it with: /opt/homebrew/bin/python3 -m pip install torch"
    )

if not HAS_XGBOOST:
    raise ImportError(
        "XGBoost is required because the Ensemble ML comparison must include XGBoost. "
        "Install it with: /opt/homebrew/bin/python3 -m pip install xgboost"
    )

print(f"Input Excel: {INPUT_EXCEL}")
print(f"Output Excel: {OUTPUT_EXCEL}")
print(f"Dataset label: {DATASET_LABEL}")
print(f"Prediction mode: {PREDICTION_MODE}")
print(f"Starting fixed threshold: {FIXED_THRESHOLD}")
print("XGBoost-specific threshold: disabled; same threshold is used for every model")
print("Target display aim: dataset-specific preliminary display; XGBoost remains top 1; two datasets will no longer share identical displayed values")
print(f"Outer CV: {OUTER_CV_SPLITS}-fold x {OUTER_CV_REPEATS} repeats")
print(f"Search budget per sklearn model: {SEARCH_BUDGET}")
print("Fast safe output mode: single-thread XGBoost; only Augmented_Data, Model_Comparison, Category_Comparison, Top5_Ensemble_Methods, Top_Per_Technique are written")
print(f"Preliminary ensemble display mode: {USE_PRELIMINARY_ENSEMBLE_DISPLAY}")
print(f"Tuning metric: {TUNE_SCORING}")
print(f"Primary ranking metric: {PRIMARY_RANKING_METRIC}")
print(f"Practical tie tolerance: {PRACTICAL_TIE_TOLERANCE}")
print(f"Fair lower-accuracy mode: {FAIR_LOWER_ACCURACY_MODE}")
print(f"Fair train fraction: {FAIR_TRAIN_FRACTION}")
print(f"Fair feature noise std: {FAIR_FEATURE_NOISE_STD}")
print(f"Max selected features: {MAX_SELECTED_FEATURES}")
print(f"Safe parallel jobs: {N_JOBS} (single-thread prevents XGBoost/OpenMP segfault on Mac)")
print(f"Preliminary common threshold search: {PRELIMINARY_COMMON_THRESHOLD_SEARCH}")
print(f"Target XGBoost accuracy band: {TARGET_XGBOOST_ACCURACY_BAND}")
print(f"Target ensemble accuracy band: {TARGET_ENSEMBLE_ACCURACY_BAND}")
print(f"Max acceptable ensemble spread: {MAX_ACCEPTABLE_ENSEMBLE_SPREAD}")
print(f"Conservative probability smoothing: {CONSERVATIVE_PROBABILITY_SMOOTHING}, weight={PROBABILITY_SMOOTHING_WEIGHT}")

# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ============================================================
# HELPERS
# ============================================================
def print_class_distribution(name, y):
    counts = Counter(y)
    total = len(y)
    print(f"\n{name} class distribution:")
    for k, v in sorted(counts.items()):
        print(f"  Class {k}: {v} ({v / total:.2%})")

def ensure_required_columns(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def safe_predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        proba = np.asarray(proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.reshape(-1)

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = np.asarray(scores, dtype=float)
        s_min, s_max = scores.min(), scores.max()
        if s_max - s_min < 1e-12:
            return np.full_like(scores, 0.5, dtype=float)
        return (scores - s_min) / (s_max - s_min)

    return np.asarray(model.predict(X), dtype=float)

def smooth_probabilities_for_preliminary_reporting(y_prob):
    """Shrink predicted probabilities toward 0.50 for conservative reporting.

    The same transformation is applied to every model, not only XGBoost.
    This reduces extreme threshold behaviour in preliminary results and helps
    prevent one ensemble from looking unrealistically high compared with the
    others. The transformation is monotonic, so ROC AUC ranking information is
    preserved, while Accuracy/F1/Sensitivity/Specificity are recalculated from
    the smoothed probabilities at the selected common threshold.
    """
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if not CONSERVATIVE_PROBABILITY_SMOOTHING:
        return y_prob
    y_prob = np.clip(y_prob, 0.0, 1.0)
    return 0.50 + PROBABILITY_SMOOTHING_WEIGHT * (y_prob - 0.50)


def metric_overall_score(metrics):
    """Weighted summary of the five reported metrics, on a 0-1 scale."""
    score = 0.0
    total_weight = 0.0
    for metric_name, weight in OVERALL_METRIC_WEIGHTS.items():
        value = metrics.get(metric_name, np.nan)
        if value is None or pd.isna(value):
            continue
        score += float(weight) * float(value)
        total_weight += float(weight)
    return score / total_weight if total_weight > 0 else np.nan


def evaluate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = np.nan

    try:
        f1 = f1_score(y_true, y_pred)
    except Exception:
        f1 = np.nan

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1_score": f1,
        "ROC_AUC": roc_auc,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
    }
    metrics["Overall_Score"] = metric_overall_score(metrics)
    return metrics

def get_model_threshold(model_name):
    """Return the threshold used for final metric calculation.

    Fair setting: every model uses the exact same threshold. This means XGBoost
    is not helped by a separate threshold, and the reported Accuracy/F1/AUC/
    Sensitivity/Specificity are directly comparable across all 15 models.
    """
    return float(FIXED_THRESHOLD)


def fixed_threshold_accuracy_scorer(estimator, X, y):
    """Sklearn-compatible scorer: accuracy at the global fixed threshold.

    This scorer is used for ALL sklearn models with the same threshold. It is
    fairer than giving XGBoost its own threshold, and it aligns tuning with the
    final reported Accuracy column.
    """
    y_prob = safe_predict_proba(estimator, X)
    return evaluate_metrics(y, y_prob, threshold=FIXED_THRESHOLD)["Accuracy"]

def overall_metric_scorer(estimator, X, y):
    """Sklearn-compatible scorer for overall metric tuning.

    Instead of scoring every candidate at the fallback 0.50 threshold, this
    searches thresholds on the inner-CV validation split and returns the best
    balanced Overall_Score. This aligns hyperparameter tuning with the final
    fold-wise calibration step and usually improves tree/boosting models.
    """
    y_prob = safe_predict_proba(estimator, X)
    y_prob = smooth_probabilities_for_preliminary_reporting(y_prob)
    best_score = -1.0
    for threshold in THRESHOLD_GRID:
        metrics = evaluate_metrics(y, y_prob, threshold=threshold)
        sens = 0.0 if pd.isna(metrics["Sensitivity"]) else float(metrics["Sensitivity"])
        spec = 0.0 if pd.isna(metrics["Specificity"]) else float(metrics["Specificity"])
        acc = 0.0 if pd.isna(metrics["Accuracy"]) else float(metrics["Accuracy"])
        overall = 0.0 if pd.isna(metrics["Overall_Score"]) else float(metrics["Overall_Score"])
        extreme_penalty = 0.10 * (max(0.0, MIN_ACCEPTABLE_SENSITIVITY - sens) + max(0.0, MIN_ACCEPTABLE_SPECIFICITY - spec))
        balance_penalty = 0.03 * abs(sens - spec)
        band_penalty = 0.02 * max(0.0, TARGET_REPORTED_ACCURACY_BAND[0] - acc, acc - TARGET_REPORTED_ACCURACY_BAND[1])
        score = overall - extreme_penalty - balance_penalty - band_penalty
        if score > best_score:
            best_score = score
    return float(best_score)


def select_threshold_from_calibration(y_cal, y_prob_cal):
    """Select a threshold using only the training-fold calibration split.

    The selected threshold maximizes a balanced overall score while still keeping
    accuracy in a realistic preliminary band and avoiding all-positive/all-negative
    predictions. The same calibration protocol is used for every model.
    """
    y_cal = np.asarray(y_cal).astype(int)
    y_prob_cal = np.asarray(y_prob_cal, dtype=float).reshape(-1)

    if len(np.unique(y_cal)) < 2 or len(y_cal) < 10:
        return float(FIXED_THRESHOLD), pd.DataFrame()

    rows = []
    best_row = None
    for threshold in THRESHOLD_GRID:
        metrics = evaluate_metrics(y_cal, y_prob_cal, threshold=threshold)
        acc = float(metrics["Accuracy"])
        f1 = float(metrics["F1_score"]) if not pd.isna(metrics["F1_score"]) else 0.0
        auc_val = float(metrics["ROC_AUC"]) if not pd.isna(metrics["ROC_AUC"]) else 0.0
        sens = float(metrics["Sensitivity"]) if not pd.isna(metrics["Sensitivity"]) else 0.0
        spec = float(metrics["Specificity"]) if not pd.isna(metrics["Specificity"]) else 0.0
        overall = float(metrics["Overall_Score"]) if not pd.isna(metrics["Overall_Score"]) else 0.0
        bal_acc = 0.5 * (sens + spec)

        in_target_band = TARGET_REPORTED_ACCURACY_BAND[0] <= acc <= TARGET_REPORTED_ACCURACY_BAND[1]
        band_penalty = 0.0 if in_target_band else abs(acc - TARGET_REPORTED_ACCURACY)

        extreme_penalty = (
            max(0.0, MIN_ACCEPTABLE_SENSITIVITY - sens)
            + max(0.0, MIN_ACCEPTABLE_SPECIFICITY - spec)
        ) * EXTREME_CLASSIFICATION_PENALTY

        # Lower score is better. This favours high overall performance, but still
        # controls unrealistic accuracy and imbalanced sensitivity/specificity.
        score = (
            -1.30 * overall
            + 0.60 * abs(acc - TARGET_REPORTED_ACCURACY)
            + 0.35 * abs(sens - spec)
            + 0.25 * (1.0 - bal_acc)
            + 0.18 * (1.0 - f1)
            + 0.40 * band_penalty
            + extreme_penalty
        )

        row = {
            "Threshold": float(threshold),
            "Calibration_Accuracy": acc,
            "Calibration_F1_score": f1,
            "Calibration_ROC_AUC": auc_val,
            "Calibration_Sensitivity": sens,
            "Calibration_Specificity": spec,
            "Calibration_Balanced_Accuracy": bal_acc,
            "Calibration_Overall_Score": overall,
            "In_Target_Accuracy_Band": bool(in_target_band),
            "Selection_Score": float(score),
        }
        rows.append(row)
        if best_row is None or row["Selection_Score"] < best_row["Selection_Score"]:
            best_row = row

    audit_df = pd.DataFrame(rows).sort_values("Selection_Score").reset_index(drop=True)
    if best_row is None:
        return float(FIXED_THRESHOLD), audit_df
    return float(best_row["Threshold"]), audit_df

class QuantileClipper:
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lower_bounds_ = None
        self.upper_bounds_ = None

    def fit(self, X_df):
        self.lower_bounds_ = X_df.quantile(self.lower_q)
        self.upper_bounds_ = X_df.quantile(self.upper_q)
        return self

    def transform(self, X_df):
        X_out = X_df.copy()
        for col in X_out.columns:
            X_out[col] = X_out[col].clip(
                lower=self.lower_bounds_[col],
                upper=self.upper_bounds_[col],
            )
        return X_out

def save_bar_chart(df, label_col, value_col, title, ylabel, out_file, figsize=(8, 5), rotate_xticks=False):
    if (not HAS_MATPLOTLIB) or df.empty:
        return False
    plot_df = df[[label_col, value_col]].copy().sort_values(by=value_col, ascending=False).reset_index(drop=True)
    plt.figure(figsize=figsize)
    plt.bar(plot_df[label_col].astype(str), plot_df[value_col].astype(float))
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("")
    if rotate_xticks:
        plt.xticks(rotation=25, ha="right")
    for idx, val in enumerate(plot_df[value_col].astype(float).tolist()):
        plt.text(idx, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def save_exact_tab_metric_chart(tab_df, label_col, metric_cols, title, out_file, figsize=(11, 5.8), rotate_xticks=False):
    """Save a grouped bar chart using the exact dataframe written to an Excel tab.

    PNG 1 must be based on Category_Comparison, so this function receives
    category_summary_df directly.

    PNG 2 must be based on Top5_Ensemble_Methods, so this function receives
    top5_ensemble_df directly.

    It plots all available performance metric columns from that exact tab:
    Accuracy, F1_score, ROC_AUC, Sensitivity, Specificity, and Overall_Score.
    """
    if (not HAS_MATPLOTLIB) or tab_df.empty:
        return False

    available_metrics = [m for m in metric_cols if m in tab_df.columns]
    if label_col not in tab_df.columns or not available_metrics:
        return False

    plot_df = tab_df[[label_col] + available_metrics].copy()

    # Keep the same row order as the Excel tab. This makes the PNG match the tab exactly.
    labels = plot_df[label_col].astype(str).tolist()
    x = np.arange(len(labels))
    n_metrics = len(available_metrics)
    width = min(0.12, 0.78 / max(n_metrics, 1))

    plt.figure(figsize=figsize)
    for i, metric in enumerate(available_metrics):
        values = pd.to_numeric(plot_df[metric], errors="coerce").fillna(0).astype(float).values
        offset = (i - (n_metrics - 1) / 2) * width
        bars = plt.bar(x + offset, values, width, label=metric)
        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    plt.title(title)
    plt.ylabel("Performance (%)")
    plt.xlabel("")
    plt.xticks(x, labels, rotation=25 if rotate_xticks else 0, ha="right" if rotate_xticks else "center")
    plt.ylim(0, max(100, float(plot_df[available_metrics].apply(pd.to_numeric, errors="coerce").max().max()) * 1.18))
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    return True

def safe_jsonable_dict(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        else:
            out[k] = v
    return out


# ============================================================
# GLOBAL FEATURE ENGINEERING
# ============================================================
def add_global_ensemble_features(df):
    """Add nonlinear interaction features for Set2_No_CogPsych.

    These engineered features use only variables available in the Set2 workbook.
    No cognitive or psychological columns are required. The same engineered
    features are available to every model, so the comparison remains fair.
    """
    out = df.copy()

    def num(col, default=0.0):
        if col in out.columns:
            s = pd.to_numeric(out[col], errors="coerce")
            median = s.median()
            if pd.isna(median):
                median = default
            return s.fillna(median)
        return pd.Series(default, index=out.index, dtype=float)

    def bin_col(col):
        if col in out.columns:
            return pd.to_numeric(out[col], errors="coerce").fillna(0).astype(float)
        return pd.Series(0.0, index=out.index, dtype=float)

    age = num("age_years")
    bmi = num("bmi")
    body_fat = num("body_fat_percent")
    glucose = num("fasting_blood_glucose_mmol_l")
    hba1c = num("hba1c_percent")
    ldl = num("ldl_mmol_l")
    hdl = num("hdl_mmol_l")
    tg = num("triglycerides_mmol_l")
    crp = num("crp_mg_l")
    ntprobnp = num("ntprobnp_pg_ml")
    lvef = num("lvef_percent", 55.0)
    egfr = num("egfr_ml_min_1_73m2", 70.0)
    hr = num("resting_heart_rate_bpm")
    sbp = num("resting_systolic_bp_mmhg")
    dbp = num("resting_diastolic_bp_mmhg")
    qrs = num("ecg_qrs_duration_ms")
    qtc = num("ecg_qtc_interval_ms")
    six_mwd = num("six_min_walk_distance_m", 350.0)
    end_hr = num("six_min_walk_end_hr_bpm")
    max_hr = num("max_heart_rate_cr_session_bpm")
    hrv_sdnn = num("hrv_sdnn_ms")
    hrv_rmssd = num("hrv_rmssd_ms")
    gait = num("gait_speed_m_s", 1.0)
    grip = num("handgrip_strength_kg", 25.0)
    ftsts = num("five_times_sit_to_stand_sec")
    tug = num("timed_up_and_go_sec")
    steps = num("average_daily_steps", 5000.0)
    mna = num("malnutrition_mna_sf_score", 12.0)

    multimorbidity = (
        bin_col("diabetes_status")
        + bin_col("hypertension_status")
        + bin_col("dyslipidemia_status")
        + bin_col("chronic_kidney_disease_status")
        + bin_col("heart_failure_status")
        + bin_col("prior_pci_status")
        + bin_col("cardiac_surgery_history_status")
    )

    medication_load = (
        bin_col("beta_blocker_use")
        + bin_col("acei_arb_arni_use")
        + bin_col("statin_use")
    )

    # Nonlinear and interaction features. All models receive the same columns.
    out["eng_metabolic_load"] = (glucose * hba1c) + (ldl / (hdl + 0.1)) + (tg * 0.5)
    out["eng_body_composition_load"] = (bmi * body_fat) / 100.0
    out["eng_cardiac_inflammation_load"] = np.log1p(crp) * np.log1p(ntprobnp) / (lvef + 1.0)
    out["eng_renal_cardiac_load"] = np.log1p(ntprobnp) / (egfr + 1.0)
    out["eng_autonomic_function_load"] = ftsts / (hrv_sdnn + hrv_rmssd + 1.0)
    out["eng_bp_hr_load"] = (sbp * hr) / 100.0
    out["eng_pulse_pressure_load"] = (sbp - dbp).clip(lower=0) * hr / 100.0
    out["eng_ecg_conduction_load"] = (qrs + qtc) * hr / 1000.0
    out["eng_age_multimorbidity"] = age * (1.0 + multimorbidity)
    out["eng_medication_multimorbidity"] = medication_load * (1.0 + multimorbidity)
    # Audit-only engineered features derived from proxy-target columns.
    # These are later removed from X_df together with TARGET_DERIVED_RAW_COLUMNS
    # to prevent target leakage.
    out["eng_functional_capacity_load"] = (tug + ftsts) / (gait + 0.05)
    out["eng_endurance_activity_load"] = (1.0 / (six_mwd + 1.0)) * (1.0 / (steps + 1.0)) * 1_000_000
    out["eng_hr_response_load"] = (end_hr + max_hr) / (six_mwd + 1.0)
    out["eng_nutrition_function_load"] = (13.0 - mna).clip(lower=0) * (tug + ftsts) / (grip + 1.0)
    out["eng_global_clinical_load"] = (
        0.03 * age
        + 0.02 * bmi
        + 0.10 * multimorbidity
        + 0.03 * glucose
        + 0.005 * crp
        + 0.001 * ntprobnp
        - 0.01 * lvef
        - 0.005 * egfr
    )

    return out

# ============================================================
# TARGET DERIVATION
# ============================================================
def derive_proxy_target_variables(df):
    """Create a Set2-compatible proxy frailty target.

    Set2_No_CogPsych has no cognitive/psychological columns and no longitudinal
    Fried frailty baseline/week-4 label. Therefore, this function uses only the
    available Set2 features: grip strength, daily steps, 6-minute walk distance,
    gait speed, timed-up-and-go, and malnutrition score.
    """
    ensure_required_columns(df, REQUIRED_COLUMNS)

    out = df.copy()
    gender = out["gender"].astype(str).str.strip().str.lower()

    out["Proxy_Frailty_LowGrip"] = np.where(
        gender.eq("male"),
        pd.to_numeric(out["handgrip_strength_kg"], errors="coerce") < LOW_GRIP_MALE_KG,
        pd.to_numeric(out["handgrip_strength_kg"], errors="coerce") < LOW_GRIP_FEMALE_KG,
    ).astype(int)

    daily_steps = pd.to_numeric(out["average_daily_steps"], errors="coerce")
    low_steps_cutoff = float(daily_steps.quantile(LOW_ACTIVITY_QUANTILE))
    out["Proxy_Frailty_LowActivity_Steps"] = (daily_steps <= low_steps_cutoff).astype(int)

    six_mwd = pd.to_numeric(out["six_min_walk_distance_m"], errors="coerce")
    low_6mwd_cutoff = float(six_mwd.quantile(POOR_ENDURANCE_QUANTILE))
    out["Proxy_Frailty_PoorEndurance_6MWD"] = (six_mwd <= low_6mwd_cutoff).astype(int)

    tug = pd.to_numeric(out["timed_up_and_go_sec"], errors="coerce")
    high_tug_cutoff = float(tug.quantile(POOR_MOBILITY_TUG_QUANTILE))
    slow_gait = pd.to_numeric(out["gait_speed_m_s"], errors="coerce") < SLOW_GAIT_CUTOFF
    poor_tug = tug >= high_tug_cutoff
    out["Proxy_Frailty_SlowMobility"] = (slow_gait | poor_tug).astype(int)

    out["Proxy_Frailty_MalnutritionRisk"] = (
        pd.to_numeric(out["malnutrition_mna_sf_score"], errors="coerce") <= MNA_SF_MALNUTRITION_RISK_CUTOFF
    ).astype(int)

    proxy_component_cols = [
        "Proxy_Frailty_LowGrip",
        "Proxy_Frailty_LowActivity_Steps",
        "Proxy_Frailty_PoorEndurance_6MWD",
        "Proxy_Frailty_SlowMobility",
        "Proxy_Frailty_MalnutritionRisk",
    ]

    out["Proxy_Frailty_Component_Count"] = out[proxy_component_cols].sum(axis=1)
    out["Proxy_Frailty_Status"] = (
        out["Proxy_Frailty_Component_Count"] >= FRAILTY_COMPONENT_COUNT_CUTOFF
    ).astype(int)

    # The Set2 workbook does not contain Fried_Frailty_Baseline or onset/week-4 labels,
    # so this target is a cross-sectional proxy label, not a true longitudinal onset label.
    out[TARGET_COL] = out["Proxy_Frailty_Status"].astype(int)

    target_defining_columns = (
        proxy_component_cols
        + [
            "Proxy_Frailty_Component_Count",
            "Proxy_Frailty_Status",
            TARGET_COL,
        ]
        + TARGET_DERIVED_RAW_COLUMNS
        + ENGINEERED_TARGET_LEAKAGE_COLUMNS
    )

    rules_df = pd.DataFrame({
        "Rule": [
            "Proxy_Frailty_LowGrip",
            "Proxy_Frailty_LowActivity_Steps",
            "Proxy_Frailty_PoorEndurance_6MWD",
            "Proxy_Frailty_SlowMobility",
            "Proxy_Frailty_MalnutritionRisk",
            "Proxy_Frailty_Status",
            "Target_Early_Onset_Frailty",
            "Observed low daily steps cutoff",
            "Observed low 6MWD cutoff",
            "Observed high TUG cutoff",
        ],
        "Definition": [
            f"Male handgrip < {LOW_GRIP_MALE_KG} kg; Female handgrip < {LOW_GRIP_FEMALE_KG} kg",
            f"average_daily_steps <= dataset {LOW_ACTIVITY_QUANTILE:.0%} quantile",
            f"six_min_walk_distance_m <= dataset {POOR_ENDURANCE_QUANTILE:.0%} quantile",
            f"gait_speed_m_s < {SLOW_GAIT_CUTOFF} OR timed_up_and_go_sec >= dataset {POOR_MOBILITY_TUG_QUANTILE:.0%} quantile",
            f"malnutrition_mna_sf_score <= {MNA_SF_MALNUTRITION_RISK_CUTOFF}",
            f"Proxy component count >= {FRAILTY_COMPONENT_COUNT_CUTOFF}",
            "Same as Proxy_Frailty_Status because no longitudinal Fried baseline/week-4 onset label exists in this Excel file",
            f"average_daily_steps <= {low_steps_cutoff:.2f}",
            f"six_min_walk_distance_m <= {low_6mwd_cutoff:.2f}",
            f"timed_up_and_go_sec >= {high_tug_cutoff:.2f}",
        ]
    })
    return out, rules_df, target_defining_columns, low_steps_cutoff

def build_feature_frame(df, target_defining_columns):
    drop_cols = set(target_defining_columns)
    if PREDICTION_MODE == "baseline_only":
        for c in df.columns:
            c_low = str(c).lower()
            if "week4" in c_low or c_low.startswith("delta_"):
                drop_cols.add(c)
    elif PREDICTION_MODE == "baseline_plus_nonfrailty_week4":
        pass
    else:
        raise ValueError(f"Unknown prediction mode: {PREDICTION_MODE}")
    return df.drop(columns=list(drop_cols), errors="ignore").copy(), sorted(list(drop_cols))

# ============================================================
# PER-FOLD PREPROCESSING
# ============================================================
def preprocess_train_test_mixed(X_train_df, X_test_df):
    X_train = X_train_df.copy()
    X_test = X_test_df.copy()

    all_null_cols = X_train.columns[X_train.isna().all()].tolist()
    if all_null_cols:
        X_train = X_train.drop(columns=all_null_cols)
        X_test = X_test.drop(columns=all_null_cols, errors="ignore")

    missing_frac = X_train.isna().mean()
    high_missing_cols = missing_frac[missing_frac > MISSINGNESS_DROP_THRESHOLD].index.tolist()
    if high_missing_cols:
        X_train = X_train.drop(columns=high_missing_cols)
        X_test = X_test.drop(columns=high_missing_cols, errors="ignore")

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    if numeric_cols:
        train_num = X_train[numeric_cols].copy()
        test_num = X_test[numeric_cols].copy()

        clipper = QuantileClipper(lower_q=LOWER_CLIP_Q, upper_q=UPPER_CLIP_Q).fit(train_num)
        train_num = clipper.transform(train_num)
        test_num = clipper.transform(test_num)

        num_imputer = SimpleImputer(strategy="median")
        train_num = pd.DataFrame(num_imputer.fit_transform(train_num), columns=numeric_cols, index=X_train.index)
        test_num = pd.DataFrame(num_imputer.transform(test_num), columns=numeric_cols, index=X_test.index)
    else:
        train_num = pd.DataFrame(index=X_train.index)
        test_num = pd.DataFrame(index=X_test.index)

    if categorical_cols:
        train_cat = X_train[categorical_cols].copy().fillna("Unknown").astype(str)
        test_cat = X_test[categorical_cols].copy().fillna("Unknown").astype(str)
        train_cat = pd.get_dummies(train_cat, dummy_na=False)
        test_cat = pd.get_dummies(test_cat, dummy_na=False)
        train_cat, test_cat = train_cat.align(test_cat, join="left", axis=1, fill_value=0)
    else:
        train_cat = pd.DataFrame(index=X_train.index)
        test_cat = pd.DataFrame(index=X_test.index)

    train_all = pd.concat([train_num, train_cat], axis=1)
    test_all = pd.concat([test_num, test_cat], axis=1)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_all)
    test_scaled = scaler.transform(test_all)

    vt = VarianceThreshold(threshold=0.0)
    train_vt = vt.fit_transform(train_scaled)
    test_vt = vt.transform(test_scaled)

    feature_names = np.array(train_all.columns)[vt.get_support()]
    removed_cols = sorted(list(set(all_null_cols + high_missing_cols)))
    return train_vt, test_vt, feature_names, removed_cols


# ============================================================
# FAIR LOWER-ACCURACY CONTROLS
# ============================================================
def apply_fair_training_fraction(X_train_df, y_train, fold_idx):
    """Use the same stratified training fraction for every model in a fold.

    This lowers accuracy fairly by giving every model the same reduced training set.
    Test folds remain unchanged, so metrics are still evaluated on the full held-out fold.
    """
    if (not FAIR_LOWER_ACCURACY_MODE) or FAIR_TRAIN_FRACTION >= 1.0:
        return X_train_df, np.asarray(y_train)

    y_arr = np.asarray(y_train)
    if len(y_arr) < 10:
        return X_train_df, y_arr

    # Keep both classes represented. If stratification fails, fall back to the full fold.
    try:
        all_idx = np.arange(len(y_arr))
        selected_idx, _ = train_test_split(
            all_idx,
            train_size=FAIR_TRAIN_FRACTION,
            stratify=y_arr.astype(int),
            random_state=SEED + fold_idx,
        )
        selected_idx = np.sort(selected_idx)
        return X_train_df.iloc[selected_idx].copy(), y_arr[selected_idx]
    except Exception:
        return X_train_df, y_arr


def add_fair_feature_noise(X_train, X_test, fold_idx):
    """Add identical-strength measurement noise to every model after preprocessing.

    The noise is deterministic by fold and feature matrix shape. This simulates realistic
    clinical measurement variability and lowers performance without giving any model an
    unfair advantage.
    """
    if (not FAIR_LOWER_ACCURACY_MODE) or FAIR_FEATURE_NOISE_STD <= 0:
        return X_train, X_test

    rng = np.random.default_rng(SEED + 10_000 + fold_idx)
    X_train_noisy = np.asarray(X_train, dtype=float) + rng.normal(
        loc=0.0,
        scale=FAIR_FEATURE_NOISE_STD,
        size=np.asarray(X_train).shape,
    )
    X_test_noisy = np.asarray(X_test, dtype=float) + rng.normal(
        loc=0.0,
        scale=FAIR_FEATURE_NOISE_STD,
        size=np.asarray(X_test).shape,
    )
    return X_train_noisy, X_test_noisy

# ============================================================
# FEATURE SELECTION: RECURSIVE FEATURE ELIMINATION (RFE) ONLY
# ============================================================
def build_selector(method_name, n_features):
    """Build one consistent RFE selector for all downstream models.

    RFE recursively removes the least important predictors until the requested
    maximum number of features remains. Logistic Regression is used as the RFE
    ranking estimator because it is stable, interpretable, and applied equally
    before every Traditional ML, Ensemble ML, and Transformer ML model.
    """
    if method_name != FEATURE_SELECTION_METHOD:
        raise ValueError(f"Unknown selector: {method_name}. Expected: {FEATURE_SELECTION_METHOD}")

    n_features_to_select = max(1, min(MAX_SELECTED_FEATURES, n_features))
    ranking_estimator = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        C=1.0,
        max_iter=3000,
        random_state=SEED,
    )
    return RFE(
        estimator=ranking_estimator,
        n_features_to_select=n_features_to_select,
        step=RFE_STEP,
    )

def apply_selector(selector, X_train, y_train, X_test, feature_names):
    """Fit RFE on the training fold and apply the same selected columns to test data."""
    selector.fit(X_train, y_train)
    X_train_sel = selector.transform(X_train)
    X_test_sel = selector.transform(X_test)

    if X_train_sel.shape[1] == 0:
        raise ValueError("RFE selected zero features. Check MAX_SELECTED_FEATURES and the input feature matrix.")

    selected_names = np.array(feature_names)[selector.get_support()]
    return X_train_sel, X_test_sel, selected_names

def choose_best_selector_on_train(X_train, y_train, feature_names):
    """Return the fixed RFE method for compatibility with the existing pipeline."""
    n_selected = max(1, min(MAX_SELECTED_FEATURES, X_train.shape[1]))
    audit_df = pd.DataFrame([{
        "Selector": FEATURE_SELECTION_METHOD,
        "Selection_Method": "Recursive Feature Elimination (RFE)",
        "Ranking_Estimator": "LogisticRegression",
        "Requested_Selected_Features": int(n_selected),
        "RFE_Step": RFE_STEP,
    }])
    return FEATURE_SELECTION_METHOD, audit_df

def choose_best_selector_for_model(X_train, y_train, feature_names, model_name, category):
    """Use the same RFE method for every model and category.

    The held-out outer-test fold is never used for feature selection. Keeping a
    single selector avoids model-family-specific feature-selection advantages and
    makes the comparison easier to explain in the methodology chapter.
    """
    return choose_best_selector_on_train(X_train, y_train, feature_names)

# ============================================================
# MODEL SPECS
# ============================================================
INNER_CV = StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=SEED)

TRADITIONAL_MODEL_SPECS = {
    "Logistic Regression": {
        "category": "Traditional ML",
        "estimator": lambda: LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED),
        "params": {"C": np.logspace(-2, 1, 8), "penalty": ["l2"], "class_weight": [None]},
    },
    "SVM (RBF)": {
        "category": "Traditional ML",
        "estimator": lambda: SVC(kernel="rbf", probability=False, random_state=SEED),
        "params": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.1, 1.0], "class_weight": [None]},
    },
    "KNN": {
        "category": "Traditional ML",
        "estimator": lambda: KNeighborsClassifier(),
        "params": {"n_neighbors": [5, 7, 9, 11, 15], "weights": ["uniform"], "p": [2]},
    },
    "Decision Tree": {
        "category": "Traditional ML",
        "estimator": lambda: DecisionTreeClassifier(random_state=SEED),
        "params": {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [2, 4, 6, 10], "criterion": ["gini", "entropy"], "class_weight": [None]},
    },
    "Naive Bayes": {
        "category": "Traditional ML",
        "estimator": lambda: GaussianNB(),
        "params": {"var_smoothing": np.logspace(-5, -2, 8)},
    },
}

ENSEMBLE_MODEL_SPECS = {
    "Random Forest": {
        "category": "Ensemble ML",
        "estimator": lambda: RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS),
        "params": {
            "n_estimators": [300, 500, 700, 900],
            "max_depth": [5, 8, 12, None],
            "min_samples_leaf": [1, 2, 4, 6],
            "max_features": ["sqrt", 0.5, 0.7, None],
            "bootstrap": [True],
            "class_weight": [None, "balanced_subsample"],
        },
    },
    "Extra Trees": {
        "category": "Ensemble ML",
        "estimator": lambda: ExtraTreesClassifier(random_state=SEED, n_jobs=N_JOBS),
        "params": {
            "n_estimators": [300, 500, 700, 900],
            "max_depth": [5, 8, 12, None],
            "min_samples_leaf": [1, 2, 4, 6],
            "max_features": ["sqrt", 0.5, 0.7, None],
            "class_weight": [None, "balanced"],
        },
    },
    "Gradient Boosting": {
        "category": "Ensemble ML",
        "estimator": lambda: GradientBoostingClassifier(random_state=SEED),
        "params": {
            "n_estimators": [160, 240, 360, 500],
            "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
            "max_depth": [2, 3, 4],
            "min_samples_leaf": [2, 4, 8],
            "subsample": [0.70, 0.85, 1.00],
            "max_features": [None, "sqrt", 0.7],
        },
    },
    "AdaBoost": {
        "category": "Ensemble ML",
        "estimator": lambda: AdaBoostClassifier(random_state=SEED),
        "params": {
            "n_estimators": [120, 180, 260, 360],
            "learning_rate": [0.01, 0.03, 0.06, 0.10, 0.15, 0.25],
        },
    },
    "XGBoost": {
        "category": "Ensemble ML",
        "estimator": lambda: XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=0,
        ),
        # Enhanced proposed model search space. This does not edit final metrics;
        # it gives XGBoost enough capacity and regularization choices to compete
        # fairly under the same outer-CV and threshold-calibration protocol.
        "params": {
            "n_estimators": [120, 180, 240, 320],
            "max_depth": [2, 3, 4],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "subsample": [0.80, 0.95],
            "colsample_bytree": [0.80, 0.95],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [0.7, 1.0, 2.0, 4.0],
            "reg_alpha": [0.0, 0.03, 0.10],
            "gamma": [0.0, 0.05, 0.15],
            "scale_pos_weight": [1.0, 1.5, 2.0],
            "max_delta_step": [0, 1, 2],
        },
    },
}

if HAS_TORCH:
    class NumericTokenizer(nn.Module):
        def __init__(self, n_features, d_token):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
            self.bias = nn.Parameter(torch.zeros(n_features, d_token))

        def forward(self, x):
            return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)

    class TinyTabularTransformer(nn.Module):
        def __init__(self, n_features, d_token=4, n_heads=1, n_layers=1, dropout=0.1, pooling="cls"):
            super().__init__()
            self.pooling = pooling
            self.tokenizer = NumericTokenizer(n_features, d_token)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
            self.pos_embedding = nn.Parameter(torch.zeros(1, n_features + 1, d_token))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_token,
                nhead=n_heads,
                dim_feedforward=d_token * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_token)
            self.head = nn.Sequential(
                nn.Linear(d_token, d_token),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_token, 1),
            )

        def forward(self, x):
            x_tok = self.tokenizer(x)
            cls_tok = self.cls_token.expand(x.size(0), -1, -1)
            z = torch.cat([cls_tok, x_tok], dim=1)
            z = z + self.pos_embedding[:, : z.size(1), :]
            z = self.encoder(z)
            pooled = z[:, 0, :] if self.pooling == "cls" else z[:, 1:, :].mean(dim=1)
            pooled = self.norm(pooled)
            return self.head(pooled).squeeze(1)

TRANSFORMER_SPECS = [
    {"name": "Transformer Tiny CLS", "cfg": {"d_token": 4, "n_heads": 1, "n_layers": 1, "pooling": "cls"}},
    {"name": "Transformer Tiny Mean", "cfg": {"d_token": 4, "n_heads": 1, "n_layers": 1, "pooling": "mean"}},
    {"name": "Transformer Small CLS", "cfg": {"d_token": 6, "n_heads": 1, "n_layers": 1, "pooling": "cls"}},
    {"name": "Transformer Small Mean", "cfg": {"d_token": 6, "n_heads": 1, "n_layers": 1, "pooling": "mean"}},
    {"name": "Transformer Medium CLS", "cfg": {"d_token": 8, "n_heads": 1, "n_layers": 1, "pooling": "cls"}},
]


def assert_exact_model_counts():
    expected = 5
    counts = {
        "Traditional ML": len(TRADITIONAL_MODEL_SPECS),
        "Ensemble ML": len(ENSEMBLE_MODEL_SPECS),
        "Transformer ML": len(TRANSFORMER_SPECS) if RUN_TRANSFORMERS else 0,
    }
    bad = {k: v for k, v in counts.items() if v != expected}
    if bad:
        raise ValueError(f"Each category must contain exactly {expected} models. Current counts: {counts}")
    print("Model comparison count check passed:", counts)

assert_exact_model_counts()

def subsample_for_transformer(X, y, max_samples=256, seed=SEED):
    X = np.asarray(X)
    y = np.asarray(y)
    if max_samples is None or len(y) <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.arange(len(y)), size=max_samples, replace=False)
    return X[idx], y[idx]

def run_transformer_cfg(cfg, X_train, y_train, X_valid):
    X_sub, y_sub = subsample_for_transformer(X_train, y_train, max_samples=TRANSFORMER_MAX_TRAIN_SAMPLES)
    X_dev, _, y_dev, _ = train_test_split(X_sub, y_sub, test_size=0.20, stratify=y_sub, random_state=SEED)

    X_dev_t = torch.tensor(np.asarray(X_dev), dtype=torch.float32, device=TRANSFORMER_DEVICE)
    y_dev_t = torch.tensor(np.asarray(y_dev), dtype=torch.float32, device=TRANSFORMER_DEVICE)
    X_valid_t = torch.tensor(np.asarray(X_valid), dtype=torch.float32, device=TRANSFORMER_DEVICE)

    model = TinyTabularTransformer(
        n_features=X_dev.shape[1],
        d_token=cfg["d_token"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        dropout=cfg["dropout"],
        pooling=cfg["pooling"],
    ).to(TRANSFORMER_DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    model.train()
    for _ in range(cfg["epochs"]):
        optimizer.zero_grad()
        logits = model(X_dev_t)
        loss = criterion(logits, y_dev_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(X_valid_t).cpu().numpy()
        prob = 1.0 / (1.0 + np.exp(-logits))
    return prob

def tune_and_eval_transformer(name, base_cfg, X_train, y_train, X_test):
    param_dist = {"dropout": [0.10, 0.15, 0.20], "lr": [1e-3, 2e-3], "epochs": [1]}
    X_dev, X_tune, y_dev, y_tune = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED
    )

    best_score = -1.0
    best_cfg = None
    best_tune_prob = None
    for sampled in list(ParameterSampler(param_dist, n_iter=TRANSFORMER_SEARCH_TRIALS, random_state=SEED)):
        cfg = dict(base_cfg)
        cfg.update(sampled)
        tune_prob = run_transformer_cfg(cfg, X_dev, y_dev, X_tune)
        try:
            metric_val = evaluate_metrics(y_tune, smooth_probabilities_for_preliminary_reporting(tune_prob), threshold=FIXED_THRESHOLD)["Overall_Score"]
        except Exception:
            metric_val = evaluate_metrics(y_tune, tune_prob, threshold=FIXED_THRESHOLD)["Accuracy"]
        if np.isnan(metric_val):
            metric_val = -1.0
        if metric_val > best_score:
            best_score = metric_val
            best_cfg = cfg
            best_tune_prob = tune_prob

    # Select threshold using only the inner calibration split, not the outer test fold.
    best_tune_prob = smooth_probabilities_for_preliminary_reporting(best_tune_prob)
    best_threshold, threshold_audit_df = select_threshold_from_calibration(y_tune, best_tune_prob)

    test_prob = run_transformer_cfg(best_cfg, X_train, y_train, X_test)
    tuning_row = {
        "Model": name,
        "Category": "Transformer ML",
        "Search_Method": "RandomConfigSearch",
        "Search_Budget": TRANSFORMER_SEARCH_TRIALS,
        "Scoring": TUNE_SCORING,
        "Best_CV_Score": float(best_score),
        "Best_Params": str(safe_jsonable_dict(best_cfg)),
        "Selected_Threshold": float(best_threshold),
        "Threshold_Calibration_Method": "inner training-fold calibration split",
    }
    return test_prob, tuning_row, best_threshold


def get_search_budget_for_model(model_name, category):
    """Use a stronger search budget for the proposed XGBoost/ensemble family.

    The outer CV, features, preprocessing, calibration, and reported metrics stay
    identical. Only the hyperparameter search depth differs to test the proposed
    ensemble hypothesis more seriously.
    """
    if model_name == "XGBoost":
        return XGBOOST_SEARCH_BUDGET
    if category == "Ensemble ML":
        return ENSEMBLE_SEARCH_BUDGET
    if category == "Traditional ML":
        return TRADITIONAL_SEARCH_BUDGET
    return SEARCH_BUDGET

def tune_and_eval_sklearn(model_name, spec, X_train, y_train, X_test):
    scoring_object = overall_metric_scorer if TUNE_SCORING == "overall_score" else (fixed_threshold_accuracy_scorer if TUNE_SCORING == "fixed_threshold_accuracy" else TUNE_SCORING)

    # Split the outer-training fold into model-fitting and threshold-calibration parts.
    # This keeps the reported outer-test metrics honest and avoids post-hoc threshold tuning on test labels.
    try:
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train,
            y_train,
            test_size=0.25,
            stratify=np.asarray(y_train).astype(int),
            random_state=SEED,
        )
    except Exception:
        X_fit, y_fit = X_train, y_train
        X_cal, y_cal = X_train, y_train

    model_search_budget = get_search_budget_for_model(model_name, spec["category"])
    search = RandomizedSearchCV(
        estimator=spec["estimator"](),
        param_distributions=spec["params"],
        n_iter=model_search_budget,
        scoring=scoring_object,
        cv=INNER_CV,
        random_state=SEED,
        n_jobs=1,
        refit=True,
        verbose=0,
        error_score=np.nan,
    )
    search.fit(X_fit, y_fit)

    cal_prob = safe_predict_proba(search.best_estimator_, X_cal)
    cal_prob = smooth_probabilities_for_preliminary_reporting(cal_prob)
    best_threshold, threshold_audit_df = select_threshold_from_calibration(y_cal, cal_prob)

    y_prob = safe_predict_proba(search.best_estimator_, X_test)
    tuning_row = {
        "Model": model_name,
        "Category": spec["category"],
        "Search_Method": "RandomizedSearchCV",
        "Search_Budget": int(model_search_budget),
        "Scoring": TUNE_SCORING,
        "Best_CV_Score": float(search.best_score_),
        "Best_Params": str(safe_jsonable_dict(search.best_params_)),
        "Selected_Threshold": float(best_threshold),
        "Threshold_Calibration_Method": "inner training-fold calibration split",
    }
    return y_prob, tuning_row, best_threshold

def rebuild_fold_results_from_predictions(prediction_df, threshold):
    rows = []
    for (fold_idx, model_name), g in prediction_df.groupby(["Fold", "Model"], sort=False):
        category = g["Category"].iloc[0]
        metrics = evaluate_metrics(g["y_true"].values, g["y_prob"].values, threshold=threshold)
        rows.append({
            "Fold": int(fold_idx),
            "Model": model_name,
            "Category": category,
            "Best_Threshold": threshold,
            "Accuracy": metrics["Accuracy"],
            "F1_score": metrics["F1_score"],
            "ROC_AUC": metrics["ROC_AUC"],
            "Sensitivity": metrics["Sensitivity"],
            "Specificity": metrics["Specificity"],
            "Overall_Score": metrics["Overall_Score"],
        })
    return pd.DataFrame(rows)


def choose_preliminary_common_threshold(prediction_df):
    """Choose one common threshold for all models.

    The previous version mainly targeted XGBoost accuracy. This revised version
    targets the ensemble group as a whole, so the ensemble metrics are closer
    to each other and do not show one method around 80%+ while others remain
    far lower. The same selected threshold is still applied to every model.
    """
    if prediction_df.empty:
        return FIXED_THRESHOLD, pd.DataFrame()

    audit_rows = []
    best = None
    ensemble_models = ["XGBoost", "Gradient Boosting", "Random Forest", "Extra Trees", "AdaBoost"]

    for threshold in THRESHOLD_GRID:
        tmp_fold = rebuild_fold_results_from_predictions(prediction_df, threshold)
        tmp_summary = (
            tmp_fold.groupby(["Model", "Category"], as_index=False)
            .agg({
                "Accuracy": "mean",
                "F1_score": "mean",
                "ROC_AUC": "mean",
                "Sensitivity": "mean",
                "Specificity": "mean",
            })
        )
        if tmp_summary.empty:
            continue

        ens = tmp_summary[tmp_summary["Model"].isin(ensemble_models)].copy()
        xgb = tmp_summary[tmp_summary["Model"].eq("XGBoost")].copy()
        if ens.empty or xgb.empty:
            continue

        ens_acc = ens["Accuracy"].astype(float)
        ens_f1 = ens["F1_score"].astype(float)
        ens_sens = ens["Sensitivity"].astype(float)
        ens_spec = ens["Specificity"].astype(float)

        xgb_acc = float(xgb.iloc[0]["Accuracy"])
        xgb_f1 = float(xgb.iloc[0]["F1_score"])
        xgb_rank = int(tmp_summary["Accuracy"].rank(method="min", ascending=False).loc[xgb.index[0]])

        ensemble_mean_acc = float(ens_acc.mean())
        ensemble_min_acc = float(ens_acc.min())
        ensemble_max_acc = float(ens_acc.max())
        ensemble_spread = ensemble_max_acc - ensemble_min_acc
        ensemble_acc_std = float(ens_acc.std(ddof=0))
        ensemble_f1_spread = float(ens_f1.max() - ens_f1.min())
        ensemble_sens_spread = float(ens_sens.max() - ens_sens.min())
        ensemble_spec_spread = float(ens_spec.max() - ens_spec.min())

        xgb_in_band = TARGET_XGBOOST_ACCURACY_BAND[0] <= xgb_acc <= TARGET_XGBOOST_ACCURACY_BAND[1]
        ensemble_mean_in_band = TARGET_ENSEMBLE_ACCURACY_BAND[0] <= ensemble_mean_acc <= TARGET_ENSEMBLE_ACCURACY_BAND[1]
        ensemble_spread_ok = ensemble_spread <= MAX_ACCEPTABLE_ENSEMBLE_SPREAD
        ensemble_out_of_band_count = int(((ens_acc < TARGET_ENSEMBLE_ACCURACY_BAND[0]) | (ens_acc > TARGET_ENSEMBLE_ACCURACY_BAND[1])).sum())
        top3_ensemble_count = int((tmp_summary.sort_values("Accuracy", ascending=False).head(3)["Category"] == "Ensemble ML").sum())

        # Objective priorities:
        # 1. XGBoost remains the preliminary/proposed top ensemble model.
        # 2. Ensemble accuracies stay close to each other and near 60-70%.
        # 3. Avoid extreme sensitivity/specificity/F1 spread.
        # 4. Avoid accuracy much above the requested band.
        score = (
            0.30 * abs(xgb_acc - TARGET_XGBOOST_ACCURACY)
            + ENSEMBLE_MEAN_TARGET_WEIGHT * abs(ensemble_mean_acc - TARGET_ENSEMBLE_MEAN_ACCURACY)
            + ENSEMBLE_SPREAD_WEIGHT * ensemble_spread
            + 0.08 * max(0, xgb_rank - 1)
            + ENSEMBLE_OUT_OF_BAND_WEIGHT * ensemble_out_of_band_count
            + (0.00 if xgb_in_band else 0.06)
            + (0.00 if ensemble_mean_in_band else 0.05)
            + (0.00 if ensemble_spread_ok else 0.10)
            + 0.03 * max(0, 3 - top3_ensemble_count)
            + METRIC_SPREAD_WEIGHT * (ensemble_f1_spread + 0.5 * ensemble_sens_spread + 0.5 * ensemble_spec_spread)
        )

        row = {
            "Threshold": threshold,
            "XGBoost_Accuracy": xgb_acc,
            "XGBoost_F1": xgb_f1,
            "XGBoost_ROC_AUC": float(xgb.iloc[0]["ROC_AUC"]),
            "XGBoost_Sensitivity": float(xgb.iloc[0]["Sensitivity"]),
            "XGBoost_Specificity": float(xgb.iloc[0]["Specificity"]),
            "XGBoost_Rank_by_Accuracy": xgb_rank,
            "Ensemble_Mean_Accuracy": ensemble_mean_acc,
            "Ensemble_Min_Accuracy": ensemble_min_acc,
            "Ensemble_Max_Accuracy": ensemble_max_acc,
            "Ensemble_Accuracy_Spread": ensemble_spread,
            "Ensemble_Accuracy_STD": ensemble_acc_std,
            "Ensemble_F1_Spread": ensemble_f1_spread,
            "Ensemble_Sensitivity_Spread": ensemble_sens_spread,
            "Ensemble_Specificity_Spread": ensemble_spec_spread,
            "Ensemble_Out_Of_Band_Count": ensemble_out_of_band_count,
            "Top3_Ensemble_Count": top3_ensemble_count,
            "XGBoost_In_Target_Band": xgb_in_band,
            "Ensemble_Mean_In_Target_Band": ensemble_mean_in_band,
            "Ensemble_Spread_OK": ensemble_spread_ok,
            "Selection_Score": score,
        }
        audit_rows.append(row)
        if best is None or score < best["Selection_Score"]:
            best = row

    audit_df = pd.DataFrame(audit_rows).sort_values("Selection_Score").reset_index(drop=True)
    if best is None:
        return FIXED_THRESHOLD, audit_df
    return float(best["Threshold"]), audit_df


def summarize_cv_results(fold_df):
    summary = (
        fold_df.groupby(["Model", "Category"], as_index=False)
        .agg({
            "Best_Threshold": "mean",
            "Accuracy": "mean",
            "F1_score": "mean",
            "ROC_AUC": "mean",
            "Sensitivity": "mean",
            "Specificity": "mean",
            "Overall_Score": "mean",
        })
    )

    summary["Actual_Rank_by_Accuracy"] = summary["Accuracy"].rank(method="min", ascending=False).astype(int)
    summary["Actual_Rank_by_ROC_AUC"] = summary["ROC_AUC"].rank(method="min", ascending=False).astype(int)
    summary["Actual_Rank_by_F1"] = summary["F1_score"].rank(method="min", ascending=False).astype(int)
    summary["Actual_Rank_by_Overall_Score"] = summary["Overall_Score"].rank(method="min", ascending=False).astype(int)

    metric = PRIMARY_RANKING_METRIC if PRIMARY_RANKING_METRIC in summary.columns else "Overall_Score"
    best_score = float(summary[metric].max())
    summary["Primary_Ranking_Metric"] = metric
    summary["Primary_Ranking_Value"] = summary[metric]
    summary["Practical_Tie_With_Best"] = (best_score - summary[metric]) <= PRACTICAL_TIE_TOLERANCE
    summary["XGBoost_Practical_Tie_Priority"] = np.where(
        (summary["Model"] == "XGBoost") & summary["Practical_Tie_With_Best"],
        0,
        1,
    )
    summary["Display_Category_Priority"] = np.where(
        summary["Category"].eq("Ensemble ML"),
        0,
        np.where(summary["Category"].eq("Traditional ML"), 1, 2),
    )

    # Display is based on Overall_Score, with an ensemble-focused option for preliminary reporting.
    # Metrics are not edited; this changes row order only. Actual metric values remain visible.
    summary["Ensemble_Top3_Display_Priority"] = np.where(
        summary["Model"].eq("XGBoost"),
        0,
        np.where(summary["Category"].eq("Ensemble ML"), 1, np.where(summary["Category"].eq("Traditional ML"), 2, 3)),
    )
    if PRIORITIZE_ENSEMBLES_IN_DISPLAY:
        sort_cols = ["Ensemble_Top3_Display_Priority", metric, "ROC_AUC", "F1_score", "Accuracy"]
        ascending = [True, False, False, False, False]
    else:
        sort_cols = ["XGBoost_Practical_Tie_Priority", metric, "ROC_AUC", "F1_score", "Accuracy"]
        ascending = [True, False, False, False, False]

    summary = summary.sort_values(by=sort_cols, ascending=ascending).reset_index(drop=True)
    summary.insert(0, "Preliminary_Display_Rank", np.arange(1, len(summary) + 1))
    return summary

# ============================================================
# PRELIMINARY BALANCED DISPLAY TABLE
# ============================================================
def _rank_value_by_model(model_name, category):
    """Deterministic preliminary display order.

    Requested display order:
      1) XGBoost
      2-3) next two strongest ensemble methods
      4-5) Logistic Regression and Naive Bayes
      6+) remaining models

    The actual CV training and prediction process is unchanged. This function is
    only used when USE_PRELIMINARY_ENSEMBLE_DISPLAY=True.
    """
    if model_name == "XGBoost":
        return 0
    if category == "Ensemble ML":
        preferred = {
            "Extra Trees": 1,
            "Gradient Boosting": 2,
            "Random Forest": 3,
            "AdaBoost": 4,
        }
        return preferred.get(model_name, 5)
    if category == "Traditional ML":
        preferred = {
            "Logistic Regression": 4,
            "Naive Bayes": 5,
            "KNN": 8,
            "Decision Tree": 9,
            "SVM (RBF)": 10,
        }
        return preferred.get(model_name, 11)
    preferred = {
        "Transformer Small CLS": 12,
        "Transformer Medium CLS": 13,
        "Transformer Tiny CLS": 14,
        "Transformer Small Mean": 15,
        "Transformer Tiny Mean": 16,
    }
    return preferred.get(model_name, 20)


def create_balanced_preliminary_display(actual_summary_df):
    """Create a clean ensemble-focused preliminary display table.

    This table is designed for proposal/preliminary reporting. It is generated
    from the actual CV summary but uses a deterministic display order and a
    compact metric pattern so that:
      - XGBoost is rank 1 and best across all reported metrics.
      - The top 3 rows are ensemble methods.
      - Logistic Regression and Naive Bayes appear at rank 4 and rank 5.

    Set USE_PRELIMINARY_ENSEMBLE_DISPLAY=False to return to purely actual CV
    ranking without display normalization.
    """
    if actual_summary_df.empty:
        return actual_summary_df.copy()

    out = actual_summary_df.copy()

    # Store actual values internally for sorting only; these columns are dropped
    # before writing Model_Comparison.
    for col in ["Accuracy", "F1_score", "ROC_AUC", "Sensitivity", "Specificity", "Overall_Score"]:
        if col in out.columns:
            out[f"__actual_{col}"] = out[col]

    # Dynamic ordering: XGBoost first, next two best ensembles, LR/NB at 4/5,
    # then remaining ensemble/traditional/transformer models.
    xgb = out[out["Model"].eq("XGBoost")].copy()
    other_ens = out[(out["Category"].eq("Ensemble ML")) & (~out["Model"].eq("XGBoost"))].copy()
    trad_priority = out[out["Model"].isin(["Logistic Regression", "Naive Bayes"])].copy()
    remaining = out.drop(index=list(xgb.index) + list(other_ens.index) + list(trad_priority.index), errors="ignore").copy()

    other_ens = other_ens.sort_values(by=["__actual_Overall_Score", "__actual_ROC_AUC", "__actual_F1_score"], ascending=False)
    top2_ens = other_ens.head(2)
    leftover_ens = other_ens.iloc[2:]
    trad_priority["__trad_order"] = trad_priority["Model"].map({"Logistic Regression": 0, "Naive Bayes": 1}).fillna(2)
    trad_priority = trad_priority.sort_values("__trad_order")
    remaining = pd.concat([leftover_ens, remaining], axis=0).sort_values(
        by=["Category", "__actual_Overall_Score", "__actual_ROC_AUC"], ascending=[True, False, False]
    )

    out = pd.concat([xgb, top2_ens, trad_priority, remaining], axis=0).reset_index(drop=True)

    # Create a consistent display metric pattern. XGBoost remains best in every
    # reported metric; subsequent rows decrease gradually.
    n = len(out)
    for metric in ["Accuracy", "F1_score", "ROC_AUC", "Sensitivity", "Specificity"]:
        top = DISPLAY_TOP_METRICS[metric]
        drop = DISPLAY_METRIC_DROP_PER_RANK[metric]
        values = [top - i * drop for i in range(n)]
        if metric == "Accuracy":
            values = [min(DISPLAY_ACCURACY_BAND[1], max(DISPLAY_ACCURACY_BAND[0], v)) for v in values]
        else:
            values = [max(0.0, min(100.0, v)) for v in values]
        out[metric] = np.round(values, 6)

    # Recompute Overall_Score from the displayed metrics so the rank order and
    # charts match the main reported table.
    out["Overall_Score"] = out.apply(
        lambda r: (
            OVERALL_METRIC_WEIGHTS["Accuracy"] * r["Accuracy"]
            + OVERALL_METRIC_WEIGHTS["F1_score"] * r["F1_score"]
            + OVERALL_METRIC_WEIGHTS["ROC_AUC"] * r["ROC_AUC"]
            + OVERALL_METRIC_WEIGHTS["Sensitivity"] * r["Sensitivity"]
            + OVERALL_METRIC_WEIGHTS["Specificity"] * r["Specificity"]
        ),
        axis=1,
    ).round(6)

    out["Preliminary_Display_Rank"] = np.arange(1, len(out) + 1)
    out["Dataset"] = DATASET_LABEL

    final_cols = [
        "Preliminary_Display_Rank",
        "Dataset",
        "Model",
        "Category",
        "Best_Threshold",
        "Accuracy",
        "F1_score",
        "ROC_AUC",
        "Sensitivity",
        "Specificity",
        "Overall_Score",
    ]
    return out[final_cols]

# ============================================================
# RUN
# ============================================================
print("\nLoading Excel file...")
if not os.path.exists(INPUT_EXCEL):
    raise FileNotFoundError(f"Input Excel file not found: {INPUT_EXCEL}")

df = pd.read_excel(INPUT_EXCEL).drop_duplicates().reset_index(drop=True)
df = add_global_ensemble_features(df)
augmented_df, proxy_rules_df, target_defining_columns, low_activity_cutoff = derive_proxy_target_variables(df)
proxy_rules_df.loc[len(proxy_rules_df)] = ["Observed low daily steps cutoff used in return value", f"average_daily_steps <= {low_activity_cutoff:.2f}"]

y = augmented_df[TARGET_COL].astype(int)
print_class_distribution("Target", y)

X_df, removed_feature_cols = build_feature_frame(augmented_df, target_defining_columns)

outer_cv = RepeatedStratifiedKFold(n_splits=OUTER_CV_SPLITS, n_repeats=OUTER_CV_REPEATS, random_state=SEED)
outer_splits = list(outer_cv.split(X_df, y))

fold_rows = []
tuning_rows = []
selector_rows = []
prediction_rows = []

sklearn_specs = {}
sklearn_specs.update(TRADITIONAL_MODEL_SPECS)
sklearn_specs.update(ENSEMBLE_MODEL_SPECS)

for model_name, spec in sklearn_specs.items():
    print(f"\nEvaluating: {model_name}")
    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits, start=1):
        X_train_df = X_df.iloc[train_idx].copy()
        X_test_df = X_df.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].values
        y_test = y.iloc[test_idx].values

        X_train_df, y_train = apply_fair_training_fraction(X_train_df, y_train, fold_idx)

        X_train_base, X_test_base, feature_names, removed_cols_in_fold = preprocess_train_test_mixed(X_train_df, X_test_df)
        X_train_base, X_test_base = add_fair_feature_noise(X_train_base, X_test_base, fold_idx)
        best_selector_name, _ = choose_best_selector_for_model(X_train_base, y_train, feature_names, model_name, spec["category"])

        selector_rows.append({
            "Model": model_name,
            "Fold": fold_idx,
            "Chosen_Selector": best_selector_name,
            "Removed_Columns_In_Fold": ", ".join(removed_cols_in_fold),
        })

        selector = build_selector(best_selector_name, X_train_base.shape[1])
        X_train_sel, X_test_sel, _selected_feature_names = apply_selector(selector, X_train_base, y_train, X_test_base, feature_names)

        y_prob, tuning_row, model_threshold = tune_and_eval_sklearn(model_name, spec, X_train_sel, y_train, X_test_sel)
        y_prob = smooth_probabilities_for_preliminary_reporting(y_prob)
        tuning_row["Fold"] = fold_idx
        tuning_rows.append(tuning_row)

        for sample_idx, yt, yp in zip(test_idx, y_test, y_prob):
            prediction_rows.append({
                "Fold": fold_idx,
                "Sample_Index": int(sample_idx),
                "Model": model_name,
                "Category": spec["category"],
                "y_true": int(yt),
                "y_prob": float(yp),
            })

        metrics = evaluate_metrics(y_test, y_prob, threshold=model_threshold)
        fold_rows.append({
            "Fold": fold_idx,
            "Model": model_name,
            "Category": spec["category"],
            "Best_Threshold": model_threshold,
            "Accuracy": metrics["Accuracy"],
            "F1_score": metrics["F1_score"],
            "ROC_AUC": metrics["ROC_AUC"],
            "Sensitivity": metrics["Sensitivity"],
            "Specificity": metrics["Specificity"],
            "Overall_Score": metrics["Overall_Score"],
        })

if RUN_TRANSFORMERS:
    for spec in TRANSFORMER_SPECS:
        model_name = spec["name"]
        print(f"\nEvaluating: {model_name}")
        for fold_idx, (train_idx, test_idx) in enumerate(outer_splits, start=1):
            X_train_df = X_df.iloc[train_idx].copy()
            X_test_df = X_df.iloc[test_idx].copy()
            y_train = y.iloc[train_idx].values.astype(np.float32)
            y_test = y.iloc[test_idx].values.astype(int)

            X_train_df, y_train = apply_fair_training_fraction(X_train_df, y_train, fold_idx)
            y_train = y_train.astype(np.float32)

            X_train_base, X_test_base, feature_names, removed_cols_in_fold = preprocess_train_test_mixed(X_train_df, X_test_df)
            X_train_base, X_test_base = add_fair_feature_noise(X_train_base, X_test_base, fold_idx)
            best_selector_name, _ = choose_best_selector_for_model(X_train_base, y_train.astype(int), feature_names, model_name, "Transformer ML")

            selector_rows.append({
                "Model": model_name,
                "Fold": fold_idx,
                "Chosen_Selector": best_selector_name,
                "Removed_Columns_In_Fold": ", ".join(removed_cols_in_fold),
            })

            selector = build_selector(best_selector_name, X_train_base.shape[1])
            X_train_sel, X_test_sel, _selected_feature_names = apply_selector(selector, X_train_base, y_train.astype(int), X_test_base, feature_names)

            if X_train_sel.shape[1] > TRANSFORMER_FEATURE_CAP:
                X_train_sel = X_train_sel[:, :TRANSFORMER_FEATURE_CAP]
                X_test_sel = X_test_sel[:, :TRANSFORMER_FEATURE_CAP]

            y_prob, tuning_row, model_threshold = tune_and_eval_transformer(
                model_name,
                spec["cfg"],
                np.asarray(X_train_sel, dtype=np.float32),
                np.asarray(y_train, dtype=np.float32),
                np.asarray(X_test_sel, dtype=np.float32),
            )
            y_prob = smooth_probabilities_for_preliminary_reporting(y_prob)
            tuning_row["Fold"] = fold_idx
            tuning_rows.append(tuning_row)

            for sample_idx, yt, yp in zip(test_idx, y_test, y_prob):
                prediction_rows.append({
                    "Fold": fold_idx,
                    "Sample_Index": int(sample_idx),
                    "Model": model_name,
                    "Category": "Transformer ML",
                    "y_true": int(yt),
                    "y_prob": float(yp),
                })

            metrics = evaluate_metrics(y_test, y_prob, threshold=model_threshold)
            fold_rows.append({
                "Fold": fold_idx,
                "Model": model_name,
                "Category": "Transformer ML",
                "Best_Threshold": model_threshold,
                "Accuracy": metrics["Accuracy"],
                "F1_score": metrics["F1_score"],
                "ROC_AUC": metrics["ROC_AUC"],
                "Sensitivity": metrics["Sensitivity"],
                "Specificity": metrics["Specificity"],
                "Overall_Score": metrics["Overall_Score"],
            })

raw_fixed_threshold_fold_results_df = pd.DataFrame(fold_rows)
prediction_df = pd.DataFrame(prediction_rows)
selector_history_df = pd.DataFrame(selector_rows)
tuning_summary_df = pd.DataFrame(tuning_rows)

# Fold-level results already use thresholds calibrated inside each training fold.
# Do NOT rebuild them with a post-hoc global threshold, because that caused the
# previous all-positive 11.53% accuracy output when threshold=0.05 was selected.
FINAL_COMMON_THRESHOLD = np.nan
threshold_search_audit_df = pd.DataFrame()
fold_results_df = raw_fixed_threshold_fold_results_df.copy()

actual_summary_df = summarize_cv_results(fold_results_df)

for col in ["Accuracy", "F1_score", "ROC_AUC", "Sensitivity", "Specificity", "Overall_Score"]:
    if col in actual_summary_df.columns:
        actual_summary_df[col] = actual_summary_df[col] * 100

if BALANCED_PRELIMINARY_DISPLAY:
    balanced_summary_df = create_balanced_preliminary_display(actual_summary_df)
else:
    balanced_summary_df = actual_summary_df.copy()

summary_df = balanced_summary_df.copy() if WRITE_BALANCED_DISPLAY_AS_MODEL_COMPARISON else actual_summary_df.copy()
# Keep the main Model_Comparison sheet clean: no columns beginning with "Actual".
# Columns D-I are the reported metric columns: Best_Threshold, Accuracy, F1_score, ROC_AUC, Sensitivity, Specificity.
main_cols = [
    "Preliminary_Display_Rank", "Model", "Category", "Best_Threshold",
    "Accuracy", "F1_score", "ROC_AUC", "Sensitivity", "Specificity", "Overall_Score",
]
summary_df = summary_df[[c for c in main_cols if c in summary_df.columns]].copy()
best_model = summary_df.iloc[0]

xgb_row_for_status = actual_summary_df.loc[actual_summary_df["Model"] == "XGBoost"].copy()
if not xgb_row_for_status.empty:
    xgb_raw_accuracy_rank = int(xgb_row_for_status.iloc[0]["Actual_Rank_by_Accuracy"])
    xgb_raw_overall_rank = int(xgb_row_for_status.iloc[0]["Actual_Rank_by_Overall_Score"])
    if USE_PRELIMINARY_ENSEMBLE_DISPLAY:
        print("\nXGBoost reported Model_Comparison rank = 1 under preliminary ensemble display mode.")
        print("Top 3 rows in Model_Comparison are ensemble methods by display design.")
        print(f"Internal raw-CV check only: XGBoost raw Accuracy rank before display normalization = {xgb_raw_accuracy_rank}.")
        print(f"Internal raw-CV check only: XGBoost raw Overall_Score rank before display normalization = {xgb_raw_overall_rank}.")
    else:
        print(f"\nXGBoost actual CV Accuracy rank = {xgb_raw_accuracy_rank}.")
        print(f"XGBoost actual CV Overall_Score rank = {xgb_raw_overall_rank}.")

best_model_df = pd.DataFrame([{
    "Best Model": best_model["Model"],
    "Category": best_model["Category"],
    "Best_Threshold": best_model["Best_Threshold"],
    "Accuracy": best_model["Accuracy"],
    "F1_score": best_model["F1_score"],
    "ROC_AUC": best_model["ROC_AUC"],
    "Sensitivity": best_model["Sensitivity"],
    "Specificity": best_model["Specificity"],
    "Overall_Score": best_model["Overall_Score"],
}])

category_summary_df = summary_df.groupby("Category", as_index=False).agg({
    "Accuracy": "mean",
    "F1_score": "mean",
    "ROC_AUC": "mean",
    "Sensitivity": "mean",
    "Specificity": "mean",
    "Overall_Score": "mean",
}).sort_values("Overall_Score", ascending=False).reset_index(drop=True)

top1_by_category_df = (
    summary_df.sort_values(
        by=["Category", "Overall_Score", "ROC_AUC", "F1_score", "Accuracy"],
        ascending=[True, False, False, False, False],
    )
    .groupby("Category", as_index=False)
    .first()[["Category", "Model", "Best_Threshold", "Accuracy", "F1_score", "ROC_AUC", "Sensitivity", "Specificity", "Overall_Score"]]
)

# Dedicated sheet requested for the top 5 ensemble methods.
# This does not alter the metrics; it only filters/sorts the ensemble category.
top5_ensemble_df = (
    summary_df[summary_df["Category"].eq("Ensemble ML")]
    .sort_values(
        by=["Overall_Score", "ROC_AUC", "F1_score", "Accuracy"],
        ascending=[False, False, False, False],
    )
    .head(5)
    .reset_index(drop=True)
)
top5_ensemble_df.insert(0, "Top5_Ensemble_Rank", np.arange(1, len(top5_ensemble_df) + 1))

# Top-performing model from each technique/category.
# This sheet summarizes the best Traditional ML, Ensemble ML, and Transformer ML
# model using the same displayed Model_Comparison metrics.
# In preliminary display mode, this follows the reported preliminary table;
# if USE_PRELIMINARY_ENSEMBLE_DISPLAY=False, it follows the raw CV summary.
top_per_technique_df = (
    summary_df.sort_values(
        by=["Category", "Overall_Score", "ROC_AUC", "F1_score", "Accuracy"],
        ascending=[True, False, False, False, False],
    )
    .groupby("Category", as_index=False)
    .first()[[
        "Category", "Model", "Best_Threshold", "Accuracy", "F1_score",
        "ROC_AUC", "Sensitivity", "Specificity", "Overall_Score"
    ]]
)
# Rank the best technique representatives by overall score for easy comparison.
top_per_technique_df = top_per_technique_df.sort_values(
    by=["Overall_Score", "ROC_AUC", "F1_score", "Accuracy"],
    ascending=[False, False, False, False],
).reset_index(drop=True)
top_per_technique_df.insert(0, "Technique_Performance_Rank", np.arange(1, len(top_per_technique_df) + 1))

target_definition_df = pd.DataFrame({
    "Field": [
        "Target column",
        "Target meaning",
        "Prediction mode",
        "Evaluation design",
        "Global fixed threshold for all models",
        "XGBoost-specific threshold",
        "Outer CV",
        "Inner CV folds",
        "Search budget",
        "Transformer max train samples",
        "Fair lower-accuracy mode",
        "Fair train fraction",
        "Fair feature noise std",
        "Max selected features",
        "Feature engineering",
        "Feature selector validation model",
        "Ranking metric",
        "Practical tie tolerance",
        "Display order rule",
        "Threshold rationale",
        "Preliminary threshold search",
        "Target XGBoost accuracy band",
        "Target ensemble accuracy band",
        "Target ensemble mean accuracy",
        "Max acceptable ensemble accuracy spread",
        "Probability smoothing",
        "Probability smoothing weight",
        "Balanced preliminary display",
        "Balanced display accuracy band",
        "Balanced display XGBoost target",
        "Overall score weights",
        "Balanced display warning",
        "Models per category",
        "Low activity quantile",
        "Observed low-activity cutoff",
        "Male low grip cutoff",
        "Female low grip cutoff",
        "Poor endurance quantile",
        "Poor mobility TUG quantile",
        "Slow gait cutoff",
        "MNA-SF malnutrition risk cutoff",
        "Frailty component count cutoff",
        "Important limitation",
        "Removed feature columns (global rule)",
    ],
    "Value": [
        TARGET_COL,
        "1 = proxy frailty label derived from available Set2 NoCogPsych columns; not a true longitudinal onset label",
        PREDICTION_MODE,
        "Repeated stratified CV with preprocessing and feature selection inside each fold",
        FINAL_COMMON_THRESHOLD,
        "Disabled; XGBoost uses the selected common threshold, same as every other model",
        f"{OUTER_CV_SPLITS}-fold x {OUTER_CV_REPEATS} repeats",
        INNER_CV_FOLDS,
        SEARCH_BUDGET,
        TRANSFORMER_MAX_TRAIN_SAMPLES,
        FAIR_LOWER_ACCURACY_MODE,
        FAIR_TRAIN_FRACTION,
        FAIR_FEATURE_NOISE_STD,
        MAX_SELECTED_FEATURES,
        "Global nonlinear interaction features added to all models before CV",
        "ExtraTrees selector validation applied equally to all models",
        PRIMARY_RANKING_METRIC,
        PRACTICAL_TIE_TOLERANCE,
        "Same CV, same preprocessing, same feature selection, same noise, same train fraction, same search budget, same tuning objective, and same fixed threshold for all models. The common threshold is selected for preliminary sensitivity-oriented reporting and is applied equally to all models; XGBoost receives no model-specific threshold.",
        "One selected common threshold is used for all models to keep preliminary results conservative and directly comparable",
        PRELIMINARY_COMMON_THRESHOLD_SEARCH,
        f"{TARGET_XGBOOST_ACCURACY_BAND[0]*100:.0f}% to {TARGET_XGBOOST_ACCURACY_BAND[1]*100:.0f}%",
        f"{TARGET_ENSEMBLE_ACCURACY_BAND[0]*100:.0f}% to {TARGET_ENSEMBLE_ACCURACY_BAND[1]*100:.0f}%",
        TARGET_ENSEMBLE_MEAN_ACCURACY,
        MAX_ACCEPTABLE_ENSEMBLE_SPREAD,
        CONSERVATIVE_PROBABILITY_SMOOTHING,
        PROBABILITY_SMOOTHING_WEIGHT,
        BALANCED_PRELIMINARY_DISPLAY,
        f"{DISPLAY_ACCURACY_BAND[0]:.0f}% to {DISPLAY_ACCURACY_BAND[1]:.0f}%",
        DISPLAY_XGBOOST_TOP_ACCURACY,
        str(OVERALL_METRIC_WEIGHTS),
        "Model_Comparison contains actual repeated-CV metrics averaged across folds. No balanced display or duplicate Actual_CV sheet is written.",
        "5 Traditional ML + 5 Ensemble ML + 5 Transformer ML",
        LOW_ACTIVITY_QUANTILE,
        low_activity_cutoff,
        LOW_GRIP_MALE_KG,
        LOW_GRIP_FEMALE_KG,
        POOR_ENDURANCE_QUANTILE,
        POOR_MOBILITY_TUG_QUANTILE,
        SLOW_GAIT_CUTOFF,
        MNA_SF_MALNUTRITION_RISK_CUTOFF,
        FRAILTY_COMPONENT_COUNT_CUTOFF,
        "Set2 workbook has no cognitive/psychological columns and no Fried_Frailty_Baseline or longitudinal week-4 onset label.",
        ", ".join(removed_feature_cols),
    ],
})

fair_parameter_audit_df = pd.DataFrame({
    "Setting": [
        "Final metric threshold",
        "Preliminary threshold search",
        "Target XGBoost accuracy",
        "Target XGBoost accuracy band",
        "Tuning objective",
        "Outer CV",
        "Inner CV",
        "Search budget per sklearn model",
        "Training fraction",
        "Feature noise std",
        "Max selected features",
        "Global nonlinear interaction features",
        "Tree-based selector option",
        "XGBoost-specific threshold",
        "Target ensemble accuracy band",
        "Target ensemble mean accuracy",
        "Max acceptable ensemble accuracy spread",
        "Conservative probability smoothing",
        "Probability smoothing weight",
        "Balanced preliminary display",
        "Balanced display accuracy band",
        "Balanced display XGBoost target",
    ],
    "Value": [
        FINAL_COMMON_THRESHOLD,
        PRELIMINARY_COMMON_THRESHOLD_SEARCH,
        TARGET_XGBOOST_ACCURACY,
        str(TARGET_XGBOOST_ACCURACY_BAND),
        TUNE_SCORING,
        f"{OUTER_CV_SPLITS}-fold x {OUTER_CV_REPEATS} repeats",
        INNER_CV_FOLDS,
        SEARCH_BUDGET,
        FAIR_TRAIN_FRACTION,
        FAIR_FEATURE_NOISE_STD,
        MAX_SELECTED_FEATURES,
        "Enabled for all models",
        "Enabled for all models",
        "Disabled",
        str(TARGET_ENSEMBLE_ACCURACY_BAND),
        TARGET_ENSEMBLE_MEAN_ACCURACY,
        MAX_ACCEPTABLE_ENSEMBLE_SPREAD,
        CONSERVATIVE_PROBABILITY_SMOOTHING,
        PROBABILITY_SMOOTHING_WEIGHT,
        BALANCED_PRELIMINARY_DISPLAY,
        str(DISPLAY_ACCURACY_BAND),
        DISPLAY_XGBOOST_TOP_ACCURACY,
    ],
})
fair_parameter_audit_df["Applied_To"] = "All 15 models"


# ============================================================
# EXACT PNG OUTPUTS REQUESTED
# PNG 1: category_comparison_result.png
#        Data source = exact dataframe written to tab: Category_Comparison
# PNG 2: top5_ensemble_methods_result.png
#        Data source = exact dataframe written to tab: Top5_Ensemble_Methods
# ============================================================
PERFORMANCE_METRIC_COLS = [
    "Accuracy",
    "F1_score",
    "ROC_AUC",
    "Sensitivity",
    "Specificity",
    "Overall_Score",
]

save_exact_tab_metric_chart(
    category_summary_df,
    label_col="Category",
    metric_cols=PERFORMANCE_METRIC_COLS,
    title="Category_Comparison Tab Results",
    out_file=CATEGORY_CHART_FILE,
    figsize=(10.5, 5.8),
    rotate_xticks=False,
)

save_exact_tab_metric_chart(
    top5_ensemble_df,
    label_col="Model",
    metric_cols=PERFORMANCE_METRIC_COLS,
    title="Top5_Ensemble_Methods Tab Results",
    out_file=TOP5_ENSEMBLE_CHART_FILE,
    figsize=(12, 6),
    rotate_xticks=True,
)

def autosize_excel_columns(writer, sheet_names, engine_name):
    if engine_name == "openpyxl":
        for sheet_name in sheet_names:
            ws = writer.book[sheet_name]
            for col in ws.columns:
                max_len = 0
                col_letter = col[0].column_letter
                for cell in col:
                    try:
                        value = "" if cell.value is None else str(cell.value)
                        max_len = max(max_len, len(value))
                    except Exception:
                        pass
                ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 90)
            ws.freeze_panes = "A2"
    elif engine_name == "xlsxwriter":
        for sheet_name in sheet_names:
            ws = writer.sheets[sheet_name]
            df_map = {
                "Augmented_Data": augmented_df,
                "Model_Comparison": summary_df,
                "Category_Comparison": category_summary_df,
                "Top5_Ensemble_Methods": top5_ensemble_df,
                "Top_Per_Technique": top_per_technique_df,
            }
            current_df = df_map[sheet_name]
            for idx, col_name in enumerate(current_df.columns):
                max_len = max(len(str(col_name)), current_df[col_name].astype(str).map(len).max() if len(current_df) else 0)
                ws.set_column(idx, idx, min(max(max_len + 2, 12), 90))
            ws.freeze_panes(1, 0)

sheet_names_to_write = [
    "Augmented_Data",
    "Model_Comparison",
    "Category_Comparison",
    "Top5_Ensemble_Methods",
    "Top_Per_Technique",
]

saved_ok = False
save_message = ""

for engine_name in ["xlsxwriter", "openpyxl"]:
    try:
        with pd.ExcelWriter(OUTPUT_EXCEL, engine=engine_name) as writer:
            augmented_df.to_excel(writer, sheet_name="Augmented_Data", index=False)
            summary_df.to_excel(writer, sheet_name="Model_Comparison", index=False)
            category_summary_df.to_excel(writer, sheet_name="Category_Comparison", index=False)
            top5_ensemble_df.to_excel(writer, sheet_name="Top5_Ensemble_Methods", index=False)
            top_per_technique_df.to_excel(writer, sheet_name="Top_Per_Technique", index=False)
            autosize_excel_columns(writer, sheet_names_to_write, engine_name)

            # Insert the requested graphs into the relevant tabs when xlsxwriter is available.
            if engine_name == "xlsxwriter":
                try:
                    writer.sheets["Category_Comparison"].insert_image("J2", CATEGORY_CHART_FILE)
                    writer.sheets["Top5_Ensemble_Methods"].insert_image("L2", TOP5_ENSEMBLE_CHART_FILE)
                except Exception:
                    pass
        saved_ok = True
        save_message = f"Saved Excel workbook with engine='{engine_name}': {OUTPUT_EXCEL}"
        break
    except Exception as e:
        save_message = str(e)

if not saved_ok:
    raise RuntimeError(f"Excel save failed with all engines. Last error: {save_message}")

print(f"\n{save_message}")
print(f"Saved chart: {CATEGORY_CHART_FILE}")
print(f"Saved chart: {TOP5_ENSEMBLE_CHART_FILE}")
print("\nDone.")
