"""Multiclass classification training pipeline for Steel Plates Faults.

Trains and compares four classifiers with strict leakage prevention:
1. Logistic Regression (linear baseline with class balancing)
2. Decision Tree (interpretable non-linear baseline with class balancing)
3. Random Forest (bagged ensemble, tuned with GridSearchCV on training CV only)
4. Gradient Boosting (sequential boosting ensemble with balanced sample weights)

Key methodology safeguards:
- Stratified train-test split happens BEFORE any scaling, imputation, or tuning.
- Preprocessing is wrapped inside scikit-learn ``Pipeline`` objects.
- Model selection uses 5-fold stratified cross-validation MACRO F1-SCORE on the
  training split ONLY — the held-out test set is NEVER used for model selection.
- Final evaluation metrics, confusion matrices, and classification reports are
  computed once on the held-out test set and saved to ``reports/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.preprocessing import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
    get_features_and_target,
    load_processed_dataset,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = REPORTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "best_fault_classifier.joblib"
RF_TUNED_MODEL_PATH = MODELS_DIR / "random_forest_tuned.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORTS_JSON = REPORTS_DIR / "classification_reports.json"
TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "test_split_holdout.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

MODEL_RATIONALE: Dict[str, str] = {
    "Logistic Regression": (
        "Fast, interpretable linear baseline. Standardized features and balanced class weights "
        "establish how separable the seven fault classes are linearly."
    ),
    "Decision Tree": (
        "Interpretable rule-based model capable of capturing non-linear interactions without feature scaling. "
        "Provides a transparent single-tree benchmark before ensembling."
    ),
    "Random Forest": (
        "Robust bagged ensemble of decision trees that reduces variance, handles correlated features well, "
        "and exposes feature importances. Tuned via GridSearchCV using macro F1."
    ),
    "Gradient Boosting": (
        "Sequential boosting ensemble that focuses iteratively on harder-to-classify examples. "
        "Trained with balanced sample weights to account for minority fault categories."
    ),
}


def ensure_output_dirs() -> None:
    """Create model and report directories if needed."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)


def build_base_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Construct leakage-safe scikit-learn pipelines for each candidate model."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.08,
                        max_depth=4,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def cross_validate_gradient_boosting(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, float]:
    """Manual CV loop for Gradient Boosting so balanced sample weights fit per fold only."""
    accs, precs, recs, f1s = [], [], [], []
    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

        weights = compute_sample_weight(class_weight="balanced", y=y_tr)
        model = clone(pipeline)
        model.fit(X_tr, y_tr, classifier__sample_weight=weights)
        preds = model.predict(X_va)

        accs.append(accuracy_score(y_va, preds))
        precs.append(precision_score(y_va, preds, average="macro", zero_division=0))
        recs.append(recall_score(y_va, preds, average="macro", zero_division=0))
        f1s.append(f1_score(y_va, preds, average="macro", zero_division=0))

    return {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_precision_macro_mean": float(np.mean(precs)),
        "cv_recall_macro_mean": float(np.mean(recs)),
        "cv_f1_macro_mean": float(np.mean(f1s)),
        "cv_f1_macro_std": float(np.std(f1s)),
    }


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    random_state: int = RANDOM_STATE,
) -> Tuple[Pipeline, Dict[str, Any], float]:
    """Tune Random Forest hyperparameters using GridSearchCV on the training set only."""
    rf_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(random_state=random_state, n_jobs=-1),
            ),
        ]
    )

    param_grid = {
        "classifier__n_estimators": [200, 350],
        "classifier__max_depth": [None, 16, 24],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }

    search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    logger.info("Tuning Random Forest with GridSearchCV (%d-fold CV, metric=f1_macro)...", cv.n_splits)
    search.fit(X_train, y_train)
    logger.info("Best RF params: %s | Best CV macro F1: %.4f", search.best_params_, search.best_score_)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def plot_confusion_matrices(
    cms: Dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    """Save a 2x2 grid of confusion matrices for all four evaluated models."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    axes_flat = axes.flatten()

    for idx, (model_name, cm) in enumerate(cms.items()):
        ax = axes_flat[idx]
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False, values_format="d")
        ax.set_title(f"{model_name} — Test Confusion Matrix", fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    out_path = FIGURES_DIR / "07_model_confusion_matrices.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_model_comparison(comparison_df: pd.DataFrame) -> None:
    """Plot side-by-side comparison of CV Macro F1 and Test Macro F1 / Accuracy."""
    melted = comparison_df.melt(
        id_vars=["model"],
        value_vars=["cv_f1_macro_mean", "test_f1_macro", "test_accuracy", "test_precision_macro", "test_recall_macro"],
        var_name="metric",
        value_name="score",
    )
    label_map = {
        "cv_f1_macro_mean": "CV Macro F1",
        "test_f1_macro": "Test Macro F1",
        "test_accuracy": "Test Accuracy",
        "test_precision_macro": "Test Macro Precision",
        "test_recall_macro": "Test Macro Recall",
    }
    melted["metric"] = melted["metric"].map(label_map)

    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=melted, x="model", y="score", hue="metric", palette="Set2", ax=ax)
    ax.set_title("Model Comparison Across Cross-Validation and Held-Out Test Metrics", fontsize=13, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score (0 to 1)")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    out_path = FIGURES_DIR / "08_model_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_best_model_confusion_matrix(cm: np.ndarray, class_names: list[str], model_name: str) -> None:
    """Save a standalone normalized + count confusion matrix for the winning model."""
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title(f"{model_name} — Counts", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    axes[0].tick_params(axis="x", rotation=35)

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu", xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1, ax=axes[1])
    axes[1].set_title(f"{model_name} — Row-Normalized Recall", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    axes[1].tick_params(axis="x", rotation=35)

    plt.tight_layout()
    out_path = FIGURES_DIR / "09_best_model_confusion_matrix.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def train_and_evaluate(df: pd.DataFrame | None = None) -> Dict[str, Any]:
    """Run full stratified training, tuning, evaluation, and artifact persistence."""
    ensure_output_dirs()
    if df is None:
        df = load_processed_dataset()

    X, y = get_features_and_target(df)
    class_names = sorted(y.unique().tolist())

    # Step 1: Stratified train/test split FIRST (strictly prevents data leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    logger.info("Train split: %d samples | Test split: %d samples", len(X_train), len(X_test))

    # Persist the exact holdout split so root cause analysis & testing stay leakage-free.
    test_holdout = X_test.copy()
    test_holdout["fault_type"] = y_test.values
    test_holdout.to_csv(TEST_SPLIT_PATH, index=False)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    base_pipelines = build_base_pipelines(RANDOM_STATE)
    fitted_models: Dict[str, Pipeline] = {}
    results_rows = []
    confusion_matrices: Dict[str, np.ndarray] = {}
    classification_reports: Dict[str, Any] = {}
    rf_best_params: Dict[str, Any] = {}

    # Step 2: Cross-validate on TRAINING set ONLY, then fit full training set.
    for name, pipeline in base_pipelines.items():
        logger.info("Evaluating %s via %d-fold stratified CV...", name, CV_FOLDS)

        if name == "Random Forest":
            best_rf_pipe, rf_best_params, _ = tune_random_forest(X_train, y_train, cv, RANDOM_STATE)
            cv_out = cross_validate(best_rf_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            cv_metrics = {
                "cv_accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
                "cv_accuracy_std": float(np.std(cv_out["test_accuracy"])),
                "cv_precision_macro_mean": float(np.mean(cv_out["test_precision_macro"])),
                "cv_recall_macro_mean": float(np.mean(cv_out["test_recall_macro"])),
                "cv_f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
                "cv_f1_macro_std": float(np.std(cv_out["test_f1_macro"])),
            }
            best_rf_pipe.fit(X_train, y_train)
            fitted_models[name] = best_rf_pipe
            joblib.dump(best_rf_pipe, RF_TUNED_MODEL_PATH)
        elif name == "Gradient Boosting":
            cv_metrics = cross_validate_gradient_boosting(pipeline, X_train, y_train, cv)
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
            fitted_models[name] = pipeline
        else:
            cv_out = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            cv_metrics = {
                "cv_accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
                "cv_accuracy_std": float(np.std(cv_out["test_accuracy"])),
                "cv_precision_macro_mean": float(np.mean(cv_out["test_precision_macro"])),
                "cv_recall_macro_mean": float(np.mean(cv_out["test_recall_macro"])),
                "cv_f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
                "cv_f1_macro_std": float(np.std(cv_out["test_f1_macro"])),
            }
            pipeline.fit(X_train, y_train)
            fitted_models[name] = pipeline

        # Step 3: Evaluate once on held-out test set for unbiased reporting.
        y_pred = fitted_models[name].predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=class_names)
        confusion_matrices[name] = cm
        classification_reports[name] = classification_report(
            y_test,
            y_pred,
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )

        row = {
            "model": name,
            "cv_f1_macro_mean": round(cv_metrics["cv_f1_macro_mean"], 4),
            "cv_f1_macro_std": round(cv_metrics["cv_f1_macro_std"], 4),
            "cv_accuracy_mean": round(cv_metrics["cv_accuracy_mean"], 4),
            "cv_precision_macro_mean": round(cv_metrics["cv_precision_macro_mean"], 4),
            "cv_recall_macro_mean": round(cv_metrics["cv_recall_macro_mean"], 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "test_f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "selection_rationale": MODEL_RATIONALE[name],
        }
        results_rows.append(row)

    # Select winning model strictly by TRAINING CV macro F1 (NOT test score).
    comparison_df = pd.DataFrame(results_rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["model"])
    best_model = fitted_models[best_model_name]

    # Save artifacts.
    joblib.dump(best_model, BEST_MODEL_PATH)
    comparison_df.to_csv(MODEL_COMPARISON_CSV, index=False)
    CLASSIFICATION_REPORTS_JSON.write_text(json.dumps(classification_reports, indent=2), encoding="utf-8")

    # Store confusion matrices in metadata for Streamlit rendering.
    metadata: Dict[str, Any] = {
        "best_model_name": best_model_name,
        "selection_criterion": f"{CV_FOLDS}-fold Stratified CV Macro F1-score (training split only)",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "class_names": class_names,
        "random_forest_best_params": rf_best_params,
        "best_model_metrics": comparison_df.iloc[0].to_dict(),
        "all_model_metrics": comparison_df.to_dict(orient="records"),
        "confusion_matrices": {k: v.tolist() for k, v in confusion_matrices.items()},
        "feature_summary_stats": {
            col: {
                "min": float(X_train[col].min()),
                "median": float(X_train[col].median()),
                "mean": float(X_train[col].mean()),
                "max": float(X_train[col].max()),
                "std": float(X_train[col].std(ddof=0)),
            }
            for col in FEATURE_COLUMNS
        },
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Generate diagnostic charts.
    plot_confusion_matrices(confusion_matrices, class_names)
    plot_model_comparison(comparison_df)
    plot_best_model_confusion_matrix(confusion_matrices[best_model_name], class_names, best_model_name)

    logger.info("Best model selected by CV Macro F1: %s -> saved to %s", best_model_name, BEST_MODEL_PATH)
    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print("\n=== Model Comparison (Sorted by CV Macro F1) ===")
    print(pd.DataFrame(meta["all_model_metrics"])[["model", "cv_f1_macro_mean", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]].to_string(index=False))
    print(f"\nBest model (selected on training CV): {meta['best_model_name']}")
    print(f"Saved model artifact: {BEST_MODEL_PATH}")
