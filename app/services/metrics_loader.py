"""Metrics loading service for model evaluation results."""

from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
import json

from src.models.cnn_paths import LEGACY_CNN_EVALUATION_DIRS, resolve_cnn_artifact

ROOT = Path(__file__).resolve().parents[2]

RF_METRICS_CSV = ROOT / "outputs" / "reports" / "model_evaluation_metrics.csv"
CNN_EVAL_JSON = ROOT / "outputs" / "models" / "cnn" / "evaluation_results.json"


def load_rf_metrics() -> Optional[pd.DataFrame]:
    """Load Random Forest cross-validation metrics from CSV."""
    try:
        return pd.read_csv(RF_METRICS_CSV)
    except Exception:
        return None


def load_rf_metrics_dict() -> Optional[Dict[str, Any]]:
    """Load Random Forest metrics as a dictionary for the Random Forest (Set A - Normalized 9) configuration."""
    df = load_rf_metrics()
    if df is None or df.empty:
        return None
    # Get the Random Forest (Set A - Normalized 9) row
    rf_row = df[(df["model"] == "random_forest") & (df["feature_set"] == "Set A (Normalized 9)")]
    if rf_row.empty:
        # Fallback to first random_forest row
        rf_row = df[df["model"] == "random_forest"]
        if rf_row.empty:
            return None
    return rf_row.iloc[0].to_dict()


def load_cnn_evaluation() -> Optional[Dict[str, Any]]:
    """Load CNN held-out test evaluation results from JSON."""
    try:
        evaluation_path = resolve_cnn_artifact(
            "evaluation_results.json",
            primary_path=CNN_EVAL_JSON,
            legacy_dirs=LEGACY_CNN_EVALUATION_DIRS,
        )
        with open(evaluation_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_rf_confusion_matrix() -> Optional[List[List[int]]]:
    """Load the out-of-fold confusion matrix for Random Forest (Set A - Normalized 9).

    Note: The CSV doesn't store confusion matrices directly.
    We could load from the saved figure or compute from OOF predictions if available.
    For now, return a placeholder structure or load from a saved JSON if it exists.
    """
    # Try to load from a saved JSON file if it exists
    cm_path = ROOT / "outputs" / "reports" / "rf_confusion_matrix.json"
    try:
        import json
        with open(cm_path, "r") as f:
            return json.load(f)
    except Exception:
        pass

    # Fallback: return None if not available
    return None


def load_rf_metrics_for_comparison() -> Optional[Dict[str, Any]]:
    """Load RF metrics formatted for the comparison page."""
    metrics = load_rf_metrics_dict()
    if metrics is None:
        return None

    # The CSV has mean/std columns, format for comparison
    source_fields = {
        "accuracy_mean": "accuracy_mean",
        "accuracy_std": "accuracy_std",
        "balanced_accuracy_mean": "balanced_accuracy_mean",
        "balanced_accuracy_std": "balanced_accuracy_std",
        "f1_score_mean": "f1_score_mean",
        "f1_score_std": "f1_score_std",
        "roc_auc_mean": "roc_auc_mean",
        "roc_auc_std": "roc_auc_std",
        "precision_pd_mean": "precision_mean",
        "precision_lpd_mean": "precision_mean",
        "recall_pd_mean": "recall_pd_mean",
        "recall_lpd_mean": "recall_lpd_mean",
        "f1_pd_mean": "f1_score_mean",
        "f1_lpd_mean": "f1_score_mean",
    }
    return {
        output_key: metrics[source_key]
        for output_key, source_key in source_fields.items()
        if source_key in metrics and pd.notna(metrics[source_key])
    }


def load_cnn_metrics_for_comparison() -> Optional[Dict[str, Any]]:
    """Load CNN metrics formatted for the comparison page."""
    eval_data = load_cnn_evaluation()
    if eval_data is None:
        return None

    test_metrics = eval_data.get("test_metrics", {})
    if not test_metrics:
        return None

    metric_keys = (
        "accuracy",
        "balanced_accuracy",
        "f1_pd",
        "f1_lpd",
        "roc_auc",
        "precision_pd",
        "precision_lpd",
        "recall_pd",
        "recall_lpd",
    )
    return {
        "test_metrics": {
            key: test_metrics[key]
            for key in metric_keys
            if key in test_metrics and test_metrics[key] is not None
        },
        "test_confusion_matrix": test_metrics.get("confusion_matrix", []),
    }