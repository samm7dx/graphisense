"""Tests for probability-based CNN evaluation metrics."""

import numpy as np
import pytest

from src.models.cnn_dataset import compute_dataset_fingerprint
from src.models.cnn_evaluate import (
    calculate_detailed_metrics,
    verify_dataset_manifest,
)
from src.models.cnn_train import calculate_metrics


def test_cnn_metrics_include_brier_and_reliability_curve():
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([
        [0.9, 0.1],
        [0.3, 0.7],
        [0.6, 0.4],
        [0.2, 0.8],
    ])
    y_pred = y_proba.argmax(axis=1)

    detailed = calculate_detailed_metrics(y_true, y_pred, y_proba)
    training = calculate_metrics(y_true, y_pred, y_proba)

    assert detailed["accuracy"] == 1.0
    assert detailed["roc_auc"] == 1.0
    assert detailed["brier_score"] == pytest.approx(0.075)
    assert len(detailed["calibration_curve"]["fraction_of_positives"]) > 0
    assert training["brier_score"] == pytest.approx(0.075)
    assert training["roc_auc"] == 1.0


def test_evaluation_rejects_dataset_content_drift(tmp_path):
    image_path = tmp_path / "Potential Dysgraphia" / "sample.jpg"
    image_path.parent.mkdir()
    image_path.write_bytes(b"training image")
    paths = [image_path]
    labels = [1]
    split_data = {
        "image_paths": [str(image_path.resolve())],
        "labels": labels,
        "dataset_manifest_sha256": compute_dataset_fingerprint(paths, labels, tmp_path),
    }

    assert verify_dataset_manifest(split_data, paths, labels, tmp_path)

    image_path.write_bytes(b"changed image")
    with pytest.raises(ValueError, match="contents differ"):
        verify_dataset_manifest(split_data, paths, labels, tmp_path)
