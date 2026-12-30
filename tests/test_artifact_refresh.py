"""Tests for discovering model and evaluation artifacts created while the app is running."""

import json
from pathlib import Path

import pandas as pd
import torch

from app.services import inference_service, metrics_loader, model_service
from src.models import cnn_paths
from src.models.cnn_evaluate import DEFAULT_CHECKPOINT_PATH as EVALUATION_CHECKPOINT_PATH
from src.models.cnn_inference import DEFAULT_CHECKPOINT_PATH as INFERENCE_CHECKPOINT_PATH


def test_cnn_training_evaluation_and_inference_share_checkpoint_path():
    expected_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "models"
        / "cnn"
        / "checkpoints"
        / "best_model.pt"
    )
    assert inference_service.CNN_CHECKPOINT_PATH == expected_path
    assert EVALUATION_CHECKPOINT_PATH == expected_path
    assert INFERENCE_CHECKPOINT_PATH == expected_path


def test_rf_metadata_is_visible_after_initial_missing_file(tmp_path, monkeypatch):
    metadata_path = tmp_path / "model_metadata.json"
    monkeypatch.setattr(model_service, "METADATA_PATH", metadata_path)

    assert model_service.load_model_metadata() is None
    metadata_path.write_text(json.dumps({"model_type": "random_forest"}), encoding="utf-8")

    assert model_service.load_model_metadata() == {"model_type": "random_forest"}


def test_cnn_checkpoint_is_visible_after_initial_missing_file(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "best_model.pt"
    monkeypatch.setattr(inference_service, "CNN_CHECKPOINT_PATH", checkpoint_path)

    assert inference_service.check_cnn_availability() == (False, "CNN checkpoint not found")
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "class_mapping": {"0": "LPD", "1": "PD"},
            "config": {"image_size": 224},
            "training_history": {"train_loss": [1.0]},
        },
        checkpoint_path,
    )

    assert inference_service.check_cnn_availability() == (True, "CNN model ready")
    assert inference_service.load_cnn_metadata()["training_epochs"] == 1


def test_cnn_legacy_checkpoint_is_visible_after_initial_missing_file(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "cnn" / "checkpoints" / "best_model.pt"
    legacy_dir = tmp_path / "cnn_dysgraphia"
    legacy_path = legacy_dir / "checkpoints" / "best_model.pt"
    monkeypatch.setattr(inference_service, "CNN_CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(cnn_paths, "LEGACY_CNN_OUTPUT_DIRS", (legacy_dir,))

    assert inference_service.check_cnn_availability() == (False, "CNN checkpoint not found")
    legacy_path.parent.mkdir(parents=True)
    torch.save(
        {
            "model_state_dict": {"weight": torch.tensor([1.0])},
            "class_mapping": {"0": "LPD", "1": "PD"},
            "config": {"image_size": 224},
            "training_history": {"train_loss": [1.0]},
        },
        legacy_path,
    )

    assert inference_service.check_cnn_availability() == (True, "CNN model ready")
    assert inference_service.load_cnn_metadata()["training_epochs"] == 1


def test_evaluation_metrics_are_visible_after_initial_missing_files(tmp_path, monkeypatch):
    rf_path = tmp_path / "model_evaluation_metrics.csv"
    cnn_path = tmp_path / "evaluation_results.json"
    monkeypatch.setattr(metrics_loader, "RF_METRICS_CSV", rf_path)
    monkeypatch.setattr(metrics_loader, "CNN_EVAL_JSON", cnn_path)

    assert metrics_loader.load_rf_metrics() is None
    assert metrics_loader.load_cnn_evaluation() is None

    pd.DataFrame(
        [{
            "model": "random_forest",
            "feature_set": "Set A (Normalized 9)",
            "accuracy_mean": 0.75,
        }]
    ).to_csv(rf_path, index=False)
    cnn_path.write_text(
        json.dumps({"test_metrics": {"accuracy": 0.8}}),
        encoding="utf-8",
    )

    assert metrics_loader.load_rf_metrics_dict()["accuracy_mean"] == 0.75
    assert metrics_loader.load_cnn_evaluation()["test_metrics"]["accuracy"] == 0.8


def test_legacy_cnn_evaluation_results_are_loaded(tmp_path, monkeypatch):
    canonical_path = tmp_path / "cnn" / "evaluation_results.json"
    legacy_dir = tmp_path / "reports" / "cnn_evaluation"
    legacy_path = legacy_dir / "evaluation_results.json"
    monkeypatch.setattr(metrics_loader, "CNN_EVAL_JSON", canonical_path)
    monkeypatch.setattr(metrics_loader, "LEGACY_CNN_EVALUATION_DIRS", (legacy_dir,))
    assert metrics_loader.load_cnn_evaluation() is None

    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(
        json.dumps({"test_metrics": {"accuracy": 0.81}}),
        encoding="utf-8",
    )

    assert metrics_loader.load_cnn_evaluation()["test_metrics"]["accuracy"] == 0.81
