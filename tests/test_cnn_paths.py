"""Tests for CNN artifact compatibility paths."""

from pathlib import Path

import pytest

from src.models import cnn_paths


def test_canonical_cnn_artifact_takes_precedence(tmp_path, monkeypatch):
    canonical = tmp_path / "cnn"
    legacy = tmp_path / "cnn_dysgraphia"
    relative_path = Path("checkpoints") / "best_model.pt"
    canonical_artifact = canonical / relative_path
    legacy_artifact = legacy / relative_path
    canonical_artifact.parent.mkdir(parents=True)
    legacy_artifact.parent.mkdir(parents=True)
    canonical_artifact.write_bytes(b"canonical")
    legacy_artifact.write_bytes(b"legacy")
    monkeypatch.setattr(cnn_paths, "LEGACY_CNN_OUTPUT_DIRS", (legacy,))

    assert cnn_paths.resolve_cnn_artifact(
        relative_path, primary_path=canonical_artifact
    ) == canonical_artifact


def test_single_legacy_cnn_artifact_is_resolved(tmp_path, monkeypatch):
    canonical = tmp_path / "cnn" / "checkpoints" / "best_model.pt"
    legacy = tmp_path / "cnn_dysgraphia"
    legacy_artifact = legacy / "checkpoints" / "best_model.pt"
    legacy_artifact.parent.mkdir(parents=True)
    legacy_artifact.write_bytes(b"legacy")
    monkeypatch.setattr(cnn_paths, "LEGACY_CNN_OUTPUT_DIRS", (legacy,))

    assert cnn_paths.resolve_cnn_checkpoint(canonical) == legacy_artifact


def test_ambiguous_legacy_artifacts_fail_explicitly(tmp_path, monkeypatch):
    canonical = tmp_path / "cnn" / "evaluation_results.json"
    legacy_dirs = (tmp_path / "cnn_dysgraphia", tmp_path / "cnn_combined")
    for output_dir in legacy_dirs:
        artifact = output_dir / "evaluation_results.json"
        artifact.parent.mkdir(parents=True)
        artifact.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cnn_paths, "LEGACY_CNN_OUTPUT_DIRS", legacy_dirs)

    with pytest.raises(ValueError, match="Multiple legacy CNN artifacts"):
        cnn_paths.resolve_cnn_artifact(
            "evaluation_results.json", primary_path=canonical
        )


def test_missing_cnn_artifact_returns_canonical_path(tmp_path, monkeypatch):
    canonical = tmp_path / "cnn" / "evaluation_results.json"
    monkeypatch.setattr(cnn_paths, "LEGACY_CNN_OUTPUT_DIRS", ())

    assert cnn_paths.resolve_cnn_artifact(
        "evaluation_results.json", primary_path=canonical
    ) == canonical
