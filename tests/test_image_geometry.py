"""Tests for inference-time training-domain geometry warnings."""

import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from PIL import Image

from app.pipeline_handler import run_app_inference
from app.services.inference_service import (
    CNN_CHECKPOINT_PATH,
    run_cnn_inference,
)
from src.dataset_discovery import get_default_dataset_root
from src.models.cnn_dataset import discover_dataset
from src.models.cnn_paths import resolve_cnn_checkpoint
from src.models.image_geometry import (
    assess_image_geometry,
    geometry_bounds_from_dimensions,
    geometry_bounds_from_paths,
)
from src.models.inference import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH


def _render_ood_prediction_for_ui():
    import numpy as np
    from app.components.prediction_results import render_prediction_results

    render_prediction_results(
        {
            "predicted_label": "LPD",
            "class_probabilities": {"LPD": 0.8582, "PD": 0.1418},
            "original_rgb": np.zeros((8, 8, 3), dtype=np.uint8),
            "binary_mask": np.zeros((8, 8), dtype=np.uint8),
            "is_light_bg": True,
            "features_used": {},
            "all_extracted_features": {},
            "model_metadata": {},
            "input_domain_warning": (
                "Input geometry is outside the observed training range. "
                "Treat this prediction as unreliable."
            ),
        }
    )


def test_geometry_check_uses_observed_training_bounds():
    bounds = geometry_bounds_from_dimensions([(600, 100), (1200, 200)])

    line_crop = assess_image_geometry(900, 150, bounds)
    full_page = assess_image_geometry(800, 600, bounds)

    assert line_crop["within_training_geometry"] is True
    assert line_crop["warning"] is None
    assert full_page["within_training_geometry"] is False
    assert "Treat this prediction as unreliable" in full_page["warning"]
    assert "height 100-200 px" in full_page["warning"]


def test_training_geometry_respects_exif_orientation(tmp_path):
    image_path = tmp_path / "oriented.jpg"
    exif = Image.Exif()
    exif[274] = 8
    Image.new("RGB", (96, 48), color="white").save(image_path, exif=exif)

    bounds = geometry_bounds_from_paths([image_path])

    assert bounds["width_px"] == {"min": 48, "max": 48}
    assert bounds["height_px"] == {"min": 96, "max": 96}
    assert bounds["aspect_ratio"] == {"min": 0.5, "max": 0.5}


def test_missing_training_geometry_warns_instead_of_silently_passing():
    assessment = assess_image_geometry(800, 600, None)

    assert assessment["within_training_geometry"] is None
    assert "cannot be checked" in assessment["warning"]
    assert "Treat this prediction as unreliable" in assessment["warning"]


def test_prediction_ui_keeps_score_visible_with_domain_warning():
    app_test = AppTest.from_function(_render_ood_prediction_for_ui).run()

    assert not app_test.exception
    assert any(
        "Treat this prediction as unreliable" in item.value
        for item in app_test.warning
    )
    assert any("85.8%" in item.value for item in app_test.markdown)
    assert any(
        "Uncalibrated model score" in item.value
        for item in app_test.markdown
    )
    assert any(
        "not real-world or clinical probabilities" in item.value
        for item in app_test.caption
    )


def test_attached_page_warns_and_training_line_crop_still_predicts():
    sample_value = os.environ.get("GRAPHISENSE_USER_SAMPLE_PATH")
    if not sample_value or not Path(sample_value).is_file():
        pytest.skip("Set GRAPHISENSE_USER_SAMPLE_PATH to the supplied page image.")
    if not DEFAULT_MODEL_PATH.is_file() or not DEFAULT_METADATA_PATH.is_file():
        pytest.skip("Trained Random Forest artifacts are not available.")

    dataset_root = get_default_dataset_root()
    image_paths, _ = discover_dataset(dataset_root)
    checkpoint = resolve_cnn_checkpoint(CNN_CHECKPOINT_PATH)
    split_metadata_path = checkpoint.parent.parent / "split_metadata.json"
    if not split_metadata_path.is_file():
        pytest.skip("CNN training split metadata is not available.")
    split_data = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    train_path = Path(
        split_data["image_paths"][split_data["train_indices"][0]]
    )
    if not image_paths or not train_path.is_file():
        pytest.skip("A training line-crop image is not available.")

    page = Path(sample_value)
    for infer in (
        lambda path: run_app_inference(path, filename=path.name, polarity="auto"),
        lambda path: run_cnn_inference(path, filename=path.name),
    ):
        page_result = infer(page)
        line_result = infer(train_path)

        assert page_result["predicted_label"] in {"LPD", "PD"}
        assert page_result["input_domain"]["within_training_geometry"] is False
        assert "Treat this prediction as unreliable" in page_result["input_domain_warning"]
        assert line_result["predicted_label"] in {"LPD", "PD"}
        assert line_result["input_domain"]["within_training_geometry"] is True
        assert line_result["input_domain_warning"] is None
