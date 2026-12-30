"""Tests for finding and previewing local sample images."""

from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from app.components import upload


def test_sample_options_find_images_in_nested_dataset(tmp_path, monkeypatch):
    dataset_root = tmp_path / "data" / "raw"
    selected_root = dataset_root / "handwriting"
    pd_image = selected_root / "Potential Dysgraphia" / "writer-1.png"
    lpd_image = selected_root / "Low Potential Dysgraphia" / "writer-2.jpeg"
    pd_image.parent.mkdir(parents=True)
    lpd_image.parent.mkdir(parents=True)
    pd_image.write_bytes(b"sample-pd")
    lpd_image.write_bytes(b"sample-lpd")
    monkeypatch.setattr(upload, "DATASET_ROOT", dataset_root)

    options = upload.get_sample_options()

    assert len(options) == 2
    assert any(label.startswith("PD · ") and path == pd_image for label, path in options.items())
    assert any(label.startswith("LPD · ") and path == lpd_image for label, path in options.items())


def test_sample_options_return_empty_when_dataset_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(upload, "DATASET_ROOT", tmp_path / "missing")

    assert upload.get_sample_options() == {}


def test_selected_sample_is_rendered_in_streamlit(tmp_path):
    dataset_root = tmp_path / "data" / "raw"
    for folder in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
        image_dir = dataset_root / folder
        image_dir.mkdir(parents=True)
        Image.new("RGB", (24, 24), color="white").save(image_dir / "sample.png")

    app_script = tmp_path / "sample_picker_app.py"
    app_script.write_text(
        "from pathlib import Path\n"
        "from app.components import upload\n"
        f"upload.DATASET_ROOT = Path({str(dataset_root)!r})\n"
        "upload.render_upload_section()\n",
        encoding="utf-8",
    )

    app = AppTest.from_file(str(app_script)).run()

    assert not app.exception
    assert any(element.type == "image" for element in app.main)
