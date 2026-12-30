"""Tests for CNN dataset discovery and handling."""

import tempfile
import json
import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.cnn_dataset import (
    discover_dataset,
    compute_dataset_fingerprint,
    save_split_metadata,
    CLASS_TO_IDX,
    SUPPORTED_EXTENSIONS,
)
from src.dataset_discovery import get_default_dataset_root


def create_synthetic_image(path: Path, size: tuple = (64, 64)) -> None:
    """Create a simple synthetic image for testing."""
    import cv2
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (size[0]-10, size[1]-10), (255, 255, 255), -1)
    cv2.imwrite(str(path), img)


class TestDatasetDiscovery:
    """Tests for dataset discovery functionality."""

    def test_default_prefers_named_local_dataset_folder(self, tmp_path: Path):
        local_dataset = tmp_path / "data" / "DATASET DYSGRAPHIA HANDWRITING"
        local_dataset.mkdir(parents=True)
        (tmp_path / "data" / "raw").mkdir()

        assert get_default_dataset_root(tmp_path) == local_dataset

    def test_default_falls_back_to_raw_when_named_folder_is_absent(self, tmp_path: Path):
        raw_dataset = tmp_path / "data" / "raw"
        raw_dataset.mkdir(parents=True)

        assert get_default_dataset_root(tmp_path) == raw_dataset

    def test_direct_root_discovery(self, tmp_path: Path):
        """Test discovery when class folders are directly under root."""
        for folder_name in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
            class_dir = tmp_path / folder_name
            class_dir.mkdir()
            create_synthetic_image(class_dir / "sample1.jpg")
            create_synthetic_image(class_dir / "sample2.jpg")

        paths, labels = discover_dataset(tmp_path)
        
        assert len(paths) == 4  # 2 images per class
        assert labels.count(0) == 2  # LPD
        assert labels.count(1) == 2  # PD
        # Check all images are from the canonical class pair.
        for path, label in zip(paths, labels):
            expected_folder = "Low Potential Dysgraphia" if label == 0 else "Potential Dysgraphia"
            assert expected_folder in str(path)

    def test_nested_dataset_discovery(self, tmp_path: Path):
        """Test discovery when class folders are nested under a subdirectory."""
        # Create nested structure: root/dataset_name/class_folders
        dataset_dir = tmp_path / "handwriting" / "extracted" / "DATASET DYSGRAPHIA HANDWRITING"
        dataset_dir.mkdir(parents=True)
        
        for folder_name in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
            class_dir = dataset_dir / folder_name
            class_dir.mkdir()
            create_synthetic_image(class_dir / "sample1.jpg")
            create_synthetic_image(class_dir / "sample2.jpg")

        # Pass the parent root (tmp_path), should find nested dataset
        paths, labels = discover_dataset(tmp_path)
        
        assert len(paths) == 4
        assert labels.count(0) == 2
        assert labels.count(1) == 2

    def test_missing_class_folder_raises_error(self, tmp_path: Path):
        """Test that missing class folder raises FileNotFoundError."""
        # Create only one class folder
        class_dir = tmp_path / "Potential Dysgraphia"
        class_dir.mkdir()
        create_synthetic_image(class_dir / "sample1.jpg")

        with pytest.raises(FileNotFoundError, match="No valid dataset found"):
            discover_dataset(tmp_path)

    def test_no_supported_images_raises_error(self, tmp_path: Path):
        """Test that empty class folder raises FileNotFoundError."""
        for folder_name in CLASS_TO_IDX.keys():
            class_dir = tmp_path / folder_name
            class_dir.mkdir()
            # Create a text file instead of image
            (class_dir / "readme.txt").write_text("not an image")

        with pytest.raises(FileNotFoundError, match="No valid dataset found"):
            discover_dataset(tmp_path)

    def test_ambiguous_nested_datasets_raises_error(self, tmp_path: Path):
        """Test that multiple nested datasets raise ValueError."""
        # Create two nested datasets
        for dataset_name in ["Dataset_A", "Dataset_B"]:
            dataset_dir = tmp_path / dataset_name
            dataset_dir.mkdir()
            for folder_name in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
                class_dir = dataset_dir / folder_name
                class_dir.mkdir()
                create_synthetic_image(class_dir / "sample1.jpg")

        with pytest.raises(ValueError, match="Multiple candidate datasets found"):
            discover_dataset(tmp_path)

    def test_explicit_nested_path_works(self, tmp_path: Path):
        """Test that explicitly passing the nested dataset path works."""
        # Create two nested datasets
        for dataset_name in ["Dataset_A", "Dataset_B"]:
            dataset_dir = tmp_path / dataset_name
            dataset_dir.mkdir()
            for folder_name in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
                class_dir = dataset_dir / folder_name
                class_dir.mkdir()
                create_synthetic_image(class_dir / "sample1.jpg")

        # Explicitly pass one of the dataset paths
        explicit_path = tmp_path / "Dataset_A"
        paths, labels = discover_dataset(explicit_path)
        
        assert len(paths) == 2
        assert labels.count(0) == 1
        assert labels.count(1) == 1

    def test_nonexistent_root_raises_error(self, tmp_path: Path):
        """Test that nonexistent root raises FileNotFoundError."""
        nonexistent = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError, match="Dataset root not found"):
            discover_dataset(nonexistent)

    def test_not_a_directory_raises_error(self, tmp_path: Path):
        """Test that file path raises NotADirectoryError."""
        file_path = tmp_path / "not_a_dir.txt"
        file_path.write_text("content")
        with pytest.raises(NotADirectoryError):
            discover_dataset(file_path)

    def test_unsupported_extension_ignored(self, tmp_path: Path):
        """Test that unsupported file extensions are ignored."""
        for folder_name in ("Potential Dysgraphia", "Low Potential Dysgraphia"):
            class_dir = tmp_path / folder_name
            class_dir.mkdir()
            create_synthetic_image(class_dir / "sample1.jpg")
            # Create unsupported file
            (class_dir / "readme.txt").write_text("text")

        paths, labels = discover_dataset(tmp_path)
        
        # Should only find the .jpg files
        assert len(paths) == 2
        for path in paths:
            assert path.suffix.lower() in SUPPORTED_EXTENSIONS

    def test_direct_dataset_is_shared_and_nested_dataset_ignored(self, tmp_path: Path):
        """A direct data/raw pair wins over supplementary nested datasets."""
        direct_pd = tmp_path / "Potential Dysgraphia"
        direct_lpd = tmp_path / "Low Potential Dysgraphia"
        nested_pd = tmp_path / "dataset2" / "Dysgraphia"
        nested_lpd = tmp_path / "dataset2" / "Normal"
        for folder in (direct_pd, direct_lpd, nested_pd, nested_lpd):
            folder.mkdir(parents=True)
            create_synthetic_image(folder / "sample.jpg")

        paths, labels = discover_dataset(tmp_path)

        assert len(paths) == 2
        assert set(labels) == {0, 1}
        assert all("dataset2" not in str(path) for path in paths)

    def test_multiple_direct_class_pairs_are_rejected(self, tmp_path: Path):
        """Training must not silently merge direct pairs from different sources."""
        for folder_name in (
            "Potential Dysgraphia",
            "Low Potential Dysgraphia",
            "Dysgraphia",
            "Normal",
        ):
            folder = tmp_path / folder_name
            folder.mkdir()
            create_synthetic_image(folder / "sample.jpg")

        with pytest.raises(ValueError, match="Multiple class-folder pairs"):
            discover_dataset(tmp_path)


def test_dataset_fingerprint_tracks_image_content_and_labels(tmp_path: Path):
    """Dataset provenance changes when an input image or its label changes."""
    image_path = tmp_path / "Potential Dysgraphia" / "sample.jpg"
    image_path.parent.mkdir()
    image_path.write_bytes(b"image contents v1")

    original = compute_dataset_fingerprint([image_path], [1], tmp_path)
    assert compute_dataset_fingerprint([image_path], [1], tmp_path) == original
    assert compute_dataset_fingerprint([image_path], [0], tmp_path) != original
    split_path = tmp_path / "split_metadata.json"
    save_split_metadata(
        [0], [], [], [image_path], [1], split_path, {}, dataset_root=tmp_path
    )
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    assert split_data["dataset_manifest_sha256"] == original
    assert split_data["image_paths"] == [str(image_path.resolve())]

    image_path.write_bytes(b"image contents v2")
    assert compute_dataset_fingerprint([image_path], [1], tmp_path) != original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])