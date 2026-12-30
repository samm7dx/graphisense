"""Shared discovery rules for the dataset used by every model."""

from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATASET_RELATIVE_PATH = Path("data") / "DATASET DYSGRAPHIA HANDWRITING"
RAW_DATASET_RELATIVE_PATH = Path("data") / "raw"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_FOLDER_PAIRS = (
    ("Potential Dysgraphia", "Low Potential Dysgraphia"),
    ("Dysgraphia", "Normal"),
    ("PD", "LPD"),
)


def get_default_dataset_root(repo_root: str | Path | None = None) -> Path:
    """Prefer the user's local dataset folder, falling back to the documented raw folder."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    local_dataset_root = root / LOCAL_DATASET_RELATIVE_PATH
    if local_dataset_root.is_dir():
        return local_dataset_root
    return root / RAW_DATASET_RELATIVE_PATH


def _contains_images(folder: Path) -> bool:
    return folder.is_dir() and any(
        path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        for path in folder.rglob("*")
    )


def discover_class_folders(dataset_root: str | Path) -> Tuple[Path, Tuple[str, str]]:
    """Resolve exactly one PD/LPD dataset, preferring a direct class-folder pair.

    A direct pair under ``data/raw`` is authoritative when optional nested datasets
    are also present. This keeps feature extraction and image-model training on the
    same images instead of silently combining different sources.
    """
    root = Path(dataset_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root}")

    direct = [
        pair for pair in CLASS_FOLDER_PAIRS
        if _contains_images(root / pair[0]) and _contains_images(root / pair[1])
    ]
    if len(direct) == 1:
        return root, direct[0]
    if len(direct) > 1:
        pairs = ", ".join(f"{pd}/{lpd}" for pd, lpd in direct)
        raise ValueError(
            f"Multiple class-folder pairs found directly under {root}: {pairs}. "
            "Keep one dataset pair under data/raw or pass an exact dataset directory."
        )

    nested = set()
    for pd_name, lpd_name in CLASS_FOLDER_PAIRS:
        for pd_folder in root.rglob(pd_name):
            if pd_folder.is_dir():
                parent = pd_folder.parent
                if _contains_images(pd_folder) and _contains_images(parent / lpd_name):
                    nested.add((parent, (pd_name, lpd_name)))

    if not nested:
        expected = " or ".join(f"'{pd}'/'{lpd}'" for pd, lpd in CLASS_FOLDER_PAIRS)
        raise FileNotFoundError(
            f"No valid dataset found under {root}. Expected class folder pairs: {expected}."
        )
    if len(nested) > 1:
        candidates = "\n  ".join(
            str(parent.relative_to(root)) for parent, _ in sorted(nested, key=lambda item: str(item[0]))
        )
        raise ValueError(
            f"Multiple candidate datasets found under {root}:\n  {candidates}\n"
            "Pass the exact dataset directory so every model uses the same images."
        )

    return next(iter(nested))
