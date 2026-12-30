"""Canonical and legacy CNN artifact paths."""

from pathlib import Path
from typing import Optional, Union

ROOT = Path(__file__).resolve().parents[2]
CNN_OUTPUT_DIR = ROOT / "outputs" / "models" / "cnn"
LEGACY_CNN_OUTPUT_DIRS = (
    ROOT / "outputs" / "models" / "cnn_dysgraphia",
    ROOT / "outputs" / "models" / "cnn_combined",
)
LEGACY_CNN_EVALUATION_DIRS = (
    *LEGACY_CNN_OUTPUT_DIRS,
    ROOT / "outputs" / "reports" / "cnn_evaluation",
)


def resolve_cnn_artifact(
    relative_path: Union[str, Path],
    primary_path: Optional[Union[str, Path]] = None,
    legacy_dirs: Optional[tuple[Path, ...]] = None,
) -> Path:
    """Prefer the canonical artifact and accept one unambiguous legacy copy."""
    relative_path = Path(relative_path)
    if relative_path.is_absolute():
        raise ValueError("relative_path must be relative to a CNN output directory")

    primary = (
        Path(primary_path)
        if primary_path is not None
        else CNN_OUTPUT_DIR / relative_path
    )
    if primary.is_file():
        return primary

    search_dirs = LEGACY_CNN_OUTPUT_DIRS if legacy_dirs is None else legacy_dirs
    legacy_matches = [
        output_dir / relative_path
        for output_dir in search_dirs
        if (output_dir / relative_path).is_file()
    ]
    if len(legacy_matches) > 1:
        raise ValueError(
            "Multiple legacy CNN artifacts found; keep one model output directory "
            f"or move the intended artifact to {primary}."
        )
    return legacy_matches[0] if legacy_matches else primary


def resolve_cnn_checkpoint(
    primary_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the best CNN checkpoint across canonical and legacy directories."""
    return resolve_cnn_artifact(
        Path("checkpoints") / "best_model.pt",
        primary_path=primary_path,
    )
