"""Training-image geometry metadata and inference-time domain checks."""

from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def geometry_bounds_from_dimensions(
    dimensions: Iterable[tuple[int, int]],
) -> dict[str, dict[str, float]]:
    """Return observed width, height, and aspect-ratio bounds for training images."""
    sizes = [(int(width), int(height)) for width, height in dimensions]
    if not sizes:
        raise ValueError("At least one training image dimension is required.")
    if any(width <= 0 or height <= 0 for width, height in sizes):
        raise ValueError("Training image dimensions must be positive.")

    widths, heights = zip(*sizes)
    aspect_ratios = [width / height for width, height in sizes]
    return {
        "width_px": {"min": min(widths), "max": max(widths)},
        "height_px": {"min": min(heights), "max": max(heights)},
        "aspect_ratio": {
            "min": min(aspect_ratios),
            "max": max(aspect_ratios),
        },
    }


def geometry_bounds_from_paths(
    image_paths: Iterable[str | Path],
) -> dict[str, dict[str, float]]:
    """Read dimensions from image headers and return their observed geometry bounds."""
    dimensions = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            dimensions.append(ImageOps.exif_transpose(image).size)
    return geometry_bounds_from_dimensions(dimensions)


def assess_image_geometry(
    width: int,
    height: int,
    training_geometry: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any]:
    """Compare input geometry with saved model-training bounds and explain any warning."""
    if width <= 0 or height <= 0:
        raise ValueError("Input image dimensions must be positive.")

    image_geometry = {
        "width_px": int(width),
        "height_px": int(height),
        "aspect_ratio": width / height,
    }
    ranges = ("width_px", "height_px", "aspect_ratio")
    valid_ranges = isinstance(training_geometry, Mapping) and all(
        isinstance(training_geometry.get(key), Mapping)
        and all(
            isinstance(training_geometry[key].get(bound), (int, float))
            and isfinite(training_geometry[key][bound])
            for bound in ("min", "max")
        )
        and training_geometry[key]["min"] <= training_geometry[key]["max"]
        for key in ranges
    )

    if not valid_ranges:
        return {
            "image_geometry": image_geometry,
            "within_training_geometry": None,
            "warning": (
                "Training-image geometry is unavailable for this model, so input-domain "
                "reliability cannot be checked. Treat this prediction as unreliable."
            ),
        }

    outside = [
        key
        for key in ranges
        if not (
            training_geometry[key]["min"]
            <= image_geometry[key]
            <= training_geometry[key]["max"]
        )
    ]
    if not outside:
        return {
            "image_geometry": image_geometry,
            "within_training_geometry": True,
            "warning": None,
        }

    width_range = training_geometry["width_px"]
    height_range = training_geometry["height_px"]
    aspect_range = training_geometry["aspect_ratio"]
    return {
        "image_geometry": image_geometry,
        "within_training_geometry": False,
        "warning": (
            f"Input geometry ({width}x{height} px; aspect ratio "
            f"{width / height:.2f}) is outside the observed training range "
            f"(width {width_range['min']:g}-{width_range['max']:g} px, "
            f"height {height_range['min']:g}-{height_range['max']:g} px, "
            f"aspect ratio {aspect_range['min']:.2f}-{aspect_range['max']:.2f}). "
            "Treat this prediction as unreliable. This check only covers geometry "
            "and cannot rule out other input-domain shifts."
        ),
    }
