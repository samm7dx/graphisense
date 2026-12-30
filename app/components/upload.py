"""Upload and input component for GraphiSense."""

import hashlib

import streamlit as st
from pathlib import Path

from src.dataset_discovery import SUPPORTED_IMAGE_EXTENSIONS, discover_class_folders
from src.dataset_discovery import get_default_dataset_root

DATASET_ROOT = get_default_dataset_root(Path(__file__).resolve().parents[2])


def get_sample_options():
    """Find a small, balanced sample list from the same dataset used for training."""
    try:
        dataset_root, (pd_folder, lpd_folder) = discover_class_folders(DATASET_ROOT)
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        st.warning(f"Sample picker is unavailable: {exc}")
        return {}

    sample_options = {}
    for folder_name, label in ((pd_folder, "PD"), (lpd_folder, "LPD")):
        folder = dataset_root / folder_name
        image_paths = sorted(
            (
                path for path in folder.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ),
            key=lambda path: str(path).lower(),
        )
        for image_path in image_paths[:5]:
            relative_path = image_path.relative_to(dataset_root)
            sample_options[f"{label} · {relative_path.as_posix()}"] = image_path
    return sample_options


def render_upload_section() -> tuple:
    """Render the image upload section and return (image_bytes, image_name, polarity_choice)."""
    st.markdown("#### Input Handwriting Sample")

    # Source selection
    input_source = st.radio(
        "Input source",
        options=["Sample Image", "Upload Image"],
        horizontal=True,
        label_visibility="collapsed",
    )

    image_bytes = None
    image_name = "sample.png"

    if input_source == "Sample Image":
        sample_options = get_sample_options()

        if sample_options:
            selected = st.selectbox(
                "Choose a handwriting sample",
                options=list(sample_options.keys()),
                label_visibility="collapsed",
            )
            sample_path = sample_options[selected]
            if sample_path.exists():
                with open(sample_path, "rb") as f:
                    image_bytes = f.read()
                image_name = sample_path.name
                st.session_state["image_bytes"] = image_bytes
                st.session_state["image_name"] = image_name
            elif not sample_path.is_file():
                st.error(f"Sample not found: {sample_path}")
        else:
            st.info("No dataset samples found locally. Upload a handwriting image to preview it.")

    else:
        uploaded = st.file_uploader(
            "Upload handwriting crop (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            # Validate file size (max 10MB)
            if uploaded.size > 10 * 1024 * 1024:
                st.error("File too large. Maximum size is 10 MB.")
                uploaded = None
            else:
                image_bytes = uploaded.getvalue()
                image_name = uploaded.name
                st.session_state["image_bytes"] = image_bytes
                st.session_state["image_name"] = image_name

    if image_bytes is not None:
        st.image(image_bytes, caption=f"Selected image · {image_name}", width=320)

    # Polarity control
    st.markdown("---")
    polarity_choice = st.selectbox(
        "Background polarity",
        options=["auto", "dark_background", "light_background"],
        format_func=lambda x: {
            "auto": "Auto-detect (recommended)",
            "dark_background": "Dark background (dataset standard)",
            "light_background": "Light background (paper photo)",
        }[x],
        help="Dataset images have dark background with light ink. Paper photos have light background with dark ink.",
    )

    return image_bytes, image_name, polarity_choice


def render_preprocessing_preview(image_bytes, polarity_choice) -> bool:
    """Render preprocessing preview and return True if preprocessed successfully."""
    from app.pipeline_handler import load_and_preprocess_image

    if image_bytes is None:
        return False

    image_fingerprint = hashlib.sha256(image_bytes).hexdigest()
    current_input = (image_fingerprint, polarity_choice)
    previous_input = st.session_state.get("preprocessed_input")
    if previous_input != current_input:
        for key in (
            "inference_result",
            "analyzed_input",
            "preprocessed",
            "preproc_stages",
            "preproc_viewer_stage",
        ):
            st.session_state.pop(key, None)

    # Check if we need to re-preprocess
    need_preprocess = st.session_state.get("preprocessed_input") != current_input

    try:
        if need_preprocess:
            with st.spinner("Preprocessing..."):
                rgb_preview, gray_preview, mask_preview, is_light_detected = load_and_preprocess_image(
                    image_bytes, polarity=polarity_choice
                )
            st.session_state["preprocessed"] = {
                "rgb": rgb_preview,
                "gray": gray_preview,
                "mask": mask_preview,
                "is_light": is_light_detected,
            }
            st.session_state["preprocessed_input"] = current_input
        else:
            preview = st.session_state["preprocessed"]
            rgb_preview = preview["rgb"]
            is_light_detected = preview["is_light"]
        h, w = rgb_preview.shape[:2]
        mode_desc = "Light background" if is_light_detected else "Dark background"
        st.caption(f"**Loaded**: `{st.session_state.get('image_name', 'sample.png')}`  |  `{w}×{h}` px  |  Detected: `{mode_desc}`")
        return True
    except Exception as e:
        st.error(f"Preprocessing failed: {type(e).__name__} — {e}")
        st.session_state.pop("preprocessed", None)
        return False


def render_empty_state():
    """Render empty state when no image is selected."""
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-state-icon">✍️</div>
            <div class="empty-state-title">No image selected</div>
            <div class="empty-state-text">
                Choose a sample image or upload your own handwriting crop to begin analysis.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )