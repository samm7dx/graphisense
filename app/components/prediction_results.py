"""Prediction results display component for GraphiSense."""

import streamlit as st
import cv2
import numpy as np


def render_expandable_preview(title: str, image: np.ndarray, key: str):
    """Render a compact preview and open a larger dialog when requested."""
    preview_col = st.columns([1, 1, 1])[1]
    with preview_col:
        st.markdown('<div class="gs-image-preview">', unsafe_allow_html=True)
        st.image(image, clamp=True, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    @st.dialog(title, width="large")
    def show_full_preview():
        st.image(image, clamp=True, width="stretch")
        st.caption(title)

    st.markdown('<div class="gs-image-action">', unsafe_allow_html=True)
    if st.button("View full size", key=f"{key}_expand", width="stretch"):
        show_full_preview()
    st.markdown("</div>", unsafe_allow_html=True)


def render_prediction_results(result: dict):
    """Render the full prediction results display."""
    label = result["predicted_label"]
    probs = result["class_probabilities"]
    rgb_img = result["original_rgb"]
    binary_mask = result["binary_mask"]
    is_light = result["is_light_bg"]
    features_used = result.get("features_used", {})
    all_features = result.get("all_extracted_features", {})
    meta = result.get("model_metadata", {})

    if result.get("input_domain_warning"):
        st.warning(result["input_domain_warning"])

    # Prediction card
    if label == "PD":
        st.markdown(
            f"""
            <div class="pred-card pred-card-pd">
                <strong>Model Prediction:</strong> Potential Dysgraphia (PD)<br>
                <strong>Uncalibrated model score:</strong> PD: <strong>{probs['PD']:.1%}</strong> &nbsp;|&nbsp; LPD: <strong>{probs['LPD']:.1%}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="pred-card pred-card-lpd">
                <strong>Model Prediction:</strong> Low Potential Dysgraphia (LPD)<br>
                <strong>Uncalibrated model score:</strong> LPD: <strong>{probs['LPD']:.1%}</strong> &nbsp;|&nbsp; PD: <strong>{probs['PD']:.1%}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Interactive probability gauges
    from app.components.charts import plot_probability_gauge
    st.plotly_chart(
        plot_probability_gauge(probs["PD"], probs["LPD"]),
        width="stretch",
        key="probability_gauge_main",
        config={"displayModeBar": False},
    )
    st.caption(
        "Scores are uncalibrated model outputs, not real-world or clinical probabilities. "
        "A geometry match alone does not guarantee the input matches the training domain."
    )

    # Side-by-side compact image previews
    c_orig, c_proc = st.columns(2)
    with c_orig:
        st.markdown('<div class="image-caption">Original Image</div>', unsafe_allow_html=True)
        render_expandable_preview("Original handwriting image", rgb_img, "result_original")
    with c_proc:
        fg_pct = (binary_mask == 255).mean() * 100
        mode_tag = "Light background" if is_light else "Dark background"
        st.markdown(f'<div class="image-caption">Binary Mask (Otsu, foreground {fg_pct:.1f}%, {mode_tag})</div>', unsafe_allow_html=True)
        render_expandable_preview("Binary mask preview", binary_mask, "result_binary")

    return features_used, all_features, meta


def render_preprocessing_preview_while_waiting(preprocessed: dict):
    """Show preprocessing preview while waiting for analysis."""
    rgb_img = preprocessed["rgb"]
    binary_mask = preprocessed["mask"]
    is_light = preprocessed["is_light"]

    c_orig, c_proc = st.columns(2)
    with c_orig:
        st.markdown('<div class="image-caption">Original Image</div>', unsafe_allow_html=True)
        render_expandable_preview("Original handwriting image", rgb_img, "waiting_original")
    with c_proc:
        fg_pct = (binary_mask == 255).mean() * 100
        mode_tag = "Light background" if is_light else "Dark background"
        st.markdown(f'<div class="image-caption">Binary Mask (Otsu, foreground {fg_pct:.1f}%, {mode_tag})</div>', unsafe_allow_html=True)
        render_expandable_preview("Binary mask preview", binary_mask, "waiting_binary")

    st.info("Click **Analyze handwriting** to run feature extraction and model inference.")