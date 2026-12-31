"""Methodology page for GraphiSense."""

import subprocess
import sys
from pathlib import Path

import streamlit as st

from src.dataset_discovery import (
    SUPPORTED_IMAGE_EXTENSIONS,
    discover_class_folders,
    get_default_dataset_root,
)

ROOT = Path(__file__).resolve().parents[2]


def render_methodology_page():
    """Render the Methodology page."""
    st.markdown("## Methodology")
    st.markdown("""
    GraphiSense implements a dual-analysis pipeline for handwriting analysis:
    """)

    st.markdown("### 📷 Image Input & Validation")
    st.markdown("""
    - **Supported formats**: JPG, JPEG, PNG
    - **Size limit**: 10 MB maximum
    - **Validation**: File existence, format, size, and decodability checks
    - **Color space handling**: Automatic conversion from BGR/RGB/RGBA to grayscale
    """)

    st.markdown("### 🔄 OpenCV Preprocessing Pipeline")
    st.markdown("""
    The preprocessing pipeline consists of 6 stages:

    1. **Original Image** — Input image as loaded (RGB)
    2. **Grayscale** — Single-channel luminance via OpenCV BGR→GRAY (ITU-R BT.601 weights)
    3. **Binary Mask (Otsu)** — Foreground/background separation via Otsu thresholding with polarity detection
    4. **Distance Transform** — Euclidean distance from foreground pixels to nearest background
    5. **Connected Components** — 8-connected component analysis with noise filtering (min area=5px²)
    6. **Row Projection** — Horizontal ink distribution (sum of foreground pixels per row)

    **Polarity handling**: Auto-detects dark/light background via border sampling (5% margins). Default assumes dataset convention (dark background, light ink).
    """)

    st.markdown("### 🔍 Static Feature Extraction (Random Forest)")
    st.markdown("""
    Extracts **25 static geometric, topological, and stroke distribution features**:

    - **Image Geometry**: Width, height, aspect ratio
    - **Ink Density**: Proportion of stroke pixels to total image area
    - **Connected Components**: Count, width/height/area statistics (mean, std)
    - **Spatial Distribution**: Normalized centroids, row projections, active row ratio
    - **Stroke Width Proxy**: Medial-axis Euclidean distance transform (2× inscribed radius)

    The Random Forest uses a **reduced subset of 9 features** (ink_density, centroid_x_norm, centroid_y_norm, active_row_ratio, component_aspect_ratio_mean, component_aspect_ratio_std, stroke_width_mean, stroke_width_median, stroke_width_std) for inference.
    """)

    st.markdown("### 🧠 Pretrained CNN Pipeline (Advanced Analysis)")
    st.markdown("""
    - **Architecture**: ResNet-18 (default) or EfficientNet-B0 with pretrained ImageNet-1K V1 weights
    - **Input**: 224×224 RGB, ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    - **Head**: Linear(512→2) for ResNet-18 or Linear(1280→2) for EfficientNet-B0
    - **Backbone freezing**: Select with `--freeze-backbone` during training
    - **Training**: AdamW optimizer, cross-entropy loss, ReduceLROnPlateau scheduler
    - **Early stopping**: Patience=10, min_delta=1e-4
    - **Checkpointing**: Best model by validation loss
    """)

    st.markdown("### 📊 Evaluation Methodology")
    st.markdown("""
    **Random Forest**: Stratified 5-fold cross-validation. Metrics: accuracy, balanced accuracy, precision, recall (per class), F1, ROC-AUC.

    **CNN**: The best validation-loss checkpoint is evaluated on the saved held-out test split. Results include accuracy, balanced accuracy, per-class precision/recall/F1, ROC-AUC, Brier score, confusion matrix, ROC curve, and a probability-reliability curve. The reliability curve describes predictions; it does not calibrate them.

    **Dataset provenance**: CNN training records a SHA-256 fingerprint over the ordered image paths, labels, and file contents alongside the split. Evaluation verifies that manifest and refuses to silently create a replacement test split. Both training pipelines select the same PD/LPD class-folder pair under the local `data/DATASET DYSGRAPHIA HANDWRITING` folder when present, otherwise under `data/raw`. If several pairs are present at the root or multiple nested datasets are found, select one dataset directory explicitly. RF and CNN scores are not a direct comparison unless their evaluation protocols also match.

    **Dataset limitations**: No participant/writer IDs are available. Splits are image-level, not writer-independent, and may yield optimistic estimates if a writer has multiple samples. Dataset labels are research categories, not independently verified diagnoses.
    """)


def render_about_dysgraphia_page():
    """Render the About Dysgraphia page."""
    st.markdown("## About Dysgraphia")
    st.markdown("""
    **Dysgraphia** is a specific learning disability that affects written expression. It can manifest as difficulties with:

    - **Handwriting legibility** - illegible or inconsistent letter formation
    - **Writing fluency** - slow, laborious writing process
    - **Spelling** - frequent spelling errors despite adequate reading ability
    - **Written expression** - difficulty organizing thoughts on paper
    - **Fine motor coordination** - awkward pencil grip, excessive pressure, or unusual writing posture

    ### Prevalence
    Dysgraphia affects approximately **5-20%** of school-aged children, with varying degrees of severity. It often co-occurs with other learning differences such as dyslexia, ADHD, or developmental coordination disorder.

    ### Impact
    Children with dysgraphia may experience:
    - Academic frustration and underachievement
    - Reduced self-esteem and confidence
    - Avoidance of writing tasks
    - Fatigue during writing activities

    ### Early Identification
    Early screening and intervention can significantly improve outcomes. GraphiSense provides a **computer vision-based screening support tool** that analyzes static handwriting images to identify potential dysgraphia indicators. This is intended as a **screening aid**, not a diagnostic tool.

    ### Important Disclaimer
    > **GraphiSense is an academic research prototype for screening support only. It does not provide medical, clinical, psychiatric, or educational diagnoses. Results should be interpreted by qualified professionals in conjunction with comprehensive assessment.**
    """)


def render_repository_info_page():
    """Render the Repository Info page."""
    st.markdown("## Repository Information")

    st.markdown("""
    ### Project Purpose
    GraphiSense is an academic research prototype investigating whether static handwriting morphology and geometric stroke features can provide screening support for potential dysgraphia indicators.
    """)

    st.markdown("### Repository Structure")
    st.code("""
graphisense/
├── app/
│   ├── main.py                 # Streamlit web application
│   └── pipeline_handler.py     # Decoupled pipeline handler
├── data/
│   ├── raw/                    # Raw image storage (dataset excluded via .gitignore)
│   │   ├── README.md
│   │   ├── Potential Dysgraphia/
│   │   └── Low Potential Dysgraphia/
│   └── processed/              # Intermediate preprocessed data
├── notebooks/
│   ├── Stepwise-Guided-Notebook.ipynb
│   └── inference_demo.ipynb
├── outputs/
│   ├── features/               # Extracted feature dataset (features.csv)
│   ├── figures/                # Diagnostic plots, ROC curves, confusion matrices
│   ├── models/                 # Saved pipelines
│   │   ├── model_pipeline.joblib       # Random Forest pipeline
│   │   ├── model_metadata.json         # Random Forest metadata
│   │   └── cnn/
│   │       ├── checkpoints/best_model.pt
│   │       └── evaluation_results.json
│   └── reports/                # Statistical and model evaluation markdown reports
├── src/
│   ├── features/               # Static feature extraction
│   ├── models/                 # ML models (RF + CNN)
│   ├── preprocessing/          # OpenCV preprocessing
│   └── visualization/          # Plotting utilities
├── tests/                      # Unit and integration tests
├── requirements.txt
└── README.md
    """)

    st.markdown("### Key Artifacts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Random Forest**")
        st.code("outputs/models/model_pipeline.joblib")
        st.code("outputs/models/model_metadata.json")
    with col2:
        st.markdown("**CNN/ResNet-18**")
        st.code("outputs/models/cnn/checkpoints/best_model.pt")
        st.code("outputs/models/cnn/evaluation_results.json")

    st.markdown("### How to Run")
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place dataset in data/DATASET DYSGRAPHIA HANDWRITING/
#    (or data/raw/ if that folder is not present)
#    data/DATASET DYSGRAPHIA HANDWRITING/
#    ├── Potential Dysgraphia/
#    └── Low Potential Dysgraphia/

# 3. Generate features & train RF on the selected dataset
python -m src.features.build_feature_dataset
python -m src.features.analyze_features
python -m src.models.train_evaluate

# 4. Train CNN on the same selected dataset
python -m src.models.cnn_train --output-dir outputs/models/cnn

# 5. Evaluate CNN
python -m src.models.cnn_evaluate --checkpoint outputs/models/cnn/checkpoints/best_model.pt

# 6. Launch Streamlit app
streamlit run app/main.py
    """)

    st.markdown("### Known Limitations")
    st.markdown("""
    - **No participant IDs**: Dataset lacks writer identifiers; image-level splits may overestimate generalization
    - **Evaluation provenance**: CNN test results are tied to a content fingerprint and saved split; evaluation rejects changed or mismatched data
    - **Probability reliability**: Brier score and reliability plots describe held-out probabilities; they do not calibrate the model
    - **Static images only**: Cannot measure dynamic properties (pressure, velocity, acceleration)
    - **Model artifacts**: Evaluation metrics appear only after training and evaluation artifacts are generated locally
    - **Research prototype**: Not validated for clinical use; screening support only
    """)


def render_comparison_page():
    """Show only metrics backed by local evaluation artifacts."""
    import pandas as pd
    from app.services import load_rf_metrics_for_comparison, load_cnn_metrics_for_comparison

    st.markdown("## Model Evaluation")
    st.caption(
        "Both training pipelines use the same PD/LPD dataset selected under "
        "`data/DATASET DYSGRAPHIA HANDWRITING` when present, otherwise `data/raw`. "
        "Evaluation results appear here only when their local artifacts are available."
    )

    dataset_root = get_default_dataset_root(ROOT)
    try:
        selected_root, (pd_name, lpd_name) = discover_class_folders(dataset_root)
        class_counts = {
            class_name: sum(
                1
                for image_path in (selected_root / class_name).rglob("*")
                if image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            for class_name in (pd_name, lpd_name)
        }
        total_images = sum(class_counts.values())
        dataset_ready = min(class_counts.values()) >= 5
        st.caption(
            f"Selected dataset: `{selected_root.relative_to(dataset_root) or Path('.')}` · "
            f"PD {class_counts[pd_name]} · LPD {class_counts[lpd_name]} · "
            f"{total_images} images total."
        )
        if not dataset_ready:
            st.warning("At least five images per class are needed for stratified 5-fold RF evaluation.")
    except FileNotFoundError:
        dataset_ready = False
        st.warning(
            f"No PD/LPD dataset was found under `{dataset_root}`. Add the two class folders "
            "there before running training; no placeholder metrics will be shown."
        )
    except ValueError as exc:
        dataset_ready = False
        st.error(f"Cannot select one training dataset: {exc}")

    if st.button(
        "Train and evaluate both models",
        type="primary",
        disabled=not dataset_ready,
        help="Runs Random Forest cross-validation and CNN train/validation/test evaluation on the selected dataset.",
    ):
        commands = (
            (
                "Random Forest",
                [
                    sys.executable,
                    "-m",
                    "src.models.train_evaluate",
                ],
            ),
            (
                "CNN / ResNet-18",
                [
                    sys.executable,
                    "-m",
                    "src.models.cnn_train",
                    "--dataset-root",
                    str(dataset_root),
                    "--output-dir",
                    str(ROOT / "outputs" / "models" / "cnn"),
                ],
            ),
        )
        run_logs = []
        with st.spinner("Training and evaluating both models on the selected dataset..."):
            for model_name, command in commands:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                run_logs.append((model_name, completed))
                if completed.returncode != 0:
                    break

        with st.expander("Training output", expanded=any(run.returncode != 0 for _, run in run_logs)):
            for model_name, run in run_logs:
                st.markdown(f"**{model_name}**")
                output = "\n".join(part for part in (run.stdout, run.stderr) if part.strip())
                st.code(output or "Completed without console output.")
                if run.returncode != 0:
                    st.error(f"{model_name} training failed (exit code {run.returncode}).")
                    break
            else:
                st.success("Both models completed. Metrics below were reloaded from the new evaluation artifacts.")

    rf_metrics = load_rf_metrics_for_comparison()
    cnn_metrics = load_cnn_metrics_for_comparison()
    columns = st.columns(2)

    if rf_metrics is None:
        with columns[0]:
            st.info("Random Forest evaluation is not available. Train and evaluate the model to generate metrics.")
    else:
        with columns[0]:
            st.markdown("### Random Forest")
            st.caption("Stratified cross-validation")
            rf_rows = []
            for label, key, std_key in (
                ("Accuracy", "accuracy_mean", "accuracy_std"),
                ("Balanced accuracy", "balanced_accuracy_mean", "balanced_accuracy_std"),
                ("F1 score", "f1_score_mean", "f1_score_std"),
                ("ROC-AUC", "roc_auc_mean", "roc_auc_std"),
            ):
                if rf_metrics.get(key) is not None:
                    value = f"{rf_metrics[key] * 100:.1f}%"
                    if rf_metrics.get(std_key) is not None:
                        value += f" ± {rf_metrics[std_key] * 100:.1f}%"
                    rf_rows.append({"Metric": label, "Value": value})
            if rf_rows:
                st.dataframe(pd.DataFrame(rf_rows), width="stretch", hide_index=True)

    if cnn_metrics is None:
        with columns[1]:
            st.info("CNN evaluation is not available. Train and evaluate the model to generate metrics.")
    else:
        with columns[1]:
            st.markdown("### CNN / ResNet-18")
            st.caption("Held-out test set")
            test_metrics = cnn_metrics.get("test_metrics", {})
            cnn_rows = [
                {"Metric": label, "Value": f"{test_metrics[key] * 100:.1f}%"}
                for label, key in (
                    ("Accuracy", "accuracy"),
                    ("Balanced accuracy", "balanced_accuracy"),
                    ("F1 score (PD)", "f1_pd"),
                    ("F1 score (LPD)", "f1_lpd"),
                    ("ROC-AUC", "roc_auc"),
                )
                if test_metrics.get(key) is not None
            ]
            if cnn_rows:
                st.dataframe(pd.DataFrame(cnn_rows), width="stretch", hide_index=True)

    if rf_metrics is not None or cnn_metrics is not None:
        import plotly.graph_objects as go

        metric_specs = (
            ("Accuracy", "accuracy_mean", "accuracy_std", "accuracy"),
            ("Balanced accuracy", "balanced_accuracy_mean", "balanced_accuracy_std", "balanced_accuracy"),
            ("ROC-AUC", "roc_auc_mean", "roc_auc_std", "roc_auc"),
        )
        figure = go.Figure()
        for model_name, source, color in (
            ("Random Forest (5-fold CV)", rf_metrics or {}, "#0284C7"),
            ("CNN (held-out test)", (cnn_metrics or {}).get("test_metrics", {}), "#D97706"),
        ):
            if model_name.startswith("Random Forest"):
                values = [
                    (label, source.get(rf_key), source.get(rf_std))
                    for label, rf_key, rf_std, _ in metric_specs
                    if source.get(rf_key) is not None
                ]
            else:
                values = [
                    (label, source.get(cnn_key), None)
                    for label, _, _, cnn_key in metric_specs
                    if source.get(cnn_key) is not None
                ]
            if values:
                figure.add_trace(go.Bar(
                    name=model_name,
                    x=[row[0] for row in values],
                    y=[row[1] for row in values],
                    error_y={
                        "type": "data",
                        "array": [row[2] or 0 for row in values],
                        "visible": model_name.startswith("Random Forest"),
                    },
                    marker_color=color,
                ))
        figure.update_layout(
            title="Reference metrics (protocols differ; not a head-to-head test)",
            yaxis_title="Score",
            yaxis=dict(range=[0, 1]),
            barmode="group",
            height=380,
            margin=dict(l=50, r=30, t=65, b=55),
        )
        st.plotly_chart(figure, width="stretch", key="model_protocol_reference_metrics")
        st.caption(
            "Random Forest bars show fold means with fold-to-fold standard deviation; "
            "CNN bars show one held-out test score without an uncertainty interval. "
            "These protocols do not support a controlled model ranking."
        )

    st.warning(
        "These metrics use different evaluation protocols and are not a controlled head-to-head comparison. "
        "Review each model's evaluation setup before interpreting differences."
    )