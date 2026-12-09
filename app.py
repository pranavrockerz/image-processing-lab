"""
Image Processing Laboratory — Main Streamlit Application.

Interactive dark-themed laboratory demonstrating classical spatial-domain
image processing algorithms:
- Point Operators
- Linear Filtering
- Neighbourhood Operators
- Fashion-MNIST Dataset & Trained Classical ML Model
"""

from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml.dataset import CLASS_NAMES, load_fashion_mnist
from ml.train import load_metrics, load_trained_bundle, predict_image
from operators.linear_filtering import (
    average_filter,
    gaussian_filter,
    laplacian_filter,
    sharpen_image,
)
from operators.neighbourhood_operators import (
    bilateral_filter,
    maximum_filter,
    median_filter,
    minimum_filter,
    sobel_edge_detection,
)
from operators.point_operators import (
    adjust_brightness,
    adjust_contrast,
    gamma_correction,
    image_negative,
    thresholding,
)
from utils import (
    create_confusion_matrix_figure,
    create_histogram_figure,
    create_sample_image,
    dataset_image_to_rgb,
    encode_image_bytes,
    load_image_from_bytes,
    resize_preserve_aspect_ratio,
    to_grayscale,
)


@dataclass(frozen=True)
class OperatorInfo:
    """Metadata for displaying operator name, formula, and explanation."""

    name: str
    formula: str
    explanation: str


POINT_INFO: dict[str, OperatorInfo] = {
    "Brightness": OperatorInfo(
        name="Brightness Adjustment",
        formula=r"g(x, y) = \operatorname{clip}\big(f(x, y) + \beta,\ 0,\ 255\big)",
        explanation=(
            "Adds a constant offset (beta) to every pixel intensity. Positive values "
            "shift the histogram right (brighter image), while negative values shift it "
            "left (darker image) without altering relative contrast."
        ),
    ),
    "Contrast": OperatorInfo(
        name="Contrast Adjustment",
        formula=r"g(x, y) = \operatorname{clip}\big(\alpha \cdot (f(x, y) - 128) + 128,\ 0,\ 255\big)",
        explanation=(
            "Scales each pixel's deviation around mid-gray (128). Values of alpha > 1 "
            "stretch the histogram for stronger contrast, while alpha < 1 compress tones "
            "toward gray."
        ),
    ),
    "Image Negative": OperatorInfo(
        name="Image Negative",
        formula=r"g(x, y) = 255 - f(x, y)",
        explanation=(
            "Inverts every pixel intensity across the 8-bit range [0, 255]. Dark regions "
            "become bright and bright regions become dark—widely used in medical imaging "
            "to inspect details in dark regions."
        ),
    ),
    "Gamma Correction": OperatorInfo(
        name="Gamma Correction (Power-Law Transform)",
        formula=r"g(x, y) = 255 \cdot \left(\frac{f(x, y)}{255}\right)^{\gamma}",
        explanation=(
            "Applies a non-linear power-law curve via a 256-entry lookup table. "
            "Gamma < 1 expands dark shadow details, whereas gamma > 1 darkens midtones "
            "and emphasizes bright highlights."
        ),
    ),
    "Thresholding": OperatorInfo(
        name="Intensity Thresholding",
        formula=r"g(x, y) = \begin{cases} 255 & \text{if } f_{\text{gray}}(x, y) > T \\ 0 & \text{otherwise} \end{cases}",
        explanation=(
            "Converts a grayscale image into a binary (black-and-white) map by comparing "
            "each pixel against threshold T (or an optimal automatic threshold in Otsu mode) "
            "to separate foreground objects from the background."
        ),
    ),
}

LINEAR_INFO: dict[str, OperatorInfo] = {
    "Average Filter": OperatorInfo(
        name="Average (Mean / Box) Filter",
        formula=r"g(x, y) = \frac{1}{k^2} \sum_{s=-a}^{a} \sum_{t=-a}^{a} f(x+s, y+t)",
        explanation=(
            "Replaces each pixel with the arithmetic mean of its k x k neighbourhood. "
            "It reduces random pixel noise uniformly, though larger kernels also blur "
            "sharp edges."
        ),
    ),
    "Gaussian Filter": OperatorInfo(
        name="Gaussian Smoothing Filter",
        formula=r"G(s, t) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{s^2 + t^2}{2\sigma^2}\right)",
        explanation=(
            "Convolves the image with a 2D bell-shaped Gaussian kernel so nearby pixels "
            "carry more weight than distant ones. Smooths noise more naturally than a box "
            "filter while better preserving structure."
        ),
    ),
    "Image Sharpening": OperatorInfo(
        name="Image Sharpening (Laplacian Boost)",
        formula=r"K = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1+4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix}",
        explanation=(
            "Enhances edges and fine textures by subtracting a scaled second derivative "
            "from the original image. Kernel weights sum to 1 so overall brightness stays "
            "unchanged."
        ),
    ),
    "Laplacian Filter": OperatorInfo(
        name="Laplacian Edge Filter",
        formula=r"\nabla^2 f(x, y) = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}",
        explanation=(
            "Computes the isotropic second-order spatial derivative on grayscale intensities. "
            "Responds strongly to rapid intensity changes (edges and fine lines) in all "
            "directions simultaneously."
        ),
    ),
}

NEIGHBOURHOOD_INFO: dict[str, OperatorInfo] = {
    "Median Filter": OperatorInfo(
        name="Median Filter (Non-Linear Order Statistic)",
        formula=r"g(x, y) = \operatorname{median}_{(s, t) \in S_{xy}} \{ f(s, t) \}",
        explanation=(
            "Sorts intensities inside a k x k window and selects the middle value. "
            "Ideal for removing salt-and-pepper (impulse) noise without smearing sharp edges."
        ),
    ),
    "Minimum Filter": OperatorInfo(
        name="Minimum Filter (Grayscale Erosion)",
        formula=r"g(x, y) = \min_{(s, t) \in S_{xy}} \{ f(s, t) \}",
        explanation=(
            "Selects the darkest pixel in each k x k neighbourhood. Removes isolated bright "
            "speckles ('salt' noise), shrinks bright objects, and widens dark regions."
        ),
    ),
    "Maximum Filter": OperatorInfo(
        name="Maximum Filter (Grayscale Dilation)",
        formula=r"g(x, y) = \max_{(s, t) \in S_{xy}} \{ f(s, t) \}",
        explanation=(
            "Selects the brightest pixel in each k x k neighbourhood. Removes isolated dark "
            "speckles ('pepper' noise), expands bright objects, and fills small dark gaps."
        ),
    ),
    "Bilateral Filter": OperatorInfo(
        name="Bilateral Edge-Preserving Filter",
        formula=r"g(p) = \frac{1}{W_p} \sum_{q \in S_p} G_{\sigma_s}(\|p-q\|)\,G_{\sigma_r}(|f(p)-f(q)|)\,f(q)",
        explanation=(
            "Weights neighbours by both spatial closeness (sigma_space) and intensity "
            "similarity (sigma_color). Smooths flat regions cleanly while stopping blur "
            "across sharp object boundaries."
        ),
    ),
    "Sobel Edge Detection": OperatorInfo(
        name="Sobel Edge Detection",
        formula=r"G_x = S_x * f,\quad G_y = S_y * f,\quad G = \sqrt{G_x^2 + G_y^2}",
        explanation=(
            "Uses directional 3 x 3 (or larger) Sobel derivative masks to measure horizontal "
            "and vertical intensity gradients. Highlights object edges while mildly smoothing "
            "perpendicular to the gradient."
        ),
    ),
}


@st.cache_data(show_spinner=False)
def _decode_uploaded_cached(file_bytes: bytes) -> np.ndarray:
    """Cache decoded RGB image array from uploaded file bytes."""
    return load_image_from_bytes(file_bytes)


@st.cache_data(show_spinner=False)
def _sample_image_cached() -> np.ndarray:
    """Cache deterministic sample image generation."""
    return create_sample_image()


@st.cache_data(show_spinner=False)
def _load_dataset_cached() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cache Fashion-MNIST dataset arrays from disk."""
    return load_fashion_mnist()


@st.cache_resource(show_spinner=False)
def _load_model_cached() -> dict:
    """Cache the trained scikit-learn classifier bundle."""
    return load_trained_bundle()


@st.cache_data(show_spinner=False)
def _load_metrics_cached() -> dict:
    """Cache model evaluation metrics JSON."""
    return load_metrics()


def _render_operator_details(info: OperatorInfo) -> None:
    """Display the selected operator's name, mathematical formula, and explanation."""
    with st.container(border=True):
        st.subheader(info.name)
        st.latex(info.formula)
        st.caption(info.explanation)


def _render_results(
    original: np.ndarray,
    processed: np.ndarray,
    info: OperatorInfo,
    download_format: str,
) -> None:
    """Render side-by-side images, intensity summary, download button, and histograms."""
    orig_h, orig_w = original.shape[:2]
    proc_h, proc_w = processed.shape[:2]

    col_orig, col_proc = st.columns(2, border=True)
    with col_orig:
        st.markdown("**Original image**")
        st.image(
            original,
            caption=f"Original ({orig_w} x {orig_h} px)",
            alt="Original input image resized while preserving aspect ratio",
            width="stretch",
        )
    with col_proc:
        st.markdown(f"**Processed — {info.name}**")
        st.image(
            processed,
            caption=f"{info.name} ({proc_w} x {proc_h} px)",
            alt=f"Processed image output produced by {info.name}",
            width="stretch",
        )

    orig_gray = to_grayscale(original)
    proc_gray = to_grayscale(processed)

    stat_cols = st.columns([1, 1, 1, 1.2], vertical_alignment="bottom")
    stat_cols[0].metric(
        "Mean intensity",
        f"{proc_gray.mean():.1f}",
        delta=f"{proc_gray.mean() - orig_gray.mean():+.1f}",
        border=True,
    )
    stat_cols[1].metric(
        "Std deviation",
        f"{proc_gray.std():.1f}",
        delta=f"{proc_gray.std() - orig_gray.std():+.1f}",
        border=True,
    )
    stat_cols[2].metric(
        "Dynamic range",
        f"{int(proc_gray.min())} - {int(proc_gray.max())}",
        delta=f"Orig: {int(orig_gray.min())} - {int(orig_gray.max())}",
        delta_color="off",
        border=True,
    )

    ext = "jpg" if download_format == "JPEG" else "png"
    mime = "image/jpeg" if download_format == "JPEG" else "image/png"
    safe_slug = info.name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    file_bytes = encode_image_bytes(processed, fmt=download_format)

    with stat_cols[3]:
        st.download_button(
            label=f"Download {download_format}",
            data=file_bytes,
            file_name=f"{safe_slug}.{ext}",
            mime=mime,
            type="primary",
            icon=":material/download:",
            width="stretch",
            key=f"download_{safe_slug}_{download_format}",
        )

    with st.container(border=True):
        st.subheader("Grayscale intensity histograms")
        fig = create_histogram_figure(original, processed)
        try:
            st.pyplot(
                fig,
                alt=(
                    f"Side-by-side grayscale intensity histograms comparing the original "
                    f"image and {info.name} output across pixel intensities 0 to 255"
                ),
                width="stretch",
            )
        finally:
            plt.close(fig)


def _render_dataset_and_model_tab(
    working_image: np.ndarray,
    true_label: str | None,
) -> None:
    """Render dataset gallery, trained model metrics, confusion matrix, and live prediction."""
    try:
        _, _, x_test, y_test = _load_dataset_cached()
        bundle = _load_model_cached()
        metrics = _load_metrics_cached()
    except FileNotFoundError as exc:
        st.warning(
            f"{exc} Run `python train_model.py` in the project directory to train the model.",
            title="Trained model not found",
        )
        return

    with st.container(border=True):
        st.subheader("Trained classical model on Fashion-MNIST dataset")
        st.caption(
            "Model trained from scratch with scikit-learn (StandardScaler + RBF SVM) on "
            "248 spatial-domain features extracted using our Point, Linear, and Neighbourhood "
            "operators—no deep learning or pretrained weights."
        )
        m_cols = st.columns(4)
        m_cols[0].metric("Dataset", "Fashion-MNIST", delta="10 classes", delta_color="off", border=True)
        m_cols[1].metric("Samples", f"{metrics['train_samples']:,} train", delta=f"{metrics['test_samples']:,} test", delta_color="off", border=True)
        m_cols[2].metric("Test accuracy", f"{metrics['test_accuracy'] * 100:.2f}%", border=True)
        m_cols[3].metric("Macro F1-score", f"{metrics['macro_f1'] * 100:.2f}%", delta=f"{metrics['feature_dim']} features", delta_color="off", border=True)

    with st.expander("Explore Fashion-MNIST dataset classes (10 classes)", expanded=False):
        with st.grid(5, border=True):
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                sample_idx = int(np.where(y_test == cls_idx)[0][0])
                tile_rgb = dataset_image_to_rgb(x_test[sample_idx], display_size=140)
                st.image(
                    tile_rgb,
                    caption=f"{cls_idx}: {cls_name}",
                    alt=f"Sample Fashion-MNIST test image for class {cls_name}",
                    width="stretch",
                )

    eval_col1, eval_col2 = st.columns([1.05, 1.15], border=True)
    with eval_col1:
        st.subheader("Operator feature pipeline")
        feat_df = pd.DataFrame(metrics["feature_groups"])
        feat_df.columns = ["Feature group", "Operators used", "Dimensions"]
        st.dataframe(
            feat_df,
            hide_index=True,
            width="stretch",
            alt="Feature extraction breakdown across Point, Linear, and Neighbourhood operators",
        )

        st.subheader("Per-class evaluation metrics")
        per_class_df = pd.DataFrame(metrics["per_class_metrics"])
        st.dataframe(
            per_class_df,
            hide_index=True,
            width="stretch",
            alt="Per-class precision, recall, and F1-score on the 5,000-image test set",
        )

    with eval_col2:
        st.subheader("Confusion matrix (5,000 test images)")
        cm_fig = create_confusion_matrix_figure(metrics["confusion_matrix"], metrics["class_names"])
        try:
            st.pyplot(
                cm_fig,
                alt="10-by-10 confusion matrix showing strong diagonal accuracy on Fashion-MNIST test images",
                width="stretch",
            )
        finally:
            plt.close(cm_fig)

    with st.container(border=True):
        st.subheader("Live model prediction & filter sensitivity")
        st.caption(
            "Test how the trained model classifies the active image before and after applying "
            "a classical image processing operator."
        )
        filter_choice = st.segmented_control(
            "Apply preprocessing filter before prediction",
            options=[
                "None (Original)",
                "Brightness (+40)",
                "Gamma (0.6)",
                "Gaussian (5x5)",
                "Median (5x5)",
                "Sharpen",
            ],
            default="None (Original)",
            key="model_sensitivity_filter",
        )
        if filter_choice is None:
            filter_choice = "None (Original)"

        if filter_choice == "Brightness (+40)":
            filtered_for_pred = adjust_brightness(working_image, beta=40)
        elif filter_choice == "Gamma (0.6)":
            filtered_for_pred = gamma_correction(working_image, gamma=0.6)
        elif filter_choice == "Gaussian (5x5)":
            filtered_for_pred = gaussian_filter(working_image, kernel_size=5, sigma=1.2)
        elif filter_choice == "Median (5x5)":
            filtered_for_pred = median_filter(working_image, kernel_size=5)
        elif filter_choice == "Sharpen":
            filtered_for_pred = sharpen_image(working_image, strength=1.0)
        else:
            filtered_for_pred = working_image

        raw_pred, raw_ranked = predict_image(working_image, bundle)
        filt_pred, filt_ranked = predict_image(filtered_for_pred, bundle)

        p_col1, p_col2, p_col3 = st.columns([1, 1, 1.4], border=True)
        with p_col1:
            st.image(
                working_image,
                caption=f"Original ({'True: ' + true_label if true_label else 'Active input'})",
                alt="Original active image passed to the trained classifier",
                width="stretch",
            )
            st.metric("Original prediction", raw_pred, delta=f"{raw_ranked[0][1] * 100:.1f}% confidence", delta_color="off")
        with p_col2:
            st.image(
                filtered_for_pred,
                caption=f"Filter: {filter_choice}",
                alt=f"Active image after applying {filter_choice} before classification",
                width="stretch",
            )
            st.metric("Filtered prediction", filt_pred, delta=f"{filt_ranked[0][1] * 100:.1f}% confidence", delta_color="off")
        with p_col3:
            st.markdown("**Top-5 class probabilities (filtered input)**")
            prob_df = pd.DataFrame(
                [
                    {"Class": cls, "Confidence (%)": round(prob * 100.0, 2)}
                    for cls, prob in filt_ranked[:5]
                ]
            )
            st.dataframe(
                prob_df,
                hide_index=True,
                width="stretch",
                alt="Top five Fashion-MNIST class confidence scores for the filtered input image",
            )


def main() -> None:
    st.set_page_config(
        page_title="Image Processing Laboratory",
        page_icon=":material/image_search:",
        layout="wide",
    )

    st.title("Image Processing Laboratory")
    st.caption(
        "Interactive spatial-domain laboratory using Point Operators, Linear Filtering, "
        "Neighbourhood Operators, and a Fashion-MNIST classical ML classifier."
    )

    _, _, x_test, y_test = _load_dataset_cached()

    with st.sidebar:
        st.header("Image input")
        uploaded_file = st.file_uploader(
            "Upload JPG, JPEG, or PNG image",
            type=["jpg", "jpeg", "png"],
            key="image_uploader",
            help="Upload a photo to process, or choose a Fashion-MNIST dataset image below.",
        )

        fallback_source = st.segmented_control(
            "Fallback image source",
            options=["Fashion-MNIST dataset", "Synthetic sample"],
            default="Fashion-MNIST dataset",
            key="fallback_source_choice",
        )
        if fallback_source is None:
            fallback_source = "Fashion-MNIST dataset"

        dataset_true_label: str | None = None
        selected_dataset_img: np.ndarray | None = None
        if uploaded_file is None and fallback_source == "Fashion-MNIST dataset":
            selected_class = st.selectbox(
                "Dataset class",
                options=["All classes"] + CLASS_NAMES,
                index=0,
                key="dataset_class_select",
            )
            if selected_class == "All classes":
                candidate_indices = np.arange(len(y_test))
            else:
                cls_id = CLASS_NAMES.index(selected_class)
                candidate_indices = np.where(y_test == cls_id)[0]

            pos = st.slider(
                "Test image index",
                min_value=0,
                max_value=len(candidate_indices) - 1,
                value=0,
                step=1,
                key="dataset_index_slider",
            )
            ds_idx = int(candidate_indices[pos])
            dataset_true_label = CLASS_NAMES[int(y_test[ds_idx])]
            selected_dataset_img = dataset_image_to_rgb(x_test[ds_idx], display_size=280)

        st.divider()
        st.header("Aspect-ratio resize")
        max_dim = st.slider(
            "Max width / height (px)",
            min_value=256,
            max_value=1200,
            value=720,
            step=32,
            key="max_dimension_slider",
            help="Resizes large images to fit within this square bound while preserving aspect ratio.",
        )

        st.divider()
        st.header("Export options")
        download_format = st.segmented_control(
            "Download file format",
            options=["PNG", "JPEG"],
            default="PNG",
            key="download_format",
        )
        if download_format is None:
            download_format = "PNG"

    raw_image: np.ndarray | None = None
    source_label = ""
    if uploaded_file is not None:
        try:
            raw_image = _decode_uploaded_cached(uploaded_file.getvalue())
            source_label = f"Uploaded file: {uploaded_file.name}"
        except Exception as exc:
            st.error(
                f"Could not read the uploaded image ({exc}). Please upload a valid JPG, JPEG, or PNG file.",
                title="Invalid image file",
            )
            return
    elif fallback_source == "Fashion-MNIST dataset" and selected_dataset_img is not None:
        raw_image = selected_dataset_img
        source_label = f"Fashion-MNIST test image (Label: {dataset_true_label})"
    else:
        raw_image = _sample_image_cached()
        source_label = "Built-in synthetic sample scene"

    working_image = resize_preserve_aspect_ratio(
        raw_image,
        max_width=max_dim,
        max_height=max_dim,
        allow_upscale=False,
    )

    orig_h, orig_w = raw_image.shape[:2]
    work_h, work_w = working_image.shape[:2]
    with st.sidebar:
        st.caption(
            f"{source_label}  \n"
            f"Original: {orig_w} x {orig_h} px | Working: {work_w} x {work_h} px"
        )
        st.divider()
        st.caption("Classical OpenCV + NumPy + scikit-learn (No deep learning or pretrained models).")

    tab_point, tab_linear, tab_neighbourhood, tab_model = st.tabs(
        [
            ":material/tune: Point Operators",
            ":material/blur_on: Linear Filtering",
            ":material/grid_on: Neighbourhood Operators",
            ":material/model_training: Dataset & Trained Model",
        ],
        on_change="rerun",
        key="category_tabs",
    )

    with tab_point:
        if tab_point.open:
            point_options = list(POINT_INFO.keys())
            selected_point = st.segmented_control(
                "Select a point operator",
                options=point_options,
                default="Brightness",
                key="point_operator_choice",
            )
            if selected_point is None:
                selected_point = "Brightness"

            with st.container(border=True):
                if selected_point == "Brightness":
                    beta = st.slider(
                        "Brightness offset (beta)",
                        min_value=-150,
                        max_value=150,
                        value=35,
                        step=5,
                        key="point_brightness_beta",
                    )
                    processed_point = adjust_brightness(working_image, beta=beta)
                elif selected_point == "Contrast":
                    alpha = st.slider(
                        "Contrast gain (alpha)",
                        min_value=0.1,
                        max_value=3.0,
                        value=1.5,
                        step=0.1,
                        key="point_contrast_alpha",
                    )
                    processed_point = adjust_contrast(working_image, alpha=alpha)
                elif selected_point == "Image Negative":
                    st.caption("No parameters required — directly maps each pixel to 255 - f(x, y).")
                    processed_point = image_negative(working_image)
                elif selected_point == "Gamma Correction":
                    gamma = st.slider(
                        "Gamma exponent",
                        min_value=0.1,
                        max_value=3.5,
                        value=0.6,
                        step=0.05,
                        key="point_gamma_value",
                    )
                    processed_point = gamma_correction(working_image, gamma=gamma)
                else:
                    thresh_col1, thresh_col2 = st.columns(2, vertical_alignment="bottom")
                    with thresh_col1:
                        thresh_mode = st.segmented_control(
                            "Thresholding mode",
                            options=["Binary", "Inverse Binary", "Otsu"],
                            default="Binary",
                            key="point_threshold_mode",
                        )
                        if thresh_mode is None:
                            thresh_mode = "Binary"
                    mode_map = {
                        "Binary": "binary",
                        "Inverse Binary": "binary_inv",
                        "Otsu": "otsu",
                    }
                    with thresh_col2:
                        thresh_val = st.slider(
                            "Threshold value (T)",
                            min_value=0,
                            max_value=255,
                            value=127,
                            step=1,
                            disabled=(thresh_mode == "Otsu"),
                            key="point_threshold_value",
                        )
                    processed_point = thresholding(
                        working_image,
                        threshold_value=thresh_val,
                        mode=mode_map[thresh_mode],
                    )

            info = POINT_INFO[selected_point]
            _render_operator_details(info)
            _render_results(working_image, processed_point, info, download_format)

    with tab_linear:
        if tab_linear.open:
            linear_options = list(LINEAR_INFO.keys())
            selected_linear = st.segmented_control(
                "Select a linear filter",
                options=linear_options,
                default="Average Filter",
                key="linear_operator_choice",
            )
            if selected_linear is None:
                selected_linear = "Average Filter"

            with st.container(border=True):
                if selected_linear == "Average Filter":
                    avg_k = st.select_slider(
                        "Kernel size (k x k)",
                        options=[3, 5, 7, 9, 11, 15, 21],
                        value=5,
                        key="linear_avg_ksize",
                    )
                    processed_linear = average_filter(working_image, kernel_size=avg_k)
                elif selected_linear == "Gaussian Filter":
                    g_col1, g_col2 = st.columns(2)
                    with g_col1:
                        gauss_k = st.select_slider(
                            "Kernel size (k x k)",
                            options=[3, 5, 7, 9, 11, 15, 21],
                            value=5,
                            key="linear_gauss_ksize",
                        )
                    with g_col2:
                        gauss_sigma = st.slider(
                            "Gaussian sigma",
                            min_value=0.2,
                            max_value=6.0,
                            value=1.5,
                            step=0.1,
                            key="linear_gauss_sigma",
                        )
                    processed_linear = gaussian_filter(
                        working_image, kernel_size=gauss_k, sigma=gauss_sigma
                    )
                elif selected_linear == "Image Sharpening":
                    sharp_strength = st.slider(
                        "Sharpening strength (alpha)",
                        min_value=0.2,
                        max_value=3.0,
                        value=1.0,
                        step=0.1,
                        key="linear_sharpen_strength",
                    )
                    processed_linear = sharpen_image(
                        working_image, strength=sharp_strength
                    )
                else:
                    lap_k = st.select_slider(
                        "Laplacian aperture size",
                        options=[1, 3, 5, 7],
                        value=3,
                        key="linear_laplacian_ksize",
                    )
                    processed_linear = laplacian_filter(
                        working_image, kernel_size=lap_k
                    )

            info = LINEAR_INFO[selected_linear]
            _render_operator_details(info)
            _render_results(working_image, processed_linear, info, download_format)

    with tab_neighbourhood:
        if tab_neighbourhood.open:
            neigh_options = list(NEIGHBOURHOOD_INFO.keys())
            selected_neigh = st.segmented_control(
                "Select a neighbourhood operator",
                options=neigh_options,
                default="Median Filter",
                key="neighbourhood_operator_choice",
            )
            if selected_neigh is None:
                selected_neigh = "Median Filter"

            with st.container(border=True):
                if selected_neigh == "Median Filter":
                    med_k = st.select_slider(
                        "Kernel size (k x k)",
                        options=[3, 5, 7, 9, 11, 15],
                        value=5,
                        key="neigh_median_ksize",
                    )
                    processed_neigh = median_filter(working_image, kernel_size=med_k)
                elif selected_neigh == "Minimum Filter":
                    min_k = st.select_slider(
                        "Neighbourhood size (k x k)",
                        options=[3, 5, 7, 9, 11],
                        value=3,
                        key="neigh_min_ksize",
                    )
                    processed_neigh = minimum_filter(working_image, kernel_size=min_k)
                elif selected_neigh == "Maximum Filter":
                    max_k = st.select_slider(
                        "Neighbourhood size (k x k)",
                        options=[3, 5, 7, 9, 11],
                        value=3,
                        key="neigh_max_ksize",
                    )
                    processed_neigh = maximum_filter(working_image, kernel_size=max_k)
                elif selected_neigh == "Bilateral Filter":
                    b_col1, b_col2, b_col3 = st.columns(3)
                    with b_col1:
                        bil_d = st.select_slider(
                            "Neighbourhood diameter (d)",
                            options=[3, 5, 7, 9, 11, 15],
                            value=9,
                            key="neigh_bilateral_d",
                        )
                    with b_col2:
                        bil_sc = st.slider(
                            "Sigma color",
                            min_value=10,
                            max_value=200,
                            value=75,
                            step=5,
                            key="neigh_bilateral_sc",
                        )
                    with b_col3:
                        bil_ss = st.slider(
                            "Sigma space",
                            min_value=10,
                            max_value=200,
                            value=75,
                            step=5,
                            key="neigh_bilateral_ss",
                        )
                    processed_neigh = bilateral_filter(
                        working_image,
                        d=bil_d,
                        sigma_color=float(bil_sc),
                        sigma_space=float(bil_ss),
                    )
                else:
                    s_col1, s_col2 = st.columns(2, vertical_alignment="bottom")
                    with s_col1:
                        sobel_dir = st.segmented_control(
                            "Gradient direction",
                            options=["Combined", "Horizontal (Gx)", "Vertical (Gy)"],
                            default="Combined",
                            key="neigh_sobel_direction",
                        )
                        if sobel_dir is None:
                            sobel_dir = "Combined"
                    dir_map = {
                        "Combined": "combined",
                        "Horizontal (Gx)": "x",
                        "Vertical (Gy)": "y",
                    }
                    with s_col2:
                        sobel_k = st.select_slider(
                            "Sobel kernel size",
                            options=[1, 3, 5, 7],
                            value=3,
                            key="neigh_sobel_ksize",
                        )
                    processed_neigh = sobel_edge_detection(
                        working_image,
                        kernel_size=sobel_k,
                        direction=dir_map[sobel_dir],
                    )

            info = NEIGHBOURHOOD_INFO[selected_neigh]
            _render_operator_details(info)
            _render_results(working_image, processed_neigh, info, download_format)

    with tab_model:
        if tab_model.open:
            _render_dataset_and_model_tab(working_image, dataset_true_label)


if __name__ == "__main__":
    main()
