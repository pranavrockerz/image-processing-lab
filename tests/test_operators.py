"""
Automated test suite for all image processing operators, utilities, and Streamlit UI.
"""

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.dataset import CLASS_NAMES, load_fashion_mnist
from ml.features import extract_operator_features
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
    compute_grayscale_histogram,
    create_confusion_matrix_figure,
    create_histogram_figure,
    create_sample_image,
    dataset_image_to_rgb,
    encode_image_bytes,
    load_image_from_bytes,
    resize_preserve_aspect_ratio,
)


@pytest.fixture
def sample_rgb() -> np.ndarray:
    """Create a 120x160 RGB image with known gradient and step edge."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :80] = 60
    img[:, 80:] = 200
    img[40:80, 50:110] = [100, 150, 220]
    return img


# --- Point Operators ---


def test_brightness_adjustment_clips_safely():
    arr = np.array([[[0, 128, 250]]], dtype=np.uint8)
    bright = adjust_brightness(arr, beta=20)
    dark = adjust_brightness(arr, beta=-30)
    assert np.array_equal(bright, np.array([[[20, 148, 255]]], dtype=np.uint8))
    assert np.array_equal(dark, np.array([[[0, 98, 220]]], dtype=np.uint8))


def test_contrast_adjustment_around_midgray():
    arr = np.array([[[28, 128, 228]]], dtype=np.uint8)
    identity = adjust_contrast(arr, alpha=1.0)
    assert np.array_equal(identity, arr)

    flat = adjust_contrast(arr, alpha=0.0)
    assert np.array_equal(flat, np.array([[[128, 128, 128]]], dtype=np.uint8))

    boosted = adjust_contrast(arr, alpha=2.0)
    assert np.array_equal(boosted, np.array([[[0, 128, 255]]], dtype=np.uint8))


def test_image_negative():
    arr = np.array([[[0, 100, 255]]], dtype=np.uint8)
    neg = image_negative(arr)
    assert np.array_equal(neg, np.array([[[255, 155, 0]]], dtype=np.uint8))


def test_gamma_correction():
    arr = np.array([[0, 64, 128, 255]], dtype=np.uint8)
    identity = gamma_correction(arr, gamma=1.0)
    assert np.array_equal(identity, arr)

    brightened = gamma_correction(arr, gamma=0.5)
    darkened = gamma_correction(arr, gamma=2.0)
    assert brightened[0, 1] > arr[0, 1]
    assert darkened[0, 2] < arr[0, 2]

    with pytest.raises(ValueError):
        gamma_correction(arr, gamma=0.0)


def test_thresholding_modes(sample_rgb):
    bin_out = thresholding(sample_rgb, threshold_value=127, mode="binary")
    inv_out = thresholding(sample_rgb, threshold_value=127, mode="binary_inv")
    otsu_out = thresholding(sample_rgb, mode="otsu")

    assert bin_out.ndim == 2
    assert set(np.unique(bin_out)).issubset({0, 255})
    assert np.array_equal(bin_out, 255 - inv_out)
    assert set(np.unique(otsu_out)).issubset({0, 255})


# --- Linear Filtering ---


def test_average_and_gaussian_filter_smooth_noise():
    rng = np.random.default_rng(0)
    noisy = np.full((64, 64, 3), 128, dtype=np.uint8)
    noisy = np.clip(noisy.astype(np.int16) + rng.integers(-30, 31, size=noisy.shape), 0, 255).astype(
        np.uint8
    )

    avg = average_filter(noisy, kernel_size=5)
    gauss = gaussian_filter(noisy, kernel_size=5, sigma=1.5)

    assert avg.shape == noisy.shape and avg.dtype == np.uint8
    assert gauss.shape == noisy.shape and gauss.dtype == np.uint8
    assert avg.std() < noisy.std()
    assert gauss.std() < noisy.std()

    with pytest.raises(ValueError):
        average_filter(noisy, kernel_size=4)


def test_sharpen_and_laplacian_filters(sample_rgb):
    sharp = sharpen_image(sample_rgb, strength=1.0)
    lap = laplacian_filter(sample_rgb, kernel_size=3)

    assert sharp.shape == sample_rgb.shape and sharp.dtype == np.uint8
    assert lap.ndim == 2 and lap.shape == sample_rgb.shape[:2]
    assert lap[:, 80].max() > 0  # Detects the vertical step edge at x=80


# --- Neighbourhood Operators ---


def test_median_filter_removes_salt_and_pepper():
    clean = np.full((50, 50, 3), 120, dtype=np.uint8)
    corrupted = clean.copy()
    corrupted[10, 10] = 255
    corrupted[25, 25] = 0

    restored = median_filter(corrupted, kernel_size=3)
    assert np.array_equal(restored, clean)


def test_min_and_max_filters():
    img = np.full((15, 15), 100, dtype=np.uint8)
    img[7, 7] = 240  # isolated bright pixel
    img[3, 3] = 10   # isolated dark pixel

    eroded = minimum_filter(img, kernel_size=3)
    dilated = maximum_filter(img, kernel_size=3)

    assert eroded[7, 7] == 100  # bright impulse removed
    assert dilated[3, 3] == 100  # dark impulse removed


def test_bilateral_filter_preserves_step_edge(sample_rgb):
    filtered = bilateral_filter(sample_rgb, d=9, sigma_color=40.0, sigma_space=40.0)
    assert filtered.shape == sample_rgb.shape
    # Step edge between column 78 and 82 should remain crisp
    assert int(filtered[10, 82, 0]) - int(filtered[10, 78, 0]) > 100


def test_sobel_edge_detection_directions(sample_rgb):
    gx = sobel_edge_detection(sample_rgb, kernel_size=3, direction="x")
    gy = sobel_edge_detection(sample_rgb, kernel_size=3, direction="y")
    comb = sobel_edge_detection(sample_rgb, kernel_size=3, direction="combined")

    assert gx.ndim == 2 and gy.ndim == 2 and comb.ndim == 2
    # Vertical edge at x=80 should be strong in Gx at row 10, zero in Gy at row 10
    assert gx[10, 80] > 100
    assert gy[10, 80] == 0
    assert comb[10, 80] > 100


# --- Utilities ---


def test_resize_preserves_aspect_ratio():
    wide = np.zeros((1000, 2000, 3), dtype=np.uint8)
    resized = resize_preserve_aspect_ratio(wide, max_width=500, max_height=500)
    assert resized.shape == (250, 500, 3)

    small = np.zeros((100, 200, 3), dtype=np.uint8)
    unchanged = resize_preserve_aspect_ratio(small, max_width=500, max_height=500)
    assert unchanged.shape == (100, 200, 3)


def test_image_io_histogram_and_encoding():
    sample = create_sample_image(320, 240)
    png_bytes = encode_image_bytes(sample, fmt="PNG")
    jpg_bytes = encode_image_bytes(sample, fmt="JPEG")

    decoded_png = load_image_from_bytes(png_bytes)
    decoded_jpg = load_image_from_bytes(jpg_bytes)
    assert decoded_png.shape == (240, 320, 3)
    assert decoded_jpg.shape == (240, 320, 3)

    hist = compute_grayscale_histogram(sample)
    assert hist.shape == (256,)
    assert int(hist.sum()) == 320 * 240

    fig = create_histogram_figure(sample, image_negative(sample))
    assert len(fig.axes) == 2


# --- Streamlit AppTest ---


def test_streamlit_app_renders_and_switches_operators():
    app_path = str(ROOT_DIR / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception
    assert len(at.title) == 1

    # Switch through Point Operators
    for op in ["Contrast", "Image Negative", "Gamma Correction", "Thresholding"]:
        at.segmented_control(key="point_operator_choice").set_value(op).run()
        assert not at.exception


def test_streamlit_app_uploaded_image_flow(sample_rgb):
    app_path = str(ROOT_DIR / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception

    buf = BytesIO()
    Image.fromarray(sample_rgb).save(buf, format="PNG")
    at.sidebar.file_uploader[0].upload("test_upload.png", buf.getvalue()).run()
    assert not at.exception


# --- Dataset, Feature Extractor & Trained Model ---


def test_dataset_feature_extraction_and_trained_model():
    x_train, y_train, x_test, y_test = load_fashion_mnist()
    assert x_train.shape == (20000, 28, 28)
    assert x_test.shape == (5000, 28, 28)
    assert len(CLASS_NAMES) == 10

    rgb_sample = dataset_image_to_rgb(x_test[0], display_size=280)
    assert rgb_sample.shape == (280, 280, 3)

    feat_2d = extract_operator_features(x_test[0])
    feat_rgb = extract_operator_features(rgb_sample)
    assert feat_2d.shape == (248,)
    assert feat_rgb.shape == (248,)
    assert np.isfinite(feat_2d).all()

    bundle = load_trained_bundle()
    metrics = load_metrics()
    assert metrics["test_accuracy"] >= 0.85

    pred_label, ranked = predict_image(rgb_sample, bundle)
    assert pred_label in CLASS_NAMES
    assert len(ranked) == 10
    assert abs(sum(p for _, p in ranked) - 1.0) < 1e-4

    cm_fig = create_confusion_matrix_figure(metrics["confusion_matrix"], CLASS_NAMES)
    assert len(cm_fig.axes) == 2

