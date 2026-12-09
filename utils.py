"""
Image Utility Functions.

Handles image loading (JPG/JPEG/PNG), aspect-ratio-preserving resizing,
grayscale conversion, Matplotlib intensity histogram plotting, and image encoding
for downloads.
"""

from io import BytesIO
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Decode uploaded image bytes (JPG, JPEG, PNG) into an RGB uint8 NumPy array.

    Applies EXIF orientation transpose so smartphone photos display upright.
    """
    with Image.open(BytesIO(file_bytes)) as pil_img:
        oriented = ImageOps.exif_transpose(pil_img)
        rgb = oriented.convert("RGB")
        return np.array(rgb, dtype=np.uint8)


def resize_preserve_aspect_ratio(
    image: np.ndarray,
    max_width: int = 800,
    max_height: int = 800,
    allow_upscale: bool = False,
) -> np.ndarray:
    """
    Resize an image to fit within (max_width, max_height) while preserving aspect ratio.

    Args:
        image: Input RGB or grayscale NumPy array.
        max_width: Maximum allowed width in pixels.
        max_height: Maximum allowed height in pixels.
        allow_upscale: If False, images smaller than bounds are kept at original size.

    Returns:
        Resized NumPy array with preserved aspect ratio.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image must be non-empty.")

    height, width = image.shape[:2]
    scale = min(max_width / float(width), max_height / float(height))
    if not allow_upscale:
        scale = min(scale, 1.0)

    if abs(scale - 1.0) < 1e-6:
        return image.copy()

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to 2D uint8 grayscale (or return as-is if already 2D)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def compute_grayscale_histogram(image: np.ndarray) -> np.ndarray:
    """Compute the 256-bin grayscale intensity histogram using OpenCV."""
    gray = to_grayscale(image)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    return hist.flatten()


def create_histogram_figure(original: np.ndarray, processed: np.ndarray) -> plt.Figure:
    """
    Create a dark-themed Matplotlib figure showing grayscale intensity histograms
    for both original and processed images side by side.
    """
    orig_hist = compute_grayscale_histogram(original)
    proc_hist = compute_grayscale_histogram(processed)
    bins = np.arange(256)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), dpi=120, facecolor="#0F172A")
    fig.subplots_adjust(wspace=0.25, bottom=0.18, top=0.84, left=0.08, right=0.98)

    configs = [
        (axes[0], orig_hist, "Original Grayscale Histogram", "#60A5FA"),
        (axes[1], proc_hist, "Processed Grayscale Histogram", "#34D399"),
    ]

    for ax, hist, title, color in configs:
        ax.set_facecolor("#1E293B")
        ax.fill_between(bins, hist, color=color, alpha=0.28)
        ax.plot(bins, hist, color=color, linewidth=1.3)
        ax.set_title(title, color="#F1F5F9", fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("Pixel Intensity (0 - 255)", color="#94A3B8", fontsize=8.5)
        ax.set_ylabel("Pixel Count", color="#94A3B8", fontsize=8.5)
        ax.set_xlim(0, 255)
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.grid(True, linestyle="--", linewidth=0.5, color="#334155", alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    return fig


def create_confusion_matrix_figure(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
) -> plt.Figure:
    """
    Create a dark-themed Matplotlib confusion matrix heatmap for model evaluation.
    """
    matrix = np.asarray(cm, dtype=np.int32)
    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=120, facecolor="#0F172A")
    ax.set_facecolor("#1E293B")

    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#94A3B8", labelsize=8)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha="right", color="#E2E8F0", fontsize=8)
    ax.set_yticklabels(class_names, color="#E2E8F0", fontsize=8)
    ax.set_title("Test Set Confusion Matrix", color="#F1F5F9", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", color="#94A3B8", fontsize=9)
    ax.set_ylabel("True Label", color="#94A3B8", fontsize=9)

    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            txt_color = "#0F172A" if val > thresh else "#F1F5F9"
            ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=7.5)

    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    return fig


def dataset_image_to_rgb(image_2d: np.ndarray, display_size: int = 280) -> np.ndarray:
    """
    Convert a 28x28 grayscale dataset image to an upscaled RGB uint8 array
    while preserving its 1:1 aspect ratio for interactive spatial filtering.
    """
    rgb = cv2.cvtColor(image_2d, cv2.COLOR_GRAY2RGB)
    if display_size and display_size != image_2d.shape[0]:
        rgb = cv2.resize(rgb, (display_size, display_size), interpolation=cv2.INTER_CUBIC)
    return rgb


def encode_image_bytes(image: np.ndarray, fmt: str = "PNG") -> bytes:
    """
    Encode an RGB or grayscale uint8 NumPy array to PNG or JPEG bytes for download.
    """
    fmt_upper = fmt.upper().strip()
    if fmt_upper == "JPG":
        fmt_upper = "JPEG"

    pil_img = Image.fromarray(image)
    if fmt_upper == "JPEG" and pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    buffer = BytesIO()
    save_kwargs = {"quality": 95} if fmt_upper == "JPEG" else {}
    pil_img.save(buffer, format=fmt_upper, **save_kwargs)
    return buffer.getvalue()


def create_sample_image(width: int = 640, height: int = 420) -> np.ndarray:
    """
    Generate a deterministic synthetic calibration scene using NumPy and OpenCV.

    Contains smooth gradients, high-contrast edges, circular shapes, fine text,
    and mild impulse speckles so users can test every operator immediately.
    """
    if width < 1 or height < 1:
        raise ValueError("Sample image width and height must be positive integers.")

    base_w, base_h = 640, 420
    x_grad = np.linspace(20, 220, base_w, dtype=np.float32)
    y_grad = np.linspace(25, 190, base_h, dtype=np.float32)[:, None]
    r = np.tile(x_grad, (base_h, 1))
    g = np.tile(y_grad, (1, base_w))
    b = 0.5 * (255.0 - r) + 0.3 * g
    canvas = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)

    # Geometric shapes for edge, gradient, and morphological testing
    cv2.rectangle(canvas, (45, 50), (210, 200), (240, 240, 240), -1)
    cv2.rectangle(canvas, (70, 75), (185, 175), (30, 60, 110), 4)
    cv2.circle(canvas, (350, 150), 75, (255, 140, 40), -1)
    cv2.circle(canvas, (350, 150), 38, (25, 25, 35), -1)

    # Checkerboard patch for sharpening and blur comparison
    start_x, start_y, cell = 460, 50, 18
    for row in range(8):
        for col in range(8):
            color = (245, 245, 245) if (row + col) % 2 == 0 else (20, 20, 25)
            x1 = start_x + col * cell
            y1 = start_y + row * cell
            cv2.rectangle(canvas, (x1, y1), (x1 + cell, y1 + cell), color, -1)

    # Diagonal lines and label
    for offset in range(0, 160, 20):
        cv2.line(canvas, (50 + offset, 245), (130 + offset, 365), (255, 255, 255), 2)
    cv2.putText(
        canvas,
        "IP LAB SAMPLE",
        (255, 340),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (250, 250, 250),
        2,
        cv2.LINE_AA,
    )

    # Add deterministic sparse salt-and-pepper noise to a small patch to demonstrate median/min/max
    rng = np.random.default_rng(42)
    noise_mask = rng.random((120, 160))
    patch = canvas[240:360, 450:610].copy()
    patch[noise_mask < 0.03] = 0
    patch[noise_mask > 0.97] = 255
    canvas[240:360, 450:610] = patch

    if width != base_w or height != base_h:
        interp = cv2.INTER_AREA if (width < base_w or height < base_h) else cv2.INTER_CUBIC
        canvas = cv2.resize(canvas, (width, height), interpolation=interp)

    return canvas
