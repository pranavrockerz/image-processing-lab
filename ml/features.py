"""
Classical Image-Processing Feature Extractor.

Extracts a compact feature vector from any image by combining all three
categories of operators implemented in this laboratory:
1. Point Operators: Gamma correction, Otsu thresholding, and intensity histogram.
2. Linear Filtering: Gaussian smoothing and Laplacian second-order edge energy.
3. Neighbourhood Operators: Directional Sobel gradients and spatial orientation histograms.
"""

import cv2
import numpy as np

from operators.linear_filtering import gaussian_filter, laplacian_filter
from operators.neighbourhood_operators import sobel_edge_detection
from operators.point_operators import gamma_correction, thresholding

TARGET_SIZE = (28, 28)

FEATURE_GROUPS: list[tuple[str, str, int]] = [
    ("Point: Intensity Grid (7x7) + Stats + 16-bin Hist", "Gamma correction + intensity distribution", 67),
    ("Point: Otsu Foreground Density (4x4 + Global)", "Otsu thresholding segmentation", 17),
    ("Linear: Laplacian Edge Energy (4x4 + Stats)", "Gaussian smoothing + Laplacian operator", 18),
    ("Neighbourhood: Sobel Magnitude (4x4 + Stats)", "Sobel Gx/Gy gradient magnitude", 18),
    ("Neighbourhood: Sobel Orientation Hist (4x4 x 8 bins)", "Directional gradient histogram", 128),
]


def _prepare_grayscale_28x28(image: np.ndarray) -> np.ndarray:
    """Convert any RGB or grayscale image to a 28x28 uint8 grayscale array."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    if gray.shape != TARGET_SIZE:
        interp = cv2.INTER_AREA if (gray.shape[0] > 28 or gray.shape[1] > 28) else cv2.INTER_CUBIC
        gray = cv2.resize(gray, TARGET_SIZE, interpolation=interp)
    return gray


def _block_means(arr: np.ndarray, grid_rows: int, grid_cols: int) -> np.ndarray:
    """Compute mean values over a uniform (grid_rows x grid_cols) spatial partition."""
    h, w = arr.shape
    row_step = h // grid_rows
    col_step = w // grid_cols
    cropped = arr[: row_step * grid_rows, : col_step * grid_cols]
    blocks = cropped.reshape(grid_rows, row_step, grid_cols, col_step)
    return blocks.mean(axis=(1, 3)).ravel().astype(np.float32)


def extract_operator_features(image: np.ndarray) -> np.ndarray:
    """
    Extract a 248-dimensional feature vector using Point, Linear, and
    Neighbourhood image processing operators.
    """
    gray = _prepare_grayscale_28x28(image)

    # 1. Point Operators: Gamma correction + Otsu thresholding + histogram
    gamma_img = gamma_correction(gray, gamma=0.9)
    gamma_norm = gamma_img.astype(np.float32) / 255.0
    grid_7x7 = _block_means(gamma_norm, 7, 7)  # 49 features
    point_stats = np.array([gamma_norm.mean(), gamma_norm.std()], dtype=np.float32)  # 2
    hist = cv2.calcHist([gamma_img], [0], None, [16], [0, 256]).ravel().astype(np.float32)
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist /= hist_sum  # 16 features

    otsu_mask = thresholding(gray, mode="otsu").astype(np.float32) / 255.0
    otsu_grid = _block_means(otsu_mask, 4, 4)  # 16 features
    otsu_ratio = np.array([otsu_mask.mean()], dtype=np.float32)  # 1

    # 2. Linear Filtering: Gaussian smoothing + Laplacian second-order edge energy
    smoothed = gaussian_filter(gamma_img, kernel_size=3, sigma=0.8)
    lap = laplacian_filter(smoothed, kernel_size=3).astype(np.float32) / 255.0
    lap_grid = _block_means(lap, 4, 4)  # 16 features
    lap_stats = np.array([lap.mean(), lap.std()], dtype=np.float32)  # 2

    # 3. Neighbourhood Operators: Sobel magnitude + spatial orientation histograms
    sobel_mag = sobel_edge_detection(smoothed, kernel_size=3, direction="combined").astype(np.float32) / 255.0
    sobel_grid = _block_means(sobel_mag, 4, 4)  # 16 features
    sobel_stats = np.array([sobel_mag.mean(), sobel_mag.std()], dtype=np.float32)  # 2

    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    # Unsigned orientation in [0, 180) degrees split into 8 bins over 4x4 cells (7x7 px each)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    bin_idx = np.clip((angle / 22.5).astype(np.int32), 0, 7)

    hog_cells = np.zeros((4, 4, 8), dtype=np.float32)
    for r_cell in range(4):
        r0, r1 = r_cell * 7, (r_cell + 1) * 7
        for c_cell in range(4):
            c0, c1 = c_cell * 7, (c_cell + 1) * 7
            cell_bins = bin_idx[r0:r1, c0:c1].ravel()
            cell_weights = mag[r0:r1, c0:c1].ravel()
            cell_hist = np.bincount(cell_bins, weights=cell_weights, minlength=8).astype(np.float32)
            norm = float(np.linalg.norm(cell_hist)) + 1e-6
            hog_cells[r_cell, c_cell] = cell_hist / norm

    return np.concatenate(
        [
            grid_7x7,
            point_stats,
            hist,
            otsu_grid,
            otsu_ratio,
            lap_grid,
            lap_stats,
            sobel_grid,
            sobel_stats,
            hog_cells.ravel(),
        ]
    )


def extract_features_batch(images: np.ndarray) -> np.ndarray:
    """Extract operator feature vectors for a batch of images (N, H, W[, C])."""
    return np.vstack([extract_operator_features(img) for img in images])
