"""
Linear Filtering Module.

Linear spatial filters compute each output pixel as a weighted linear
combination of pixels within a local k x k kernel window:
    g(x, y) = sum_{s=-a}^{a} sum_{t=-b}^{b} w(s, t) * f(x + s, y + t)
"""

import cv2
import numpy as np


def _validate_image_and_kernel(image: np.ndarray, kernel_size: int) -> tuple[np.ndarray, int]:
    """Validate image array and ensure kernel_size is an odd integer >= 3."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    k = int(kernel_size)
    if k < 3 or k % 2 == 0:
        raise ValueError("Kernel size must be an odd integer >= 3.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image, k


def average_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply a normalized box (mean/average) smoothing filter.

    Each pixel is replaced by the arithmetic mean of its k x k neighbourhood.

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd kernel dimension >= 3 (e.g., 3, 5, 7, 9).

    Returns:
        Smoothed uint8 image.
    """
    img, k = _validate_image_and_kernel(image, kernel_size)
    return cv2.blur(img, (k, k))


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """
    Apply a 2D Gaussian low-pass smoothing filter.

    Kernel weights follow a 2D Gaussian bell curve so closer neighbours carry
    higher weight than distant ones, reducing blurring artifacts relative to box blur.

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd kernel dimension >= 3.
        sigma: Standard deviation of the Gaussian distribution (> 0).

    Returns:
        Gaussian-smoothed uint8 image.
    """
    img, k = _validate_image_and_kernel(image, kernel_size)
    if sigma <= 0:
        raise ValueError("Sigma must be strictly greater than 0.")
    return cv2.GaussianBlur(img, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def sharpen_image(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Sharpen image edges and fine details using a 2D convolution sharpening kernel.

    Uses the 4-neighbour Laplacian sharpening mask parameterized by strength (alpha):
        K = [[ 0,       -alpha,     0    ],
             [-alpha, 1 + 4*alpha, -alpha],
             [ 0,       -alpha,     0    ]]

    Args:
        image: Input RGB or grayscale image (uint8).
        strength: Sharpening intensity >= 0.0 (1.0 gives the classic 5-center kernel).

    Returns:
        Sharpened uint8 image.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if strength < 0:
        raise ValueError("Sharpening strength must be non-negative.")
    img = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)

    a = float(strength)
    kernel = np.array(
        [
            [0.0, -a, 0.0],
            [-a, 1.0 + 4.0 * a, -a],
            [0.0, -a, 0.0],
        ],
        dtype=np.float32,
    )
    filtered = cv2.filter2D(img, cv2.CV_32F, kernel)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def laplacian_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Detect edges using the isotropic second-order spatial derivative (Laplacian).

    Formula:
        nabla^2 f = d^2f/dx^2 + d^2f/dy^2

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Aperture size used to compute second derivatives (odd: 1, 3, 5, 7).

    Returns:
        2D uint8 edge magnitude map.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    k = int(kernel_size)
    if k not in (1, 3, 5, 7):
        raise ValueError("Laplacian kernel_size must be one of 1, 3, 5, or 7.")

    img = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
    abs_lap = np.abs(laplacian)
    # Normalize larger apertures to [0, 255] when derivative scale exceeds 255.
    if k > 3 and abs_lap.max() > 0:
        abs_lap = (abs_lap / abs_lap.max()) * 255.0
    return np.clip(abs_lap, 0, 255).astype(np.uint8)
