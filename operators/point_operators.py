"""
Point Operators Module.

Point operators transform each pixel independently based solely on its own
intensity value: g(x, y) = T[f(x, y)].
"""

import cv2
import numpy as np


def _validate_uint8_image(image: np.ndarray) -> np.ndarray:
    """Validate and ensure the input image is a non-empty uint8 NumPy array."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.dtype != np.uint8:
        return np.clip(image, 0, 255).astype(np.uint8)
    return image


def adjust_brightness(image: np.ndarray, beta: float = 0.0) -> np.ndarray:
    """
    Adjust image brightness by adding a constant intensity offset (beta).

    Formula:
        g(x, y) = clip(f(x, y) + beta, 0, 255)

    Args:
        image: Input RGB or grayscale image (uint8).
        beta: Brightness offset in [-150, 150]. Positive brightens, negative darkens.

    Returns:
        Brightness-adjusted uint8 image.
    """
    img = _validate_uint8_image(image)
    shifted = img.astype(np.float32) + float(beta)
    return np.clip(shifted, 0, 255).astype(np.uint8)


def adjust_contrast(image: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    Adjust image contrast by scaling pixel deviations around mid-gray (128).

    Formula:
        g(x, y) = clip(alpha * (f(x, y) - 128) + 128, 0, 255)

    Args:
        image: Input RGB or grayscale image (uint8).
        alpha: Contrast gain factor (>= 0.0).
            alpha = 1.0 leaves the image unchanged,
            alpha < 1.0 compresses dynamic range (lower contrast),
            alpha > 1.0 expands dynamic range (higher contrast).

    Returns:
        Contrast-adjusted uint8 image.
    """
    if alpha < 0:
        raise ValueError("Contrast factor alpha must be non-negative.")
    img = _validate_uint8_image(image)
    scaled = float(alpha) * (img.astype(np.float32) - 128.0) + 128.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def image_negative(image: np.ndarray) -> np.ndarray:
    """
    Compute the photographic negative of an 8-bit image.

    Formula:
        g(x, y) = (L - 1) - f(x, y) = 255 - f(x, y)

    Args:
        image: Input RGB or grayscale image (uint8).

    Returns:
        Inverted uint8 image.
    """
    img = _validate_uint8_image(image)
    return 255 - img


def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Apply power-law (gamma) intensity transformation using a lookup table.

    Formula:
        g(x, y) = 255 * (f(x, y) / 255) ** gamma

    Args:
        image: Input RGB or grayscale image (uint8).
        gamma: Positive exponent (> 0).
            gamma < 1.0 brightens dark/shadow regions,
            gamma > 1.0 darkens midtones and enhances highlights.

    Returns:
        Gamma-corrected uint8 image.
    """
    if gamma <= 0:
        raise ValueError("Gamma must be strictly greater than 0.")
    img = _validate_uint8_image(image)
    # Build a 256-entry lookup table once for fast O(N) pixel remapping.
    normalized = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.power(normalized, float(gamma)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def thresholding(
    image: np.ndarray,
    threshold_value: int = 127,
    mode: str = "binary",
) -> np.ndarray:
    """
    Segment an image into foreground and background based on intensity threshold T.

    Formula (Binary):
        g(x, y) = 255 if gray(x, y) > T else 0

    Args:
        image: Input RGB or grayscale image (uint8).
        threshold_value: Threshold level T in [0, 255] (ignored in 'otsu' mode).
        mode: One of 'binary', 'binary_inv', or 'otsu'.

    Returns:
        2D binary grayscale image (uint8) with pixel values 0 and 255.
    """
    img = _validate_uint8_image(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

    t_val = int(np.clip(threshold_value, 0, 255))
    mode_key = mode.lower().strip()

    if mode_key == "binary":
        _, binary = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
    elif mode_key == "binary_inv":
        _, binary = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY_INV)
    elif mode_key == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError("Threshold mode must be 'binary', 'binary_inv', or 'otsu'.")

    return binary
