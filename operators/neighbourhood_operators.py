"""
Neighbourhood Operators Module.

Neighbourhood operators compute each output pixel from pixels inside a local
spatial region S_xy using non-linear order statistics, intensity-aware
weighting, or directional gradient masks.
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


def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply a non-linear median filter over a k x k neighbourhood.

    Replaces each pixel with the median intensity in its local window, making it
    highly effective against salt-and-pepper (impulse) noise while preserving edges.

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd kernel dimension >= 3.

    Returns:
        Median-filtered uint8 image.
    """
    img, k = _validate_image_and_kernel(image, kernel_size)
    return cv2.medianBlur(img, k)


def minimum_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Apply a minimum (morphological erosion) filter over a k x k neighbourhood.

    Formula:
        g(x, y) = min_{(s, t) in S_xy} f(s, t)

    Removes isolated bright spots ('salt' noise) and shrinks bright regions.

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd kernel dimension >= 3.

    Returns:
        Minimum-filtered uint8 image.
    """
    img, k = _validate_image_and_kernel(image, kernel_size)
    structuring_element = np.ones((k, k), dtype=np.uint8)
    return cv2.erode(img, structuring_element)


def maximum_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Apply a maximum (morphological dilation) filter over a k x k neighbourhood.

    Formula:
        g(x, y) = max_{(s, t) in S_xy} f(s, t)

    Removes isolated dark spots ('pepper' noise) and expands bright regions.

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd kernel dimension >= 3.

    Returns:
        Maximum-filtered uint8 image.
    """
    img, k = _validate_image_and_kernel(image, kernel_size)
    structuring_element = np.ones((k, k), dtype=np.uint8)
    return cv2.dilate(img, structuring_element)


def bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Apply an edge-preserving bilateral smoothing filter.

    Combines spatial Gaussian weights with range (intensity-difference) Gaussian
    weights so flat regions blur while sharp edges remain crisp.

    Args:
        image: Input RGB or grayscale image (uint8).
        d: Diameter of each pixel neighbourhood (> 0).
        sigma_color: Filter sigma in the color/intensity space (> 0).
        sigma_space: Filter sigma in the coordinate space (> 0).

    Returns:
        Bilateral-filtered uint8 image.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if int(d) < 1:
        raise ValueError("Neighbourhood diameter d must be >= 1.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("sigma_color and sigma_space must be strictly greater than 0.")
    img = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def sobel_edge_detection(
    image: np.ndarray,
    kernel_size: int = 3,
    direction: str = "combined",
) -> np.ndarray:
    """
    Compute first-order spatial gradients using Sobel operators.

    Formula:
        G_x = S_x * f,   G_y = S_y * f,   G = sqrt(G_x^2 + G_y^2)

    Args:
        image: Input RGB or grayscale image (uint8).
        kernel_size: Odd Sobel aperture size in {1, 3, 5, 7}.
        direction: 'combined' (gradient magnitude), 'x' (vertical edges),
            or 'y' (horizontal edges).

    Returns:
        2D uint8 gradient edge map.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    k = int(kernel_size)
    if k not in (1, 3, 5, 7):
        raise ValueError("Sobel kernel_size must be one of 1, 3, 5, or 7.")

    img = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)

    dir_key = direction.lower().strip()
    if dir_key == "x":
        mag = np.abs(gx)
    elif dir_key == "y":
        mag = np.abs(gy)
    elif dir_key == "combined":
        mag = np.hypot(gx, gy)
    else:
        raise ValueError("Direction must be 'combined', 'x', or 'y'.")

    if k > 3 and mag.max() > 0:
        mag = (mag / mag.max()) * 255.0
    return np.clip(mag, 0, 255).astype(np.uint8)
