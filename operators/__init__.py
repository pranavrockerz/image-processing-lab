"""
Image Processing Operators Package.

Provides classical spatial-domain image processing algorithms grouped into:
- Point Operators
- Linear Filtering
- Neighbourhood Operators
"""

from .point_operators import (
    adjust_brightness,
    adjust_contrast,
    gamma_correction,
    image_negative,
    thresholding,
)
from .linear_filtering import (
    average_filter,
    gaussian_filter,
    laplacian_filter,
    sharpen_image,
)
from .neighbourhood_operators import (
    bilateral_filter,
    maximum_filter,
    median_filter,
    minimum_filter,
    sobel_edge_detection,
)

__all__ = [
    "adjust_brightness",
    "adjust_contrast",
    "image_negative",
    "gamma_correction",
    "thresholding",
    "average_filter",
    "gaussian_filter",
    "sharpen_image",
    "laplacian_filter",
    "median_filter",
    "minimum_filter",
    "maximum_filter",
    "bilateral_filter",
    "sobel_edge_detection",
]
