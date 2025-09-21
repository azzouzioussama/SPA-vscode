"""
Image processing utilities and helper functions.
Includes conversions between PIL and OpenCV formats.
"""
from PIL import Image
import numpy as np
import cv2

def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """
    Converts a PIL Image to an OpenCV image (BGR format).

    Args:
        pil_image: The image in PIL format.

    Returns:
        The image as a NumPy array in BGR format.
    """
    # Convert RGB to BGR
    return cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv_image: np.ndarray) -> Image.Image:
    """
    Converts an OpenCV image (BGR format) to a PIL Image.

    Args:
        cv_image: The image as a NumPy array in BGR format.

    Returns:
        The image in PIL format.
    """
    # Convert BGR to RGB
    return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))

def check_image_safety(pil_image: Image.Image) -> bool:
    """
    Placeholder for a function to check if an image is safe (e.g., not corrupt,
    not excessively large).

    Args:
        pil_image: The input image.

    Returns:
        True if the image is considered safe, False otherwise.
    """
    # Example check: ensure image is not too large to prevent DoS
    max_pixels = 4096 * 4096
    if pil_image.width * pil_image.height > max_pixels:
        print(f"Warning: Image is very large ({pil_image.width}x{pil_image.height}).")
        return False # Or just log a warning
    
    return True
