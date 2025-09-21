"""
Image quality analysis pipeline.
Calculates heuristics for exposure, sharpness, noise, and composition.
"""
from typing import Dict, Any, Tuple, List
from PIL import Image
import numpy as np
import cv2

from ..utils.images import pil_to_cv2
from ..config import (
    UNDEREXPOSED_THRESHOLD, OVEREXPOSED_THRESHOLD, CLIPPING_THRESHOLD,
    BLURRY_THRESHOLD, LOW_CONTRAST_THRESHOLD
)

def _estimate_exposure(l_channel: np.ndarray) -> Tuple[Dict[str, float], List[str]]:
    """Analyzes the luminance channel for exposure issues."""
    hist = cv2.calcHist([l_channel], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    
    mean_luminance = (np.arange(256) * hist).sum() / 255.0
    
    low_clip = hist[0]
    high_clip = hist[-1]
    
    metrics = {
        "mean_luminance": round(mean_luminance, 3),
        "low_clip_percent": round(low_clip * 100, 2),
        "high_clip_percent": round(high_clip * 100, 2),
    }
    
    defects = []
    if mean_luminance < UNDEREXPOSED_THRESHOLD and low_clip > CLIPPING_THRESHOLD:
        defects.append("Underexposed")
    if mean_luminance > OVEREXPOSED_THRESHOLD and high_clip > CLIPPING_THRESHOLD:
        defects.append("Overexposed")
        
    # Check for low contrast
    cumulative_hist = np.cumsum(hist)
    low_percentile_val = np.searchsorted(cumulative_hist, 0.01)
    high_percentile_val = np.searchsorted(cumulative_hist, 0.99)
    dynamic_range = (high_percentile_val - low_percentile_val) / 255.0
    if dynamic_range < LOW_CONTRAST_THRESHOLD:
        defects.append("Low Contrast")

    return metrics, defects

def _estimate_sharpness(gray_image: np.ndarray) -> Dict[str, float]:
    """Estimates image sharpness using the variance of the Laplacian."""
    laplacian_var = cv2.Laplacian(gray_image, cv2.CV_64F).var()
    return {"laplacian_variance": round(laplacian_var, 2)}

def analyze(pil_image: Image.Image, *args) -> Dict[str, Any]:
    """
    Returns quality metrics and defect flags for a given PIL image.

    Args:
        pil_image: The input image.
        *args: Placeholder for future threshold adjustments from UI.

    Returns:
        A dictionary with keys: exposure, sharpness, defects.
    """
    # Convert to OpenCV format
    cv_image = pil_to_cv2(pil_image)
    gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    # Use LAB color space for luminance-independent analysis
    lab_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
    l_channel, _, _ = cv2.split(lab_image)

    # --- Run Analyses ---
    exposure_metrics, exposure_defects = _estimate_exposure(l_channel)
    sharpness_metrics = _estimate_sharpness(gray_image)
    
    all_defects = list(exposure_defects)
    
    # Check for blur
    if sharpness_metrics["laplacian_variance"] < BLURRY_THRESHOLD:
        all_defects.append("Blurry")

    # --- TODO: Add other analyses like noise and composition ---

    return {
        "exposure": exposure_metrics,
        "sharpness": sharpness_metrics,
        "defects": list(set(all_defects)), # Return unique defects
    }
