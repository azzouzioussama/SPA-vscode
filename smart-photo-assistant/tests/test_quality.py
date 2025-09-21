import pytest
from PIL import Image
import numpy as np

from smart_photo.pipelines.quality import analyze

def create_test_image(width, height, color):
    """Creates a solid color PIL image."""
    return Image.fromarray(np.full((height, width, 3), color, dtype=np.uint8), 'RGB')

def test_underexposed_defect():
    """Test that a dark image triggers the 'Underexposed' defect."""
    dark_image = create_test_image(100, 100, (10, 10, 10))
    analysis = analyze(dark_image)
    assert "Underexposed" in analysis["defects"]
    assert "Overexposed" not in analysis["defects"]

def test_overexposed_defect():
    """Test that a bright image triggers the 'Overexposed' defect."""
    bright_image = create_test_image(100, 100, (250, 250, 250))
    analysis = analyze(bright_image)
    assert "Overexposed" in analysis["defects"]
    assert "Underexposed" not in analysis["defects"]

def test_blurry_defect():
    """Test that a uniform (and thus blurry) image triggers the 'Blurry' defect."""
    # A solid color image has zero variance, so it should be flagged as blurry.
    blurry_image = create_test_image(100, 100, (128, 128, 128))
    analysis = analyze(blurry_image)
    assert "Blurry" in analysis["defects"]

def test_low_contrast_defect():
    """Test that an image with a narrow histogram triggers 'Low Contrast'."""
    # Create an image with only mid-gray values
    img_array = np.random.randint(100, 150, size=(100, 100, 3), dtype=np.uint8)
    low_contrast_image = Image.fromarray(img_array, 'RGB')
    analysis = analyze(low_contrast_image)
    assert "Low Contrast" in analysis["defects"]
