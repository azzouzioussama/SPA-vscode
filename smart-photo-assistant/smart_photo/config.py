"""
Configuration settings for the Smart Photo Assistant application.
"""
from typing import List
import os

# --- Project Root ---
# This makes file paths robust to where the script is run from.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- Model Checkpoints ---
CLIP_MODEL: str = "openai/clip-vit-base-patch32"
BLIP_CAPTION_MODEL: str = "Salesforce/blip-image-captioning-base"
LLM_MODEL: str = "google/flan-t5-base"

# --- UI & Analysis Defaults ---
DEFAULT_CANDIDATE_LABELS: List[str] = [
    "person", "product", "bottle", "phone", "laptop", "camera", 
    "landscape", "portrait", "food", "indoor", "outdoor", "text", "logo"
]

# --- RAG Knowledge Base ---
RAG_KNOWLEDGE_BASE_DIR: str = os.path.join(PROJECT_ROOT, "data", "best_practices")
RAG_FAISS_INDEX_PATH: str = os.path.join(RAG_KNOWLEDGE_BASE_DIR, "kb.faiss")
RAG_METADATA_PATH: str = os.path.join(RAG_KNOWLEDGE_BASE_DIR, "kb_meta.pkl")

# --- Quality Heuristic Thresholds ---
# These can be adjusted in the "Advanced" UI section.

# Exposure
UNDEREXPOSED_THRESHOLD: float = 0.35
OVEREXPOSED_THRESHOLD: float = 0.65
CLIPPING_THRESHOLD: float = 0.05  # 5% of pixels are pure black or white

# Sharpness
BLURRY_THRESHOLD: float = 120.0  # Variance of Laplacian

# Contrast
LOW_CONTRAST_THRESHOLD: float = 0.4 # Histogram range as a fraction of total

# Noise (placeholder, as it's percentile-based)
NOISE_PERCENTILE_THRESHOLD: float = 95.0
