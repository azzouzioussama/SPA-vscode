"""
Vision pipelines for image tagging (CLIP) and captioning (BLIP).
"""
from typing import List, Tuple
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
import torch

from ..config import CLIP_MODEL, BLIP_CAPTION_MODEL

# --- Model Caches ---
_clip_model = None
_clip_processor = None
_blip_model = None
_blip_processor = None

def _get_clip_model_and_processor(use_gpu: bool = False):
    """Lazy-loads the CLIP model and processor."""
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        print(f"Loading CLIP model: {CLIP_MODEL}...")
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL, token=False)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL, token=False)
        if use_gpu and torch.cuda.is_available():
            _clip_model.to("cuda")
        print("CLIP model loaded.")
    return _clip_model, _clip_processor

def _get_blip_model_and_processor(use_gpu: bool = False):
    """Lazy-loads the BLIP model and processor."""
    global _blip_model, _blip_processor
    if _blip_model is None or _blip_processor is None:
        print(f"Loading BLIP model: {BLIP_CAPTION_MODEL}...")
        _blip_processor = BlipProcessor.from_pretrained(BLIP_CAPTION_MODEL, token=False)
        _blip_model = BlipForConditionalGeneration.from_pretrained(BLIP_CAPTION_MODEL, token=False)
        if use_gpu and torch.cuda.is_available():
            _blip_model.to("cuda")
        print("BLIP model loaded.")
    return _blip_model, _blip_processor

def tag_with_clip(pil_image: Image.Image, candidate_labels: List[str], use_gpu: bool = False) -> List[Tuple[str, float]]:
    """
    Performs zero-shot classification on an image using CLIP.

    Args:
        pil_image: The input image.
        candidate_labels: A list of strings to classify against.
        use_gpu: Whether to use GPU for inference.

    Returns:
        A list of (label, score) tuples, sorted by score.
    """
    model, processor = _get_clip_model_and_processor(use_gpu)
    
    inputs = processor(text=candidate_labels, images=pil_image, return_tensors="pt", padding=True)
    if use_gpu and torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
    
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]
    
    results = sorted(zip(candidate_labels, probs), key=lambda x: x[1], reverse=True)
    return [(label, float(score)) for label, score in results]

def caption_blip(pil_image: Image.Image, use_gpu: bool = False) -> str:
    """
    Generates a caption for an image using BLIP.

    Args:
        pil_image: The input image.
        use_gpu: Whether to use GPU for inference.

    Returns:
        A string containing the generated caption.
    """
    model, processor = _get_blip_model_and_processor(use_gpu)
    
    inputs = processor(images=pil_image, return_tensors="pt")
    if use_gpu and torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(**inputs)
    
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption
