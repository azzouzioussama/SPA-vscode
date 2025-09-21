import gradio as gr
import argparse
from PIL import Image
import json

from smart_photo.ui import create_ui
from smart_photo.pipelines.vision import tag_with_clip, caption_blip
from smart_photo.pipelines.quality import analyze as analyze_quality
from smart_photo.pipelines.llm import describe, answer
from smart_photo.pipelines.rag import build_index, search_index
from smart_photo.utils.text import create_markdown_report
from smart_photo.config import (
    DEFAULT_CANDIDATE_LABELS,
    RAG_KNOWLEDGE_BASE_DIR,
)

# --- Model Loading & Caching (simplified for startup) ---
# In a real app, this would be managed by a more robust cache utility
MODELS = {
    "rag_index": None,
    "rag_meta": None,
}

def load_models():
    """Load all models and build indexes on startup."""
    print("Loading models and building RAG index...")
    MODELS["rag_index"], MODELS["rag_meta"] = build_index(RAG_KNOWLEDGE_BASE_DIR)
    # Pre-load other models if necessary (Hugging Face does lazy loading)
    print("Models loaded.")

# --- Main Analysis Function ---
def analyze_image(image: Image.Image, question: str, *quality_thresholds):
    """
    The core pipeline that runs when the user clicks "Analyze".
    """
    if image is None:
        return (None, "Please upload an image first.", None, None, None, None)

    # 1. Technical Analysis
    quality_metrics = analyze_quality(image, *quality_thresholds)

    # 2. Vision Analysis
    tags = tag_with_clip(image, DEFAULT_CANDIDATE_LABELS)
    caption = caption_blip(image)

    # 3. Natural Language Insight
    context = {
        "caption": caption,
        "tags": dict(tags),
        "metrics": quality_metrics,
        "question": question if question else ""
    }
    description = describe(context)

    # 4. RAG & Q&A
    rag_tips = []
    final_answer = ""
    # Retrieve tips based on detected defects
    if quality_metrics.get("defects"):
        defect_query = "How to fix: " + ", ".join(quality_metrics["defects"])
        rag_tips = search_index(MODELS["rag_index"], MODELS["rag_meta"], defect_query, k=2)

    # Always generate an answer. If no question, use a default one.
    user_question = question if question else "explain"
    context["question"] = user_question # Update context for the report
    image_facts = context
    final_answer = answer(image_facts, user_question, rag_tips)
    
    # 5. Prepare outputs
    report_md = create_markdown_report(context, description, final_answer, rag_tips)
    report_json = json.dumps(context, indent=2, default=str)

    # Gradio outputs must be in the correct order
    # "Insights", "Technical", "Advice (RAG)", "Raw JSON"
    return (
        description,
        quality_metrics,
        rag_tips,
        report_json,
        report_md, # For the copyable report
        report_json, # For the downloadable file
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Photo Assistant")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to run the Gradio app on.")
    parser.add_argument("--port", type=int, default=None, help="Port to run the Gradio app on. Defaults to 7860.")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU for inference if available.")
    args = parser.parse_args()

    # TODO: Pass use_gpu flag to model loaders
    load_models()

    demo = create_ui(analyze_image)
    
    # Use a default port if none is provided, but allow Gradio to find an open one if it's busy
    port_to_use = args.port if args.port is not None else 7860
    print(f"Starting Gradio app on http://{args.host}:{port_to_use} (or next available port)")
    demo.launch(server_name=args.host, server_port=args.port)
