"""
LLM pipeline for text refinement and Question-Answering.
Uses Flan-T5 for instruction-following tasks.
"""
from typing import Dict, List, Any
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

from ..config import LLM_MODEL

# --- Model Cache ---
_model = None
_tokenizer = None

def _get_model_and_tokenizer(use_gpu: bool = False):
    """Lazy-loads the model and tokenizer."""
    global _model, _tokenizer
    if _model is None or _tokenizer is None:
        print(f"Loading LLM: {LLM_MODEL}...")
        _tokenizer = T5Tokenizer.from_pretrained(LLM_MODEL, token=False)
        _model = T5ForConditionalGeneration.from_pretrained(LLM_MODEL, token=False)
        if use_gpu and torch.cuda.is_available():
            _model.to("cuda")
        print("LLM loaded.")
    return _model, _tokenizer

def describe(context: Dict[str, Any], use_gpu: bool = False) -> str:
    """
    Refines a raw caption into a presentable 2-3 sentence description.

    Args:
        context: A dictionary containing 'caption', 'tags', and 'metrics'.
        use_gpu: Whether to use GPU for inference.

    Returns:
        A refined, friendly description of the image.
    """
    model, tokenizer = _get_model_and_tokenizer(use_gpu)
    
    # Convert tags dict to a simpler string for the prompt
    tags_list = [f"{tag} ({score:.2f})" for tag, score in context.get('tags', {}).items()]
    tags_str = ", ".join(tags_list)

    prompt = f"""
Summarize the following photo analysis in a helpful, 2-sentence description for a user.

- Caption: "{context.get('caption', 'N/A')}"
- Tags: {tags_str if tags_str else 'N/A'}
- Detected Issues: {context.get('metrics', {}).get('defects', 'None')}

Summary:
"""
    inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
    if use_gpu and torch.cuda.is_available():
        inputs = inputs.to("cuda")
        
    outputs = model.generate(
        inputs.input_ids, 
        max_length=150, 
        num_beams=4, 
        early_stopping=True,
        repetition_penalty=2.5
    )
    description = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return description.strip()

def answer(image_facts: Dict[str, Any], question: str, retrieved_tips: List[Dict], use_gpu: bool = False) -> str:
    """
    Answers a user's question about the image using provided facts and RAG tips.

    Args:
        image_facts: A dictionary of facts (caption, tags, metrics).
        question: The user's question.
        retrieved_tips: A list of dictionaries, each a tip from the knowledge base.
        use_gpu: Whether to use GPU for inference.

    Returns:
        A concise answer to the question.
    """
    if not question:
        return ""
        
    model, tokenizer = _get_model_and_tokenizer(use_gpu)
    
    tips_str = "\n".join([f"- {tip['snippet']} (Source: {tip['title']} {tip['section']})" for tip in retrieved_tips])
    
    prompt = f"""
First, explain the main "Detected Issues" and suggest how to fix them, using the provided tips.
Then, answer the user's question.
Use bullet points for steps.

Facts about the image:
- Caption: "{image_facts.get('caption', 'N/A')}"
- Detected Issues: {image_facts.get('metrics', {}).get('defects', 'None')}

Relevant Tips:
{tips_str if tips_str else "No specific tips available."}

Question: {question}

Answer:
"""
    inputs = tokenizer(prompt, return_tensors="pt", max_length=2048, truncation=True)
    if use_gpu and torch.cuda.is_available():
        inputs = inputs.to("cuda")

    outputs = model.generate(
        inputs.input_ids, 
        max_length=200, 
        num_beams=4, 
        early_stopping=True,
        repetition_penalty=2.5
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return response.strip()
