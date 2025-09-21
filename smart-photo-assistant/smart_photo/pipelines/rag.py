"""
RAG pipeline for building and searching a knowledge base of photography tips.
Uses FAISS for indexing and CLIP for text embeddings.
"""
import os
import re
import pickle
from typing import List, Tuple, Dict, Any
import numpy as np
import faiss
from transformers import CLIPProcessor, CLIPModel
import markdown

from ..config import CLIP_MODEL, RAG_FAISS_INDEX_PATH, RAG_METADATA_PATH

# --- Model Cache ---
_model = None
_processor = None

def _get_model_and_processor():
    """Lazy-loads the CLIP model and processor."""
    global _model, _processor
    if (_model is None or _processor is None):
        print(f"Loading RAG text encoder: {CLIP_MODEL}...")
        _model = CLIPModel.from_pretrained(CLIP_MODEL, token=False)
        _processor = CLIPProcessor.from_pretrained(CLIP_MODEL, token=False)
        print("RAG text encoder loaded.")
    return _model, _processor

def _embed_text(text_list: List[str]) -> np.ndarray:
    """Embeds a list of text strings using CLIP."""
    model, processor = _get_model_and_processor()
    inputs = processor(text=text_list, return_tensors="pt", padding=True, truncation=True)
    text_features = model.get_text_features(**inputs)
    return text_features.detach().numpy()

def build_index(markdown_dir: str) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    Builds a FAISS index from markdown files in a directory.

    Each markdown file is parsed for sections (H2 tags). Each section's content
    becomes a document in the index.

    Args:
        markdown_dir: The directory containing markdown files.

    Returns:
        A tuple of (FAISS index, metadata list).
    """
    if os.path.exists(RAG_FAISS_INDEX_PATH) and os.path.exists(RAG_METADATA_PATH):
        print("Loading existing RAG index from disk.")
        index = faiss.read_index(RAG_FAISS_INDEX_PATH)
        with open(RAG_METADATA_PATH, "rb") as f:
            metadata = pickle.load(f)
        return index, metadata

    print("Building new RAG index...")
    chunks = []
    metadata = []
    for filename in os.listdir(markdown_dir):
        if filename.endswith(".md"):
            filepath = os.path.join(markdown_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                
                # Extract H2 sections with proper section markers
                # This regex looks for "## §X:" patterns specifically
                sections = re.findall(r'## (§\d+):?\s*(.*?)(?=\n## |$)', content, re.DOTALL)
                
                if not sections:
                    # If no properly formatted sections found, fall back to splitting by H2
                    # But skip including the part before the first H2 as a separate section
                    raw_sections = re.split(r'\n## ', content)
                    # Skip the first element (the part before any H2)
                    raw_sections = raw_sections[1:]
                    
                    for i, section_content in enumerate(raw_sections, 1):
                        if not section_content.strip():
                            continue
                        
                        lines = section_content.strip().split('\n')
                        title_line = lines[0]
                        body_content = "\n".join(lines[1:]).strip()
                        
                        # Try to extract section number from title
                        match = re.match(r'(§\d+):?\s*(.*)', title_line)
                        if match:
                            section_id = match.group(1)
                            section_title = match.group(2)
                        else:
                            # If no section marker, create one
                            section_id = f"§{i}"
                            section_title = title_line
                        
                        html = markdown.markdown(body_content)
                        plain_text = ''.join(re.findall(r'>(.*?)<', html.replace('\n', ' ')))
                        
                        snippet_text = " ".join(body_content.strip().split()[:40]) + "..."
                        
                        chunks.append(plain_text)
                        metadata.append({
                            "title": filename,
                            "section": section_id.strip(),
                            "snippet": snippet_text
                        })
                else:
                    # If we found properly formatted sections, use them directly
                    for section_id, section_content in sections:
                        if not section_content.strip():
                            continue
                        
                        # Get the content after the section title
                        lines = section_content.strip().split('\n')
                        body_content = "\n".join(lines[1:]).strip() if len(lines) > 1 else section_content.strip()
                        
                        html = markdown.markdown(body_content)
                        plain_text = ''.join(re.findall(r'>(.*?)<', html.replace('\n', ' ')))
                        
                        snippet_text = " ".join(body_content.strip().split()[:40]) + "..."
                        
                        chunks.append(plain_text)
                        metadata.append({
                            "title": filename,
                            "section": section_id.strip(),
                            "snippet": snippet_text
                        })

    if not chunks:
        raise ValueError("No markdown content found to build index.")

    embeddings = _embed_text(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype('float32'))

    # Save index and metadata
    faiss.write_index(index, RAG_FAISS_INDEX_PATH)
    with open(RAG_METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)
    
    print(f"RAG index built and saved with {len(chunks)} documents.")
    return index, metadata

def search_index(index: faiss.Index, metadata: List[Dict], query: str, k: int = 3) -> List[Dict[str, Any]]:
    """
    Searches the FAISS index for a given query.

    Args:
        index: The FAISS index.
        metadata: The list of metadata dictionaries.
        query: The search query string.
        k: The number of top results to return.

    Returns:
        A list of top-k matching documents with their metadata.
    """
    query_embedding = _embed_text([query]).astype('float32')
    distances, indices = index.search(query_embedding, k)
    
    results = []
    for i in indices[0]:
        if i != -1: # faiss returns -1 for no result
            results.append(metadata[i])
            
    return results
