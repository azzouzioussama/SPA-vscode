"""
Caching utilities for models and other expensive resources.

This is a placeholder for a more robust caching mechanism, e.g., using
joblib or a custom on-disk cache manager to handle model loading and warmup.
Hugging Face's `transformers` library already handles caching of downloaded
model files, so this would be for caching loaded model objects in memory
or providing a more sophisticated pre-loading strategy.
"""

# Global cache dictionary (simple in-memory cache)
_GLOBAL_CACHE = {}

def get_from_cache(key):
    """Gets an item from the global cache."""
    return _GLOBAL_CACHE.get(key)

def set_in_cache(key, value):
    """Sets an item in the global cache."""
    _GLOBAL_CACHE[key] = value
    print(f"Cached object with key: {key}")

def warmup_models():
    """
    A function to be called on application startup to pre-load all models
    and avoid a long delay on the first user request.
    """
    print("Warming up models...")
    # Example:
    # from ..pipelines import vision, llm, rag
    # vision._get_clip_model_and_processor()
    # vision._get_blip_model_and_processor()
    # llm._get_model_and_tokenizer()
    # rag._get_model_and_processor()
    print("Model warmup complete.")
