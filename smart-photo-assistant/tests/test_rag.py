import pytest
import os
import shutil

from smart_photo.pipelines.rag import build_index, search_index
from smart_photo.config import RAG_KNOWLEDGE_BASE_DIR, RAG_FAISS_INDEX_PATH, RAG_METADATA_PATH

# Create a temporary test knowledge base
TEST_KB_DIR = "tests/temp_kb"
MD_CONTENT = """
# Test Doc

## §1: About Exposure
This section is about underexposed photos.
"""

@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown():
    """Set up a temporary markdown directory for testing."""
    os.makedirs(TEST_KB_DIR, exist_ok=True)
    with open(os.path.join(TEST_KB_DIR, "test.md"), "w") as f:
        f.write(MD_CONTENT)
    
    # Clean up previous test artifacts if they exist
    if os.path.exists(RAG_FAISS_INDEX_PATH):
        os.remove(RAG_FAISS_INDEX_PATH)
    if os.path.exists(RAG_METADATA_PATH):
        os.remove(RAG_METADATA_PATH)

    yield # Run tests

    # Teardown: remove temp directory and generated index files
    shutil.rmtree(TEST_KB_DIR)
    if os.path.exists(RAG_FAISS_INDEX_PATH):
        os.remove(RAG_FAISS_INDEX_PATH)
    if os.path.exists(RAG_METADATA_PATH):
        os.remove(RAG_METADATA_PATH)

def test_build_index():
    """Test that the FAISS index and metadata are created."""
    index, metadata = build_index(TEST_KB_DIR)
    assert index.ntotal == 1
    assert len(metadata) == 1
    assert metadata[0]["title"] == "test.md"
    assert metadata[0]["section"] == "§1"

def test_search_index():
    """Test searching the index for a relevant query."""
    index, metadata = build_index(TEST_KB_DIR)
    results = search_index(index, metadata, "how to fix underexposed photo", k=1)
    assert len(results) == 1
    assert results[0]["title"] == "test.md"
    assert "underexposed" in results[0]["snippet"]
