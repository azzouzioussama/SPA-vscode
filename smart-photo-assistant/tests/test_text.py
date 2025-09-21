import pytest
from smart_photo.utils.text import create_markdown_report

def test_create_markdown_report():
    """Test that the markdown report generator includes key sections."""
    context = {
        "caption": "a test photo",
        "tags": {"test": 0.9},
        "metrics": {
            "defects": ["Blurry"],
            "exposure": {"mean_luminance": 0.5},
            "sharpness": {"laplacian_variance": 50.0}
        },
        "question": "is it good?"
    }
    description = "This is a test description."
    qa_answer = "It could be sharper."
    rag_tips = [{"title": "sharpness.md", "section": "§1", "snippet": "Use a tripod..."}]

    report = create_markdown_report(context, description, qa_answer, rag_tips)

    assert "# Smart Photo Analysis Report" in report
    assert "## 💡 AI-Generated Summary" in report
    assert description in report
    assert "## ❓ Question & Answer" in report
    assert qa_answer in report
    assert "## 📊 Technical Analysis" in report
    assert "Detected Issues:** Blurry" in report
    assert "## 📚 Related Tips" in report
    assert "sharpness.md" in report
    assert "Detected Tags" in report
    assert "test (0.90)" in report
