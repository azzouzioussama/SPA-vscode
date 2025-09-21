"""
Text formatting utilities, including the markdown report generator.
"""
from typing import Dict, Any, List

def create_markdown_report(
    context: Dict[str, Any],
    description: str,
    qa_answer: str,
    rag_tips: List[Dict]
) -> str:
    """
    Generates a comprehensive markdown report from the analysis results.

    Args:
        context: The dictionary of analysis results (caption, tags, metrics).
        description: The AI-generated description.
        qa_answer: The answer to the user's question, if any.
        rag_tips: A list of retrieved tips from the knowledge base.

    Returns:
        A string containing the formatted markdown report.
    """
    report = []
    
    report.append("# Smart Photo Analysis Report")
    report.append("\n## 💡 AI-Generated Summary")
    report.append(description)

    if qa_answer:
        report.append("\n## ❓ Question & Answer")
        report.append(f"**Q:** {context.get('question', 'N/A')}")
        report.append(f"**A:** {qa_answer}")

    report.append("\n## 📊 Technical Analysis")
    
    # Defects
    defects = context.get("metrics", {}).get("defects", [])
    if defects:
        report.append(f"**Detected Issues:** {', '.join(defects)}")
    else:
        report.append("**Detected Issues:** None")

    # Metrics
    metrics = context.get("metrics", {})
    report.append("\n### Key Metrics:")
    if "exposure" in metrics:
        report.append(f"- **Exposure (Mean Luminance):** {metrics['exposure']['mean_luminance']}")
    if "sharpness" in metrics:
        report.append(f"- **Sharpness (Laplacian Variance):** {metrics['sharpness']['laplacian_variance']}")

    # Tags
    tags = context.get("tags", {})
    if tags:
        report.append("\n### Detected Tags:")
        # The context['tags'] is a dict, so we use .items()
        tag_list = [f"- {tag} ({score:.2f})" for tag, score in tags.items()]
        report.append("\n".join(tag_list))

    # RAG Tips
    if rag_tips:
        report.append("\n## 📚 Related Tips")
        for tip in rag_tips:
            report.append(f"- **{tip['title']} ({tip['section']})**: {tip['snippet']}")

    return "\n".join(report)
