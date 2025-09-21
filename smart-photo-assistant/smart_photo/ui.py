"""
Defines the Gradio UI for the Smart Photo Assistant.
"""
import gradio as gr
from typing import Callable

from .config import (
    UNDEREXPOSED_THRESHOLD, OVEREXPOSED_THRESHOLD, CLIPPING_THRESHOLD,
    BLURRY_THRESHOLD, LOW_CONTRAST_THRESHOLD, DEFAULT_CANDIDATE_LABELS
)

def create_ui(analyze_fn: Callable) -> gr.Blocks:
    """
    Creates the main Gradio interface.

    Args:
        analyze_fn: The function to call when the "Analyze" button is clicked.
    
    Returns:
        A Gradio Blocks interface.
    """
    with gr.Blocks(theme=gr.themes.Soft(), title="Smart Photo Assistant") as demo:
        gr.Markdown("# 📸 Smart Photo Assistant")
        gr.Markdown("Upload an image to get a technical analysis, AI-powered insights, and actionable advice.")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload Your Photo")
                question_input = gr.Textbox(label="Ask a question about your photo (optional)")
                
                with gr.Accordion("Advanced Settings", open=False):
                    # Threshold sliders
                    underexposed_slider = gr.Slider(0, 1, value=UNDEREXPOSED_THRESHOLD, label="Underexposed Threshold")
                    overexposed_slider = gr.Slider(0, 1, value=OVEREXPOSED_THRESHOLD, label="Overexposed Threshold")
                    blur_slider = gr.Slider(0, 500, value=BLURRY_THRESHOLD, label="Blurry Threshold (Laplacian Var)")
                    # TODO: Add more sliders for other configs
                
                analyze_button = gr.Button("Analyze", variant="primary")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("💡 Insights"):
                        insight_output = gr.Markdown(label="AI-Generated Description")
                    with gr.TabItem("📊 Technical Analysis"):
                        tech_output = gr.JSON(label="Quality Metrics & Defects")
                    with gr.TabItem("📚 Advice (RAG)"):
                        rag_output = gr.JSON(label="Retrieved Photography Tips")
                    with gr.TabItem("📄 Raw JSON"):
                        json_output = gr.JSON(label="Full Analysis Output")

        with gr.Row():
            # Hidden components for storing report data
            markdown_report = gr.Textbox(label="Markdown Report", visible=False)
            json_report = gr.Textbox(label="JSON Report", visible=False)

            copy_button = gr.Button("📋 Copy Report (Markdown)")
            download_button = gr.DownloadButton("💾 Download JSON", visible=True)
            
        copy_feedback = gr.Markdown(value="") # For feedback on copy

        # --- Event Handlers ---
        analyze_button.click(
            fn=analyze_fn,
            inputs=[image_input, question_input, underexposed_slider, overexposed_slider, blur_slider],
            outputs=[insight_output, tech_output, rag_output, json_output, markdown_report, json_report]
        )

        # Connect the download button to the hidden JSON data
        def get_json_file(json_string):
            if not json_string:
                return None
            # Gradio's DownloadButton needs a file path. We create a temporary one.
            # This is a simplified approach.
            with open("analysis_report.json", "w") as f:
                f.write(json_string)
            return "analysis_report.json"

        download_button.click(
            fn=lambda x: gr.DownloadButton(value=get_json_file(x), visible=True),
            inputs=[json_report],
            outputs=[download_button]
        )
        
        # The copy button uses a simple JS trick to copy content from a hidden textbox
        copy_button.click(fn=None, inputs=[markdown_report], outputs=[copy_feedback], js="""
        (txt) => {
            const textarea = document.createElement('textarea');
            textarea.value = txt;
            document.body.appendChild(textarea);
            textarea.select();
            document.execCommand('copy');
            document.body.removeChild(textarea);
            return "Report copied to clipboard!";
        }
        """)

    return demo
