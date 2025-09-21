# Smart Photo Assistant

An AI-powered tool to analyze and provide insights on your photos. This local-first application runs on your CPU and helps you understand technical quality, content, and potential improvements for your images.

## Features
- **Technical Analysis**: Get metrics on exposure, sharpness, noise, and composition with intelligent defect detection.
- **Content Tagging**: Zero-shot object detection using CLIP for identifying common subjects in photos.
- **AI-Generated Insights**: Image captioning and descriptive summaries via BLIP and Flan-T5.
- **Actionable Advice**: Receive photography tips from a built-in knowledge base to fix detected issues.
- **Q&A System**: Ask questions about your photos and get AI-powered responses.
- **Privacy First**: All processing is done on your local machine. No data is sent to the cloud.

## Quick Start

### Local Installation (Recommended)
Ensure you have Python 3.11 installed.

```bash
# Clone the repository
git clone https://github.com/your-username/smart-photo-assistant.git
cd smart-photo-assistant

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```
Open your browser to `http://127.0.0.1:7860`.

### Using Docker
```bash
# Build the Docker image
docker build -t smart-photo-assistant .

# Run the container
docker run -p 7860:7860 smart-photo-assistant
```
Open your browser to `http://localhost:7860`.

## Models Used
This application uses lightweight, CPU-friendly models to ensure it runs smoothly on most modern laptops.

| Model Type      | Checkpoint                             | Size (approx.) | Purpose                  |
|-----------------|----------------------------------------|----------------|--------------------------|
| Vision (CLIP)   | `openai/clip-vit-base-patch32`         | 350 MB         | Image Embeddings, Tagging|
| Vision (BLIP)   | `Salesforce/blip-image-captioning-base`| 990 MB         | Image Captioning         |
| Language (LLM)  | `google/flan-t5-base`                  | 990 MB         | Q&A, Text Refinement     |

**Note**: The first time you run the app, it will download these models, which may take several minutes and require an internet connection. Subsequent runs will be faster and can work offline.

## How Heuristics Work
The technical analysis is based on the following heuristics with configurable thresholds (`smart_photo/config.py`).

| Heuristic   | Metric                  | Default Threshold | Defect Triggered When...                               |
|-------------|-------------------------|-------------------|--------------------------------------------------------|
| **Exposure**| Mean Luminance          | `0.35` - `0.65`   | Value is outside this range with clipped pixels > 5%.  |
| **Sharpness** | Variance of Laplacian | `< 120.0`         | Image is likely blurry when variance is below threshold.|
| **Contrast**| Histogram Spread        | `< 0.4`           | The dynamic range of the image is low (narrow histogram).|

## Knowledge Base
The application includes a built-in knowledge base of photography best practices in markdown format. It uses a RAG (Retrieval-Augmented Generation) system to retrieve relevant tips based on detected issues in photos. The knowledge base covers topics like:
- Exposure settings
- Lighting techniques
- Composition guidelines
- Product photography tips

## Privacy
Your images and data are processed entirely on your device and are never uploaded to any external server.

## License
This project is licensed under the MIT License.
