FROM python:3.11-slim

# Install system dependencies required for opencv and git
RUN apt-get update && apt-get install -y git libgl1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Using --no-cache-dir to reduce image size
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

# Add --host and --port arguments for Gradio
CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
