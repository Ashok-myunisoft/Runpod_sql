FROM runpod/pytorch:2.0.1-py3.10-cuda11.8.0-runtime

WORKDIR /app

# Install minimal deps
RUN apt-get update && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# HuggingFace cache (IMPORTANT)
ENV HF_HOME=/app/hf_cache
ENV TRANSFORMERS_CACHE=/app/hf_cache

# Copy handler
COPY handler.py .

# Start serverless worker
CMD ["python", "handler.py"]