FROM runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 🔥 Set HuggingFace cache location
ENV HF_HOME=/app/hf_cache

# 🔥 Pre-download SQLCoder model (CRITICAL FIX)
RUN python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
AutoTokenizer.from_pretrained('defog/sqlcoder-7b-2'); \
AutoModelForCausalLM.from_pretrained('defog/sqlcoder-7b-2')"

# Copy handler
COPY handler.py .

# Start
CMD ["python", "handler.py"]