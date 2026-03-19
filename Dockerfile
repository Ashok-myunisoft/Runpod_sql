FROM runpod/pytorch:2.1.0-py3.10-cuda12.1.1-devel

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY handler.py .

# Run handler
CMD ["python", "handler.py"]
