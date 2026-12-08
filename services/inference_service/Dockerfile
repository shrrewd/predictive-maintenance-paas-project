# Dockerfile for Inference Service (CPU-only PyTorch for x86_64 and ARM64/aarch64)
FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and pre-install pure-Python torch dependencies from PyPI,
# then install the CPU-only torch wheel (~180 MB, no ~5 GB CUDA libs).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir filelock typing-extensions sympy networkx jinja2 fsspec \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/cache && chmod 777 /app/cache

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
