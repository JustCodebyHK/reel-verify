# Render builds this image with the repository root as the Docker context.
# The current Render service is CPU-based; local CUDA development is unchanged.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HF_HOME=/app/models/huggingface \
    MODELS_ROOT=/app/models \
    MODELS_READY_MARKER=/app/models/.models-ready \
    AI_IMAGE_DETECTOR_PATH=/app/models/ai_image_detector \
    AI_IMAGE_DETECTOR_MODEL_ID=Ateeqq/ai-vs-human-image-detector \
    WHISPER_MODEL=base \
    WHISPER_DOWNLOAD_ROOT=/app/models/whisper \
    QWEN_GGUF_REPO_ID=unsloth/Qwen3.5-2B-GGUF \
    QWEN_GGUF_FILENAME=Qwen3.5-2B-IQ4_XS.gguf \
    QWEN_GGUF_PATH=/app/models/qwen/Qwen3.5-2B-IQ4_XS.gguf \
    QWEN_CONTEXT_SIZE=4096 \
    MAX_CONCURRENT_VERIFICATIONS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The build context is the repository root, so backend files retain their prefix.
COPY backend/requirements-cloud.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir setuptools==75.8.0 wheel && \
    pip install --no-cache-dir \
        torch==2.6.0 \
        torchvision==0.21.0 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        llama-cpp-python==0.3.38 \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu && \
    pip install --no-cache-dir -r requirements-cloud.txt && \
    pip install --no-cache-dir --no-build-isolation --no-deps openai-whisper==20240930

COPY backend/app/ ./app/
COPY backend/scripts/setup_models.py ./scripts/setup_models.py
COPY backend/scripts/start.sh ./scripts/start.sh

RUN mkdir -p /tmp /app/models

EXPOSE 8000

# Use Python so the image does not depend on curl being installed. The health
# check follows the same dynamic port contract as Render.
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=5)" || exit 1

CMD ["/bin/sh", "/app/scripts/start.sh"]
