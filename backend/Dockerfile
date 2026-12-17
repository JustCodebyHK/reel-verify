# Render builds this image with the repository root as the Docker context.
# The cloud profile is deliberately limited to Render's free 512 MB instance.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    RUNTIME_PROFILE=cloud \
    HF_HOME=/app/models/huggingface \
    MODELS_ROOT=/app/models \
    MODELS_READY_MARKER=/app/models/.models-ready \
    MODELS_FAILED_MARKER=/app/models/.models-failed \
    VISION_BACKEND=onnx \
    AI_IMAGE_DETECTOR_PATH=/app/models/ai_image_detector \
    AI_IMAGE_DETECTOR_REPO_ID=neilxxx/ai-vs-human-SigLIP-ONNX \
    AI_IMAGE_DETECTOR_REVISION=dd89749ee94a9e78ef6d80c7c856e0d8d1f1c46c \
    AI_IMAGE_DETECTOR_ONNX_FILENAME=onnx/model_quantized.onnx \
    AI_IMAGE_DETECTOR_SHA256=04b8b2e450d979d961bbe99cf60491643b897b0714f3baea01c28b540e28fef2 \
    AUDIO_BACKEND=faster-whisper \
    FASTER_WHISPER_MODEL_ID=Systran/faster-whisper-tiny \
    FASTER_WHISPER_REVISION=d90ca5fe260221311c53c58e660288d3deb8d356 \
    FASTER_WHISPER_SHA256=dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1 \
    FASTER_WHISPER_MODEL_PATH=/app/models/whisper \
    FASTER_WHISPER_COMPUTE_TYPE=int8 \
    FASTER_WHISPER_CPU_THREADS=1 \
    WHISPER_MODEL=/app/models/whisper \
    WHISPER_DOWNLOAD_ROOT=/app/models/whisper \
    LLM_PROVIDER=gemini \
    GEMINI_MODEL=gemini-3.5-flash-lite \
    GEMINI_TIMEOUT_SECONDS=20 \
    GEMINI_MAX_RETRIES=1 \
    MAX_EVIDENCE_WORKERS=3 \
    MODEL_READY_WAIT_SECONDS=180 \
    MODEL_PROVISIONING_RETRIES=3 \
    MODEL_REPAIR_INTERVAL_SECONDS=60 \
    DOWNLOAD_TMP_DIR=/tmp/reel-verifier \
    MAX_REEL_SIZE_MB=100 \
    MAX_CONCURRENT_VERIFICATIONS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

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
    pip install --no-cache-dir -r requirements-cloud.txt

# Bake the pinned, checksum-verified optional models into the image. This
# removes routine model downloads from Free-tier cold starts while preserving
# the runtime repair path for a damaged or missing artifact.
COPY backend/scripts/setup_models.py ./scripts/setup_models.py
RUN RUNTIME_PROFILE=local LLM_PROVIDER=local python scripts/setup_models.py && \
    find /app/models -type d -name '.cache' -prune -exec rm -rf '{}' + && \
    rm -rf /app/models/huggingface && \
    rm -f /app/models/.models-ready /app/models/.models-failed

COPY backend/scripts/smoke_models.py ./scripts/smoke_models.py
COPY backend/app/ ./app/
COPY backend/scripts/start.sh ./scripts/start.sh

RUN mkdir -p /tmp /app/models

EXPOSE 8000

# Use Python so the image does not depend on curl being installed. The health
# check follows the same dynamic port contract as Render.
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=5)" || exit 1

CMD ["/bin/sh", "/app/scripts/start.sh"]
