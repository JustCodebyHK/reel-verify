# AGENT.md — Instagram Reel Authenticity & Fact-Verification App

## 1. Project objective

Build a cross-platform verifier for public Instagram Reels. A user shares a Reel
URL with the app; the FastAPI backend downloads the video, extracts visual and
audio signals, verifies concrete transcript claims against retrieved sources,
and returns a structured multi-signal report.

The report keeps three trust pillars separate:

1. **Visual forensics score** — a probabilistic AI-generated-image/deepfake
   signal from sampled video frames.
2. **Audio and text extraction** — a Whisper transcript, plus OCR when an OCR
   capability is available.
3. **Fact-check and context grounding** — evidence-aware claim verdicts with
   reasoning, confidence, source excerpts, and source URLs.

Never present the visual score or an unsupported model answer as an independent
fact-check. A claim is evidence-backed only when retrieved sources support a
concrete verdict; otherwise report `Insufficient Evidence`.

## 2. Runtime constraints

The backend runs locally without a paid cloud GPU and adapts to two target
Windows developer machines:

1. **Primary dev/demo host (Lenovo ThinkPad `20TA00J2IG`)**
   - CPU: 11th Gen Intel Core i5-1135G7 (4C/8T)
   - RAM: 16 GB
   - GPU: integrated Intel Iris Xe
   - Runtime: CPU GGUF inference with a small quantized Qwen model and CPU
     Whisper.
2. **Secondary host (ASUS ROG Strix G16)**
   - CPU: 13th Gen Intel Core i7-13650HX
   - GPU: NVIDIA RTX 4050 Laptop (6 GB VRAM)
   - RAM: 16 GB
   - Runtime: CUDA-offloaded quantized Qwen GGUF inference, keeping total VRAM
     under 5.2 GB.

The cloud deployment targets Render's free 512 MB instance. It uses a quantized
ONNX image-forensics model, Faster Whisper Tiny with INT8 CPU inference, and
the hosted Gemini API for claim extraction and evidence interpretation. No
PyTorch, Transformers, llama.cpp, or local GGUF model is installed in the cloud
image. Local development retains the CUDA-capable PyTorch/Transformers and
OpenAI Whisper path. The current analyzer is text-only; visual conclusions come
from the dedicated image-forensics detector, and on-screen OCR is an optional
future capability rather than a claimed current output.

## 3. Repository map

```text
reel-verifier/
├── AGENT.md
├── render.yaml                       # Render Blueprint
├── DEPLOYMENT.md                     # Deployment and recovery guide
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI routes and request orchestration
│   │   ├── downloader.py             # yt-dlp Instagram media downloader
│   │   ├── vision_forensics.py       # Keyframes and ONNX/PyTorch image forensics
│   │   ├── audio_transcriber.py      # Faster Whisper / OpenAI Whisper transcription
│   │   ├── gemini_client.py          # Hosted Gemini chat adapter
│   │   ├── vlm_analyzer.py           # Gemini or Qwen claim extraction
│   │   ├── web_sources.py            # Wikipedia and Google Fact Check retrieval
│   │   ├── verification_engine.py    # Evidence-aware verdicts and citations
│   │   ├── fact_checker.py           # Verification-engine API adapter
│   │   └── schemas.py                # Pydantic request/response models
│   ├── scripts/
│   │   ├── setup_models.py           # Idempotent model provisioning
│   │   ├── start.sh                  # Dynamic port + background provisioning
│   │   └── validate_docker_context.py
│   └── requirements.txt
└── mobile_app/                       # Flutter Android and web client
    ├── android/
    ├── lib/main.dart                 # UI, API client, report, and citations
    └── pubspec.yaml
```

## 4. Engineering rules

- Keep model paths and model identifiers environment-configurable; never embed a
  developer-specific absolute path.
- Load large models lazily where practical and keep `/health` as liveness.
  Bind Render's dynamic `PORT` before verifying models in the background;
  Render uses the local-only `/startup-ready` endpoint as its deployment gate,
  while `/ready` validates the detector, Whisper, language-model provider,
  and successful provisioning marker.
- Bake pinned, checksum-verified cloud model artifacts into the Docker image.
  Render's free tier has no persistent disk, so runtime downloads are only a
  repair path for damaged or missing artifacts, not the normal cold-start
  path.
- Restrict downloads to validated public Instagram Reel/post HTTP(S) URLs.
  Ignore client-supplied cookie paths; use only server-side configuration.
- Serialize stateful model inference. The cloud deployment permits one full
  verification job at a time and releases the Whisper and ONNX models between
  stages so they are never resident together.
- Keep secrets in Render/GitHub environment secrets. Never commit `.env`,
  cookies, signing keys, or API keys.
- Release Android artifacts with the dedicated upload key. A release build must
  fail when signing configuration is missing rather than use debug signing.
- Run backend tests, Flutter analysis/tests, actionlint, Render Blueprint schema
  validation, and the Docker context/smoke checks before committing deployment
  changes.
