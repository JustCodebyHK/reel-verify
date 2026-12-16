# AGENT.md — Instagram Reel Authenticity & Fact-Verification App

## 1. Project Overview & Core Objective
Build a cross-platform mobile + local-first AI verification system that determines the authenticity of Instagram Reels.
- **Primary Workflow:** A user watches a Reel in Instagram -> taps **Share** -> selects this app from the OS Share Sheet -> the app sends the Reel URL to a FastAPI backend -> the backend downloads the video, runs a multi-modal AI forensic & claim-extraction pipeline, cross-checks claims against live fact-check/web sources, and returns a structured, multi-signal authenticity report.
- **Design Philosophy:** Never reduce authenticity to a single opaque "True/False" binary. Present three transparent trust pillars:
  1. **Visual Forensics Score** (AI-generated video / deepfake probability).
  2. **Audio & On-Screen Data Extraction** (transcript + OCR of charts, statistics, news tickers, dates).
  3. **Fact-Check & Context Grounding** (claim verification backed by external links and audio-visual consistency checks).

---

## 2. Target Hardware & Runtime Constraints
The backend MUST run locally with zero paid cloud GPU dependencies and auto-adapt to two target Windows developer machines:
1. **Primary Dev / Demo Machine (Lenovo ThinkPad `20TA00J2IG`):**
   - **CPU:** 11th Gen Intel Core i5-1135G7 (4C/8T)
   - **RAM:** 16.0 GB DDR4 (15.7 GB usable)
   - **GPU:** Integrated Intel Iris Xe Graphics (no discrete VRAM)
   - **Mandatory Runtime Optimization:** Use **OpenVINO INT4** (`device="GPU"` targeting Iris Xe, fallback `"CPU"`) for the Vision-Language Model and **CTranslate2 INT8** on CPU for Whisper. Do **NOT** use raw BF16 weights or unquantized PyTorch VLMs on this machine.
2. **Secondary High-Speed Host (ASUS ROG Strix G16):**
   - **CPU:** 13th Gen Intel Core i7-13650HX | **GPU:** NVIDIA RTX 4050 Laptop (6 GB VRAM) | **RAM:** 16 GB
   - **Runtime Optimization:** CUDA acceleration (`Q8_0` or `Q4_K_M` GGUF / 4-bit quantized weights) keeping total VRAM under 5.2 GB.

---

## 3. Repository Structure
Scaffold and maintain the following directory layout:

```text
reel-verifier/
├── AGENT.md
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint & /verify-reel endpoint
│   │   ├── downloader.py            # yt-dlp / Cobalt Instagram Reel downloader
│   │   ├── vision_forensics.py      # Keyframe sampling + AI/Deepfake classifier
│   │   ├── audio_transcriber.py     # faster-whisper INT8 speech-to-text
│   │   ├── vlm_analyzer.py          # Qwen3-VL-2B-Instruct (OpenVINO INT4) OCR & context check
│   │   ├── fact_checker.py          # Google Fact Check Tools API + web search grounding
│   │   └── schemas.py               # Pydantic request/response models
│   ├── models/                      # Local model artifacts (gitignored)
│   ├── scripts/
│   │   └── setup_models.py          # One-time model download & OpenVINO INT4 export
│   └── requirements.txt
└── mobile_app/                      # Flutter client (Android Share Intent receiver)
    ├── android/app/src/main/AndroidManifest.xml
    ├── lib/
    │   ├── main.dart
    │   ├── services/api_service.dart
    │   └── screens/verdict_screen.dart
    └── pubspec.yaml
```