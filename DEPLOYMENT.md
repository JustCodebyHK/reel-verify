# Deployment Guide

## Components

- **Backend:** FastAPI in a CPU Docker image, deployed to Render Free.
- **Web client:** Flutter Web, deployed to Firebase Hosting.
- **Android client:** Flutter APK/AAB built from the same client source.

The cloud backend is designed for Render's **512 MB free instance**. It uses:

- a quantized ONNX SigLIP image-forensics model;
- Faster Whisper Tiny with INT8 CPU inference;
- hosted Gemini for transcript claim extraction and evidence interpretation;
- Wikipedia evidence retrieval, with optional Google Fact Check retrieval.

The cloud image does not install PyTorch, Transformers, llama.cpp, OpenAI
Whisper, or a local GGUF model. CUDA remains available for local development on
the ASUS RTX 4050.

## 1. Render backend

### Blueprint settings

`render.yaml` declares:

| Setting | Value |
| --- | --- |
| Runtime | Docker |
| Root Directory | `.` |
| Dockerfile Path | `./backend/Dockerfile` |
| Docker Context | `.` |
| Docker Command | `/bin/sh /app/scripts/start.sh` |
| Plan | `free` (512 MB RAM) |
| Health Check Path | `/startup-ready` (local startup gate) |
| Auto Deploy | New commits to `main` |

Render Free does **not** support persistent disks. The production image
therefore bakes the pinned, checksum-verified ONNX and Faster Whisper
artifacts (about 165 MB total) into the image instead of relying on an
ephemeral runtime download. A spin-down, restart, or redeploy starts from the
same baked artifacts; the runtime downloader remains only as a repair path for
a damaged or missing artifact.

### Required secret

Create `GEMINI_API_KEY` in Render's service environment. Use a key restricted to
the Generative Language API and keep the key in Render/GitHub environment
secrets only. The default model is `gemini-3.5-flash-lite`.

Optional secrets:

- `GOOGLE_FACTCHECK_API_KEY` adds Google Fact Check results to evidence
  retrieval. Wikipedia retrieval does not need a key.
- `INSTAGRAM_COOKIES_PATH` points to a server-side `cookies.txt` when required
  for public Reel downloads. Client-supplied paths are ignored.

### Cloud environment

The Docker image supplies safe defaults, so a manually created service only
needs the Gemini secret. The equivalent settings are:

```env
RUNTIME_PROFILE=cloud
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=20
GEMINI_MAX_RETRIES=1
MAX_EVIDENCE_WORKERS=3

VISION_BACKEND=onnx
AI_IMAGE_DETECTOR_REPO_ID=neilxxx/ai-vs-human-SigLIP-ONNX
AI_IMAGE_DETECTOR_REVISION=dd89749ee94a9e78ef6d80c7c856e0d8d1f1c46c
AI_IMAGE_DETECTOR_ONNX_FILENAME=onnx/model_quantized.onnx
AI_IMAGE_DETECTOR_SHA256=04b8b2e450d979d961bbe99cf60491643b897b0714f3baea01c28b540e28fef2

AUDIO_BACKEND=faster-whisper
FASTER_WHISPER_MODEL_ID=Systran/faster-whisper-tiny
FASTER_WHISPER_REVISION=d90ca5fe260221311c53c58e660288d3deb8d356
FASTER_WHISPER_SHA256=dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1
FASTER_WHISPER_COMPUTE_TYPE=int8
FASTER_WHISPER_CPU_THREADS=1

MAX_CONCURRENT_VERIFICATIONS=1
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

### Startup and provisioning

`backend/scripts/start.sh` binds Uvicorn immediately on Render's dynamic
`PORT`, then verifies the baked model artifacts in the background. The
provisioner pins each Hugging Face revision, validates the primary artifact's
SHA-256 checksum, and writes `/app/models/.models-ready` only after startup
configuration succeeds. A fatal setup error is recorded in
`/app/models/.models-failed`, so requests fail fast instead of waiting for the
full timeout.

The hosted Gemini client is configured from the environment without loading a
local model. If a baked artifact is damaged or absent, the same idempotent
provisioner downloads the pinned revision, and the background repair process
continues retrying until the optional capability is restored. The API and
model stages run sequentially in the cloud profile. Whisper is released before
the ONNX detector runs, and the detector is released before Gemini analysis,
keeping only one heavyweight model resident at a time.

### Readiness

The service exposes three distinct contracts:

- `/health` is liveness only and returns HTTP 200 without loading a model.
- `/startup-ready` is Render's deployment gate. It checks only local startup
  state and never calls Gemini, so an external provider outage cannot create a
  restart loop.
- `/ready` is strict application readiness and validates the configured Gemini
  model as well as local capabilities.

```bash
curl https://reel-verify.onrender.com/health
curl https://reel-verify.onrender.com/startup-ready
curl https://reel-verify.onrender.com/ready
```

A fully provisioned `/ready` response is:

```json
{
  "status": "ready",
  "checks": {
    "llm_enabled": true,
    "llm_model": true,
    "vision_model": true,
    "whisper_model": true,
    "provisioning_complete": true
  }
}
```

The language-model provider and provisioning marker are readiness-critical.
Readiness validates that the configured Gemini key can access the selected
model, not merely that the key is non-empty. If an optional local detector or
transcriber cannot be provisioned, `/ready` returns HTTP 200 with
`"status": "degraded"` and the corresponding capability check is false. API
responses identify unavailable capabilities through `capability_warnings`
rather than presenting a missing visual score as `0%`.

## 2. Firebase Hosting (Flutter Web)

Build the web client with the deployed Render URL:

```bash
cd mobile_app
flutter pub get
flutter build web --release --base-href "/" \
  --dart-define=API_BASE_URL=https://reel-verify.onrender.com
firebase deploy --project=reel-verifier --only hosting
```

Live site: <https://reel-verifier.web.app>

The default API URL in the client is `https://reel-verify.onrender.com`. If
Render assigns a different hostname, always pass it with
`--dart-define=API_BASE_URL=...` or set the `API_BASE_URL` GitHub Actions
repository variable.

## 3. Android APK and AAB

```bash
cd mobile_app
flutter pub get
flutter build apk --release \
  --dart-define=API_BASE_URL=https://reel-verify.onrender.com
flutter build appbundle --release \
  --dart-define=API_BASE_URL=https://reel-verify.onrender.com
```

Outputs:

- APK: `mobile_app/build/app/outputs/flutter-apk/app-release.apk`
- AAB: `mobile_app/build/app/outputs/bundle/release/app-release.aab`

The application ID is `com.justcodebyhk.reelverifier`. Release builds use the
upload key described by `mobile_app/android/key.properties`; that file and the
`.jks` keystore are ignored by Git. A local backup of the generated upload key
is stored outside the repository at:

```text
C:\Users\<user>\.android\reel-verifier-upload.jks
C:\Users\<user>\.android\reel-verifier-key.properties
```

Back up these files before publishing. Release builds fail with a clear error
if the upload-key properties or keystore are missing; they never silently fall
back to debug signing.

## 4. GitHub Actions

`.github/workflows/ci-cd.yml` runs:

1. Backend tests and a repository-root Docker build with two 512 MB smoke
   tests: real ONNX and Faster Whisper inference against the baked artifacts,
   plus a live-container startup test that uses the production start command on
   a non-default dynamic port and verifies the `/health` and `/startup-ready`
   contracts.
2. Flutter analysis/tests and a web build.
3. Firebase deployment when `FIREBASE_SERVICE_ACCOUNT` is configured.
4. Signed Android APK/AAB artifacts on `main`.

Render deploys commits natively through its connected Git repository. Required
GitHub secret for Firebase deployment:

```text
FIREBASE_SERVICE_ACCOUNT
```

The signed Android CI job additionally requires:

```text
ANDROID_KEYSTORE_BASE64
ANDROID_KEYSTORE_PASSWORD
ANDROID_KEY_PASSWORD
ANDROID_KEY_ALIAS
```

Optional repository variable:

```text
API_BASE_URL=https://reel-verify.onrender.com
```

Deployment steps are skipped with a notice when their credentials are absent,
so validation jobs do not fail merely because optional deployment secrets have
not been configured yet.

## Local development

### Backend with CUDA

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/setup_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Set `QWEN_GGUF_PATH` to the local GGUF file before starting the backend. See
`backend/.env.example` for all paths. The local profile retains PyTorch /
Transformers visual inference, OpenAI Whisper, and CUDA-offloaded llama.cpp
inference. It is separate from the memory-constrained cloud profile.

### Flutter

```bash
cd mobile_app
flutter run -d chrome --web-port 8080 \
  --dart-define=API_BASE_URL=http://localhost:8000
```

## Verification behavior

- The visual detector is a probabilistic heuristic and can be wrong on heavily
  compressed social-media video. It is never presented as an independent
  fact-check.
- The verifier transcribes speech, extracts concrete claims, retrieves external
  evidence, and asks the configured Gemini or local Qwen model to assess whether
  the evidence supports or contradicts each claim.
- Claim results include their reasoning and source URLs. The API marks each
  result as `evidence_backed` only when a concrete verdict cites a valid,
  non-empty retrieved source that supports, contradicts, or qualifies the
  claim. Without such a citation, the verdict is forced to `Insufficient
  Evidence`, confidence is capped, and the UI labels it as a model assessment
  rather than an independently verified finding.
- The free Wikipedia retrieval path is useful for general facts but is not
  comprehensive for breaking news. A rotated Google Fact Check key adds
  additional fact-check reviews where available.

## Troubleshooting

### Render

- **`/scripts: not found`**: the Docker context must be the repository root.
- **Readiness check fails**: inspect Render logs and confirm
  `/app/models/.models-ready` exists, `/app/models/.models-failed` does not,
  `GEMINI_API_KEY` can access `GEMINI_MODEL`, and the baked artifacts match
  their pinned SHA-256 checksums. `/health` remains available for liveness,
  while `/startup-ready` reports whether local startup has completed.
- **`Out of memory (used over 512Mi)`**: keep one worker and one verification
  slot, retain the single-thread environment variables, and do not add the
  local PyTorch/Transformers or GGUF dependencies to the cloud image.
- **Gemini returns 403/404**: confirm the key is restricted to the Generative
  Language API and that `GEMINI_MODEL` is available to that Google Cloud
  project.
- **Instagram download fails**: Instagram may require fresh cookies for some
  posts. Supply a valid `cookies.txt` through the backend environment rather
  than committing it.

### Flutter/Firebase

- **API calls fail**: rebuild with the exact Render hostname in
  `API_BASE_URL`; Firebase does not rewrite API paths.
- **CORS error**: confirm the backend still allows the Firebase origin and that
  the URL uses HTTPS.
- **Android Kotlin cache error**: run `flutter clean`, stop Gradle daemons, and
  rebuild with the checked-in `gradle.properties` setting.
