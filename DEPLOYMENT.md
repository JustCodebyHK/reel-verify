# Deployment Guide

## Components

- **Backend:** FastAPI in a CPU Docker image, deployed to Render.
- **Web client:** Flutter Web, deployed to Firebase Hosting.
- **Android client:** Flutter APK/AAB built from the same client source.

The cloud backend uses CPU PyTorch. CUDA remains available for local development on
the ASUS RTX 4050.

## 1. Render backend

### Blueprint setup

1. Open the Render Blueprint for this repository:
   <https://render.com/deploy?repo=https://github.com/JustCodebyHK/reel-verify>
2. Confirm the service values in `render.yaml`:
   - Runtime: Docker
   - Root Directory: `.`
   - Dockerfile Path: `./backend/Dockerfile`
   - Docker Context: `.`
   - Docker Command: `/bin/sh /app/scripts/start.sh`
   - Plan: `2c-4g`
   - Disk: 10 GB mounted at `/app/models`
   - Health Check Path: `/ready`
3. Set `GOOGLE_FACTCHECK_API_KEY` to a newly rotated key, or leave it unset if
   Google Fact Check results are not required. Wikipedia evidence retrieval does
   not need a key.
4. Deploy the service.

The runtime start command binds Uvicorn immediately on Render's `PORT`
(`8000` as a local fallback), then provisions the visual detector, Whisper
Base, and `Qwen3.5-2B-IQ4_XS.gguf` in the background on `/app/models`. The
provisioner is idempotent, so later deploys only verify existing files. A
success marker is written only after provisioning completes; `/ready` stays
HTTP 503 until that marker exists and the GGUF model has loaded. Model
provisioning must run at runtime: Render pre-deploy commands execute on
separate compute and cannot write to the service's persistent disk.

### Manual service setup

If the service was created manually instead of through the Blueprint, use these
settings:

| Setting | Value |
| --- | --- |
| Runtime | Docker |
| Root Directory | `.` |
| Dockerfile Path | `./backend/Dockerfile` |
| Docker Context | `.` |
| Docker Command | `/bin/sh /app/scripts/start.sh` (also the image default) |
| Health Check Path | `/ready` |
| Instance | `2c-4g` |
| Disk mount | `/app/models` (10 GB) |

The Blueprint enables Render's native commit auto-deploy. Once the Blueprint is
connected to this repository, each commit to `main` rebuilds the Docker image
and starts the service with the model-provisioning command above. GitHub
Actions validates the same commit independently, so no Render API token is
required in GitHub.

### Environment variables

The Blueprint supplies these non-secret defaults:

```env
MODELS_ROOT=/app/models
MODELS_READY_MARKER=/app/models/.models-ready
HF_HOME=/app/models/huggingface
AI_IMAGE_DETECTOR_PATH=/app/models/ai_image_detector
AI_IMAGE_DETECTOR_MODEL_ID=Ateeqq/ai-vs-human-image-detector
WHISPER_MODEL=base
WHISPER_DOWNLOAD_ROOT=/app/models/whisper
QWEN_GGUF_REPO_ID=unsloth/Qwen3.5-2B-GGUF
QWEN_GGUF_FILENAME=Qwen3.5-2B-IQ4_XS.gguf
QWEN_GGUF_PATH=/app/models/qwen/Qwen3.5-2B-IQ4_XS.gguf
QWEN_CONTEXT_SIZE=4096
MAX_CONCURRENT_VERIFICATIONS=1
```

The same non-secret defaults are baked into the Docker image, so a manually
created service remains correctly configured even when Render does not apply
`render.yaml`. The image's default command is also the production start
command.

`GOOGLE_FACTCHECK_API_KEY` and `INSTAGRAM_COOKIES_PATH` are optional. The
cookies path must refer to a server-side `cookies.txt`; client-supplied paths
are ignored. Store all real values in Render's
environment settings, never in Git.

### Verify the deployment

`/health` is the liveness endpoint. `/ready` is the Render readiness check and
returns HTTP 503 until all required model artifacts are available:

```bash
curl https://<render-hostname>/health
curl https://<render-hostname>/ready
```

Expected readiness response:

```json
{
  "status": "ready",
  "checks": {
    "llm_enabled": true,
    "gguf_model": true,
    "vision_model": true,
    "whisper_model": true,
    "provisioning_complete": true
  }
}
```

The first start downloads roughly 2 GB of model files and can take several
minutes. The HTTP server remains live during that work, while `/ready`
continues to return HTTP 503. Later starts reuse the persistent disk. Qwen is
loaded lazily after provisioning completes; the detector and Whisper remain
lazily loaded on first use.

## 2. Firebase Hosting (Flutter Web)

Build the web client with the deployed Render URL:

```bash
cd mobile_app
flutter pub get
flutter build web --release --base-href "/" \
  --dart-define=API_BASE_URL=https://<render-hostname>
firebase deploy --project=reel-verifier --only hosting
```

Live site: <https://reel-verifier.web.app>

The default API URL in the client is
`https://reel-verify.onrender.com`. If Render assigns a different
hostname, always pass it with `--dart-define=API_BASE_URL=...` or set the
`API_BASE_URL` GitHub Actions repository variable.

## 3. Android APK and AAB

```bash
cd mobile_app
flutter pub get
flutter build apk --release \
  --dart-define=API_BASE_URL=https://<render-hostname>
flutter build appbundle --release \
  --dart-define=API_BASE_URL=https://<render-hostname>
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
back to debug signing. The Android project also disables Kotlin incremental
compilation because Kotlin's cache cannot relativize source paths when the Pub
cache and workspace are on different Windows drives.

## 4. GitHub Actions

`.github/workflows/ci-cd.yml` runs:

1. Backend tests and a repository-root Docker build with a live container smoke
   test that runs the exact production start command on a non-default dynamic
   port while model provisioning is deliberately still in progress.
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
API_BASE_URL=https://<render-hostname>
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
`backend/.env.example` for all paths.

### Flutter

```bash
cd mobile_app
flutter run -d chrome --web-port 8080 \
  --dart-define=API_BASE_URL=http://localhost:8000
```

## Verification behavior

- The visual detector is a probabilistic heuristic and can be wrong on heavily
  compressed social-media video.
- The verifier transcribes speech, extracts concrete claims, retrieves external
  evidence, and asks the local Qwen model to assess whether the evidence
  supports or contradicts each claim.
- Claim results include their reasoning and source URLs. The API marks each
  result as `evidence_backed` only when a concrete verdict cites a valid,
  non-empty retrieved source that supports, contradicts, or qualifies the
  claim. Without such a citation, the verdict is forced to `Insufficient
  Evidence`, confidence is capped, and the UI labels it as a model assessment
  rather than an independently verified finding.
- The current free Wikipedia retrieval path is useful for general facts but is
  not comprehensive for breaking news. A rotated Google Fact Check key adds
  additional fact-check reviews where available.

## Troubleshooting

### Render

- **`/scripts: not found`**: the Docker context must be the repository root.
- **Readiness check fails**: inspect Render logs and confirm the disk is mounted
  at `/app/models`, the background `scripts/setup_models.py` process completed,
  `/app/models/.models-ready` exists, and the expected model artifacts are
  present. The server should still answer `/health` while provisioning runs.
- **Model out of memory**: keep one worker, use the `2c-4g` plan, and retain
  `QWEN_CONTEXT_SIZE=4096`.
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
