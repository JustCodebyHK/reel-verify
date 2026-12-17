import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .audio_transcriber import AudioTranscriber
from .downloader import download_reel
from .fact_checker import set_verification_llm, verify_claims_with_warnings
from .gemini_client import GeminiChatClient
from .schemas import ReelVerifyRequest, ReelVerifyResponse
from .vision_forensics import VisionForensicsEngine
from .vlm_analyzer import VLMContextAnalyzer


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm the selected language-model backend after model provisioning."""
    stop_event = threading.Event()

    def warm_llm():
        while not stop_event.is_set():
            if _model_provisioning_complete():
                vlm_analyzer.ensure_loaded()
                if vlm_analyzer.llm is not None:
                    return
            stop_event.wait(30)

    worker = threading.Thread(
        target=warm_llm,
        name="model-loader",
        daemon=True,
    )
    worker.start()
    try:
        yield
    finally:
        stop_event.set()


app = FastAPI(
    title="Instagram Reel Authenticity Verifier",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

forensics_engine = VisionForensicsEngine()
transcriber = AudioTranscriber()

_llm_provider = os.getenv("LLM_PROVIDER", "local").strip().lower()
_hosted_llm = GeminiChatClient.from_env() if _llm_provider == "gemini" else None
vlm_analyzer = VLMContextAnalyzer(llm=_hosted_llm)

# Resolve the LLM lazily so models can be provisioned after process startup.
set_verification_llm(vlm_analyzer.ensure_loaded)

try:
    _max_concurrent_verifications = max(
        1, int(os.getenv("MAX_CONCURRENT_VERIFICATIONS", "1"))
    )
except ValueError:
    _max_concurrent_verifications = 1
_verification_slots = threading.BoundedSemaphore(_max_concurrent_verifications)

_release_heavy_models = (
    os.getenv("RUNTIME_PROFILE", "local").strip().lower() == "cloud"
)

try:
    _model_ready_wait_seconds = max(
        0, int(os.getenv("MODEL_READY_WAIT_SECONDS", "180"))
    )
except ValueError:
    _model_ready_wait_seconds = 180


def _model_provisioning_complete() -> bool:
    """Return whether the runtime model provisioner completed successfully."""
    models_root = os.getenv("MODELS_ROOT", "./models")
    marker_path = os.getenv(
        "MODELS_READY_MARKER", os.path.join(models_root, ".models-ready")
    )
    return os.path.isfile(marker_path) and os.path.getsize(marker_path) > 0


def _model_provisioning_failed() -> bool:
    """Return whether the runtime provisioner recorded a fatal failure."""
    models_root = os.getenv("MODELS_ROOT", "./models")
    marker_path = os.getenv(
        "MODELS_FAILED_MARKER", os.path.join(models_root, ".models-failed")
    )
    return os.path.isfile(marker_path) and os.path.getsize(marker_path) > 0


def _wait_for_cloud_runtime() -> None:
    """Wait for core cloud capabilities before starting a verification.

    Render's liveness probe uses ``/health`` and its deployment gate uses the
    local-only ``/startup-ready`` endpoint. A real verification must still wait
    for the provisioning marker and a usable hosted model.
    """
    if not _release_heavy_models or _model_ready_wait_seconds <= 0:
        return

    deadline = time.monotonic() + _model_ready_wait_seconds
    while time.monotonic() < deadline:
        if _model_provisioning_failed():
            raise HTTPException(
                status_code=503,
                detail=(
                    "The verifier could not complete its startup configuration. "
                    "Please contact the service administrator."
                ),
            )
        if _model_provisioning_complete():
            break
        time.sleep(1)

    if _model_provisioning_failed():
        raise HTTPException(
            status_code=503,
            detail=(
                "The verifier could not complete its startup configuration. "
                "Please contact the service administrator."
            ),
        )

    if not _model_provisioning_complete():
        raise HTTPException(
            status_code=503,
            detail=(
                "The verifier is still provisioning its cloud models. "
                "Please retry in a short while."
            ),
        )

    if not vlm_analyzer.is_provisioned(force=True):
        raise HTTPException(
            status_code=503,
            detail=(
                "The verification provider is temporarily unavailable. "
                "Please retry in a short while."
            ),
        )


def _is_valid_instagram_url(url: str) -> bool:
    """Accept only HTTP(S) Instagram reel/post URLs."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False

    hostname = (parsed.hostname or "").lower()
    allowed_paths = ("/reel/", "/reels/", "/p/", "/tv/")
    return (
        parsed.scheme in ("http", "https")
        and hostname in ("instagram.com", "www.instagram.com")
        and parsed.path.startswith(allowed_paths)
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "vlm_device": vlm_analyzer.device,
        "llm_enabled": vlm_analyzer.is_enabled(),
        "llm_loaded": vlm_analyzer.llm is not None,
        "llm_backend": vlm_analyzer.backend_name,
        "vision_backend": forensics_engine.backend_name,
        "audio_backend": transcriber.backend_name,
        "vision_model_loaded": forensics_engine.model is not None,
        "whisper_model_loaded": transcriber.model is not None,
    }


@app.get("/startup-ready")
def startup_ready():
    """Report local startup completion without contacting external services."""
    if _model_provisioning_failed():
        raise HTTPException(
            status_code=503,
            detail={"status": "startup_failed"},
        )
    if not _model_provisioning_complete():
        raise HTTPException(
            status_code=503,
            detail={"status": "starting"},
        )
    return {
        "status": "started",
        "checks": {
            "provisioning_complete": True,
            "vision_model": forensics_engine.is_provisioned(),
            "whisper_model": transcriber.is_provisioned(),
        },
    }


@app.get("/ready")
def ready():
    """Report whether all deployment-critical model artifacts are available."""
    provisioning_complete = _model_provisioning_complete()

    checks = {
        "llm_enabled": vlm_analyzer.is_enabled(),
        "llm_model": vlm_analyzer.is_provisioned(),
        "vision_model": forensics_engine.is_provisioned(),
        "whisper_model": transcriber.is_provisioned(),
        "provisioning_complete": provisioning_complete,
    }
    core_checks = {
        "llm_enabled": checks["llm_enabled"],
        "llm_model": checks["llm_model"],
        "provisioning_complete": checks["provisioning_complete"],
    }
    if all(core_checks.values()):
        status = (
            "ready"
            if checks["vision_model"] and checks["whisper_model"]
            else "degraded"
        )
        return {"status": status, "checks": checks}

    raise HTTPException(
        status_code=503,
        detail={"status": "not_ready", "checks": checks},
    )


@app.post("/verify-reel", response_model=ReelVerifyResponse)
def verify_reel(req: ReelVerifyRequest):
    if not _is_valid_instagram_url(req.url):
        raise HTTPException(
            status_code=400,
            detail="URL must be a valid Instagram Reel or post link.",
        )

    if not _verification_slots.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="The verifier is busy. Please retry in a short while.",
        )

    video_path = None
    try:
        _wait_for_cloud_runtime()
        video_path = download_reel(
            req.url,
            cookies_path=os.getenv("INSTAGRAM_COOKIES_PATH"),
        )

        # Keep only one heavyweight model resident at a time in the free-tier
        # cloud profile. Local development may run the stages concurrently.
        if _release_heavy_models:
            pil_frames, np_frames = forensics_engine.extract_keyframes(
                video_path, 4, 480
            )
            transcript = transcriber.transcribe(video_path)
            transcriber.release()
        else:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_frames = executor.submit(
                    forensics_engine.extract_keyframes, video_path, 4, 480
                )
                future_transcript = executor.submit(transcriber.transcribe, video_path)
                pil_frames, np_frames = future_frames.result()
                transcript = future_transcript.result()

        capability_warnings = []
        try:
            ai_score, visual_verdict = forensics_engine.score_ai_generation(pil_frames)
        except Exception:
            logger.exception("Visual-forensics scoring failed")
            ai_score = None
            visual_verdict = "Visual analysis unavailable; fact checks may still be available"
        if ai_score is None:
            capability_warnings.append(
                "The visual-forensics detector was unavailable for this Reel."
            )
        if _release_heavy_models:
            forensics_engine.release()

        if not transcript:
            capability_warnings.append(
                "No speech transcript was available, so claim extraction may be limited."
            )

        vlm_findings = vlm_analyzer.analyze(
            np_frames,
            transcript,
            ai_score,
            visual_verdict,
        )
        capability_warnings.extend(vlm_findings.capability_warnings)
        fact_checks, fact_check_warnings = verify_claims_with_warnings(
            vlm_findings.extracted_claims
        )
        capability_warnings.extend(fact_check_warnings)
        capability_warnings = list(dict.fromkeys(capability_warnings))

        return ReelVerifyResponse(
            reel_url=req.url,
            ai_visual_fake_score=ai_score,
            visual_verdict=visual_verdict,
            transcript=transcript,
            vlm_device=vlm_analyzer.device,
            vlm_findings=vlm_findings,
            fact_checks=fact_checks,
            capability_warnings=capability_warnings,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Reel verification failed")
        raise HTTPException(
            status_code=500,
            detail="Verification failed. Check that the Reel is public and retry.",
        )
    finally:
        if _release_heavy_models:
            transcriber.release()
            forensics_engine.release()
        try:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
        finally:
            _verification_slots.release()
