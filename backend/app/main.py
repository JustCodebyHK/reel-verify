import concurrent.futures
import logging
import os
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import ReelVerifyRequest, ReelVerifyResponse
from .downloader import download_reel
from .vision_forensics import VisionForensicsEngine
from .audio_transcriber import AudioTranscriber
from .vlm_analyzer import VLMContextAnalyzer
from .fact_checker import verify_claims, set_verification_llm


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm the local LLM in the background after model provisioning."""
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
vlm_analyzer = VLMContextAnalyzer()

# Resolve the LLM lazily so models can be provisioned after process startup.
set_verification_llm(vlm_analyzer.ensure_loaded)

# Thread pool for parallel I/O operations
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
try:
    _max_concurrent_verifications = max(
        1, int(os.getenv("MAX_CONCURRENT_VERIFICATIONS", "1"))
    )
except ValueError:
    _max_concurrent_verifications = 1
_verification_slots = threading.BoundedSemaphore(_max_concurrent_verifications)


def _model_provisioning_complete() -> bool:
    """Return whether the runtime model provisioner completed successfully."""
    models_root = os.getenv("MODELS_ROOT", "./models")
    marker_path = os.getenv(
        "MODELS_READY_MARKER", os.path.join(models_root, ".models-ready")
    )
    return os.path.isfile(marker_path) and os.path.getsize(marker_path) > 0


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
        "vision_model_loaded": forensics_engine.model is not None,
        "whisper_model_loaded": transcriber.model is not None,
    }


@app.get("/ready")
def ready():
    """Report whether all deployment-critical model artifacts are available."""
    provisioning_complete = _model_provisioning_complete()

    checks = {
        "llm_enabled": vlm_analyzer.llm is not None,
        "gguf_model": vlm_analyzer.is_provisioned(),
        "vision_model": forensics_engine.is_provisioned(),
        "whisper_model": transcriber.is_provisioned(),
        "provisioning_complete": provisioning_complete,
    }
    if all(checks.values()):
        return {"status": "ready", "checks": checks}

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
        video_path = download_reel(
            req.url,
            cookies_path=os.getenv("INSTAGRAM_COOKIES_PATH"),
        )
        
        # Run frame extraction and audio transcription in PARALLEL
        future_frames = _executor.submit(
            forensics_engine.extract_keyframes, video_path, 4, 480  # Reduced from 8 to 4 frames
        )
        future_transcript = _executor.submit(transcriber.transcribe, video_path)
        
        pil_frames, np_frames = future_frames.result()
        transcript = future_transcript.result()
        
        ai_score, visual_verdict = forensics_engine.score_ai_generation(pil_frames)
        vlm_findings = vlm_analyzer.analyze(np_frames, transcript, ai_score, visual_verdict)
        fact_checks = verify_claims(vlm_findings.extracted_claims)

        return ReelVerifyResponse(
            reel_url=req.url,
            ai_visual_fake_score=ai_score,
            visual_verdict=visual_verdict,
            transcript=transcript,
            vlm_device=vlm_analyzer.device,
            vlm_findings=vlm_findings,
            fact_checks=fact_checks,
        )
    except Exception:
        logger.exception("Reel verification failed")
        raise HTTPException(
            status_code=500,
            detail="Verification failed. Check that the Reel is public and retry.",
        )
    finally:
        try:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
        finally:
            _verification_slots.release()