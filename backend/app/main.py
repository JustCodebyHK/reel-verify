import os
import concurrent.futures
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import ReelVerifyRequest, ReelVerifyResponse
from .downloader import download_reel
from .vision_forensics import VisionForensicsEngine
from .audio_transcriber import AudioTranscriber
from .vlm_analyzer import VLMContextAnalyzer
from .fact_checker import verify_claims, set_verification_llm


app = FastAPI(title="Instagram Reel Authenticity Verifier", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

forensics_engine = VisionForensicsEngine()
transcriber = AudioTranscriber()
vlm_analyzer = VLMContextAnalyzer()

# Pass the LLM to the verification engine for active fact-checking
set_verification_llm(vlm_analyzer.llm)

# Thread pool for parallel I/O operations
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)


@app.get("/health")
def health():
    return {"status": "ok", "vlm_device": vlm_analyzer.device}


@app.post("/verify-reel", response_model=ReelVerifyResponse)
def verify_reel(req: ReelVerifyRequest):
    if "instagram.com" not in req.url.lower():
        raise HTTPException(status_code=400, detail="URL must be a valid Instagram Reel or post link.")

    video_path = None
    try:
        video_path = download_reel(req.url, cookies_path=req.cookies_path)
        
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
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Verification failed: {exc}")
    finally:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)