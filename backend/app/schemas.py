from typing import List, Optional
from pydantic import BaseModel, Field


class ReelVerifyRequest(BaseModel):
    url: str = Field(..., description="Shared Instagram Reel or Post URL")
    cookies_path: Optional[str] = Field(default=None, description="Optional path to yt-dlp cookies.txt")


class ClaimVerification(BaseModel):
    claim: str
    status: str  # "Verified", "Misleading / Disputed", "Unverified"
    source_title: Optional[str] = None
    source_url: Optional[str] = None


class VLMFindings(BaseModel):
    on_screen_text: List[str] = []
    extracted_claims: List[str] = []
    visual_red_flags: List[str] = []
    audio_visual_consistency: str = ""
    summary: str = ""


class ReelVerifyResponse(BaseModel):
    reel_url: str
    ai_visual_fake_score: float
    visual_verdict: str
    transcript: str
    vlm_device: str
    vlm_findings: VLMFindings
    fact_checks: List[ClaimVerification] = []