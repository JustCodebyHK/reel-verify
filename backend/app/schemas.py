from typing import List, Optional
from pydantic import BaseModel, Field


class ReelVerifyRequest(BaseModel):
    url: str = Field(
        ...,
        min_length=10,
        max_length=2048,
        description="Shared Instagram Reel or Post URL",
    )


class VerificationSource(BaseModel):
    title: str
    url: str
    snippet: str
    publisher: str
    credibility_score: float
    rating: Optional[str] = None


class ClaimVerification(BaseModel):
    claim: str
    status: str  # Verified, False, Misleading, or Insufficient Evidence
    evidence_backed: bool = False
    confidence: Optional[float] = None
    reasoning: Optional[str] = None
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    sources: List[VerificationSource] = Field(default_factory=list)


class VLMFindings(BaseModel):
    on_screen_text: List[str] = Field(default_factory=list)
    extracted_claims: List[str] = Field(default_factory=list)
    visual_red_flags: List[str] = Field(default_factory=list)
    audio_visual_consistency: str = ""
    summary: str = ""
    capability_warnings: List[str] = Field(default_factory=list)


class ReelVerifyResponse(BaseModel):
    reel_url: str
    ai_visual_fake_score: Optional[float]
    visual_verdict: str
    transcript: str
    vlm_device: str
    vlm_findings: VLMFindings
    fact_checks: List[ClaimVerification] = Field(default_factory=list)
    capability_warnings: List[str] = Field(default_factory=list)