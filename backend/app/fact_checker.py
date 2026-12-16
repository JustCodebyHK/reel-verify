"""
Active Fact-Checker using Verification Engine
Replaces passive Google Fact Check API with active web verification.
"""
import os
from typing import List
from .schemas import ClaimVerification
from .verification_engine import verify_claims_active
from .vlm_analyzer import VLMContextAnalyzer


# Global LLM instance (shared with VLM analyzer)
_verification_llm = None


def set_verification_llm(llm):
    """Set the LLM instance for verification (called from main.py)."""
    global _verification_llm
    _verification_llm = llm


def verify_claims(claims: List[str]) -> List[ClaimVerification]:
    """
    Actively verify claims by searching web and using LLM reasoning.
    Replaces passive Google Fact Check API lookup.
    """
    if not claims:
        return []
    
    print(f"[Verification Engine] Verifying {len(claims)} claims...")
    
    try:
        results = verify_claims_active(claims, llm=_verification_llm)
        
        verifications = []
        for r in results:
            # Extract source info for the response
            source_title = None
            source_url = None
            if r.get("sources"):
                source_title = r["sources"][0].get("title")
                source_url = r["sources"][0].get("url")
            
            verifications.append(ClaimVerification(
                claim=r["claim"],
                status=r["status"],
                source_title=source_title,
                source_url=source_url
            ))
        
        print(f"[Verification Engine] Completed {len(verifications)} verifications")
        return verifications
        
    except Exception as e:
        print(f"[Verification Engine] Error: {e}")
        # Fallback to basic response
        return [
            ClaimVerification(
                claim=claim,
                status="Verification Error",
                source_title=None,
                source_url=None
            )
            for claim in claims
        ]


# Backwards compatibility - old Google Fact Check function
def _query_google_fact_check(claim: str) -> ClaimVerification:
    """Legacy function - kept for backwards compatibility."""
    return ClaimVerification(
        claim=claim,
        status="Legacy: Use active verification engine",
        source_title=None,
        source_url=None
    )