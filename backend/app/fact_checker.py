"""
Fact-check adapter for the active verification engine.

The engine evaluates extracted claims with the configured local LLM and
external evidence. Its results are evidence-backed model assessments and
should still be presented with their citations and confidence.
"""
from typing import List
from .schemas import ClaimVerification, VerificationSource
from .verification_engine import verify_claims_active


# Global LLM instance (shared with VLM analyzer)
_verification_llm = None


def set_verification_llm(llm):
    """Set the LLM instance for verification (called from main.py)."""
    global _verification_llm
    _verification_llm = llm


def verify_claims(claims: List[str]) -> List[ClaimVerification]:
    """Evaluate extracted claims with the active verification engine."""
    if not claims:
        return []
    
    print(f"[Verification Engine] Verifying {len(claims)} claims...")
    
    try:
        results = verify_claims_active(claims, llm=_verification_llm)
        
        verifications = []
        for r in results:
            sources = [
                VerificationSource(**source)
                for source in r.get("sources", [])
                if isinstance(source, dict)
            ]
            source_title = sources[0].title if sources else None
            source_url = sources[0].url if sources else None

            verifications.append(ClaimVerification(
                claim=r["claim"],
                status=r["status"],
                evidence_backed=bool(r.get("evidence_backed", False)),
                confidence=r.get("confidence"),
                reasoning=r.get("reasoning"),
                source_title=source_title,
                source_url=source_url,
                sources=sources,
            ))
        
        print(f"[Verification Engine] Completed {len(verifications)} verifications")
        return verifications
        
    except Exception as e:
        print(f"[Verification Engine] Error: {e}")
        # Fallback to basic response
        return [
            ClaimVerification(
                claim=claim,
                status="Insufficient Evidence",
                confidence=0.0,
                reasoning=(
                    "The verification engine could not complete this assessment."
                ),
                source_title=None,
                source_url=None,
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