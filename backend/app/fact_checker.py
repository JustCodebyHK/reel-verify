"""
Fact-check adapter for the active verification engine.

The engine evaluates extracted claims with the configured language model and
external evidence. Concrete verdicts with valid retrieved-source citations
are evidence-backed model assessments and should still be presented with their
citations and confidence.
"""
from typing import List
from .schemas import ClaimVerification, VerificationSource
from .verification_engine import verify_claims_active


# Global LLM instance (shared with VLM analyzer). A provider may be used so a
# model provisioned after process startup can be loaded lazily on first use.
_verification_llm = None
_verification_llm_provider = None


def set_verification_llm(llm):
    """Set the LLM instance or a zero-argument provider for verification."""
    global _verification_llm, _verification_llm_provider
    if callable(llm) and not hasattr(llm, "create_chat_completion"):
        _verification_llm_provider = llm
        _verification_llm = None
    else:
        _verification_llm = llm
        _verification_llm_provider = None


def _resolve_verification_llm():
    if _verification_llm_provider is not None:
        return _verification_llm_provider()
    return _verification_llm


def verify_claims_with_warnings(
    claims: List[str],
) -> tuple[List[ClaimVerification], List[str]]:
    """Evaluate claims and report any loss of model-backed assessment."""
    if not claims:
        return [], []

    print(f"[Verification Engine] Verifying {len(claims)} claims...")

    try:
        results = verify_claims_active(
            claims, llm=_resolve_verification_llm()
        )

        verifications = []
        provider_failed = False
        for r in results:
            sources = [
                VerificationSource(**source)
                for source in r.get("sources", [])
                if isinstance(source, dict)
            ]
            source_title = sources[0].title if sources else None
            source_url = sources[0].url if sources else None
            provider_failed = provider_failed or bool(
                r.get("provider_failed", False)
            )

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

        warnings = []
        if provider_failed:
            warnings.append(
                "The verification model could not assess one or more claims; "
                "those results are shown as Insufficient Evidence."
            )

        print(f"[Verification Engine] Completed {len(verifications)} verifications")
        return verifications, warnings

    except Exception as e:
        print(f"[Verification Engine] Error: {e}")
        verifications = [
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
        return verifications, [
            "The verification engine could not assess the extracted claims."
        ]


def verify_claims(claims: List[str]) -> List[ClaimVerification]:
    """Evaluate extracted claims with the active verification engine."""
    verifications, _warnings = verify_claims_with_warnings(claims)
    return verifications


# Backwards compatibility - old Google Fact Check function
def _query_google_fact_check(claim: str) -> ClaimVerification:
    """Legacy function - kept for backwards compatibility."""
    return ClaimVerification(
        claim=claim,
        status="Legacy: Use active verification engine",
        source_title=None,
        source_url=None
    )