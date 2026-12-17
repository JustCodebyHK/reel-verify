from app import fact_checker


def test_fact_checker_reports_a_verification_model_failure(monkeypatch):
    monkeypatch.setattr(
        fact_checker,
        "verify_claims_active",
        lambda claims, llm=None: [
            {
                "claim": claims[0],
                "status": "Insufficient Evidence (Confidence: 0%)",
                "evidence_backed": False,
                "confidence": 0.0,
                "reasoning": "The verification model is unavailable.",
                "sources": [],
                "provider_failed": True,
            }
        ],
    )

    verifications, warnings = fact_checker.verify_claims_with_warnings(
        ["A test claim"]
    )

    assert len(verifications) == 1
    assert verifications[0].status.startswith("Insufficient Evidence")
    assert any("verification model" in warning.lower() for warning in warnings)
