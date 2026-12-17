from app import verification_engine
from app.verification_engine import VerificationEngine
from app.web_sources import _google_fact_check_sources, _wikipedia_sources


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_wikipedia_source_parser_returns_citable_extract(monkeypatch):
    payload = {
        "query": {
            "pages": {
                "42": {
                    "index": 1,
                    "title": "Neil Armstrong",
                    "fullurl": "https://en.wikipedia.org/wiki/Neil_Armstrong",
                    "extract": "Neil Armstrong was the first person to walk on the Moon.",
                }
            }
        }
    }
    monkeypatch.setattr(
        "app.web_sources.requests.get",
        lambda *args, **kwargs: FakeResponse(payload),
    )

    sources = _wikipedia_sources("first person on the Moon", limit=3)

    assert len(sources) == 1
    assert sources[0].title == "Wikipedia: Neil Armstrong"
    assert sources[0].url.endswith("Neil_Armstrong")
    assert "first person" in sources[0].snippet


def test_google_fact_check_key_is_sent_as_a_header(monkeypatch):
    captured = {}

    class EmptyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"claims": []}

    def fake_get(url, **kwargs):
        captured.update(kwargs)
        return EmptyResponse()

    monkeypatch.setenv("GOOGLE_FACTCHECK_API_KEY", "secret-test-key")
    monkeypatch.setattr("app.web_sources.requests.get", fake_get)

    sources = _google_fact_check_sources("a test claim", limit=2)

    assert sources == []
    assert captured["headers"]["X-Goog-Api-Key"] == "secret-test-key"
    assert "key" not in captured["params"]
    assert "secret-test-key" not in str(captured["params"])


def test_llm_verification_uses_retrieved_evidence(monkeypatch):
    captured = {}

    class FakeLLM:
        def create_chat_completion(self, **kwargs):
            captured.update(kwargs)
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict":"Verified","confidence":0.91,'
                                '"reasoning":"The source confirms it [S1]."}'
                            )
                        }
                    }
                ]
            }

    source = {
        "title": "Neil Armstrong",
        "url": "https://en.wikipedia.org/wiki/Neil_Armstrong",
        "snippet": "He was the first person to walk on the Moon.",
        "publisher": "Wikipedia",
        "credibility_score": 0.65,
        "rating": None,
    }
    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: [source]
    )

    result = VerificationEngine(llm=FakeLLM()).verify_claim(
        "Neil Armstrong was the first person on the Moon."
    )

    assert result.verdict == "Verified"
    assert result.evidence_backed is True
    assert result.confidence == 0.91
    assert result.sources == [source]
    assert "Neil Armstrong" in captured["messages"][0]["content"]


def test_llm_verification_requires_a_valid_source_citation(monkeypatch):
    class UncitedLLM:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict":"Verified","confidence":0.88,'
                                '"reasoning":"The retrieved page appears to confirm it."}'
                            )
                        }
                    }
                ]
            }

    source = {
        "title": "Neil Armstrong",
        "url": "https://en.wikipedia.org/wiki/Neil_Armstrong",
        "snippet": "He was the first person to walk on the Moon.",
        "publisher": "Wikipedia",
        "credibility_score": 0.65,
        "rating": None,
    }
    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: [source]
    )

    result = VerificationEngine(llm=UncitedLLM()).verify_claim(
        "Neil Armstrong was the first person on the Moon."
    )

    assert result.verdict == "Insufficient Evidence"
    assert result.evidence_backed is False
    assert result.confidence == 0.5
    assert "not linked to the verdict" in result.reasoning


def test_llm_verification_rejects_an_invalid_source_citation(monkeypatch):
    class InvalidCitationLLM:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict":"Verified","confidence":0.9,'
                                '"reasoning":"An invented source confirms it [S9]."}'
                            )
                        }
                    }
                ]
            }

    source = {
        "title": "Neil Armstrong",
        "url": "https://en.wikipedia.org/wiki/Neil_Armstrong",
        "snippet": "He was the first person to walk on the Moon.",
        "publisher": "Wikipedia",
        "credibility_score": 0.65,
        "rating": None,
    }
    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: [source]
    )

    result = VerificationEngine(llm=InvalidCitationLLM()).verify_claim(
        "Neil Armstrong was the first person on the Moon."
    )

    assert result.verdict == "Insufficient Evidence"
    assert result.evidence_backed is False
    assert "[invalid source reference removed]" in result.reasoning


def test_llm_verification_accepts_a_grouped_source_citation(monkeypatch):
    class GroupedCitationLLM:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict":"Verified","confidence":0.9,'
                                '"reasoning":"Both sources confirm it [S1, S2]."}'
                            )
                        }
                    }
                ]
            }

    sources = [
        {
            "title": "First source",
            "url": "https://example.test/first",
            "snippet": "The first source confirms the claim.",
            "publisher": "Example",
            "credibility_score": 0.7,
            "rating": None,
        },
        {
            "title": "Second source",
            "url": "https://example.test/second",
            "snippet": "The second source confirms the claim.",
            "publisher": "Example",
            "credibility_score": 0.7,
            "rating": None,
        },
    ]
    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: sources
    )

    result = VerificationEngine(llm=GroupedCitationLLM()).verify_claim(
        "A supported claim"
    )

    assert result.verdict == "Verified"
    assert result.evidence_backed is True
    assert "[S1, S2]" in result.reasoning


def test_llm_verification_without_sources_cannot_mark_claim_verified(monkeypatch):
    class OverconfidentLLM:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"verdict":"Verified","confidence":0.99,'
                                '"reasoning":"Internal model knowledge."}'
                            )
                        }
                    }
                ]
            }

    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: []
    )

    result = VerificationEngine(llm=OverconfidentLLM()).verify_claim(
        "A test claim"
    )

    assert result.verdict == "Insufficient Evidence"
    assert result.evidence_backed is False
    assert result.confidence == 0.5
    assert "No external evidence" in result.reasoning


def test_llm_verification_falls_back_when_response_is_invalid(monkeypatch):
    class InvalidLLM:
        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "not-json"}}]}

    monkeypatch.setattr(
        verification_engine, "find_evidence", lambda query, limit=4: []
    )

    result = VerificationEngine(llm=InvalidLLM()).verify_claim("A test claim")

    assert result.verdict == "Insufficient Evidence"
    assert result.confidence == 0.0
    assert result.provider_failed is True
