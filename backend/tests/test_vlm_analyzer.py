from app import vlm_analyzer
from app.vlm_analyzer import VLMContextAnalyzer


def test_gguf_model_is_loaded_lazily_and_retried(monkeypatch, tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"complete")
    calls = []

    class FakeLlama:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(vlm_analyzer, "Llama", FakeLlama)

    analyzer = VLMContextAnalyzer(model_path=str(model_path))

    assert analyzer.llm is None
    assert analyzer.is_enabled() is True
    assert analyzer.is_provisioned() is True

    llm = analyzer.ensure_loaded()

    assert llm is analyzer.llm
    assert len(calls) == 1
    assert analyzer.ensure_loaded() is llm
    assert len(calls) == 1


def test_unready_hosted_provider_is_not_returned_as_a_loaded_model():
    class UnreadyProvider:
        backend_name = "gemini"

        def is_ready(self, force=False):
            return False

    analyzer = VLMContextAnalyzer(llm=UnreadyProvider())

    assert analyzer.is_provisioned() is False
    assert analyzer.ensure_loaded() is None


def test_missing_gguf_model_remains_disabled(monkeypatch, tmp_path):
    class FakeLlama:
        def __init__(self, **kwargs):
            raise AssertionError("missing GGUF must not be loaded")

    monkeypatch.setattr(vlm_analyzer, "Llama", FakeLlama)

    analyzer = VLMContextAnalyzer(model_path=str(tmp_path / "missing.gguf"))

    assert analyzer.ensure_loaded() is None
    assert analyzer.llm is None


def test_hosted_provider_is_ready_without_a_local_gguf(monkeypatch):
    class HostedLLM:
        backend_name = "gemini"

        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(vlm_analyzer, "Llama", None)
    monkeypatch.delenv("QWEN_GGUF_PATH", raising=False)
    provider = HostedLLM()

    analyzer = VLMContextAnalyzer(model_path="", llm=provider)

    assert analyzer.device == "hosted"
    assert analyzer.backend_name == "gemini"
    assert analyzer.is_enabled() is True
    assert analyzer.is_provisioned() is True
    assert analyzer.ensure_loaded() is provider
    assert analyzer.llm is provider


def test_claim_extraction_works_without_visual_frames(monkeypatch):
    class HostedLLM:
        backend_name = "gemini"

        def create_chat_completion(self, **kwargs):
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"extracted_claims":["The sky is blue."],'
                                '"summary":"A transcript-only assessment."}'
                            )
                        }
                    }
                ]
            }

    monkeypatch.delenv("QWEN_GGUF_PATH", raising=False)
    analyzer = VLMContextAnalyzer(model_path="", llm=HostedLLM())

    findings = analyzer.analyze(None, "The sky is blue.")

    assert findings.extracted_claims == ["The sky is blue."]
    assert findings.summary == "A transcript-only assessment."
