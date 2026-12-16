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


def test_missing_gguf_model_remains_disabled(monkeypatch, tmp_path):
    class FakeLlama:
        def __init__(self, **kwargs):
            raise AssertionError("missing GGUF must not be loaded")

    monkeypatch.setattr(vlm_analyzer, "Llama", FakeLlama)

    analyzer = VLMContextAnalyzer(model_path=str(tmp_path / "missing.gguf"))

    assert analyzer.ensure_loaded() is None
    assert analyzer.llm is None
