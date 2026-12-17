import pytest
import requests

from app.gemini_client import GeminiChatClient


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def test_gemini_client_maps_generate_content_to_chat_completion(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"ok": true}'}]
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("app.gemini_client.requests.post", fake_post)
    client = GeminiChatClient("secret-test-key", model="gemini-test")

    response = client.create_chat_completion(
        messages=[{"role": "user", "content": "Return JSON"}],
        temperature=0.0,
        max_tokens=20,
        response_format={"type": "json_object"},
    )

    assert response["choices"][0]["message"]["content"] == '{"ok": true}'
    assert captured["url"].endswith("/gemini-test:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "secret-test-key"
    assert captured["json"]["generationConfig"]["responseMimeType"] == (
        "application/json"
    )
    assert captured["json"]["contents"][0]["role"] == "user"


def test_gemini_client_from_env_requires_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert GeminiChatClient.from_env() is None

    monkeypatch.setenv("GEMINI_API_KEY", "configured-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-configured")
    client = GeminiChatClient.from_env()

    assert client is not None
    assert client.model == "gemini-configured"
    assert client.api_key == "configured-key"


def test_gemini_client_rejects_an_empty_candidate_list():
    with pytest.raises(RuntimeError, match="no response candidates"):
        GeminiChatClient._response_text({"candidates": []})


def test_gemini_client_bounds_timeout_attempts_and_retries(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs)
        raise requests.Timeout("simulated timeout")

    monkeypatch.setattr("app.gemini_client.requests.post", fake_post)
    monkeypatch.setattr("app.gemini_client.time.sleep", lambda _seconds: None)
    client = GeminiChatClient("secret-test-key", timeout=3, max_retries=1)

    with pytest.raises(RuntimeError, match="Gemini request failed"):
        client.create_chat_completion(
            messages=[{"role": "user", "content": "Return JSON"}]
        )

    assert len(calls) == 2
    assert all(call["timeout"] == 3 for call in calls)


def test_gemini_readiness_rejects_an_unusable_model(monkeypatch):
    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse({}, status_code=403)

    monkeypatch.setattr("app.gemini_client.requests.get", fake_get)
    client = GeminiChatClient("secret-test-key", model="gemini-test")

    assert client.is_ready() is False
    assert captured["url"].endswith("/models/gemini-test")
    assert captured["headers"]["x-goog-api-key"] == "secret-test-key"


def test_gemini_readiness_can_be_forced_after_a_cached_failure(monkeypatch):
    statuses = iter([403, 200])
    monkeypatch.setattr(
        "app.gemini_client.requests.get",
        lambda *args, **kwargs: FakeResponse({}, status_code=next(statuses)),
    )
    client = GeminiChatClient("secret-test-key", model="gemini-test")

    assert client.is_ready() is False
    assert client.is_ready(force=True) is True
