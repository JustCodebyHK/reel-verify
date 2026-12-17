from fastapi.testclient import TestClient

import app.main as main_module
from app.main import _is_valid_instagram_url, app


def test_health_endpoint_starts_without_optional_models():
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "llm_enabled" in payload
    assert "llm_backend" in payload
    assert "vision_backend" in payload
    assert "audio_backend" in payload


def test_startup_readiness_is_local_and_reports_provisioning_state(monkeypatch):
    monkeypatch.setattr(main_module, "_model_provisioning_failed", lambda: False)
    monkeypatch.setattr(main_module, "_model_provisioning_complete", lambda: False)

    response = TestClient(app).get("/startup-ready")

    assert response.status_code == 503
    assert response.json()["detail"] == {"status": "starting"}


def test_startup_readiness_reports_a_fatal_provisioning_failure(monkeypatch):
    monkeypatch.setattr(main_module, "_model_provisioning_failed", lambda: True)
    monkeypatch.setattr(main_module, "_model_provisioning_complete", lambda: False)

    response = TestClient(app).get("/startup-ready")

    assert response.status_code == 503
    assert response.json()["detail"] == {"status": "startup_failed"}


def test_startup_readiness_succeeds_without_contacting_the_llm(monkeypatch):
    monkeypatch.setattr(main_module, "_model_provisioning_failed", lambda: False)
    monkeypatch.setattr(main_module, "_model_provisioning_complete", lambda: True)
    monkeypatch.setattr(
        main_module.forensics_engine, "is_provisioned", lambda: True
    )
    monkeypatch.setattr(
        main_module.transcriber, "is_provisioned", lambda: True
    )

    def fail_external_check(*args, **kwargs):
        raise AssertionError("Startup readiness must not contact Gemini")

    monkeypatch.setattr(
        main_module.vlm_analyzer, "is_provisioned", fail_external_check
    )

    response = TestClient(app).get("/startup-ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "started",
        "checks": {
            "provisioning_complete": True,
            "vision_model": True,
            "whisper_model": True,
        },
    }


def test_readiness_endpoint_reports_missing_models(monkeypatch):
    monkeypatch.setattr(main_module.vlm_analyzer, "llm", None)
    monkeypatch.setattr(main_module.vlm_analyzer, "is_enabled", lambda: False)
    monkeypatch.setattr(
        main_module.vlm_analyzer, "is_provisioned", lambda: False
    )
    monkeypatch.setattr(
        main_module.forensics_engine, "is_provisioned", lambda: False
    )
    monkeypatch.setattr(
        main_module.transcriber, "is_provisioned", lambda: False
    )
    monkeypatch.setattr(
        main_module, "_model_provisioning_complete", lambda: False
    )

    response = TestClient(app).get("/ready")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["status"] == "not_ready"
    assert detail["checks"] == {
        "llm_enabled": False,
        "llm_model": False,
        "vision_model": False,
        "whisper_model": False,
        "provisioning_complete": False,
    }


def test_readiness_does_not_load_llm_before_provisioning_completes(monkeypatch):
    monkeypatch.setattr(
        main_module, "_model_provisioning_complete", lambda: False
    )

    def fail_load():
        raise AssertionError("LLM must not load before provisioning completes")

    monkeypatch.setattr(main_module.vlm_analyzer, "ensure_loaded", fail_load)

    response = TestClient(app).get("/ready")

    assert response.status_code == 503


def test_readiness_endpoint_succeeds_when_models_are_available(monkeypatch):
    monkeypatch.setattr(main_module.vlm_analyzer, "llm", object())
    monkeypatch.setattr(main_module.vlm_analyzer, "is_enabled", lambda: True)
    monkeypatch.setattr(
        main_module.vlm_analyzer, "is_provisioned", lambda: True
    )
    monkeypatch.setattr(
        main_module.forensics_engine, "is_provisioned", lambda: True
    )
    monkeypatch.setattr(
        main_module.transcriber, "is_provisioned", lambda: True
    )
    monkeypatch.setattr(
        main_module, "_model_provisioning_complete", lambda: True
    )

    response = TestClient(app).get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"]["provisioning_complete"] is True
    assert response.json()["checks"]["llm_model"] is True


def test_instagram_url_validation_accepts_only_reel_and_post_urls():
    assert _is_valid_instagram_url(
        "https://www.instagram.com/reel/abc123/?igshid=test"
    )
    assert _is_valid_instagram_url("https://instagram.com/p/abc123/")

    assert not _is_valid_instagram_url("https://evilinstagram.com/reel/abc123/")
    assert not _is_valid_instagram_url("https://instagram.com.evil.test/reel/abc123/")
    assert not _is_valid_instagram_url("https://instagram.com/stories/example/")
    assert not _is_valid_instagram_url("javascript:alert(1)")


def test_verify_reel_rejects_non_instagram_urls_before_downloading():
    response = TestClient(app).post(
        "/verify-reel",
        json={"url": "https://evilinstagram.com/reel/abc123/"},
    )

    assert response.status_code == 400
