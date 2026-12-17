import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app.main import app
from app.schemas import VLMFindings


def test_verify_reel_returns_429_when_capacity_is_full(monkeypatch):
    monkeypatch.setattr(
        main_module,
        "download_reel",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("download must not start when capacity is full")
        ),
    )
    assert main_module._verification_slots.acquire(blocking=False)
    try:
        response = TestClient(app).post(
            "/verify-reel",
            json={"url": "https://www.instagram.com/reel/test123/"},
        )
    finally:
        main_module._verification_slots.release()

    assert response.status_code == 429


def test_verify_reel_runs_pipeline_and_ignores_client_cookie_paths(
    monkeypatch, tmp_path
):
    video_path = tmp_path / "reel.mp4"
    video_path.write_bytes(b"test-video")
    captured = {}

    def fake_download(url, cookies_path=None):
        captured["url"] = url
        captured["cookies_path"] = cookies_path
        return str(video_path)

    monkeypatch.delenv("INSTAGRAM_COOKIES_PATH", raising=False)
    monkeypatch.setattr(main_module, "download_reel", fake_download)
    monkeypatch.setattr(
        main_module.forensics_engine,
        "extract_keyframes",
        lambda *args, **kwargs: (
            [Image.new("RGB", (8, 8))],
            [np.zeros((8, 8, 3), dtype=np.uint8)],
        ),
    )
    monkeypatch.setattr(
        main_module.forensics_engine,
        "score_ai_generation",
        lambda frames: (0.1, "Likely authentic footage"),
    )
    monkeypatch.setattr(
        main_module.transcriber,
        "transcribe",
        lambda path: "A verified test transcript.",
    )
    monkeypatch.setattr(
        main_module.vlm_analyzer,
        "analyze",
        lambda *args, **kwargs: VLMFindings(
            summary="A test summary.",
            extracted_claims=[],
        ),
    )
    monkeypatch.setattr(
        main_module,
        "verify_claims_with_warnings",
        lambda claims: ([], []),
    )

    response = TestClient(app).post(
        "/verify-reel",
        json={
            "url": "https://www.instagram.com/reel/test123/",
            "cookies_path": "/etc/passwd",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["transcript"] == "A verified test transcript."
    assert payload["vlm_findings"]["summary"] == "A test summary."
    assert captured["url"] == "https://www.instagram.com/reel/test123/"
    assert captured["cookies_path"] is None
