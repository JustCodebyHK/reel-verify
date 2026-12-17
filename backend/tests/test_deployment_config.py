from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_render_waits_for_local_startup_without_using_external_readiness():
    render_yaml = (REPOSITORY_ROOT / "render.yaml").read_text(encoding="utf-8")

    assert "healthCheckPath: /startup-ready" in render_yaml
    assert "healthCheckPath: /ready" not in render_yaml
    assert "healthCheckPath: /health" not in render_yaml


def test_cloud_image_bounds_hosted_model_latency():
    dockerfile = (
        REPOSITORY_ROOT / "backend" / "Dockerfile"
    ).read_text(encoding="utf-8")

    assert "GEMINI_TIMEOUT_SECONDS=20" in dockerfile
    assert "GEMINI_MAX_RETRIES=1" in dockerfile
