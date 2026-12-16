import pytest

from scripts import setup_models


def test_setup_models_skips_complete_artifacts(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    whisper_path = models_root / "whisper"
    qwen_path = models_root / "qwen" / "model.gguf"
    detector_path.mkdir(parents=True)
    whisper_path.mkdir(parents=True)
    qwen_path.parent.mkdir(parents=True)

    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        (detector_path / name).write_text("complete", encoding="utf-8")
    (whisper_path / "base.pt").write_bytes(b"complete")
    qwen_path.write_bytes(b"complete")

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))
    monkeypatch.setenv("WHISPER_DOWNLOAD_ROOT", str(whisper_path))
    monkeypatch.setenv("WHISPER_MODEL", "base")
    monkeypatch.setenv("QWEN_GGUF_PATH", str(qwen_path))
    monkeypatch.setenv("QWEN_GGUF_REPO_ID", "example/qwen")
    monkeypatch.setenv("QWEN_GGUF_FILENAME", "model.gguf")

    def fail_download(*args, **kwargs):
        raise AssertionError("complete artifacts must not be downloaded again")

    monkeypatch.setattr(setup_models, "snapshot_download", fail_download)
    monkeypatch.setattr(setup_models, "hf_hub_download", fail_download)
    monkeypatch.setattr(setup_models.whisper, "load_model", fail_download)

    setup_models.main()

    assert (models_root / ".models-ready").is_file()


def test_failed_provisioning_removes_stale_readiness_marker(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    marker_path = models_root / ".models-ready"
    detector_path.mkdir(parents=True)
    marker_path.write_text("stale", encoding="utf-8")

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))

    def fail_download(*args, **kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(setup_models, "snapshot_download", fail_download)

    with pytest.raises(RuntimeError, match="download failed"):
        setup_models.main()

    assert not marker_path.exists()
