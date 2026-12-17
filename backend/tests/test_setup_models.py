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
    monkeypatch.setenv("VISION_BACKEND", "transformers")
    monkeypatch.setenv("AUDIO_BACKEND", "whisper")
    monkeypatch.setenv("LLM_PROVIDER", "local")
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

    setup_models.main()

    assert (models_root / ".models-ready").is_file()


def test_failed_provisioning_removes_stale_readiness_marker(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    marker_path = models_root / ".models-ready"
    detector_path.mkdir(parents=True)
    marker_path.write_text("stale", encoding="utf-8")

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("VISION_BACKEND", "transformers")
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))

    def fail_download(*args, **kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(setup_models, "snapshot_download", fail_download)

    with pytest.raises(RuntimeError, match="download failed"):
        setup_models.main()

    assert not marker_path.exists()
    assert (models_root / ".models-failed").is_file()


def test_cloud_profile_provisions_onnx_and_faster_whisper(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    whisper_path = models_root / "whisper"
    calls = []

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("VISION_BACKEND", "onnx")
    monkeypatch.setenv("AUDIO_BACKEND", "faster-whisper")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))
    monkeypatch.setenv("WHISPER_DOWNLOAD_ROOT", str(whisper_path))
    monkeypatch.setenv("AI_IMAGE_DETECTOR_SHA256", "")
    monkeypatch.setenv("FASTER_WHISPER_SHA256", "")

    def fake_snapshot(repo_id, local_dir, allow_patterns=None, revision=None):
        calls.append((repo_id, local_dir, allow_patterns))
        target = setup_models.Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        if "SigLIP" in repo_id:
            (target / "config.json").write_text("{}", encoding="utf-8")
            (target / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            model_path = target / "onnx" / "model_quantized.onnx"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(b"complete")
        else:
            for name in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
                (target / name).write_bytes(b"complete")

    monkeypatch.setattr(setup_models, "snapshot_download", fake_snapshot)

    setup_models.main()

    assert [call[0] for call in calls] == [
        "neilxxx/ai-vs-human-SigLIP-ONNX",
        "Systran/faster-whisper-tiny",
    ]
    assert (models_root / ".models-ready").is_file()


def test_cloud_profile_retries_a_transient_optional_model_failure(
    monkeypatch, tmp_path
):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    detector_path.mkdir(parents=True)
    attempts = []

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("RUNTIME_PROFILE", "cloud")
    monkeypatch.setenv("VISION_BACKEND", "onnx")
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))
    monkeypatch.setenv("AI_IMAGE_DETECTOR_SHA256", "")
    monkeypatch.setenv("MODEL_PROVISIONING_RETRIES", "3")
    monkeypatch.setattr(setup_models, "_provision_whisper", lambda *args: None)
    monkeypatch.setattr(setup_models, "_provision_llm", lambda *args: None)
    monkeypatch.setattr(setup_models.time, "sleep", lambda _seconds: None)

    def flaky_snapshot(repo_id, local_dir, allow_patterns=None, revision=None):
        attempts.append(repo_id)
        if len(attempts) == 1:
            raise RuntimeError("temporary network failure")
        target = setup_models.Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        (target / "preprocessor_config.json").write_text("{}", encoding="utf-8")
        model_path = target / "onnx" / "model_quantized.onnx"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"complete")

    monkeypatch.setattr(setup_models, "snapshot_download", flaky_snapshot)

    setup_models.main()

    assert len(attempts) == 2
    assert (models_root / ".models-ready").is_file()


def test_corrupt_baked_detector_is_downloaded_again(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    detector_path = models_root / "detector"
    model_path = detector_path / "onnx" / "model_quantized.onnx"
    model_path.parent.mkdir(parents=True)
    (detector_path / "config.json").write_text("{}", encoding="utf-8")
    (detector_path / "preprocessor_config.json").write_text(
        "{}", encoding="utf-8"
    )
    model_path.write_bytes(b"corrupt")
    downloads = []

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("RUNTIME_PROFILE", "cloud")
    monkeypatch.setenv("VISION_BACKEND", "onnx")
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(detector_path))
    monkeypatch.setenv(
        "AI_IMAGE_DETECTOR_SHA256",
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
    )
    monkeypatch.setenv("FASTER_WHISPER_SHA256", "")
    monkeypatch.setattr(setup_models, "_provision_whisper", lambda *args: None)
    monkeypatch.setattr(setup_models, "_provision_llm", lambda *args: None)

    def fake_snapshot(repo_id, local_dir, allow_patterns=None, revision=None):
        downloads.append(repo_id)
        target = setup_models.Path(local_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        (target / "preprocessor_config.json").write_text(
            "{}", encoding="utf-8"
        )
        model = target / "onnx" / "model_quantized.onnx"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"hello")

    monkeypatch.setattr(setup_models, "snapshot_download", fake_snapshot)

    setup_models.main()

    assert downloads == ["neilxxx/ai-vs-human-SigLIP-ONNX"]
    assert model_path.read_bytes() == b"hello"
    assert (models_root / ".models-ready").is_file()


def test_cloud_profile_requires_gemini_key(monkeypatch, tmp_path):
    models_root = tmp_path / "models"
    models_root.mkdir()

    monkeypatch.setenv("MODELS_ROOT", str(models_root))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        setup_models._provision_llm(models_root, "gemini")
