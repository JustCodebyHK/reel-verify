"""Provision the models used by the backend.

The script is idempotent so Render can run it from the service start command.
Local development can also invoke it manually. The cloud profile uses a
quantized ONNX detector, Faster Whisper Tiny, and a hosted Gemini model so the
service fits Render's free 512 MB instance.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


DEFAULT_ONNX_REPO_ID = "neilxxx/ai-vs-human-SigLIP-ONNX"
DEFAULT_ONNX_FILENAME = "onnx/model_quantized.onnx"
DEFAULT_ONNX_REVISION = "dd89749ee94a9e78ef6d80c7c856e0d8d1f1c46c"
DEFAULT_ONNX_SHA256 = (
    "04b8b2e450d979d961bbe99cf60491643b897b0714f3baea01c28b540e28fef2"
)
DEFAULT_FASTER_WHISPER_REPO_ID = "Systran/faster-whisper-tiny"
DEFAULT_FASTER_WHISPER_REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"
DEFAULT_FASTER_WHISPER_SHA256 = (
    "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"
)


def _has_content(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(path: Path, expected: str, label: str) -> None:
    if not expected:
        return
    actual = _sha256(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"{label} checksum mismatch")


def _checksum_matches(path: Path, expected: str) -> bool:
    if not expected:
        return _has_content(path)
    return _has_content(path) and _sha256(path).lower() == expected.lower()


def _detector_expected_sha256(repo_id: str, revision: str) -> str:
    if "AI_IMAGE_DETECTOR_SHA256" in os.environ:
        return os.environ["AI_IMAGE_DETECTOR_SHA256"].strip()
    if repo_id == DEFAULT_ONNX_REPO_ID and revision == DEFAULT_ONNX_REVISION:
        return DEFAULT_ONNX_SHA256
    return ""


def _whisper_expected_sha256(repo_id: str, revision: str) -> str:
    if "FASTER_WHISPER_SHA256" in os.environ:
        return os.environ["FASTER_WHISPER_SHA256"].strip()
    if (
        repo_id == DEFAULT_FASTER_WHISPER_REPO_ID
        and revision == DEFAULT_FASTER_WHISPER_REVISION
    ):
        return DEFAULT_FASTER_WHISPER_SHA256
    return ""


def _detector_is_complete(detector_path: Path, backend: str, onnx_filename: str) -> bool:
    if backend == "onnx":
        required_files = (
            "config.json",
            "preprocessor_config.json",
            onnx_filename,
        )
    else:
        required_files = (
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        )
    return all(_has_content(detector_path / name) for name in required_files)


def _faster_whisper_is_complete(whisper_path: Path) -> bool:
    return all(
        _has_content(whisper_path / name)
        for name in ("model.bin", "tokenizer.json", "vocabulary.txt")
    )


def _provisioning_attempts() -> int:
    try:
        return max(1, int(os.getenv("MODEL_PROVISIONING_RETRIES", "3")))
    except ValueError:
        return 3


def _provision_optional(label: str, provisioner) -> bool:
    """Retry an optional cloud capability before allowing degraded mode."""
    attempts = _provisioning_attempts()
    for attempt in range(1, attempts + 1):
        try:
            provisioner()
            return True
        except Exception as exc:
            print(
                f"WARNING: {label} provisioning attempt {attempt}/{attempts} "
                f"failed (type={type(exc).__name__})."
            )
            if attempt < attempts:
                time.sleep(min(5, 2 ** (attempt - 1)))
    return False


def _ready_marker_path(models_root: Path) -> Path:
    return Path(
        os.getenv("MODELS_READY_MARKER", str(models_root / ".models-ready"))
    )


def _failure_marker_path(models_root: Path) -> Path:
    return Path(
        os.getenv(
            "MODELS_FAILED_MARKER", str(models_root / ".models-failed")
        )
    )


def _clear_ready_marker(marker_path: Path) -> None:
    marker_path.unlink(missing_ok=True)


def _clear_failure_marker(marker_path: Path) -> None:
    marker_path.unlink(missing_ok=True)


def _write_failure_marker(marker_path: Path, error: Exception) -> None:
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = marker_path.with_name(f"{marker_path.name}.tmp")
    temporary_path.write_text(
        f"model provisioning failed ({type(error).__name__})\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, marker_path)


def _write_ready_marker(marker_path: Path) -> None:
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = marker_path.with_name(f"{marker_path.name}.tmp")
    temporary_path.write_text("model provisioning completed\n", encoding="utf-8")
    os.replace(temporary_path, marker_path)


def _provision_detector(detector_path: Path, backend: str) -> None:
    if backend == "onnx":
        onnx_filename = os.getenv(
            "AI_IMAGE_DETECTOR_ONNX_FILENAME", DEFAULT_ONNX_FILENAME
        )
        repo_id = os.getenv("AI_IMAGE_DETECTOR_REPO_ID", DEFAULT_ONNX_REPO_ID)
        revision = os.getenv("AI_IMAGE_DETECTOR_REVISION", DEFAULT_ONNX_REVISION)
        expected_sha256 = _detector_expected_sha256(repo_id, revision)
        model_path = detector_path / onnx_filename
        if _detector_is_complete(detector_path, backend, onnx_filename):
            if _checksum_matches(model_path, expected_sha256):
                print(f"[1/3] ONNX visual detector already present at {detector_path}")
                return
            print("[1/3] ONNX visual detector checksum mismatch; downloading again.")
            model_path.unlink(missing_ok=True)

        print(f"[1/3] Downloading ONNX visual detector from {repo_id}...")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(detector_path),
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                onnx_filename,
            ],
        )
        if not _detector_is_complete(detector_path, backend, onnx_filename):
            raise RuntimeError("ONNX visual detector provisioning is incomplete")
        _verify_sha256(model_path, expected_sha256, "ONNX visual detector")
        return

    if _detector_is_complete(detector_path, backend, ""):
        print(f"[1/3] AI visual detector already present at {detector_path}")
        return

    repo_id = os.getenv(
        "AI_IMAGE_DETECTOR_MODEL_ID", "Ateeqq/ai-vs-human-image-detector"
    )
    print(f"[1/3] Downloading AI-generated visual detector from {repo_id}...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(detector_path),
    )


def _provision_whisper(whisper_root: Path, backend: str) -> None:
    if backend == "faster-whisper":
        repo_id = os.getenv(
            "FASTER_WHISPER_MODEL_ID", DEFAULT_FASTER_WHISPER_REPO_ID
        )
        revision = os.getenv(
            "FASTER_WHISPER_REVISION", DEFAULT_FASTER_WHISPER_REVISION
        )
        expected_sha256 = _whisper_expected_sha256(repo_id, revision)
        model_path = whisper_root / "model.bin"
        if _faster_whisper_is_complete(whisper_root):
            if _checksum_matches(model_path, expected_sha256):
                print(f"[2/3] Faster Whisper model already present at {whisper_root}")
                return
            print("[2/3] Faster Whisper checksum mismatch; downloading again.")
            model_path.unlink(missing_ok=True)

        print(f"[2/3] Downloading Faster Whisper model from {repo_id}...")
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(whisper_root),
            allow_patterns=[
                "config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.txt",
            ],
        )
        if not _faster_whisper_is_complete(whisper_root):
            raise RuntimeError("Faster Whisper provisioning is incomplete")
        _verify_sha256(model_path, expected_sha256, "Faster Whisper model")
        return

    whisper_model = os.getenv("WHISPER_MODEL", "small")
    whisper_path = whisper_root / f"{whisper_model}.pt"
    if _has_content(whisper_path):
        print(f"[2/3] Whisper model already present at {whisper_path}")
        return

    import whisper

    print(f"[2/3] Downloading Whisper model '{whisper_model}'...")
    whisper.load_model(
        whisper_model,
        device="cpu",
        download_root=str(whisper_root),
    )


def _optional_model_paths() -> tuple[Path, Path, str, str]:
    models_root = Path(os.getenv("MODELS_ROOT", "./models"))
    detector_path = Path(
        os.getenv("AI_IMAGE_DETECTOR_PATH", str(models_root / "ai_image_detector"))
    )
    whisper_root = Path(
        os.getenv("WHISPER_DOWNLOAD_ROOT", str(models_root / "whisper"))
    )
    vision_backend = os.getenv("VISION_BACKEND", "transformers").strip().lower()
    audio_backend = os.getenv("AUDIO_BACKEND", "whisper").strip().lower()
    return detector_path, whisper_root, vision_backend, audio_backend


def _optional_models_complete(
    detector_path: Path,
    whisper_root: Path,
    vision_backend: str,
    audio_backend: str,
) -> tuple[bool, bool]:
    onnx_filename = os.getenv(
        "AI_IMAGE_DETECTOR_ONNX_FILENAME", DEFAULT_ONNX_FILENAME
    )
    detector_complete = _detector_is_complete(
        detector_path, vision_backend, onnx_filename
    )
    if detector_complete and vision_backend == "onnx":
        repo_id = os.getenv("AI_IMAGE_DETECTOR_REPO_ID", DEFAULT_ONNX_REPO_ID)
        revision = os.getenv("AI_IMAGE_DETECTOR_REVISION", DEFAULT_ONNX_REVISION)
        detector_complete = _checksum_matches(
            detector_path / onnx_filename,
            _detector_expected_sha256(repo_id, revision),
        )

    if audio_backend == "faster-whisper":
        whisper_complete = _faster_whisper_is_complete(whisper_root)
        if whisper_complete:
            repo_id = os.getenv(
                "FASTER_WHISPER_MODEL_ID", DEFAULT_FASTER_WHISPER_REPO_ID
            )
            revision = os.getenv(
                "FASTER_WHISPER_REVISION", DEFAULT_FASTER_WHISPER_REVISION
            )
            whisper_complete = _checksum_matches(
                whisper_root / "model.bin",
                _whisper_expected_sha256(repo_id, revision),
            )
    else:
        whisper_model = os.getenv("WHISPER_MODEL", "small")
        whisper_complete = _has_content(whisper_root / f"{whisper_model}.pt")
    return detector_complete, whisper_complete


def _repair_optional_models_once() -> tuple[bool, bool]:
    detector_path, whisper_root, vision_backend, audio_backend = (
        _optional_model_paths()
    )
    detector_path.mkdir(parents=True, exist_ok=True)
    whisper_root.mkdir(parents=True, exist_ok=True)

    detector_complete, whisper_complete = _optional_models_complete(
        detector_path, whisper_root, vision_backend, audio_backend
    )
    if not detector_complete:
        detector_complete = _provision_optional(
            "Optional visual detector repair",
            lambda: _provision_detector(detector_path, vision_backend),
        )
    if not whisper_complete:
        whisper_complete = _provision_optional(
            "Optional transcription model repair",
            lambda: _provision_whisper(whisper_root, audio_backend),
        )
    return detector_complete, whisper_complete


def repair_optional_models() -> None:
    """Retry optional model downloads until the cloud instance is repaired."""
    try:
        interval_seconds = max(
            15, int(os.getenv("MODEL_REPAIR_INTERVAL_SECONDS", "60"))
        )
    except ValueError:
        interval_seconds = 60

    while True:
        detector_complete, whisper_complete = _repair_optional_models_once()
        if detector_complete and whisper_complete:
            print("Optional cloud models are fully provisioned; repair complete.")
            return
        print(
            "Optional cloud model repair will retry in "
            f"{interval_seconds} seconds."
        )
        time.sleep(interval_seconds)


def _provision_llm(models_root: Path, provider: str) -> None:
    if provider == "gemini":
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise RuntimeError("GEMINI_API_KEY is required for the Gemini provider")
        print("[3/3] Using hosted Gemini; no local GGUF download is required.")
        return

    qwen_repo = os.getenv("QWEN_GGUF_REPO_ID", "").strip()
    qwen_path = Path(
        os.getenv("QWEN_GGUF_PATH", str(models_root / "qwen" / "model.gguf"))
    )
    qwen_path.parent.mkdir(parents=True, exist_ok=True)

    if not qwen_repo:
        print("[3/3] Skipping optional Qwen GGUF download (QWEN_GGUF_REPO_ID is not set).")
        return
    if _has_content(qwen_path):
        print(f"[3/3] Qwen GGUF model already present at {qwen_path}")
        return

    filename = os.getenv("QWEN_GGUF_FILENAME", "")
    if not filename:
        raise RuntimeError(
            "QWEN_GGUF_FILENAME must be set when QWEN_GGUF_REPO_ID is configured."
        )
    print(f"[3/3] Downloading Qwen GGUF model to {qwen_path}...")
    downloaded = hf_hub_download(
        repo_id=qwen_repo,
        filename=filename,
        local_dir=str(qwen_path.parent),
    )
    if Path(downloaded).resolve() != qwen_path.resolve():
        raise RuntimeError(
            f"Downloaded Qwen model to {downloaded}, expected {qwen_path}."
        )
    print(f"Qwen model ready at {downloaded}")


def main() -> None:
    models_root = Path(os.getenv("MODELS_ROOT", "./models"))
    models_root.mkdir(parents=True, exist_ok=True)
    marker_path = _ready_marker_path(models_root)
    failure_path = _failure_marker_path(models_root)
    _clear_ready_marker(marker_path)
    _clear_failure_marker(failure_path)

    try:
        # CI uses this hook to prove that Uvicorn binds before model provisioning.
        delay_seconds = float(
            os.getenv("MODEL_PROVISIONING_TEST_DELAY_SECONDS", "0")
        )
        if delay_seconds > 0:
            print(f"Delaying model provisioning by {delay_seconds} seconds")
            time.sleep(delay_seconds)

        vision_backend = os.getenv(
            "VISION_BACKEND", "transformers"
        ).strip().lower()
        audio_backend = os.getenv("AUDIO_BACKEND", "whisper").strip().lower()
        llm_provider = os.getenv("LLM_PROVIDER", "local").strip().lower()

        detector_path = Path(
            os.getenv(
                "AI_IMAGE_DETECTOR_PATH",
                str(models_root / "ai_image_detector"),
            )
        )
        detector_path.mkdir(parents=True, exist_ok=True)
        if os.getenv("RUNTIME_PROFILE", "local").strip().lower() == "cloud":
            _provision_optional(
                "Optional visual detector",
                lambda: _provision_detector(detector_path, vision_backend),
            )
        else:
            _provision_detector(detector_path, vision_backend)

        whisper_root = Path(
            os.getenv("WHISPER_DOWNLOAD_ROOT", str(models_root / "whisper"))
        )
        whisper_root.mkdir(parents=True, exist_ok=True)
        if os.getenv("RUNTIME_PROFILE", "local").strip().lower() == "cloud":
            _provision_optional(
                "Optional transcription model",
                lambda: _provision_whisper(whisper_root, audio_backend),
            )
        else:
            _provision_whisper(whisper_root, audio_backend)

        _provision_llm(models_root, llm_provider)

        _write_ready_marker(marker_path)
        print(f"Model provisioning complete; readiness marker: {marker_path}")
    except Exception as exc:
        _write_failure_marker(failure_path, exc)
        raise


if __name__ == "__main__":
    if "--repair-optional" in sys.argv:
        repair_optional_models()
    else:
        main()
