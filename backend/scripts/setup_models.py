"""Provision the models used by the backend.

The script is idempotent so Render can run it from the service start command
against a persistent disk. Local development can also invoke it manually.
"""
from __future__ import annotations

import os
from pathlib import Path

import whisper
from huggingface_hub import hf_hub_download, snapshot_download


def _has_content(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _detector_is_complete(detector_path: Path) -> bool:
    required_files = (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
    )
    return all(_has_content(detector_path / name) for name in required_files)


def main() -> None:
    models_root = Path(os.getenv("MODELS_ROOT", "./models"))
    models_root.mkdir(parents=True, exist_ok=True)

    detector_path = Path(
        os.getenv("AI_IMAGE_DETECTOR_PATH", str(models_root / "ai_image_detector"))
    )
    if _detector_is_complete(detector_path):
        print(f"[1/3] AI visual detector already present at {detector_path}")
    else:
        print(f"[1/3] Downloading AI-generated visual detector to {detector_path}...")
        snapshot_download(
            repo_id=os.getenv(
                "AI_IMAGE_DETECTOR_MODEL_ID", "Ateeqq/ai-vs-human-image-detector"
            ),
            local_dir=str(detector_path),
        )

    whisper_root = Path(
        os.getenv("WHISPER_DOWNLOAD_ROOT", str(models_root / "whisper"))
    )
    whisper_model = os.getenv("WHISPER_MODEL", "small")
    whisper_root.mkdir(parents=True, exist_ok=True)
    whisper_path = whisper_root / f"{whisper_model}.pt"
    if _has_content(whisper_path):
        print(f"[2/3] Whisper model already present at {whisper_path}")
    else:
        print(f"[2/3] Downloading Whisper model '{whisper_model}' to {whisper_root}...")
        whisper.load_model(
            whisper_model,
            device="cpu",
            download_root=str(whisper_root),
        )

    qwen_repo = os.getenv("QWEN_GGUF_REPO_ID", "").strip()
    if not qwen_repo:
        print("[3/3] Skipping optional Qwen GGUF download (QWEN_GGUF_REPO_ID is not set).")
        return

    qwen_path = Path(
        os.getenv("QWEN_GGUF_PATH", str(models_root / "qwen" / "model.gguf"))
    )
    qwen_path.parent.mkdir(parents=True, exist_ok=True)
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


if __name__ == "__main__":
    main()
