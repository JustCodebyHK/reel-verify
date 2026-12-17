"""Exercise the cloud model artifacts without contacting an external provider.

This script is used by the 512 MB Docker smoke test. It loads the quantized
ONNX detector and Faster Whisper Tiny sequentially, matching the production
orchestration, so a broken artifact or an out-of-memory regression fails CI.
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from app.audio_transcriber import AudioTranscriber
from app.vision_forensics import VisionForensicsEngine


def _write_silent_media(path: Path) -> None:
    sample_rate = 16_000
    samples = [0] * (sample_rate // 2)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack("<" + "h" * len(samples), *samples))


def smoke_visual_detector() -> float:
    engine = VisionForensicsEngine()
    if not engine.is_provisioned():
        raise RuntimeError("The cloud visual-detector artifacts are missing")
    frame = Image.new("RGB", (320, 240), color=(120, 140, 160))
    score, verdict = engine.score_ai_generation([frame])
    engine.release()
    if score is None or not 0.0 <= score <= 1.0:
        raise RuntimeError("The cloud visual detector returned an invalid score")
    print(f"visual_score={score:.3f} verdict={verdict}")
    return score


def smoke_transcriber() -> str:
    transcriber = AudioTranscriber()
    if not transcriber.is_provisioned():
        raise RuntimeError("The cloud transcription artifacts are missing")
    with tempfile.TemporaryDirectory(prefix="reel-verifier-smoke-") as directory:
        media_path = Path(directory) / "silence.media"
        _write_silent_media(media_path)
        transcript = transcriber.transcribe(str(media_path))
    transcriber.release()
    if not isinstance(transcript, str):
        raise RuntimeError("The cloud transcriber returned an invalid transcript")
    print(f"transcript_chars={len(transcript)}")
    return transcript


def main() -> None:
    os.environ.setdefault("RUNTIME_PROFILE", "cloud")
    smoke_visual_detector()
    smoke_transcriber()
    print("Cloud model smoke test passed.")


if __name__ == "__main__":
    main()
