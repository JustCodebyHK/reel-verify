import os
import shutil
import subprocess
import threading

import torch
import whisper


class AudioTranscriber:
    """Loads Whisper lazily and discovers FFmpeg from the runtime environment."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("WHISPER_MODEL", "small")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.download_root = os.getenv("WHISPER_DOWNLOAD_ROOT") or None
        self.ffmpeg_path = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
        self._model_lock = threading.Lock()

        if not self.ffmpeg_path:
            print(
                "Warning: FFmpeg was not found. Set FFMPEG_BINARY before "
                "transcribing audio."
            )

    def _ensure_loaded(self) -> None:
        if self.model is None:
            self.model = whisper.load_model(
                self.model_name,
                device=self.device,
                download_root=self.download_root,
            )

    def is_provisioned(self) -> bool:
        """Return whether FFmpeg and the configured Whisper artifact exist."""
        if not self.ffmpeg_path or not os.path.isfile(self.ffmpeg_path):
            return False
        if self.download_root:
            model_path = os.path.join(self.download_root, f"{self.model_name}.pt")
            return os.path.isfile(model_path) and os.path.getsize(model_path) > 0
        return self.model is not None

    def transcribe(self, video_path: str) -> str:
        audio_path = os.path.splitext(video_path)[0] + ".wav"
        try:
            if not self.ffmpeg_path:
                raise RuntimeError("FFmpeg is unavailable")

            with self._model_lock:
                self._ensure_loaded()

                cmd = [
                    self.ffmpeg_path,
                    "-y",
                    "-i",
                    video_path,
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    audio_path,
                ]
                subprocess.run(cmd, check=True, capture_output=True, timeout=60)

                result = self.model.transcribe(
                    audio_path,
                    fp16=self.device == "cuda",
                    language="en",
                )

                return result["text"].strip()
        except Exception as exc:
            print(f"Transcription error: {exc}")
            return ""
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
