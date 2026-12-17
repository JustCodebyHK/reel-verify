import gc
import os
import shutil
import subprocess
import threading
from typing import Optional


class AudioTranscriber:
    """Transcribe Reel audio with a local or memory-efficient Whisper backend."""

    def __init__(self, model_name: Optional[str] = None):
        self.backend = os.getenv("AUDIO_BACKEND", "whisper").strip().lower()
        self.model_name = model_name or os.getenv("WHISPER_MODEL", "small")
        if self.backend == "faster-whisper":
            self.model_name = (
                os.getenv("FASTER_WHISPER_MODEL_PATH")
                or self.model_name
            )
        self.model = None
        self.download_root = os.getenv("WHISPER_DOWNLOAD_ROOT") or None
        self.ffmpeg_path = os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
        self._model_lock = threading.Lock()

        if self.backend == "faster-whisper":
            self.device = os.getenv("FASTER_WHISPER_DEVICE", "cpu").lower()
        else:
            self.device = self._detect_torch_device()

        if not self.ffmpeg_path:
            print(
                "Warning: FFmpeg was not found. Set FFMPEG_BINARY before "
                "transcribing audio."
            )

    @staticmethod
    def _detect_torch_device() -> str:
        if os.getenv("RUNTIME_PROFILE", "local").strip().lower() == "cloud":
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @property
    def backend_name(self) -> str:
        return self.backend

    def _ensure_loaded(self) -> None:
        if self.model is None:
            if self.backend == "faster-whisper":
                self._load_faster_whisper()
            else:
                self._load_openai_whisper()

    def _load_faster_whisper(self) -> None:
        from faster_whisper import WhisperModel

        compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "int8")
        cpu_threads = int(os.getenv("FASTER_WHISPER_CPU_THREADS", "1"))
        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
            download_root=self.download_root,
        )
        print(
            f"[AudioTranscriber] Faster Whisper loaded ({self.model_name}, "
            f"{compute_type}, {self.device})"
        )

    def _load_openai_whisper(self) -> None:
        import whisper

        self.model = whisper.load_model(
            self.model_name,
            device=self.device,
            download_root=self.download_root,
        )
        print(f"[AudioTranscriber] OpenAI Whisper loaded ({self.model_name})")

    def is_provisioned(self) -> bool:
        """Return whether FFmpeg and the configured Whisper artifact exist."""
        if not self.ffmpeg_path or not os.path.isfile(self.ffmpeg_path):
            return False
        if self.backend == "faster-whisper":
            model_path = (
                os.getenv("FASTER_WHISPER_MODEL_PATH") or self.model_name
            )
            required = ("model.bin", "tokenizer.json", "vocabulary.txt")
            return os.path.isdir(model_path) and all(
                os.path.isfile(os.path.join(model_path, name))
                and os.path.getsize(os.path.join(model_path, name)) > 0
                for name in required
            )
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
                self._extract_audio(video_path, audio_path)
                if self.backend == "faster-whisper":
                    return self._transcribe_faster(audio_path)
                return self._transcribe_openai(audio_path)
        except Exception as exc:
            print(f"Transcription error: {exc}")
            return ""
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

    def _extract_audio(self, video_path: str, audio_path: str) -> None:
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

    def _transcribe_faster(self, audio_path: str) -> str:
        segments, _ = self.model.transcribe(
            audio_path,
            language="en",
            beam_size=1,
            best_of=1,
            vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def _transcribe_openai(self, audio_path: str) -> str:
        result = self.model.transcribe(
            audio_path,
            fp16=self.device == "cuda",
            language="en",
        )
        return str(result["text"]).strip()

    def release(self) -> None:
        """Release the loaded model so the next job starts with low memory."""
        with self._model_lock:
            self.model = None
            gc.collect()
