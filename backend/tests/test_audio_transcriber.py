import sys
from types import SimpleNamespace

from app.audio_transcriber import AudioTranscriber


class FakeWhisperModel:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    def transcribe(self, _audio_path, **_kwargs):
        return [SimpleNamespace(text="hello from the reel")], object()


def test_faster_whisper_backend_loads_int8_model(monkeypatch, tmp_path):
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    for name in ("model.bin", "tokenizer.json", "vocabulary.txt"):
        (model_dir / name).write_bytes(b"complete")

    fake_module = SimpleNamespace(WhisperModel=FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setenv("AUDIO_BACKEND", "faster-whisper")
    monkeypatch.setenv("FASTER_WHISPER_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("FASTER_WHISPER_COMPUTE_TYPE", "int8")
    monkeypatch.setenv("FASTER_WHISPER_CPU_THREADS", "1")
    monkeypatch.setenv("FFMPEG_BINARY", sys.executable)

    transcriber = AudioTranscriber()

    assert transcriber.backend_name == "faster-whisper"
    assert transcriber.is_provisioned() is True

    transcriber._ensure_loaded()

    assert isinstance(transcriber.model, FakeWhisperModel)
    assert transcriber.model.kwargs["compute_type"] == "int8"
    assert transcriber.model.kwargs["cpu_threads"] == 1

    transcriber.release()
    assert transcriber.model is None
