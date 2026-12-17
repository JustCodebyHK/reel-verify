import json
import sys
from types import SimpleNamespace

from PIL import Image

from app.vision_forensics import VisionForensicsEngine


class FakeSession:
    def __init__(self, model_path, providers):
        self.model_path = model_path
        self.providers = providers

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, _output_names, inputs):
        assert list(inputs) == ["pixel_values"]
        assert inputs["pixel_values"].shape == (1, 3, 224, 224)
        return [[[0.0, 4.0]]]


def test_onnx_detector_is_provisioned_and_scores_frames(monkeypatch, tmp_path):
    model_dir = tmp_path / "detector"
    model_path = model_dir / "onnx" / "model_quantized.onnx"
    model_path.parent.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"id2label": {"0": "ai", "1": "hum"}}),
        encoding="utf-8",
    )
    (model_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "size": {"height": 224, "width": 224},
            }
        ),
        encoding="utf-8",
    )
    model_path.write_bytes(b"complete")

    fake_onnxruntime = SimpleNamespace(
        InferenceSession=lambda model_path, providers: FakeSession(
            model_path, providers
        )
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime)
    monkeypatch.setenv("VISION_BACKEND", "onnx")
    monkeypatch.setenv("AI_IMAGE_DETECTOR_PATH", str(model_dir))

    engine = VisionForensicsEngine()

    assert engine.is_provisioned() is True
    score, verdict = engine.score_ai_generation(
        [Image.new("RGB", (320, 240), color=(120, 140, 160))]
    )

    assert score < 0.1
    assert "Likely authentic" in verdict
    assert engine.fake_idx == 0

    engine.release()
    assert engine.model is None


def test_missing_frames_do_not_produce_a_zero_authenticity_score():
    engine = VisionForensicsEngine()

    score, verdict = engine.score_ai_generation([])

    assert score is None
    assert "unavailable" in verdict.lower()
    assert "authentic" not in verdict.lower()
