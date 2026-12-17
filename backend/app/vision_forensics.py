import gc
import json
import os
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


class VisionForensicsEngine:
    """Load an image-forensics model lazily so /health can start independently.

    The cloud deployment uses the quantized ONNX SigLIP model to stay within
    Render's 512 MB memory limit. Local development can continue to use the
    PyTorch/Transformers backend for CUDA acceleration.
    """

    DEFAULT_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
    DEFAULT_ONNX_REPO_ID = "neilxxx/ai-vs-human-SigLIP-ONNX"
    DEFAULT_ONNX_FILENAME = "onnx/model_quantized.onnx"

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.getenv(
            "AI_IMAGE_DETECTOR_PATH", "./models/ai_image_detector"
        )
        self.model_id = os.getenv("AI_IMAGE_DETECTOR_MODEL_ID", self.DEFAULT_MODEL_ID)
        self.onnx_repo_id = os.getenv(
            "AI_IMAGE_DETECTOR_REPO_ID", self.DEFAULT_ONNX_REPO_ID
        )
        self.onnx_filename = os.getenv(
            "AI_IMAGE_DETECTOR_ONNX_FILENAME", self.DEFAULT_ONNX_FILENAME
        )
        self.backend = os.getenv("VISION_BACKEND", "transformers").strip().lower()
        self.processor = None
        self.model = None
        self.device = "cpu"
        self.fake_idx = 1
        self._model_lock = threading.RLock()

    @property
    def backend_name(self) -> str:
        return self.backend

    def _required_files(self) -> tuple[str, ...]:
        if self.backend == "onnx":
            return (
                "config.json",
                "preprocessor_config.json",
                self.onnx_filename,
            )
        return (
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        )

    def is_provisioned(self) -> bool:
        """Return whether all local detector artifacts are present."""
        return all(
            os.path.isfile(os.path.join(self.model_dir, name))
            and os.path.getsize(os.path.join(self.model_dir, name)) > 0
            for name in self._required_files()
        )

    def _ensure_loaded(self) -> None:
        with self._model_lock:
            if self.model is not None and self.processor is not None:
                return
            if self.backend == "onnx":
                self._ensure_loaded_onnx()
            else:
                self._ensure_loaded_transformers()

    def _ensure_loaded_onnx(self) -> None:
        import onnxruntime as ort

        model_path = os.path.join(self.model_dir, self.onnx_filename)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX detector is not provisioned: {model_path}")

        with open(os.path.join(self.model_dir, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
        with open(
            os.path.join(self.model_dir, "preprocessor_config.json"),
            encoding="utf-8",
        ) as handle:
            preprocessor = json.load(handle)

        self.model = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        self.processor = preprocessor
        self.device = "cpu"
        self.fake_idx = self._find_fake_index(config.get("id2label", {}))
        print(f"[VisionForensics] ONNX model loaded: {model_path}")
        print(f"[VisionForensics] Fake class index: {self.fake_idx}")
        print(
            "[VisionForensics] WARNING: This model may have high false "
            "positive rates on compressed social media video"
        )

    def _ensure_loaded_transformers(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        source = self.model_dir
        if not self.is_provisioned():
            source = self.model_id
            print(f"[VisionForensics] Local model not found; loading {source}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(source)
        self.model = AutoModelForImageClassification.from_pretrained(source)
        self.model.eval()
        self.model.to(self.device)

        self.fake_idx = self._find_fake_index(self.model.config.id2label)
        print(f"[VisionForensics] Fake class index: {self.fake_idx}")
        print(f"[VisionForensics] Labels: {self.model.config.id2label}")
        print(
            "[VisionForensics] WARNING: This model may have high false "
            "positive rates on compressed social media video"
        )

    @staticmethod
    def _find_fake_index(labels) -> int:
        for idx, label in labels.items():
            if any(
                keyword in str(label).lower()
                for keyword in ("fake", "ai", "synthetic", "generated")
            ):
                return int(idx)
        return 1

    def extract_keyframes(
        self, video_path: str, max_frames: int = 12, max_side: int = 480
    ) -> Tuple[List[Image.Image], Optional[List[np.ndarray]]]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return [], None

        # Sample more frames for better representation
        indices = np.linspace(0, total - 1, min(max_frames, total), dtype=int)
        pil_frames: List[Image.Image] = []
        np_frames: List[np.ndarray] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape

            # Calculate frame quality (sharpness via Laplacian variance)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            scale = max_side / max(h, w)
            if scale < 1.0:
                rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))

            # Only use frames with decent sharpness
            if sharpness > 50:
                pil_frames.append(Image.fromarray(rgb))
                np_frames.append(rgb)
            else:
                print(
                    f"[VisionForensics] Skipping blurry frame at index {idx} "
                    f"(sharpness: {sharpness:.1f})"
                )

        cap.release()
        if not np_frames:
            # Fallback: use all frames if none pass sharpness test
            cap = cv2.VideoCapture(video_path)
            indices = np.linspace(0, total - 1, min(8, total), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = rgb.shape
                scale = max_side / max(h, w)
                if scale < 1.0:
                    rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
                pil_frames.append(Image.fromarray(rgb))
                np_frames.append(rgb)
            cap.release()

        print(f"[VisionForensics] Using {len(pil_frames)} frames for analysis")
        return pil_frames, np_frames

    def score_ai_generation(
        self, pil_frames: List[Image.Image]
    ) -> Tuple[Optional[float], str]:
        if not pil_frames:
            return None, "Visual analysis unavailable: no usable frames extracted"

        with self._model_lock:
            self._ensure_loaded()
            if self.backend == "onnx":
                scores = self._score_onnx(pil_frames)
            else:
                scores = self._score_transformers(pil_frames)

        print(f"[VisionForensics] Per-frame AI scores: {[round(s, 3) for s in scores]}")

        # Use median instead of mean for robustness against outliers
        median_score = float(np.median(scores))
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))

        print(
            f"[VisionForensics] Median: {median_score:.3f}, "
            f"Mean: {mean_score:.3f}, Std: {std_score:.3f}"
        )

        if std_score > 0.3:
            final_score = median_score
            consistency_note = " (high variance - using median)"
        else:
            final_score = mean_score
            consistency_note = ""

        if final_score >= 0.50:
            verdict = f"High probability of AI-generated / synthetic visuals{consistency_note}"
        elif final_score >= 0.30:
            verdict = f"Moderate synthetic / heavy post-processing indicators{consistency_note}"
        elif final_score >= 0.10:
            verdict = f"Possible synthetic indicators - review recommended{consistency_note}"
        else:
            verdict = f"Likely authentic camera / screen-recorded footage{consistency_note}"

        return round(final_score, 3), verdict

    def _score_transformers(self, pil_frames: List[Image.Image]) -> np.ndarray:
        import torch

        inputs = self.processor(images=pil_frames, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
        return probs[:, self.fake_idx].cpu().numpy()

    def _score_onnx(self, pil_frames: List[Image.Image]) -> np.ndarray:
        size = self.processor.get("size", {})
        height = int(size.get("height", 224))
        width = int(size.get("width", 224))
        mean = np.asarray(
            self.processor.get("image_mean", [0.5, 0.5, 0.5]),
            dtype=np.float32,
        ).reshape(1, 1, 3)
        std = np.asarray(
            self.processor.get("image_std", [0.5, 0.5, 0.5]),
            dtype=np.float32,
        ).reshape(1, 1, 3)

        batch = []
        for frame in pil_frames:
            resized = frame.convert("RGB").resize(
                (width, height),
                Image.Resampling.BILINEAR,
            )
            array = np.asarray(resized, dtype=np.float32) / 255.0
            array = (array - mean) / std
            batch.append(np.transpose(array, (2, 0, 1)))
        tensor = np.stack(batch).astype(np.float32)

        input_meta = self.model.get_inputs()[0]
        logits = self.model.run(None, {input_meta.name: tensor})[0]
        logits = np.asarray(logits, dtype=np.float64)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        return probabilities[:, self.fake_idx]

    def release(self) -> None:
        """Release the loaded model so the next job starts with low memory."""
        with self._model_lock:
            self.model = None
            self.processor = None
            gc.collect()
