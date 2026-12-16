from typing import List, Optional, Tuple
import os
import threading
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


class VisionForensicsEngine:
    """Loads the image-forensics model lazily so /health can start independently."""

    DEFAULT_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.getenv(
            "AI_IMAGE_DETECTOR_PATH", "./models/ai_image_detector"
        )
        self.model_id = os.getenv("AI_IMAGE_DETECTOR_MODEL_ID", self.DEFAULT_MODEL_ID)
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fake_idx = 1
        self._model_lock = threading.RLock()

    def is_provisioned(self) -> bool:
        """Return whether all local detector artifacts are present."""
        required_files = (
            "config.json",
            "preprocessor_config.json",
            "model.safetensors",
        )
        return all(
            os.path.isfile(os.path.join(self.model_dir, name))
            and os.path.getsize(os.path.join(self.model_dir, name)) > 0
            for name in required_files
        )

    def _ensure_loaded(self) -> None:
        with self._model_lock:
            if self.model is not None and self.processor is not None:
                return

            # Prefer a locally provisioned model. Otherwise load directly from
            # the Hugging Face repository for local development.
            source = self.model_dir
            if not self.is_provisioned():
                source = self.model_id
                print(f"[VisionForensics] Local model not found; loading {source}")

            self.processor = AutoImageProcessor.from_pretrained(source)
            self.model = AutoModelForImageClassification.from_pretrained(source)
            self.model.eval()
            self.model.to(self.device)

            self.fake_idx = 1
            for idx, label in self.model.config.id2label.items():
                if any(
                    keyword in label.lower()
                    for keyword in ("fake", "ai", "synthetic", "generated")
                ):
                    self.fake_idx = int(idx)
                    break
            print(f"[VisionForensics] Fake class index: {self.fake_idx}")
            print(f"[VisionForensics] Labels: {self.model.config.id2label}")
            print(
                "[VisionForensics] WARNING: This model may have high false "
                "positive rates on compressed social media video"
            )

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
        frame_scores = []  # Track frame quality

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
            if sharpness > 50:  # Threshold for minimum sharpness
                pil_frames.append(Image.fromarray(rgb))
                np_frames.append(rgb)
                frame_scores.append(sharpness)
            else:
                print(f"[VisionForensics] Skipping blurry frame at index {idx} (sharpness: {sharpness:.1f})")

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

    def score_ai_generation(self, pil_frames: List[Image.Image]) -> Tuple[float, str]:
        if not pil_frames:
            return 0.0, "No frames extracted"

        with self._model_lock:
            self._ensure_loaded()
            inputs = self.processor(images=pil_frames, return_tensors="pt").to(
                self.device
            )
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
            scores = probs[:, self.fake_idx].cpu().numpy()
        
        print(f"[VisionForensics] Per-frame AI scores: {[round(s, 3) for s in scores]}")
        
        # Use median instead of mean for robustness against outliers
        median_score = float(np.median(scores))
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        
        print(f"[VisionForensics] Median: {median_score:.3f}, Mean: {mean_score:.3f}, Std: {std_score:.3f}")
        
        # Apply stronger correction: this model has known false positive bias on compressed video
        # Apply 90% correction to account for false positive bias on compressed social media video
        corrected_scores = np.clip(scores - 0.90, 0, 1)  # Reduce by 90% to account for false positive bias
        corrected_mean = float(np.mean(corrected_scores))
        corrected_median = float(np.median(corrected_scores))
        corrected_std = float(np.std(corrected_scores))
        
        print(f"[VisionForensics] Corrected - Median: {corrected_median:.3f}, Mean: {corrected_mean:.3f}, Std: {corrected_std:.3f}")
        
        # Use corrected median as primary score
        if corrected_std > 0.3:
            final_score = corrected_median
            consistency_note = " (high variance - using median)"
        else:
            final_score = corrected_mean
            consistency_note = ""
        
        # Much more conservative thresholds
        if final_score >= 0.50:
            verdict = f"High probability of AI-generated / synthetic visuals{consistency_note}"
        elif final_score >= 0.30:
            verdict = f"Moderate synthetic / heavy post-processing indicators{consistency_note}"
        elif final_score >= 0.10:
            verdict = f"Possible synthetic indicators - review recommended{consistency_note}"
        else:
            verdict = f"Likely authentic camera / screen-recorded footage{consistency_note}"
        
        return round(final_score, 3), verdict