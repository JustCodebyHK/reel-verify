import json
import os
import re
import threading
from typing import List, Optional

import numpy as np
import torch

from .schemas import VLMFindings

try:
    from llama_cpp import Llama
except ImportError:  # The cloud image can run without the optional local LLM.
    Llama = None


class _LockedLLM:
    """Serialize access to the stateful llama.cpp context."""

    def __init__(self, analyzer: "VLMContextAnalyzer"):
        self._analyzer = analyzer

    def create_chat_completion(self, **kwargs):
        with self._analyzer._llm_lock:
            return self._analyzer._llm.create_chat_completion(**kwargs)


class VLMContextAnalyzer:
    """Local text-LLM analyzer used for claim extraction and verification."""

    def __init__(self, model_path: Optional[str] = None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = model_path or os.getenv("QWEN_GGUF_PATH", "")
        self._llm = None
        self._llm_lock = threading.RLock()
        self.llm = None
        self._load_error: Optional[str] = None

        if self.model_path and os.path.isdir(self.model_path):
            self.model_path = os.path.join(self.model_path, "model.gguf")

        if not self.model_path:
            print("Local LLM is disabled; set QWEN_GGUF_PATH to enable claim verification")
        elif Llama is None:
            print("Warning: llama-cpp-python is not installed; local LLM is disabled")

    def is_enabled(self) -> bool:
        """Return whether a local GGUF model is configured and supported."""
        return bool(self.model_path) and Llama is not None

    def is_provisioned(self) -> bool:
        """Return whether the configured GGUF artifact is present."""
        return (
            bool(self.model_path)
            and os.path.isfile(self.model_path)
            and os.path.getsize(self.model_path) > 0
        )

    def ensure_loaded(self):
        """Load the GGUF model on first use and retry after provisioning."""
        with self._llm_lock:
            if self.llm is not None:
                return self.llm
            if not self.is_enabled() or not self.is_provisioned():
                return None

            try:
                self._llm = Llama(
                    model_path=self.model_path,
                    n_gpu_layers=-1 if self.device == "cuda" else 0,
                    n_ctx=int(os.getenv("QWEN_CONTEXT_SIZE", "4096")),
                    n_batch=512,
                    verbose=False,
                    chat_format="qwen",
                )
                self.llm = _LockedLLM(self)
                self._load_error = None
                print(f"Local LLM loaded on {self.device}: {self.model_path}")
                return self.llm
            except Exception as exc:
                self._load_error = str(exc)
                print(f"Warning: Failed to load local LLM: {exc}")
                return None

    def analyze(
        self,
        np_frames: Optional[List],
        transcript: str,
        ai_score: float = 0.0,
        visual_verdict: str = "",
    ) -> VLMFindings:
        if not np_frames:
            return VLMFindings(summary="No video frames available for analysis.")

        # Use local LLM for claim extraction from transcript. The model may have
        # been provisioned after this process started, so initialize lazily.
        llm = self.ensure_loaded() if transcript else None
        if llm and transcript:
            return self._analyze_with_llm(transcript, ai_score, visual_verdict)

        return self._analyze_fallback(transcript, ai_score, visual_verdict)

    def _analyze_with_llm(
        self, transcript: str, ai_score: float, visual_verdict: str
    ) -> VLMFindings:
        """Use the configured GGUF model for claim extraction and summarization."""
        prompt = (
            "You are a forensic fact-checking assistant analyzing an Instagram Reel transcript.\n"
            f"Audio transcript: {transcript if transcript else '[No speech detected]'}\n"
            f"Visual AI Score: {ai_score:.2f} ({visual_verdict})\n\n"
            "Extract at most five concrete factual or statistical claims from "
            "the transcript. Respond ONLY with valid JSON:\n"
            "{\n"
            '  "on_screen_text": ["[Not available - text-only mode]"],\n'
            '  "extracted_claims": ["list of concrete factual or statistical claims from transcript"],\n'
            '  "visual_red_flags": ["[Cannot assess without vision]"],\n'
            '  "audio_visual_consistency": "[Cannot assess without vision]",\n'
            '  "summary": "2-sentence objective summary of what the Reel claims and any authenticity concerns"\n'
            "}"
        )

        try:
            response = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=320,
                response_format={"type": "json_object"},
            )
            raw = response["choices"][0]["message"]["content"]
            findings = self._parse_json_safe(raw)
            findings.extracted_claims = [
                str(claim).strip()[:500]
                for claim in findings.extracted_claims[:5]
                if str(claim).strip()
            ]
            return findings
        except Exception as exc:
            return VLMFindings(summary=f"Text analysis failed: {exc}")

    def _analyze_fallback(
        self, transcript: str, ai_score: float, visual_verdict: str
    ) -> VLMFindings:
        """Fallback when an LLM is not configured."""
        claims = []
        if transcript:
            sentences = [s.strip() for s in transcript.split(".") if len(s.strip()) > 10]
            claims = [sentence[:500] for sentence in sentences[:5]]

        summary_parts = []
        if transcript:
            summary_parts.append("Audio transcript: '" + transcript[:100] + "...'")
        summary_parts.append(
            "Visual analysis: "
            + visual_verdict
            + " (AI score: "
            + str(round(ai_score, 2))
            + ")"
        )

        if ai_score > 0.7:
            summary_parts.append("High probability of AI-generated/synthetic content detected.")
        elif ai_score > 0.4:
            summary_parts.append(
                "Moderate synthetic/heavy post-processing indicators detected."
            )
        else:
            summary_parts.append(
                "Content appears to be authentic camera/screen-recorded footage."
            )

        return VLMFindings(
            on_screen_text=["[Multimodal OCR not available - using transcript only]"],
            extracted_claims=claims,
            visual_red_flags=["[Full visual analysis requires multimodal model]"],
            audio_visual_consistency="[Cannot verify without multimodal analysis]",
            summary=" ".join(summary_parts),
        )

    def _parse_json_safe(self, raw_text: str) -> VLMFindings:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return VLMFindings(**data)
            except Exception:
                pass
        return VLMFindings(summary=raw_text)
