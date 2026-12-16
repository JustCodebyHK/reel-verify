import json
import re
import os
import torch
import numpy as np
from typing import Optional, List
from llama_cpp import Llama
from .schemas import VLMFindings


class VLMContextAnalyzer:
    def __init__(self, model_dir: str = r"C:\Users\Harshal D\AppData\Roaming\Jan\data\llamacpp\models\Qwen3_5-4B-IQ4_XS"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize local LLM (Qwen3.5-4B) for text analysis
        qwen_path = os.path.join(model_dir, "model.gguf")
        if os.path.exists(qwen_path):
            self.llm = Llama(
                model_path=qwen_path,
                n_gpu_layers=-1,
                n_ctx=4096,
                n_batch=512,
                verbose=False,
                chat_format="qwen",
            )
            print(f"Local LLM (Qwen3.5-4B) loaded on {self.device}")
        else:
            self.llm = None
            print("Warning: Local LLM not found")

    def analyze(self, np_frames: Optional[List], transcript: str, ai_score: float = 0.0, visual_verdict: str = "") -> VLMFindings:
        if not np_frames:
            return VLMFindings(summary="No video frames available for analysis.")

        # Use local LLM for claim extraction from transcript
        if self.llm and transcript:
            return self._analyze_with_llm(transcript, ai_score, visual_verdict)
        
        # Fallback
        return self._analyze_fallback(transcript, ai_score, visual_verdict)

    def _analyze_with_llm(self, transcript: str, ai_score: float, visual_verdict: str) -> VLMFindings:
        """Use local Qwen3.5-4B for claim extraction and summarization from transcript."""
        prompt = (
            "You are a forensic fact-checking assistant analyzing an Instagram Reel transcript.\n"
            f"Audio transcript: {transcript if transcript else '[No speech detected]'}\n"
            f"Visual AI Score: {ai_score:.2f} ({visual_verdict})\n\n"
            "Extract factual claims from the transcript. Respond ONLY with valid JSON:\n"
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
            return self._parse_json_safe(raw)
        except Exception as e:
            return VLMFindings(summary=f"Text analysis failed: {str(e)}")

    def _analyze_fallback(self, transcript: str, ai_score: float, visual_verdict: str) -> VLMFindings:
        """Fallback when LLM not available."""
        claims = []
        if transcript:
            sentences = [s.strip() for s in transcript.split('.') if len(s.strip()) > 10]
            claims = sentences[:5]

        summary_parts = []
        if transcript:
            summary_parts.append("Audio transcript: '" + transcript[:100] + "...'")
        summary_parts.append("Visual analysis: " + visual_verdict + " (AI score: " + str(round(ai_score, 2)) + ")")
        
        if ai_score > 0.7:
            summary_parts.append("High probability of AI-generated/synthetic content detected.")
        elif ai_score > 0.4:
            summary_parts.append("Moderate synthetic/heavy post-processing indicators detected.")
        else:
            summary_parts.append("Content appears to be authentic camera/screen-recorded footage.")

        return VLMFindings(
            on_screen_text=["[Multimodal OCR not available - using transcript only]"],
            extracted_claims=claims if claims else ["[No clear claims extracted from transcript]"],
            visual_red_flags=["[Full visual analysis requires multimodal model]"],
            audio_visual_consistency="[Cannot verify without multimodal analysis]",
            summary=" ".join(summary_parts)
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