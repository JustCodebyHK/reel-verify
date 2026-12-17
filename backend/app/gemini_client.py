"""Gemini chat adapter used by the memory-constrained cloud deployment.

The client exposes the same small ``create_chat_completion`` surface used by
llama.cpp so claim extraction and evidence verification do not need to know
which model backend is active.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

import requests


class GeminiChatClient:
    """Call Gemini's generateContent API using a server-side API key."""

    DEFAULT_MODEL = "gemini-3.5-flash-lite"
    DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
    READINESS_CACHE_SECONDS = 60.0

    def __init__(
        self,
        api_key: str,
        model: Optional[str] = None,
        timeout: float = 20.0,
        max_retries: int = 1,
    ):
        self.api_key = str(api_key or "").strip()
        if not self.api_key:
            raise ValueError("A Gemini API key is required")
        self.model = str(model or self.DEFAULT_MODEL).strip()
        if not self.model:
            self.model = self.DEFAULT_MODEL
        if self.model.startswith("models/"):
            self.model = self.model.removeprefix("models/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self._readiness_lock = threading.Lock()
        self._readiness_checked_at = 0.0
        self._ready = False

    @classmethod
    def from_env(cls) -> Optional["GeminiChatClient"]:
        """Return a client when Gemini credentials are configured."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            timeout = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "20"))
        except ValueError:
            timeout = 20.0
        try:
            max_retries = int(os.getenv("GEMINI_MAX_RETRIES", "1"))
        except ValueError:
            max_retries = 1
        return cls(
            api_key=api_key,
            model=os.getenv("GEMINI_MODEL", cls.DEFAULT_MODEL),
            timeout=timeout,
            max_retries=max_retries,
        )

    @property
    def backend_name(self) -> str:
        return "gemini"

    def is_ready(self, force: bool = False) -> bool:
        """Return whether the configured key can access the selected model.

        The result is cached briefly so readiness probes do not add a network
        round trip to every health request.
        """
        now = time.monotonic()
        with self._readiness_lock:
            if (
                not force
                and self._readiness_checked_at
                and now - self._readiness_checked_at < self.READINESS_CACHE_SECONDS
            ):
                return self._ready

            endpoint = f"{self.DEFAULT_ENDPOINT}/models/{self.model}"
            try:
                response = requests.get(
                    endpoint,
                    headers={"x-goog-api-key": self.api_key},
                    timeout=min(self.timeout, 5.0),
                )
                self._ready = response.status_code == 200
            except requests.RequestException:
                self._ready = False
            self._readiness_checked_at = time.monotonic()
            return self._ready

    def create_chat_completion(
        self,
        messages: Iterable[Dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 280,
        response_format: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        """Return an OpenAI-style chat-completion-shaped response."""
        contents = self._to_gemini_contents(messages)
        generation_config: Dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        }
        if self.model.startswith("gemini-3"):
            # Gemini 3 uses discrete thinking levels. MINIMAL keeps extraction
            # and evidence assessment fast without exceeding the output cap.
            generation_config["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
        if isinstance(response_format, dict):
            if response_format.get("type") == "json_object":
                generation_config["responseMimeType"] = "application/json"

        endpoint = (
            f"{self.DEFAULT_ENDPOINT}/models/{self.model}:generateContent"
        )
        response = None
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    endpoint,
                    headers={
                        "x-goog-api-key": self.api_key,
                        "Content-Type": "application/json",
                    },
                    json={
                        "contents": contents,
                        "generationConfig": generation_config,
                    },
                    timeout=self.timeout,
                )
                if response.status_code not in {429, 500, 502, 503, 504}:
                    break
                last_error = RuntimeError(
                    f"Gemini returned HTTP {response.status_code}"
                )
            except requests.RequestException as exc:
                last_error = exc
            if attempt < self.max_retries:
                time.sleep(min(4, 2**attempt))

        if response is None:
            raise RuntimeError("Gemini request failed") from last_error
        if response.status_code in {429, 500, 502, 503, 504}:
            raise RuntimeError("Gemini request failed after retries") from last_error
        response.raise_for_status()
        payload = response.json()
        text = self._response_text(payload)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": text,
                    }
                }
            ]
        }

    @staticmethod
    def _to_gemini_contents(
        messages: Iterable[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        contents: List[Dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user")).lower()
            gemini_role = "model" if role in {"assistant", "model"} else "user"
            content = message.get("content", "")
            if isinstance(content, str):
                parts = [{"text": content}]
            elif isinstance(content, list):
                parts = content
            else:
                parts = [{"text": str(content)}]
            contents.append({"role": gemini_role, "parts": parts})
        return contents

    @staticmethod
    def _response_text(payload: Dict[str, Any]) -> str:
        candidates = payload.get("candidates") or []
        if not candidates:
            feedback = payload.get("promptFeedback") or {}
            block_reason = feedback.get("blockReason")
            if block_reason:
                raise RuntimeError(f"Gemini blocked the request: {block_reason}")
            raise RuntimeError("Gemini returned no response candidates")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict)
        ).strip()
        if not text:
            finish_reason = candidate.get("finishReason")
            if finish_reason:
                raise RuntimeError(
                    f"Gemini returned no text (finish reason: {finish_reason})"
                )
            raise RuntimeError("Gemini returned an empty response")
        return text
