from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

from config import LLMConfig, LLMProvider


def _parse_json_response(text: str) -> Any:
    """Parse JSON from LLM response, optionally wrapped in ```json ... ```."""
    text = (text or "").strip()
    if not text:
        return []
    for start in ("```json", "```"):
        if text.startswith(start):
            text = text[len(start) :].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    return json.loads(text)


def _image_to_base64_data(image_path: str) -> Tuple[str, str]:
    """Read image file, return (base64_string, mime_type e.g. image/png)."""
    path = Path(image_path)
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    ext = path.suffix.lower()
    mime = "image/png" if ext in (".png",) else "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
    return b64, mime


class LLMClient:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def chat_json(self, prompt: str) -> Any:
        """
        Call the configured LLM and expect a JSON-parsable response.
        The prompt should clearly instruct the model to output ONLY JSON.
        """
        if self.cfg.provider is LLMProvider.GPT:
            return self._chat_openai_responses_text(prompt)
        if self.cfg.provider in (LLMProvider.DEEPSEEK, LLMProvider.QWEN):
            return self._chat_openai_compat_chat_completions(prompt)
        elif self.cfg.provider is LLMProvider.GEMINI:
            return self._chat_gemini_style(prompt)
        raise ValueError(f"Unsupported provider {self.cfg.provider}")

    def chat_json_vision(self, prompt: str, image_paths: List[str]) -> Any:
        """
        Call the vision-capable LLM with one or more images; expect JSON response.
        """
        if not image_paths:
            return self.chat_json(prompt)
        if self.cfg.provider is LLMProvider.GPT:
            return self._chat_openai_responses_vision(prompt, image_paths)
        if self.cfg.provider is LLMProvider.QWEN:
            return self._chat_openai_compat_chat_completions_vision(prompt, image_paths)
        if self.cfg.provider is LLMProvider.DEEPSEEK:
            raise RuntimeError(
                "DeepSeek provider is not configured for image inputs in this pipeline. "
                "Use provider=gpt / gemini / qwen for image receipts."
            )
        elif self.cfg.provider is LLMProvider.GEMINI:
            return self._chat_gemini_style_vision(prompt, image_paths)
        raise ValueError(f"Unsupported provider {self.cfg.provider}")

    def _extract_openai_responses_text(self, data: Dict[str, Any]) -> str:
        # Some responses include output_text; otherwise scan output items.
        if isinstance(data.get("output_text"), str) and data["output_text"].strip():
            return data["output_text"]
        outputs = data.get("output") or []
        for item in outputs:
            content = item.get("content") if isinstance(item, dict) else None
            if not isinstance(content, list):
                continue
            for c in content:
                if isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip():
                    return c["text"]
        return ""

    def _raise_for_status_with_body(self, resp: requests.Response) -> None:
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} error: {resp.text}")
        resp.raise_for_status()

    def _chat_openai_responses_text(self, prompt: str) -> Any:
        """
        Official OpenAI Responses API:
        POST /responses
        - input items: type=input_text
        - JSON mode: text.format.type=json_object
        """
        url = f"{self.cfg.base_url}/responses"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "instructions": "You are an assistant that extracts structured data and MUST respond with valid JSON only.",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt,
                        }
                    ],
                }
            ],
            "temperature": self.cfg.temperature,
            "text": {"format": {"type": "json_object"}},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        text = self._extract_openai_responses_text(data)
        return _parse_json_response(text)

    def _chat_openai_compat_chat_completions(self, prompt: str) -> Any:
        """
        OpenAI-compatible Chat Completions API (used by DeepSeek).
        POST /chat/completions
        """
        url = f"{self.cfg.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an assistant that extracts structured data and MUST respond with valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.cfg.temperature,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return _parse_json_response(content)

    def _chat_openai_compat_chat_completions_vision(self, prompt: str, image_paths: List[str]) -> Any:
        """
        OpenAI-compatible Chat Completions with image_url content (used by Qwen).
        POST /chat/completions
        """
        url = f"{self.cfg.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64, mime = _image_to_base64_data(p)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an assistant that extracts structured data and MUST respond with valid JSON only.",
                },
                {
                    "role": "user",
                    "content": content,
                },
            ],
            "temperature": self.cfg.temperature,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        content_text = data["choices"][0]["message"]["content"]
        return _parse_json_response(content_text)

    def _chat_gemini_style(self, prompt: str) -> Any:
        url = f"{self.cfg.base_url}/models/{self.cfg.model}:generateContent?key={self.cfg.api_key}"
        headers = {
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": "You are an assistant that extracts structured data and MUST respond with valid JSON only.\n\n"
                            + prompt
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": self.cfg.temperature,
            },
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _parse_json_response(text)

    def _chat_openai_responses_vision(self, prompt: str, image_paths: List[str]) -> Any:
        content: List[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for p in image_paths:
            b64, mime = _image_to_base64_data(p)
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{b64}",
                    "detail": "auto",
                }
            )
        url = f"{self.cfg.base_url}/responses"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "instructions": "You are an assistant that extracts structured data and MUST respond with valid JSON only.",
            "input": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            "text": {"format": {"type": "json_object"}},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        text = self._extract_openai_responses_text(data)
        return _parse_json_response(text)

    def _chat_gemini_style_vision(self, prompt: str, image_paths: List[str]) -> Any:
        parts: List[Dict[str, Any]] = [{"text": "You are an assistant that extracts structured data and MUST respond with valid JSON only.\n\n" + prompt}]
        for p in image_paths:
            b64, mime = _image_to_base64_data(p)
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        url = f"{self.cfg.base_url}/models/{self.cfg.model}:generateContent?key={self.cfg.api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": self.cfg.temperature},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        self._raise_for_status_with_body(resp)
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _parse_json_response(text)

