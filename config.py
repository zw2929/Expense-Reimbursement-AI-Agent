from enum import Enum
from dataclasses import dataclass
import os
from typing import Optional

from dotenv import load_dotenv


class LLMProvider(str, Enum):
    GPT = "gpt"
    GEMINI = "gemini"
    DEEPSEEK = "deepseek"
    QWEN = "qwen"


@dataclass
class LLMConfig:
    provider: LLMProvider
    model: str
    api_key: str
    base_url: Optional[str] = None
    temperature: float = 0.1


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_llm_config(provider_name: str, api_key_override: Optional[str] = None) -> LLMConfig:
    # Load variables from a .env file in the project root if present,
    # without overriding already-set real environment variables.
    load_dotenv(override=False)

    provider = LLMProvider(provider_name.lower())

    if provider is LLMProvider.GPT:
        api_key = os.getenv("OPENAI_API_KEY", "")
        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        temperature = _get_float_env("OPENAI_TEMPERATURE", 0.1)
    elif provider is LLMProvider.GEMINI:
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        base_url = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        temperature = _get_float_env("GEMINI_TEMPERATURE", 0.1)
    elif provider is LLMProvider.DEEPSEEK:
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        temperature = _get_float_env("DEEPSEEK_TEMPERATURE", 0.1)
    elif provider is LLMProvider.QWEN:  # QWEN (Qwen3.5 Flash, OpenAI-compatible Chat Completions)
        # Prefer QWEN_API_KEY, fall back to DASHSCOPE_API_KEY if set.
        api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY", "")
        model = os.getenv("QWEN_MODEL", "qwen3.5-flash")
        # Default to international compatible-mode endpoint (can be overridden).
        base_url = os.getenv(
            "QWEN_BASE_URL",
            "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
        )
        temperature = _get_float_env("QWEN_TEMPERATURE", 0.1)
    else:
        api_key = ""
        base_url = ""
        temperature = 0.1

    # Allow caller to supply API key (e.g. from web form); overrides env.
    if api_key_override is not None and str(api_key_override).strip():
        api_key = str(api_key_override).strip()

    if not api_key:
        raise RuntimeError(
            f"Missing API key for provider {provider.value}. "
            "Set it in .env or enter it in the app (sidebar)."
        )

    base_url = (base_url or "").rstrip("/")
    return LLMConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
    )

