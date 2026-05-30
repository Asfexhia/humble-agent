"""Shared LLM client.

Provider-agnostic: it talks to ANY OpenAI-compatible endpoint. You choose the
provider purely through environment variables (or a local .env file), so the
same code works with OpenAI, DeepSeek, Qwen/DashScope, Zhipu GLM, Moonshot,
or a local Ollama server.

Environment variables
---------------------
LLM_BASE_URL   e.g. https://api.deepseek.com/v1
                    https://dashscope.aliyuncs.com/compatible-mode/v1   (Qwen)
                    https://open.bigmodel.cn/api/paas/v4                (Zhipu)
                    http://localhost:11434/v1                           (Ollama)
                    https://api.openai.com/v1                           (OpenAI)
LLM_API_KEY    your key (for Ollama any non-empty string works, e.g. "ollama")
LLM_MODEL      e.g. deepseek-chat / qwen-plus / glm-4 / gpt-4o-mini / llama3.1
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    """Tiny .env loader (no external dependency). Looks in CWD and project root."""
    for candidate in (Path(".env"), Path(__file__).resolve().parent.parent / ".env"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
            return


_load_dotenv()


class LLMConfig:
    def __init__(self):
        self.base_url = os.environ.get("LLM_BASE_URL") or None
        self.api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


_client = None


def get_client():
    """Return a cached OpenAI-compatible client, or raise a helpful error."""
    global _client
    if _client is not None:
        return _client

    cfg = LLMConfig()
    if not cfg.configured:
        raise RuntimeError(
            "No LLM configured. Set LLM_API_KEY (and usually LLM_BASE_URL / "
            "LLM_MODEL) in your environment or in a .env file. "
            "See .env.example."
        )
    _fix_ssl_cert_env()
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Please `pip install openai`.") from exc

    _client = OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    return _client


def _fix_ssl_cert_env() -> None:
    """Self-heal a broken SSL_CERT_FILE / SSL_CERT_DIR.

    If these env vars point to a path that no longer exists, the httpx client
    used by `openai` crashes with FileNotFoundError when building its SSL
    context (even for plain-HTTP local endpoints like Ollama). We repoint them
    to certifi's bundle, or drop them.
    """
    bad = any(
        os.environ.get(var) and not os.path.exists(os.environ[var])
        for var in ("SSL_CERT_FILE", "SSL_CERT_DIR")
    )
    if not bad:
        return
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
        os.environ.pop("SSL_CERT_DIR", None)
    except Exception:
        os.environ.pop("SSL_CERT_FILE", None)
        os.environ.pop("SSL_CERT_DIR", None)


def chat(messages, temperature: float = 0.3, model: str | None = None) -> str:
    """One-shot chat completion -> returns the assistant's text."""
    cfg = LLMConfig()
    client = get_client()
    resp = client.chat.completions.create(
        model=model or cfg.model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def is_configured() -> bool:
    return LLMConfig().configured
