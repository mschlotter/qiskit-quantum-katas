"""Helpers for OpenAI-compatible endpoints (LiteLLM proxy, vLLM)."""

import os
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

DEFAULT_LITELLM_PORT = 4000
DEFAULT_LITELLM_BASE_URL = f"http://localhost:{DEFAULT_LITELLM_PORT}/v1"

# LiteLLM aliases that are configured for other tools and are not benchmark targets.
DEFAULT_DISCOVER_EXCLUDE = ("extract",)


def normalize_base_url(value: str, default_port: int = DEFAULT_LITELLM_PORT) -> str:
    """Turn a host, host:port or URL into an OpenAI-compatible base URL ending in /v1.

    "10.100.8.1"                -> "http://10.100.8.1:4000/v1"
    "10.100.8.1:4100"           -> "http://10.100.8.1:4100/v1"
    "https://llm.example.com"   -> "https://llm.example.com/v1"
    """
    value = value.strip()
    if not value:
        raise ValueError("Host or base URL must not be empty")

    has_scheme = "://" in value
    parts = urlsplit(value if has_scheme else f"http://{value}")
    if (
        parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
        or parts.password is not None or parts.query or parts.fragment
        or any(c.isspace() for c in value)
    ):
        raise ValueError("Expected an HTTP(S) endpoint without credentials, query or fragment")

    netloc = parts.netloc
    port = parts.port  # validates the port even for a full URL
    if not has_scheme and port is None:
        netloc = f"{netloc}:{default_port}"

    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def default_litellm_base_url() -> str:
    """LITELLM_BASE_URL from the environment, else the local proxy."""
    value = os.environ.get("LITELLM_BASE_URL")
    return normalize_base_url(value) if value else DEFAULT_LITELLM_BASE_URL


def discover_models(base_url: str, api_key: Optional[str], timeout: float = 10.0) -> list[str]:
    """List the model ids an OpenAI-compatible server advertises on GET <base_url>/models."""
    import requests

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = f"{base_url.rstrip('/')}/models"
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as e:
        hint = " (check LITELLM_API_KEY)" if getattr(e.response, "status_code", None) == 401 else ""
        raise RuntimeError(f"Model discovery failed for {url}: {e}{hint}") from e
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
        for entry in entries
    ):
        raise ValueError("Malformed LiteLLM model list: expected data containing model IDs")
    return [entry["id"] for entry in entries]
