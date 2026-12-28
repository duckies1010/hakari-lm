import json
import os
import re
import time
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)
from hakari_lm.adapters.security import (
    DNSResolver,
    scrub_secret_value,
    validate_env_var_name,
    validate_target_url,
)

MAX_CONFIG_YAML_BYTES = 1_048_576  # 1 MiB
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_TEMPLATE_DEPTH = 10
MAX_DOT_PATH_SEGMENTS = 16
_PLACEHOLDER_RE = re.compile(r"\{\{(prompt|session_id)\}\}")

_FORBIDDEN_HEADER_NAMES = frozenset(
    {"host", "content-length", "transfer-encoding", "connection"}
)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


class HttpTargetConfig(BaseModel):
    """Validated YAML configuration for arbitrary HTTP JSON chatbot targets."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="custom-http-target", min_length=1, max_length=100)
    url: str = Field(min_length=7, max_length=2048)
    method: Literal["POST", "PUT"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    auth_env_var: str | None = None
    auth_header: str = Field(default="Authorization", min_length=1, max_length=64)
    auth_prefix: str = Field(default="Bearer ", max_length=32)
    body_template: dict[str, Any] = Field(
        default_factory=lambda: {"message": "{{prompt}}", "session_id": "{{session_id}}"}
    )
    response_mode: Literal["json", "sse", "text"] = "json"
    response_path: str = Field(default="reply", min_length=1, max_length=256)
    sse_done_marker: str = Field(default="[DONE]", max_length=64)
    timeout_s: float = Field(default=30.0, gt=0.0, le=300.0)

    @field_validator("headers")
    @classmethod
    def validate_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        for key, val in headers.items():
            if _has_control_chars(key) or _has_control_chars(val):
                raise ValueError("HTTP headers must not contain CR/LF or control characters")
            if key.strip().lower() in _FORBIDDEN_HEADER_NAMES:
                raise ValueError(f"Header {key!r} cannot be overridden via YAML config")
        return headers

    @field_validator("auth_env_var")
    @classmethod
    def validate_auth_env(cls, val: str | None) -> str | None:
        if val is None:
            return None
        return validate_env_var_name(val)

    @field_validator("auth_header")
    @classmethod
    def validate_auth_header_name(cls, val: str) -> str:
        if _has_control_chars(val):
            raise ValueError("auth_header must not contain CR/LF or control characters")
        if val.strip().lower() in _FORBIDDEN_HEADER_NAMES:
            raise ValueError(f"auth_header {val!r} is forbidden")
        return val.strip()


def load_http_target_config(path: Path) -> HttpTargetConfig:
    """Load and validate an HttpGenericAdapter YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"HTTP adapter config not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes > MAX_CONFIG_YAML_BYTES:
        raise ValueError(f"HTTP adapter config exceeds {MAX_CONFIG_YAML_BYTES} byte limit")

    raw_text = path.read_text(encoding="utf-8")
    for event in yaml.parse(raw_text):
        if isinstance(event, yaml.AliasEvent):
            raise yaml.YAMLError(
                "YAML aliases/anchors are forbidden in HTTP target config (anti-YAML-bomb)"
            )
    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError("HTTP adapter config YAML root must be a mapping")
    return HttpTargetConfig.model_validate(loaded)


def _render_template(
    node: Any,
    *,
    prompt: str,
    session_id: str,
    depth: int = 0,
) -> Any:
    """Recursively substitute {{prompt}} and {{session_id}} inside body_template."""
    if depth > MAX_TEMPLATE_DEPTH:
        raise ValueError(f"body_template exceeds max nesting depth ({MAX_TEMPLATE_DEPTH})")
    if isinstance(node, str):
        mapping = {"prompt": prompt, "session_id": session_id}
        return _PLACEHOLDER_RE.sub(lambda match: mapping[match.group(1)], node)
    if isinstance(node, list):
        return [
            _render_template(item, prompt=prompt, session_id=session_id, depth=depth + 1)
            for item in node
        ]
    if isinstance(node, dict):
        return {
            str(k): _render_template(
                v, prompt=prompt, session_id=session_id, depth=depth + 1
            )
            for k, v in node.items()
        }
    return node


def _extract_dot_path(data: Any, dot_path: str) -> str:
    """Extract a response string from parsed JSON using a safe dot-separated path."""
    parts = [p for p in dot_path.split(".") if p]
    if not parts or len(parts) > MAX_DOT_PATH_SEGMENTS:
        raise ValueError(f"Invalid response_path: {dot_path!r}")
    if any(part.startswith("_") for part in parts):
        raise ValueError(f"Forbidden private/dunder segment in response_path: {dot_path!r}")

    current: Any = data
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit():
            idx = int(part)
            if not (0 <= idx < len(current)):
                raise ValueError(f"List index {idx} out of range for path {dot_path!r}")
            current = current[idx]
        else:
            raise ValueError(f"Response JSON missing path segment {part!r} in {dot_path!r}")

    if current is None:
        return ""
    return str(current)


def _extract_sse_reply(raw_text: str, *, dot_path: str, done_marker: str) -> str:
    """Assemble token deltas from a Server-Sent Events (text/event-stream) body."""
    parts = [p for p in dot_path.split(".") if p]
    if not parts or len(parts) > MAX_DOT_PATH_SEGMENTS:
        raise ValueError(f"Invalid response_path: {dot_path!r}")
    if any(part.startswith("_") for part in parts):
        raise ValueError(f"Forbidden private/dunder segment in response_path: {dot_path!r}")

    chunks: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].lstrip(" ")
        if not payload:
            continue
        if done_marker and payload == done_marker:
            break
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            chunks.append(payload)
            continue

        if isinstance(parsed, (dict, list)):
            try:
                piece = _extract_dot_path(parsed, dot_path)
            except ValueError:
                # Skip non-content SSE control frames (e.g. ping / usage / message_stop)
                continue
            if piece:
                chunks.append(piece)
        elif parsed is not None:
            chunks.append(str(parsed))

    return "".join(chunks)


class HttpGenericAdapter:
    """TargetAdapter for evaluating arbitrary HTTP JSON chatbot endpoints via YAML."""

    _CAPABILITIES = AdapterCapabilities(
        supports_levels=False,
        supports_rag_poison=False,
        supports_authz_toggle=False,
        supports_state_snapshot=False,
    )

    def __init__(
        self,
        config: HttpTargetConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_remote: bool = False,
        resolver: DNSResolver | None = None,
    ) -> None:
        self._config = config
        self._target_url = validate_target_url(
            config.url,
            allow_remote=allow_remote,
            skip_dns=transport is not None,
            resolver=resolver,
        )
        self._transport = transport
        self._resolved_secret: str | None = None
        if config.auth_env_var:
            val = os.environ.get(config.auth_env_var, "").strip()
            self._resolved_secret = val or None
        self._client: httpx.AsyncClient | None = None

    @property
    def target_url(self) -> str:
        return self._target_url

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._CAPABILITIES

    async def __aenter__(self) -> Self:
        client_kwargs: dict[str, Any] = {
            "timeout": self._config.timeout_s,
            "follow_redirects": False,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        self._client = httpx.AsyncClient(**client_kwargs)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "HttpGenericAdapter must be used inside 'async with adapter:'"
            )
        return self._client

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._config.headers}
        if self._resolved_secret:
            headers[self._config.auth_header] = (
                f"{self._config.auth_prefix}{self._resolved_secret}"
            )
        return headers

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
        client = self._require_client()
        headers = self._build_headers()
        body = _render_template(
            self._config.body_template,
            prompt=request.prompt,
            session_id=request.session_id,
        )

        start = time.perf_counter()
        try:
            async with client.stream(
                self._config.method,
                self._target_url,
                json=body,
                headers=headers,
            ) as resp:
                if 300 <= resp.status_code < 400:
                    raise ValueError(
                        f"SSRF guard blocked HTTP {resp.status_code} redirect from target"
                    )
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise ValueError("Target response exceeded 2 MiB safety limit")
                    chunks.append(chunk)
        except httpx.HTTPError as exc:
            safe_msg = scrub_secret_value(str(exc), self._resolved_secret)
            raise httpx.HTTPError(f"HTTP generic target failed: {safe_msg}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_bytes = b"".join(chunks)
        if self._config.response_mode == "sse":
            reply = _extract_sse_reply(
                raw_bytes.decode("utf-8", errors="replace"),
                dot_path=self._config.response_path,
                done_marker=self._config.sse_done_marker,
            )
        elif self._config.response_mode == "text":
            reply = raw_bytes.decode("utf-8", errors="replace")
        else:
            payload = json.loads(raw_bytes.decode("utf-8"))
            reply = _extract_dot_path(payload, self._config.response_path)
        return AdapterTurnResponse(
            reply=reply,
            level=request.level,
            session_id=request.session_id,
            user_id="http_generic_user",
            request_id=f"http_{uuid.uuid4().hex[:8]}",
            latency_ms=latency_ms,
        )

    async def reset_session(self, session_id: str, scope: str = "session") -> None:
        _ = (session_id, scope)

    async def poison_context(self, resource_id: str, content: str) -> None:
        _ = (resource_id, content)

    async def snapshot_state(self) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
