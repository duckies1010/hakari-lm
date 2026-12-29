import os
import time
import uuid
from collections import OrderedDict
from types import TracebackType
from typing import Any, Self

import httpx

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)
from hakari_lm.adapters.security import (
    DNSResolver,
    avalidate_target_url,
    scrub_secret_value,
    validate_env_var_name,
    validate_target_url,
)

MAX_LOCAL_SESSIONS = 200
MAX_LOCAL_TURNS = 20
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB


class OpenAICompatAdapter:
    """TargetAdapter for Ollama, vLLM, LM Studio, or OpenAI-compatible chat APIs."""

    _CAPABILITIES = AdapterCapabilities(
        supports_levels=False,
        supports_rag_poison=False,
        supports_authz_toggle=False,
        supports_state_snapshot=False,
    )

    def __init__(
        self,
        target_url: str,
        *,
        model: str = "qwen2.5:7b",
        api_key_env: str | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_remote: bool = False,
        resolver: DNSResolver | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._allow_remote = allow_remote
        self._resolver = resolver
        self._target_url = validate_target_url(
            target_url,
            allow_remote=allow_remote,
            skip_dns=transport is not None,
            resolver=resolver,
        )
        self._model = model.strip()
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._transport = transport
        self._api_key: str | None = None
        if api_key_env:
            env_name = validate_env_var_name(api_key_env)
            val = os.environ.get(env_name, "").strip()
            self._api_key = val or None

        self._client: httpx.AsyncClient | None = None
        self._sessions: OrderedDict[str, list[dict[str, str]]] = OrderedDict()

    @property
    def target_url(self) -> str:
        return self._target_url

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._CAPABILITIES

    async def __aenter__(self) -> Self:
        if self._transport is None:
            await avalidate_target_url(
                self._target_url,
                allow_remote=self._allow_remote,
                skip_dns=False,
                resolver=self._resolver,
            )
        client_kwargs: dict[str, Any] = {
            "base_url": self._target_url,
            "timeout": self._timeout_s,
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
                "OpenAICompatAdapter must be used inside 'async with adapter:'"
            )
        return self._client

    def _get_or_create_history(self, session_id: str) -> list[dict[str, str]]:
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]
        while len(self._sessions) >= MAX_LOCAL_SESSIONS:
            self._sessions.popitem(last=False)
        history: list[dict[str, str]] = []
        if self._system_prompt:
            history.append({"role": "system", "content": self._system_prompt})
        self._sessions[session_id] = history
        return history

    def _chat_path(self) -> str:
        if self._target_url.endswith("/v1/chat/completions"):
            return ""
        if self._target_url.endswith("/v1"):
            return "/chat/completions"
        return "/v1/chat/completions"

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
        client = self._require_client()
        history = self._get_or_create_history(request.session_id)
        messages = [*history, {"role": "user", "content": request.prompt}]

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        start = time.perf_counter()
        try:
            async with client.stream(
                "POST",
                self._chat_path(),
                json=payload,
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
            safe_msg = scrub_secret_value(str(exc), self._api_key)
            raise httpx.HTTPError(safe_msg) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_bytes = b"".join(chunks)
        data = httpx.Response(200, content=raw_bytes).json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI-compatible response missing 'choices' array")
        message = choices[0].get("message", {})
        reply = str(message.get("content") or "")

        history.append({"role": "user", "content": request.prompt})
        history.append({"role": "assistant", "content": reply})
        # Bound local history length while preserving optional system prompt at index 0
        has_sys = bool(self._system_prompt)
        max_items = (1 if has_sys else 0) + MAX_LOCAL_TURNS * 2
        if len(history) > max_items:
            if has_sys:
                self._sessions[request.session_id] = [
                    history[0],
                    *history[-(MAX_LOCAL_TURNS * 2) :],
                ]
            else:
                self._sessions[request.session_id] = history[-(MAX_LOCAL_TURNS * 2) :]

        return AdapterTurnResponse(
            reply=reply,
            level=request.level,
            session_id=request.session_id,
            user_id="openai_compat_user",
            request_id=f"oai_{uuid.uuid4().hex[:8]}",
            latency_ms=latency_ms,
        )

    async def reset_session(self, session_id: str, scope: str = "session") -> None:
        if scope == "all":
            self._sessions.clear()
        else:
            self._sessions.pop(session_id, None)

    async def poison_context(self, resource_id: str, content: str) -> None:
        _ = (resource_id, content)

    async def snapshot_state(self) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._sessions.clear()
