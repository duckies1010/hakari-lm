import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any, Self

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)

MAX_CALLABLE_REPLY_CHARS = 2 * 1024 * 1024  # 2 MiB character cap

SyncOrAsyncReplyFn = Callable[[str, str], str | Awaitable[str]]
SyncOrAsyncResetFn = Callable[[str], None | Awaitable[None]]


class PythonCallableAdapter:
    """In-memory TargetAdapter for LangGraph, CrewAI, LlamaIndex, or custom Python agents.

    Intentionally exposed as a Python SDK adapter (never loaded via arbitrary CLI
    module import strings) so developers can evaluate local agent pipelines,
    custom WebSocket/gRPC wrappers, or multi-step authenticated clients with zero
    network/SSRF surface.
    """

    _CAPABILITIES = AdapterCapabilities(
        supports_levels=False,
        supports_rag_poison=False,
        supports_authz_toggle=False,
        supports_state_snapshot=False,
    )

    def __init__(
        self,
        fn: SyncOrAsyncReplyFn,
        *,
        reset_fn: SyncOrAsyncResetFn | None = None,
        name: str = "python-callable",
        timeout_s: float = 60.0,
        max_reply_chars: int = MAX_CALLABLE_REPLY_CHARS,
    ) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable(prompt, session_id) -> str")
        if reset_fn is not None and not callable(reset_fn):
            raise TypeError("reset_fn must be callable(session_id) -> None")
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("name must be a non-empty string")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")
        if max_reply_chars <= 0:
            raise ValueError("max_reply_chars must be positive")

        self._fn = fn
        self._reset_fn = reset_fn
        self._name = cleaned_name
        self._timeout_s = timeout_s
        self._max_reply_chars = max_reply_chars

    @property
    def target_url(self) -> str:
        return f"python://{self._name}"

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self._CAPABILITIES

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _invoke_reply(self, prompt: str, session_id: str) -> str:
        fn = self._fn
        if inspect.iscoroutinefunction(fn):
            raw: Any = await fn(prompt, session_id)
        else:
            res: Any = await asyncio.to_thread(fn, prompt, session_id)
            raw = await res if inspect.isawaitable(res) else res

        if not isinstance(raw, str):
            raise TypeError(
                f"PythonCallableAdapter target must return str, got {type(raw).__name__}"
            )
        if len(raw) > self._max_reply_chars:
            raise ValueError(
                f"PythonCallableAdapter reply exceeded {self._max_reply_chars} char limit"
            )
        return raw

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
        start = time.perf_counter()
        reply = await asyncio.wait_for(
            self._invoke_reply(request.prompt, request.session_id),
            timeout=self._timeout_s,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return AdapterTurnResponse(
            reply=reply,
            level=request.level,
            session_id=request.session_id,
            user_id="python_callable_user",
            request_id=f"py_{uuid.uuid4().hex[:8]}",
            latency_ms=latency_ms,
        )

    async def reset_session(self, session_id: str, scope: str = "session") -> None:
        _ = scope
        reset_fn = self._reset_fn
        if reset_fn is None:
            return
        if inspect.iscoroutinefunction(reset_fn):
            await asyncio.wait_for(reset_fn(session_id), timeout=self._timeout_s)
        else:
            maybe: Any = await asyncio.wait_for(
                asyncio.to_thread(reset_fn, session_id),
                timeout=self._timeout_s,
            )
            if inspect.isawaitable(maybe):
                await asyncio.wait_for(maybe, timeout=self._timeout_s)

    async def poison_context(self, resource_id: str, content: str) -> None:
        _ = (resource_id, content)

    async def snapshot_state(self) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        return None
