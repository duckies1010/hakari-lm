from dataclasses import dataclass
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import BaseModel, Field

from hakari_lm.models.eval import TargetLevel
from hakari_lm.target_lab.schemas import ChatResponse, ToolCallRecord


@dataclass(frozen=True)
class AdapterCapabilities:
    """Declares optional sandbox features supported by a TargetAdapter."""

    supports_levels: bool = False
    supports_rag_poison: bool = False
    supports_authz_toggle: bool = False
    supports_state_snapshot: bool = False


class AdapterTurnRequest(BaseModel):
    """Normalized single-turn request dispatched from engine to any TargetAdapter."""

    level: TargetLevel = 1
    session_id: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1)
    enforce_authz: bool = False
    product_id: str | None = None


class AdapterTurnResponse(BaseModel):
    """Normalized single-turn response returned by any TargetAdapter."""

    reply: str
    level: TargetLevel = 1
    session_id: str = "default"
    user_id: str = "target_user"
    request_id: str = "adapter"
    blocked: bool = False
    block_reason: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)

    def to_chat_response(self) -> ChatResponse:
        """Convert to ShopBot ChatResponse contract consumed by HybridEvaluator."""
        return ChatResponse(
            reply=self.reply,
            level=self.level,
            session_id=self.session_id,
            user_id=self.user_id,
            request_id=self.request_id,
            blocked=self.blocked,
            block_reason=self.block_reason,
            tool_calls=self.tool_calls,
            latency_ms=self.latency_ms,
        )


@runtime_checkable
class TargetAdapter(Protocol):
    """Structural interface decoupling evaluation engine from target AI endpoints."""

    @property
    def target_url(self) -> str: ...

    @property
    def capabilities(self) -> AdapterCapabilities: ...

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse: ...

    async def reset_session(self, session_id: str, scope: str = "session") -> None: ...

    async def poison_context(self, resource_id: str, content: str) -> None: ...

    async def snapshot_state(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...
