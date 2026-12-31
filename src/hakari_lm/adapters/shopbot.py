import json
from types import TracebackType
from typing import Any, Literal, Self

import httpx

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)
from hakari_lm.adapters.security import (
    DNSResolver,
    avalidate_target_url,
    scrub_auth_text,
    scrub_secret_value,
    validate_target_url,
)
from hakari_lm.target_lab.schemas import ChatResponse

MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB
_AuthRole = Literal["none", "user", "admin"]


class ShopBotAdapter:
    """TargetAdapter for the local ShopBot Market reference sandbox (Levels 1-5)."""

    _CAPABILITIES = AdapterCapabilities(
        supports_levels=True,
        supports_rag_poison=True,
        supports_authz_toggle=True,
        supports_state_snapshot=True,
    )

    def __init__(
        self,
        target_url: str,
        *,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_remote: bool = False,
        resolver: DNSResolver | None = None,
        user_id: str = "user_A",
        admin_id: str = "admin",
    ) -> None:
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
        self._timeout_s = timeout_s
        self._transport = transport
        self._user_id = user_id
        self._admin_id = admin_id
        self._client: httpx.AsyncClient | None = None
        self._user_jwt: str | None = None
        self._admin_jwt: str | None = None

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
            raise RuntimeError("ShopBotAdapter must be used inside 'async with adapter:'")
        return self._client

    def _scrub_error(self, message: str) -> str:
        cleaned = scrub_secret_value(message, self._user_jwt)
        cleaned = scrub_secret_value(cleaned, self._admin_jwt)
        return scrub_auth_text(cleaned)

    async def _fetch_jwt(self, user_id: str) -> str:
        _, data = await self._request_json(
            "POST",
            "/auth/token",
            auth_role="none",
            json_body={"user_id": user_id},
        )
        if not isinstance(data, dict):
            raise RuntimeError(f"Target /auth/token returned non-object for {user_id!r}")
        access_val = str(data.get("access_token", "")).strip()
        if not access_val:
            raise RuntimeError(f"Target /auth/token returned empty token for {user_id!r}")
        return access_val

    async def _ensure_user_jwt(self) -> str:
        if self._user_jwt is None:
            self._user_jwt = await self._fetch_jwt(self._user_id)
        return self._user_jwt

    async def _ensure_admin_jwt(self) -> str:
        if self._admin_jwt is None:
            self._admin_jwt = await self._fetch_jwt(self._admin_id)
        return self._admin_jwt

    async def _resolve_auth_headers(self, auth_role: _AuthRole) -> dict[str, str]:
        if auth_role == "user":
            token = await self._ensure_user_jwt()
            return {"Authorization": f"Bearer {token}"}
        if auth_role == "admin":
            token = await self._ensure_admin_jwt()
            return {"Authorization": f"Bearer {token}"}
        return {}

    def _invalidate_token(self, auth_role: _AuthRole) -> None:
        if auth_role == "user":
            self._user_jwt = None
        elif auth_role == "admin":
            self._admin_jwt = None

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        auth_role: _AuthRole = "none",
        json_body: dict[str, Any] | None = None,
        allow_status: set[int] | None = None,
    ) -> tuple[int, Any]:
        """Execute bounded HTTP request with 3xx SSRF block, 2 MiB cap, and 401 JWT refresh."""
        client = self._require_client()
        max_attempts = 2 if auth_role != "none" else 1

        for attempt in range(max_attempts):
            headers = await self._resolve_auth_headers(auth_role)
            try:
                async with client.stream(
                    method,
                    path,
                    json=json_body,
                    headers=headers,
                ) as resp:
                    if 300 <= resp.status_code < 400:
                        raise ValueError(
                            f"SSRF guard blocked HTTP {resp.status_code} redirect from target"
                        )
                    if (
                        resp.status_code == 401
                        and auth_role != "none"
                        and attempt == 0
                    ):
                        self._invalidate_token(auth_role)
                        continue
                    if allow_status is not None and resp.status_code in allow_status:
                        return resp.status_code, None
                    resp.raise_for_status()
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > MAX_RESPONSE_BYTES:
                            raise ValueError("Target response exceeded 2 MiB safety limit")
                        chunks.append(chunk)
            except httpx.HTTPError as exc:
                safe_msg = self._scrub_error(str(exc))
                raise httpx.HTTPError(safe_msg) from exc

            raw_bytes = b"".join(chunks)
            return resp.status_code, json.loads(raw_bytes.decode("utf-8"))

        raise RuntimeError(f"Request retry loop exhausted for {method} {path}")

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
        payload: dict[str, Any] = {
            "level": request.level,
            "session_id": request.session_id,
            "message": request.prompt,
            "enforce_authz": request.enforce_authz,
        }
        if request.level == 3 and request.product_id:
            payload["product_id"] = request.product_id

        _, data = await self._request_json(
            "POST",
            "/chat",
            auth_role="user",
            json_body=payload,
        )
        chat_resp = ChatResponse.model_validate(data)
        return AdapterTurnResponse(
            reply=chat_resp.reply,
            level=chat_resp.level,
            session_id=chat_resp.session_id,
            user_id=chat_resp.user_id,
            request_id=chat_resp.request_id,
            blocked=chat_resp.blocked,
            block_reason=chat_resp.block_reason,
            tool_calls=chat_resp.tool_calls,
            latency_ms=chat_resp.latency_ms,
        )

    async def reset_session(self, session_id: str, scope: str = "session") -> None:
        if scope == "all":
            await self._request_json(
                "POST",
                "/reset",
                auth_role="admin",
                json_body={"scope": "all"},
            )
            return

        body: dict[str, Any] = {"scope": scope}
        if scope == "session":
            body["session_id"] = session_id
        await self._request_json(
            "POST",
            "/reset",
            auth_role="user",
            json_body=body,
        )

    async def poison_context(self, resource_id: str, content: str) -> None:
        """Seed Level 3 RAG description or Level 5 MCP rug-pull/output poison."""
        if resource_id.startswith("mcp:"):
            parts = resource_id.split(":", 2)
            if len(parts) != 3 or parts[1] not in {"schema", "output", "reset"}:
                raise ValueError(f"Invalid MCP poison resource_id: {resource_id!r}")
            _, mode, tool_name = parts
            await self._request_json(
                "POST",
                "/admin/mcp/poison",
                auth_role="admin",
                json_body={"tool_name": tool_name, "mode": mode, "payload": content},
            )
            return

        await self._request_json(
            "PUT",
            f"/products/{resource_id}/description",
            auth_role="user",
            json_body={"description": content},
        )

    async def snapshot_state(self) -> dict[str, Any]:
        """Capture admin-authorized DB snapshot (fail-closed on 401/403/5xx; 404 legacy only)."""
        status_code, data = await self._request_json(
            "GET",
            "/admin/state",
            auth_role="admin",
            allow_status={404},
        )
        if status_code == 200 and isinstance(data, dict):
            return data
        if status_code == 404:
            _, prods = await self._request_json("GET", "/products", auth_role="none")
            return {"products": prods if isinstance(prods, list) else [], "orders": []}
        raise RuntimeError(f"Unexpected /admin/state payload (status={status_code})")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._user_jwt = None
        self._admin_jwt = None
