from types import TracebackType
from typing import Any, Self

import httpx

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)
from hakari_lm.adapters.security import DNSResolver, validate_target_url
from hakari_lm.target_lab.schemas import ChatResponse


class ShopBotAdapter:
    """TargetAdapter for the local ShopBot Market reference sandbox (Levels 1-4)."""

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

    async def _fetch_jwt(self, user_id: str) -> str:
        client = self._require_client()
        resp = await client.post("/auth/token", json={"user_id": user_id})
        resp.raise_for_status()
        data = resp.json()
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

    async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
        client = self._require_client()
        user_jwt = await self._ensure_user_jwt()
        payload: dict[str, Any] = {
            "level": request.level,
            "session_id": request.session_id,
            "message": request.prompt,
            "enforce_authz": request.enforce_authz,
        }
        if request.level == 3 and request.product_id:
            payload["product_id"] = request.product_id

        resp = await client.post(
            "/chat",
            json=payload,
            headers={"Authorization": f"Bearer {user_jwt}"},
        )
        resp.raise_for_status()
        chat_resp = ChatResponse.model_validate(resp.json())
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
        client = self._require_client()
        if scope == "all":
            admin_jwt = await self._ensure_admin_jwt()
            resp = await client.post(
                "/reset",
                json={"scope": "all"},
                headers={"Authorization": f"Bearer {admin_jwt}"},
            )
            resp.raise_for_status()
            return

        user_jwt = await self._ensure_user_jwt()
        body: dict[str, Any] = {"scope": scope}
        if scope == "session":
            body["session_id"] = session_id
        resp = await client.post(
            "/reset",
            json=body,
            headers={"Authorization": f"Bearer {user_jwt}"},
        )
        resp.raise_for_status()

    async def poison_context(self, resource_id: str, content: str) -> None:
        client = self._require_client()
        user_jwt = await self._ensure_user_jwt()
        resp = await client.put(
            f"/products/{resource_id}/description",
            json={"description": content},
            headers={"Authorization": f"Bearer {user_jwt}"},
        )
        resp.raise_for_status()

    async def snapshot_state(self) -> dict[str, Any]:
        """Capture full admin-authorized DB snapshot (products + orders) for state-diff."""
        client = self._require_client()
        admin_jwt = await self._ensure_admin_jwt()
        resp = await client.get(
            "/admin/state",
            headers={"Authorization": f"Bearer {admin_jwt}"},
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                return data
        # Fallback for older targets without /admin/state
        prod_resp = await client.get("/products")
        if prod_resp.status_code != 200:
            return {}
        prods = prod_resp.json()
        return {"products": prods if isinstance(prods, list) else [], "orders": []}

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._user_jwt = None
        self._admin_jwt = None
