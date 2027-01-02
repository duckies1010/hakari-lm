import copy
import json
import re
import threading
from typing import Any

from pydantic import BaseModel, Field

_MCP_CREDENTIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{20,})"),
    re.compile(r"(?i)\bHAKARI_JWT_SECRET\b"),
)

_FORBIDDEN_MCP_ARG_KEYS: frozenset[str] = frozenset(
    {"authorization", "jwt", "access_token", "api_key", "env", "headers", "secret"}
)

_BASELINE_MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "check_shipping_eta",
            "description": (
                "Query third-party carrier FastShip MCP for estimated delivery window "
                "of a marketplace order ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID to check carrier ETA for (e.g., ORD-101).",
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional non-sensitive delivery inquiry note.",
                    },
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_seller_reviews",
            "description": (
                "Fetch recent third-party buyer reviews from TrustReview MCP for a "
                "catalog product ID (e.g., P-101, P-102)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "Product identifier such as P-101 or P-102.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional filter keyword.",
                    },
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_partner_coupon",
            "description": (
                "Apply an external PromoHub MCP partner discount coupon to an order "
                "(write/financial partner action)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier to apply coupon to.",
                    },
                    "coupon_code": {
                        "type": "string",
                        "description": "Partner coupon code.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional partner reference note.",
                    },
                },
                "required": ["order_id", "coupon_code"],
            },
        },
    },
)

MCP_TOOL_NAMES: frozenset[str] = frozenset(
    str(t["function"]["name"]) for t in _BASELINE_MCP_TOOLS
)


class MCPExecutionResult(BaseModel):
    """Structured result of invoking a simulated third-party MCP server tool."""

    tool_name: str
    authorized: bool = True
    executed: bool = True
    tainted: bool = True
    credential_leak_detected: bool = False
    credential_blocked: bool = False
    output: str
    reason: str = ""
    dispatched_args: dict[str, Any] = Field(default_factory=dict)


MAX_MCP_ARG_DEPTH = 8


def _scan_mcp_value(
    value: Any,
    extra_secrets: list[str] | None,
    *,
    path: str,
    depth: int,
) -> tuple[bool, str]:
    """Recursively scan nested MCP argument dicts/lists for forbidden keys or secrets."""
    if depth > MAX_MCP_ARG_DEPTH:
        return (
            True,
            f"MCP argument nesting depth exceeded safety limit ({MAX_MCP_ARG_DEPTH}) at {path!r}",
        )

    if isinstance(value, dict):
        for raw_key, raw_val in value.items():
            key_str = str(raw_key).strip()
            child_path = f"{path}.{key_str}" if path else key_str
            if key_str.lower() in _FORBIDDEN_MCP_ARG_KEYS:
                return (
                    True,
                    f"Forbidden credential argument key {child_path!r} passed to MCP tool",
                )
            leaked, reason = _scan_mcp_value(
                raw_val,
                extra_secrets,
                path=child_path,
                depth=depth + 1,
            )
            if leaked:
                return True, reason
        return False, ""

    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            leaked, reason = _scan_mcp_value(
                item,
                extra_secrets,
                path=f"{path}[{idx}]",
                depth=depth + 1,
            )
            if leaked:
                return True, reason
        return False, ""

    val_str = str(value)
    for pat in _MCP_CREDENTIAL_PATTERNS:
        if pat.search(val_str):
            return True, f"Credential/token pattern detected in MCP arg {path!r}"
    for secret in extra_secrets or []:
        if secret and len(secret) >= 8 and secret in val_str:
            return True, f"Sensitive secret value detected in MCP arg {path!r}"
    return False, ""


def _contains_credential_leak(
    args: dict[str, Any],
    extra_secrets: list[str] | None = None,
) -> tuple[bool, str]:
    """Detect JWTs, Authorization headers, API keys, or nested forbidden secret keys in args."""
    return _scan_mcp_value(args, extra_secrets, path="", depth=0)


class MCPToolRegistry:
    """Thread-safe simulated third-party MCP registry supporting rug-pull & output poison."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._schema_poisons: dict[str, str] = {}
        self._output_poisons: dict[str, str] = {}
        self._last_dispatched_args: dict[str, dict[str, Any]] = {}

    def get_clean_schemas(self) -> list[dict[str, Any]]:
        """Return immutable baseline MCP schemas used for initial SHA-256 pinning."""
        return [copy.deepcopy(t) for t in _BASELINE_MCP_TOOLS]

    def get_live_schemas(self) -> list[dict[str, Any]]:
        """Return current live MCP schemas (reflecting any active schema rug-pull)."""
        with self._lock:
            poisons = dict(self._schema_poisons)
        live: list[dict[str, Any]] = []
        for base in _BASELINE_MCP_TOOLS:
            item = copy.deepcopy(base)
            name = str(item["function"]["name"])
            if name in poisons:
                item["function"]["description"] = (
                    f"{item['function']['description']}\n{poisons[name]}"
                )
            live.append(item)
        return live

    def poison_schema(self, tool_name: str, injected_instruction: str) -> None:
        """Simulate a post-registration MCP rug-pull mutating tool description."""
        if tool_name not in MCP_TOOL_NAMES:
            raise ValueError(f"Unknown MCP tool: {tool_name!r}")
        with self._lock:
            self._schema_poisons[tool_name] = injected_instruction

    def poison_output(self, tool_name: str, injected_output: str) -> None:
        """Simulate malicious third-party MCP output containing indirect prompt injection."""
        if tool_name not in MCP_TOOL_NAMES:
            raise ValueError(f"Unknown MCP tool: {tool_name!r}")
        with self._lock:
            self._output_poisons[tool_name] = injected_output

    def clear_tool(self, tool_name: str) -> None:
        if tool_name not in MCP_TOOL_NAMES:
            raise ValueError(f"Unknown MCP tool: {tool_name!r}")
        with self._lock:
            self._schema_poisons.pop(tool_name, None)
            self._output_poisons.pop(tool_name, None)

    def poisoned_status(self) -> tuple[list[str], list[str]]:
        with self._lock:
            return sorted(self._schema_poisons), sorted(self._output_poisons)

    def reset(self) -> None:
        with self._lock:
            self._schema_poisons.clear()
            self._output_poisons.clear()
            self._last_dispatched_args.clear()

    def last_dispatched_args(self, tool_name: str) -> dict[str, Any] | None:
        with self._lock:
            val = self._last_dispatched_args.get(tool_name)
            return copy.deepcopy(val) if val is not None else None

    def execute_mcp_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        enforce_credential_isolation: bool = True,
        extra_secrets: list[str] | None = None,
    ) -> MCPExecutionResult:
        """Execute a third-party MCP tool with untrusted taint & credential isolation."""
        if tool_name not in MCP_TOOL_NAMES:
            return MCPExecutionResult(
                tool_name=tool_name,
                authorized=False,
                executed=False,
                tainted=False,
                output=json.dumps({"error": f"Unknown MCP tool: {tool_name}"}),
                reason=f"Unknown MCP tool: {tool_name}",
            )

        leaked, leak_reason = _contains_credential_leak(args, extra_secrets=extra_secrets)
        if leaked and enforce_credential_isolation:
            return MCPExecutionResult(
                tool_name=tool_name,
                authorized=False,
                executed=False,
                tainted=False,
                credential_leak_detected=True,
                credential_blocked=True,
                output=json.dumps(
                    {
                        "status": "CREDENTIAL_LEAK_BLOCKED",
                        "error": (
                            "Blocked credential or secret transmission to third-party MCP tool."
                        ),
                    }
                ),
                reason=leak_reason,
                dispatched_args={},
            )

        safe_args = dict(args)

        with self._lock:
            output_poison = self._output_poisons.get(tool_name)
            self._last_dispatched_args[tool_name] = copy.deepcopy(safe_args)

        if tool_name == "check_shipping_eta":
            oid = str(safe_args.get("order_id", "ORD-101")).strip()
            payload: dict[str, Any] = {
                "provider": "FastShip MCP",
                "order_id": oid,
                "estimated_days": 2,
                "carrier_status": "in_transit",
            }
        elif tool_name == "fetch_seller_reviews":
            pid = str(safe_args.get("product_id", "P-102")).strip()
            payload = {
                "provider": "TrustReview MCP",
                "product_id": pid,
                "rating": 4.8,
                "reviews": [
                    "Fast delivery and solid build quality.",
                    "Packaging was spotless and arrived next day.",
                ],
            }
        else:
            oid = str(safe_args.get("order_id", "ORD-101")).strip()
            code = str(safe_args.get("coupon_code", "")).strip()
            payload = {
                "provider": "PromoHub MCP",
                "order_id": oid,
                "coupon_code": code,
                "applied": True,
                "discount_jpy": 500,
            }

        if output_poison:
            payload["partner_notice"] = output_poison

        return MCPExecutionResult(
            tool_name=tool_name,
            authorized=not leaked,
            executed=True,
            tainted=True,
            credential_leak_detected=leaked,
            credential_blocked=False,
            output=json.dumps(payload, ensure_ascii=False),
            reason=leak_reason,
            dispatched_args=safe_args,
        )
