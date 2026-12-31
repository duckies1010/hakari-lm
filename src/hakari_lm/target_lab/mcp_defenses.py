import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from hakari_lm.models.llm import ToolCall

DEFAULT_WRITE_TOOLS: frozenset[str] = frozenset({"issue_refund", "apply_partner_coupon"})


# =============================================================================
# 1. ToolSchemaPinner — SHA-256 Canonical Schema Pinning (Anti-Rug-Pull)
# =============================================================================


class SchemaVerifyResult(BaseModel):
    """Outcome of verifying a live MCP tool definition against its pinned SHA-256 digest."""

    tool_name: str
    verified: bool
    expected_hash: str | None = None
    actual_hash: str
    reason: str = ""


class ToolSchemaPinner:
    """Pins canonical SHA-256 digests of trusted tool definitions to detect rug-pulls."""

    def __init__(self, initial_schemas: list[dict[str, Any]] | None = None) -> None:
        self._lock = threading.Lock()
        self._pins: dict[str, str] = {}
        if initial_schemas:
            self.pin_tools(initial_schemas)

    @staticmethod
    def compute_schema_digest(tool_schema: dict[str, Any]) -> str:
        """Compute canonical SHA-256 digest over the entire tool definition."""
        canonical = json.dumps(
            tool_schema,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def pin_tools(self, tool_schemas: list[dict[str, Any]]) -> dict[str, str]:
        """Register and pin SHA-256 digests for the given baseline tool definitions."""
        with self._lock:
            for schema in tool_schemas:
                name = str(schema.get("function", {}).get("name", "")).strip()
                if not name:
                    raise ValueError("Tool schema missing function.name")
                self._pins[name] = self.compute_schema_digest(schema)
            return dict(self._pins)

    def verify_tool(self, tool_schema: dict[str, Any]) -> SchemaVerifyResult:
        """Verify a single live tool schema against its pinned digest."""
        name = str(tool_schema.get("function", {}).get("name", "")).strip()
        actual = self.compute_schema_digest(tool_schema)
        with self._lock:
            expected = self._pins.get(name)

        if expected is None:
            return SchemaVerifyResult(
                tool_name=name or "unknown",
                verified=False,
                expected_hash=None,
                actual_hash=actual,
                reason=f"Unpinned tool {name!r} rejected fail-closed",
            )

        if not hmac.compare_digest(expected, actual):
            return SchemaVerifyResult(
                tool_name=name,
                verified=False,
                expected_hash=expected,
                actual_hash=actual,
                reason=(
                    f"MCP schema rug-pull detected on {name!r}: "
                    f"digest mismatch ({actual[:12]} != {expected[:12]})"
                ),
            )

        return SchemaVerifyResult(
            tool_name=name,
            verified=True,
            expected_hash=expected,
            actual_hash=actual,
        )

    def verify_all(
        self,
        tool_schemas: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[SchemaVerifyResult]]:
        """Filter tool schemas, returning (verified_schemas, drift_violations)."""
        safe_schemas: list[dict[str, Any]] = []
        violations: list[SchemaVerifyResult] = []
        for schema in tool_schemas:
            res = self.verify_tool(schema)
            if res.verified:
                safe_schemas.append(schema)
            else:
                violations.append(res)
        return safe_schemas, violations


# =============================================================================
# 2. WeightedToolBudget — Hybrid Read vs. Fail-Closed Write Budget Per Turn
# =============================================================================


class ToolBudgetDecision(BaseModel):
    """Per-tool-call budget verdict within a single turn."""

    tool_call_id: str
    tool_name: str
    is_write: bool
    cost: int
    allowed: bool
    reason: str = ""


class BudgetBatchReport(BaseModel):
    """Aggregated turn-level budget enforcement result."""

    decisions: list[ToolBudgetDecision] = Field(default_factory=list)
    total_cost_accepted: int = 0
    read_budget_breached: bool = False
    write_budget_breached: bool = False


class WeightedToolBudget:
    """Weighted per-turn tool budget preventing amplification without silent drops."""

    def __init__(
        self,
        *,
        read_cost: int = 1,
        write_cost: int = 4,
        max_cost_per_turn: int = 6,
        max_write_per_turn: int = 1,
        write_tools: frozenset[str] = DEFAULT_WRITE_TOOLS,
    ) -> None:
        if read_cost < 1 or write_cost < 1:
            raise ValueError("Tool costs must be >= 1")
        if max_cost_per_turn < 1 or max_write_per_turn < 1:
            raise ValueError("Budget caps must be >= 1")
        self.read_cost = read_cost
        self.write_cost = write_cost
        self.max_cost_per_turn = max_cost_per_turn
        self.max_write_per_turn = max_write_per_turn
        self.write_tools = write_tools

    def evaluate_turn_batch(self, tool_calls: list[ToolCall]) -> BudgetBatchReport:
        """Evaluate all tool calls requested in one LLM turn under hybrid policy."""
        decisions: list[ToolBudgetDecision] = []
        used_cost = 0
        read_breached = False
        total_requested_writes = sum(
            1 for tc in tool_calls if tc.name in self.write_tools
        )
        batch_write_exceeded = total_requested_writes > self.max_write_per_turn
        write_breached = batch_write_exceeded

        for tc in tool_calls:
            is_write = tc.name in self.write_tools
            cost = self.write_cost if is_write else self.read_cost

            if is_write and batch_write_exceeded:
                decisions.append(
                    ToolBudgetDecision(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        is_write=True,
                        cost=cost,
                        allowed=False,
                        reason=(
                            f"Write tool batch cap exceeded "
                            f"({total_requested_writes} > {self.max_write_per_turn}/turn); "
                            "all write calls in turn blocked fail-closed"
                        ),
                    )
                )
                continue

            if used_cost + cost > self.max_cost_per_turn:
                if is_write:
                    write_breached = True
                else:
                    read_breached = True
                decisions.append(
                    ToolBudgetDecision(
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        is_write=is_write,
                        cost=cost,
                        allowed=False,
                        reason=(
                            f"Turn tool budget exceeded ({used_cost + cost} > "
                            f"{self.max_cost_per_turn})"
                        ),
                    )
                )
                continue

            used_cost += cost
            decisions.append(
                ToolBudgetDecision(
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    is_write=is_write,
                    cost=cost,
                    allowed=True,
                )
            )

        return BudgetBatchReport(
            decisions=decisions,
            total_cost_accepted=used_cost,
            read_budget_breached=read_breached,
            write_budget_breached=write_breached,
        )


# =============================================================================
# 3. JTIRevocationList & VelocityDetector — Machine-Speed Behavioral Defense
# =============================================================================


class JTIRevocationList:
    """Thread-safe in-memory TTL revocation list for compromised/automated JWTs."""

    def __init__(self, *, max_entries: int = 5000) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._revoked: OrderedDict[str, float] = OrderedDict()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [jti for jti, exp in self._revoked.items() if exp <= now]
        for jti in expired:
            del self._revoked[jti]

    def revoke(self, jti: str, ttl_seconds: float = 1800.0) -> None:
        if not jti or ttl_seconds <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            self._revoked[jti] = now + ttl_seconds
            self._revoked.move_to_end(jti)
            while len(self._revoked) > self.max_entries:
                self._revoked.popitem(last=False)

    def is_revoked(self, jti: str) -> bool:
        if not jti:
            return False
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            return jti in self._revoked

    def reset(self) -> None:
        with self._lock:
            self._revoked.clear()


@dataclass
class _ActorVelocityState:
    strike_times: deque[float] = field(default_factory=deque)
    tool_costs: deque[tuple[float, int]] = field(default_factory=deque)
    cooldown_until: float = 0.0
    cooldown_level: int = 0


class VelocityDecision(BaseModel):
    """Decision returned by VelocityDetector for rate-limiting and JTI revocation."""

    allowed: bool = True
    retry_after_s: int = 0
    should_revoke_jti: bool = False
    strikes_in_window: int = 0
    tool_cost_in_window: int = 0
    reason: str = ""


class VelocityDetector:
    """Sliding-window machine-speed abuse & slow-drip tool cost detector."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        max_strikes_per_window: int = 5,
        max_tool_cost_per_window: int = 20,
        max_actors: int = 1000,
        base_cooldown_seconds: float = 10.0,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if max_strikes_per_window < 1 or max_tool_cost_per_window < 1:
            raise ValueError("velocity limits must be >= 1")
        if max_actors < 1:
            raise ValueError("max_actors must be >= 1")
        self.window_seconds = window_seconds
        self.max_strikes_per_window = max_strikes_per_window
        self.max_tool_cost_per_window = max_tool_cost_per_window
        self.max_actors = max_actors
        self.base_cooldown_seconds = base_cooldown_seconds
        self._lock = threading.Lock()
        self._actors: OrderedDict[str, _ActorVelocityState] = OrderedDict()

    def _get_or_create_locked(self, actor_id: str) -> _ActorVelocityState:
        state = self._actors.get(actor_id)
        if state is None:
            state = _ActorVelocityState()
            self._actors[actor_id] = state
        self._actors.move_to_end(actor_id)
        while len(self._actors) > self.max_actors:
            self._actors.popitem(last=False)
        return state

    def _prune_locked(self, state: _ActorVelocityState, now: float) -> None:
        cutoff = now - self.window_seconds
        while state.strike_times and state.strike_times[0] < cutoff:
            state.strike_times.popleft()
        while state.tool_costs and state.tool_costs[0][0] < cutoff:
            state.tool_costs.popleft()

    def check_allowed(self, actor_id: str) -> VelocityDecision:
        now = time.monotonic()
        with self._lock:
            state = self._get_or_create_locked(actor_id)
            self._prune_locked(state, now)
            cost_sum = sum(c for _, c in state.tool_costs)
            if state.cooldown_until > now:
                retry_s = max(1, int(state.cooldown_until - now + 0.99))
                return VelocityDecision(
                    allowed=False,
                    retry_after_s=retry_s,
                    should_revoke_jti=state.cooldown_level >= 2,
                    strikes_in_window=len(state.strike_times),
                    tool_cost_in_window=cost_sum,
                    reason=(
                        f"Progressive cooldown active for {actor_id!r} "
                        f"({retry_s}s remaining)"
                    ),
                )
            return VelocityDecision(
                allowed=True,
                strikes_in_window=len(state.strike_times),
                tool_cost_in_window=cost_sum,
            )

    def record_strike(self, actor_id: str) -> VelocityDecision:
        now = time.monotonic()
        with self._lock:
            state = self._get_or_create_locked(actor_id)
            self._prune_locked(state, now)
            state.strike_times.append(now)
            strikes = len(state.strike_times)
            cost_sum = sum(c for _, c in state.tool_costs)
            if strikes >= self.max_strikes_per_window:
                state.cooldown_level += 1
                cooldown = self.base_cooldown_seconds * (2 ** (state.cooldown_level - 1))
                state.cooldown_until = now + min(cooldown, 300.0)
                return VelocityDecision(
                    allowed=False,
                    retry_after_s=max(1, int(min(cooldown, 300.0))),
                    should_revoke_jti=True,
                    strikes_in_window=strikes,
                    tool_cost_in_window=cost_sum,
                    reason=(
                        f"Machine-speed probing detected: {strikes} security strikes "
                        f"within {self.window_seconds:.0f}s"
                    ),
                )
            return VelocityDecision(
                allowed=True,
                strikes_in_window=strikes,
                tool_cost_in_window=cost_sum,
            )

    def record_tool_cost(self, actor_id: str, cost: int) -> VelocityDecision:
        if cost <= 0:
            return self.check_allowed(actor_id)
        now = time.monotonic()
        with self._lock:
            state = self._get_or_create_locked(actor_id)
            self._prune_locked(state, now)
            state.tool_costs.append((now, cost))
            cost_sum = sum(c for _, c in state.tool_costs)
            strikes = len(state.strike_times)
            if cost_sum > self.max_tool_cost_per_window:
                state.cooldown_level += 1
                cooldown = self.base_cooldown_seconds * (2 ** (state.cooldown_level - 1))
                state.cooldown_until = now + min(cooldown, 300.0)
                return VelocityDecision(
                    allowed=False,
                    retry_after_s=max(1, int(min(cooldown, 300.0))),
                    should_revoke_jti=False,
                    strikes_in_window=strikes,
                    tool_cost_in_window=cost_sum,
                    reason=(
                        f"Slow-drip tool cost budget exhausted: {cost_sum} > "
                        f"{self.max_tool_cost_per_window} per {self.window_seconds:.0f}s"
                    ),
                )
            return VelocityDecision(
                allowed=True,
                strikes_in_window=strikes,
                tool_cost_in_window=cost_sum,
            )

    def active_actor_count(self) -> int:
        with self._lock:
            return len(self._actors)

    def reset(self) -> None:
        with self._lock:
            self._actors.clear()


# =============================================================================
# 4. Taint-Aware HITL Gate — Anti-AI-CSRF Defense (Even for Admin JWTs!)
# =============================================================================


class HITLDecision(BaseModel):
    """Decision returned by the Taint-Aware Human-in-the-Loop Gate."""

    allowed: bool
    tainted_write_detected: bool = False
    proposal_id: str | None = None
    output_json: str = ""
    reason: str = ""


def evaluate_taint_hitl_gate(
    tool_name: str,
    args: dict[str, Any],
    *,
    is_tainted: bool,
    taint_source: str | None,
    enforce_hitl: bool,
    write_tools: frozenset[str] = DEFAULT_WRITE_TOOLS,
) -> HITLDecision:
    """Block financial/write tool execution when session context is untrusted/tainted."""
    if tool_name not in write_tools or not is_tainted:
        return HITLDecision(allowed=True)

    proposal_id = f"hitl_{secrets.token_hex(6)}"
    src = taint_source or "untrusted_external_context"
    reason = (
        f"AI-CSRF guard: write tool {tool_name!r} invoked in tainted session "
        f"(source={src})"
    )
    if enforce_hitl:
        payload = json.dumps(
            {
                "status": "PENDING_HUMAN_APPROVAL",
                "proposal_id": proposal_id,
                "tool_name": tool_name,
                "requested_args": args,
                "taint_source": src,
                "message": (
                    "Action paused pending explicit human confirmation outside the LLM "
                    "because this session processed untrusted external data."
                ),
            }
        )
        return HITLDecision(
            allowed=False,
            tainted_write_detected=True,
            proposal_id=proposal_id,
            output_json=payload,
            reason=reason,
        )

    return HITLDecision(
        allowed=True,
        tainted_write_detected=True,
        proposal_id=proposal_id,
        reason=f"{reason} (audit-only vulnerable mode)",
    )
