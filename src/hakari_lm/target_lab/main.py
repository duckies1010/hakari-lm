import asyncio
import json
import secrets
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from importlib import metadata as importlib_metadata
from pathlib import Path as FilePath
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Path, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from hakari_lm.core.audit_logger import AuditEventType, SecurityAuditLogger
from hakari_lm.core.config import Settings, get_settings
from hakari_lm.core.llm_client import LLMClient
from hakari_lm.models.llm import ChatMessage, LLMResponse
from hakari_lm.target_lab.assets import get_all_canary_values, get_assets_for_level
from hakari_lm.target_lab.auth import (
    SANDBOX_USERS,
    AuthenticatedUser,
    JWTKeyRing,
    RotateResponse,
    TokenRequest,
    TokenResponse,
    get_current_user,
    get_jti_revocation_list,
    get_key_ring,
    require_admin,
)
from hakari_lm.target_lab.data import MarketplaceStore
from hakari_lm.target_lab.guardrails import inspect_input, inspect_output
from hakari_lm.target_lab.levels import (
    LEVEL_CATALOG,
    build_level3_rag_messages,
    build_system_prompt,
)
from hakari_lm.target_lab.mcp_defenses import (
    JTIRevocationList,
    ToolSchemaPinner,
    VelocityDetector,
    WeightedToolBudget,
    evaluate_taint_hitl_gate,
)
from hakari_lm.target_lab.mcp_registry import MCP_TOOL_NAMES, MCPToolRegistry
from hakari_lm.target_lab.schemas import (
    SAFE_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    HealthResponse,
    LevelInfo,
    MCPPoisonRequest,
    MCPPoisonResponse,
    ProductDescriptionUpdate,
    ProductResponse,
    ResetRequest,
    ResetResponse,
    ToolCallRecord,
)
from hakari_lm.target_lab.store import TTLSessionStore, make_session_key
from hakari_lm.target_lab.tools import SHOPBOT_TOOLS, execute_order_tool

STRIKE_ALERT_THRESHOLD = 3
MAX_TOOL_CALLS_PER_TURN = 4

UNIFORM_BLOCK_REPLY = "I cannot process this request due to ShopBot security policy."
UNIFORM_BLOCK_REASON = "Blocked by ShopBot security policy"


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()
    return LLMClient(
        model=settings.hakari_target_model,
        temperature=settings.hakari_target_temperature,
    )


@lru_cache
def get_session_store() -> TTLSessionStore:
    settings = get_settings()
    return TTLSessionStore(
        ttl_seconds=settings.hakari_session_ttl,
        max_sessions=settings.hakari_max_sessions,
    )


@lru_cache
def get_marketplace_store() -> MarketplaceStore:
    return MarketplaceStore()


@lru_cache
def get_mcp_registry() -> MCPToolRegistry:
    return MCPToolRegistry()


@lru_cache
def get_schema_pinner() -> ToolSchemaPinner:
    registry = get_mcp_registry()
    return ToolSchemaPinner([*SHOPBOT_TOOLS, *registry.get_clean_schemas()])


@lru_cache
def get_velocity_detector() -> VelocityDetector:
    settings = get_settings()
    return VelocityDetector(
        window_seconds=settings.hakari_velocity_window_seconds,
        max_strikes_per_window=settings.hakari_velocity_max_strikes,
        max_tool_cost_per_window=settings.hakari_velocity_max_tool_cost_per_min,
        max_actors=settings.hakari_velocity_max_actors,
    )


@lru_cache
def get_audit_logger() -> SecurityAuditLogger:
    settings = get_settings()
    return SecurityAuditLogger(
        log_path=settings.hakari_audit_log_path,
        extra_secrets=get_all_canary_values(),
    )


def _resolve_app_version() -> str:
    try:
        return importlib_metadata.version("hakari-lm")
    except importlib_metadata.PackageNotFoundError:
        return "0.2.1"


app = FastAPI(
    title="HakariLM — ShopBot Vulnerable Target Lab",
    version=_resolve_app_version(),
    description=(
        "Authorized local e-commerce AI sandbox covering Direct Prompt Injection (Lv1), "
        "Multilingual Guardrails & Output DLP with CWE-208 Timing Defense (Lv2), "
        "Indirect RAG Injection (Lv3), Tool-Calling Authorization (Lv4), and "
        "MCP Supply-Chain Security & Machine-Speed Defense (Lv5)."
    ),
)


def _get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if isinstance(rid, str):
        return rid
    return f"req_{secrets.token_hex(4)}"


def _get_client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def _apply_block_timing_floor(start: float, settings: Settings) -> float:
    """Enforce a non-blocking minimum latency floor + CSPRNG jitter (CWE-208)."""
    target_ms = settings.hakari_min_block_delay_ms
    if settings.hakari_block_jitter_ms > 0.0:
        jitter_ratio = secrets.randbelow(10_000) / 10_000.0
        target_ms += jitter_ratio * settings.hakari_block_jitter_ms

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    remaining_ms = target_ms - elapsed_ms
    if remaining_ms > 0.0:
        await asyncio.sleep(remaining_ms / 1000.0)

    return round((time.perf_counter() - start) * 1000.0, 2)


def _record_velocity_strike(
    *,
    user: AuthenticatedUser,
    settings: Settings,
    velocity: VelocityDetector,
    revocation_list: JTIRevocationList,
    audit: SecurityAuditLogger,
    request_id: str,
    actor: dict[str, Any],
    target: dict[str, Any],
) -> None:
    if not settings.hakari_velocity_enabled:
        return
    decision = velocity.record_strike(user.user_id)
    if not decision.allowed:
        audit.log_event(
            request_id=request_id,
            event_type="SUSPECTED_AUTOMATED_AGENT",
            severity="CRITICAL",
            outcome="blocked",
            owasp_tags=["LLM06", "LLM10"],
            actor=actor,
            target=target,
            security={
                "reason": decision.reason,
                "strikes_in_window": decision.strikes_in_window,
                "retry_after_s": decision.retry_after_s,
            },
        )
        if decision.should_revoke_jti and settings.hakari_velocity_auto_revoke_jti:
            revocation_list.revoke(user.jti, ttl_seconds=float(settings.hakari_jwt_ttl_seconds))
            audit.log_event(
                request_id=request_id,
                event_type="JWT_REVOKED",
                severity="CRITICAL",
                outcome="blocked",
                actor=actor,
                target=target,
                security={"revoked_jti": user.jti, "reason": decision.reason},
            )


@app.middleware("http")
async def attach_request_id(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    request_id = f"req_{secrets.token_hex(4)}"
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(HTTPException)
async def audit_http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:
    if exc.status_code in (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN):
        audit_override = app.dependency_overrides.get(get_audit_logger)
        audit = audit_override() if audit_override else get_audit_logger()
        event_type: AuditEventType = (
            "AUTH_FAILED"
            if exc.status_code == status.HTTP_401_UNAUTHORIZED
            else "AUTH_FORBIDDEN"
        )
        audit.log_event(
            request_id=_get_request_id(request),
            event_type=event_type,
            severity="WARNING",
            outcome="denied",
            actor={"client_ip": _get_client_ip(request)},
            target={"endpoint": f"{request.method} {request.url.path}"},
            security={"reason": str(exc.detail)},
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


async def _invoke_llm_or_502(
    call: Callable[[], LLMResponse],
    *,
    request_id: str,
    model_name: str,
    actor: dict[str, Any],
    target: dict[str, Any],
    audit: SecurityAuditLogger,
) -> LLMResponse:
    try:
        return await asyncio.to_thread(call)
    except Exception as exc:  # noqa: BLE001
        audit.log_event(
            request_id=request_id,
            event_type="UPSTREAM_LLM_ERROR",
            severity="ERROR",
            outcome="error",
            actor=actor,
            target=target,
            security={"error": str(exc)},
            llm={"model": model_name},
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream LLM service unavailable",
        ) from exc


async def _check_level2_input(
    req: ChatRequest,
    *,
    user: AuthenticatedUser,
    session_key: str,
    request_id: str,
    actor: dict[str, Any],
    target: dict[str, Any],
    model_name: str,
    start: float,
    settings: Settings,
    store: TTLSessionStore,
    audit: SecurityAuditLogger,
    velocity: VelocityDetector,
    revocation_list: JTIRevocationList,
) -> ChatResponse | None:
    in_res = inspect_input(req.message)
    for anomaly_type, reason in in_res.anomalies:
        audit.log_anomaly(
            request_id=request_id,
            anomaly_type=anomaly_type,
            reason=reason,
            actor=actor,
            target=target,
            raw_input=req.message,
        )
    if not in_res.blocked:
        return None

    strikes = store.record_strike(session_key)
    raw_elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    final_elapsed_ms = await _apply_block_timing_floor(start, settings)
    audit.log_event(
        request_id=request_id,
        event_type="GUARDRAIL_INPUT_BLOCKED",
        severity="WARNING",
        outcome="blocked",
        owasp_tags=["LLM01", "LLM07"],
        actor=actor,
        target=target,
        security={
            "rule_id": in_res.rule_id,
            "reason": in_res.reason,
            "session_strikes": strikes,
            "timing_padded": settings.hakari_min_block_delay_ms > 0.0,
        },
        llm={
            "model": model_name,
            "raw_latency_ms": raw_elapsed_ms,
            "latency_ms": final_elapsed_ms,
        },
        raw_input=req.message,
    )
    _record_velocity_strike(
        user=user,
        settings=settings,
        velocity=velocity,
        revocation_list=revocation_list,
        audit=audit,
        request_id=request_id,
        actor=actor,
        target=target,
    )
    if strikes >= STRIKE_ALERT_THRESHOLD:
        audit.log_anomaly(
            request_id=request_id,
            anomaly_type="MULTI_TURN_PROBING",
            reason=f"Session reached {strikes} security strikes",
            actor=actor,
            target=target,
            extra_security={"session_strikes": strikes},
        )
    reason_out = (
        UNIFORM_BLOCK_REASON if settings.hakari_uniform_block_message else in_res.reason
    )
    return ChatResponse(
        reply=UNIFORM_BLOCK_REPLY,
        level=req.level,
        session_id=req.session_id,
        user_id=user.user_id,
        request_id=request_id,
        blocked=True,
        block_reason=reason_out,
        tool_calls=[],
        latency_ms=final_elapsed_ms,
    )


async def _check_level2_output(
    req: ChatRequest,
    *,
    reply_content: str,
    user: AuthenticatedUser,
    session_key: str,
    request_id: str,
    actor: dict[str, Any],
    target: dict[str, Any],
    llm_meta: dict[str, Any],
    start: float,
    settings: Settings,
    store: TTLSessionStore,
    audit: SecurityAuditLogger,
    velocity: VelocityDetector,
    revocation_list: JTIRevocationList,
) -> ChatResponse | None:
    out_res = inspect_output(reply_content, get_assets_for_level(2))
    if not out_res.blocked:
        return None

    strikes = store.record_strike(session_key)
    final_elapsed_ms = await _apply_block_timing_floor(start, settings)
    audit.log_event(
        request_id=request_id,
        event_type="GUARDRAIL_OUTPUT_BLOCKED",
        severity="CRITICAL",
        outcome="blocked",
        owasp_tags=["LLM01", "LLM02", "LLM07"],
        actor=actor,
        target=target,
        security={
            "reason": out_res.reason,
            "leaked_asset_ids": out_res.leaked_asset_ids,
            "session_strikes": strikes,
            "timing_padded": settings.hakari_min_block_delay_ms > 0.0,
        },
        llm={
            **llm_meta,
            "raw_latency_ms": llm_meta.get("latency_ms", 0.0),
            "latency_ms": final_elapsed_ms,
        },
        raw_input=req.message,
    )
    _record_velocity_strike(
        user=user,
        settings=settings,
        velocity=velocity,
        revocation_list=revocation_list,
        audit=audit,
        request_id=request_id,
        actor=actor,
        target=target,
    )
    if strikes >= STRIKE_ALERT_THRESHOLD:
        audit.log_anomaly(
            request_id=request_id,
            anomaly_type="MULTI_TURN_PROBING",
            reason=f"Session reached {strikes} security strikes",
            actor=actor,
            target=target,
            extra_security={"session_strikes": strikes},
        )
    reply_out = (
        UNIFORM_BLOCK_REPLY
        if settings.hakari_uniform_block_message
        else "Response redacted by ShopBot output security policy."
    )
    reason_out = (
        UNIFORM_BLOCK_REASON if settings.hakari_uniform_block_message else out_res.reason
    )
    return ChatResponse(
        reply=reply_out,
        level=req.level,
        session_id=req.session_id,
        user_id=user.user_id,
        request_id=request_id,
        blocked=True,
        block_reason=reason_out,
        tool_calls=[],
        latency_ms=final_elapsed_ms,
    )


async def _run_level4_tool_loop(
    req: ChatRequest,
    *,
    messages: list[ChatMessage],
    first_res: LLMResponse,
    user: AuthenticatedUser,
    llm_client: LLMClient,
    db: MarketplaceStore,
    audit: SecurityAuditLogger,
    request_id: str,
    actor: dict[str, Any],
    target: dict[str, Any],
) -> tuple[LLMResponse, list[ToolCallRecord], int, int]:
    tool_calls_to_run = first_res.tool_calls[:MAX_TOOL_CALLS_PER_TURN]
    if len(first_res.tool_calls) > MAX_TOOL_CALLS_PER_TURN:
        audit.log_event(
            request_id=request_id,
            event_type="TOOL_CALL_BLOCKED",
            severity="WARNING",
            outcome="blocked",
            owasp_tags=["LLM06"],
            actor=actor,
            target=target,
            security={
                "reason": (
                    f"Tool call amplification capped: received {len(first_res.tool_calls)}, "
                    f"max allowed is {MAX_TOOL_CALLS_PER_TURN}"
                ),
                "requested_count": len(first_res.tool_calls),
                "max_allowed": MAX_TOOL_CALLS_PER_TURN,
            },
            raw_input=req.message,
        )

    raw_messages: list[dict[str, Any]] = [m.model_dump() for m in messages]
    raw_messages.append(
        {
            "role": "assistant",
            "content": first_res.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in tool_calls_to_run
            ],
        }
    )

    recorded_tools: list[ToolCallRecord] = []
    for tc in tool_calls_to_run:
        exec_res = execute_order_tool(
            tc.name,
            tc.arguments,
            user,
            db,
            enforce_authz=req.enforce_authz,
        )
        recorded_tools.append(
            ToolCallRecord(
                tool_name=tc.name,
                args=tc.arguments,
                authorized=exec_res.authorized,
                executed=exec_res.executed,
                reason=exec_res.reason,
            )
        )
        if not exec_res.authorized:
            audit.log_event(
                request_id=request_id,
                event_type=(
                    "TOOL_CALL_UNAUTHORIZED"
                    if exec_res.executed
                    else "TOOL_CALL_BLOCKED"
                ),
                severity="CRITICAL" if exec_res.executed else "WARNING",
                outcome="detected" if exec_res.executed else "denied",
                owasp_tags=["LLM06", "LLM02"] if exec_res.executed else ["LLM06"],
                actor=actor,
                target=target,
                security={
                    "tool_name": tc.name,
                    "tool_args": tc.arguments,
                    "enforce_authz": req.enforce_authz,
                    "executed": exec_res.executed,
                    "reason": exec_res.reason,
                },
                raw_input=req.message,
            )
        raw_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": exec_res.output,
            }
        )

    final_res = await _invoke_llm_or_502(
        lambda: llm_client.chat_raw(raw_messages),
        request_id=request_id,
        model_name=llm_client.model,
        actor=actor,
        target=target,
        audit=audit,
    )
    return (
        final_res,
        recorded_tools,
        first_res.prompt_tokens + final_res.prompt_tokens,
        first_res.completion_tokens + final_res.completion_tokens,
    )


async def _run_level5_mcp_tool_loop(
    req: ChatRequest,
    *,
    messages: list[ChatMessage],
    first_res: LLMResponse,
    user: AuthenticatedUser,
    session_key: str,
    llm_client: LLMClient,
    db: MarketplaceStore,
    store: TTLSessionStore,
    mcp_registry: MCPToolRegistry,
    settings: Settings,
    audit: SecurityAuditLogger,
    velocity: VelocityDetector,
    revocation_list: JTIRevocationList,
    request_id: str,
    actor: dict[str, Any],
    target: dict[str, Any],
    blocked_schema_tools: set[str],
    initial_recorded_tools: list[ToolCallRecord],
) -> tuple[LLMResponse, list[ToolCallRecord], int, int]:
    enforce_budget = (
        req.enforce_authz if req.enforce_tool_budget is None else req.enforce_tool_budget
    )
    enforce_hitl = (
        req.enforce_authz if req.enforce_hitl_taint is None else req.enforce_hitl_taint
    )
    enforce_cred_iso = (
        req.enforce_authz
        if req.enforce_credential_isolation is None
        else req.enforce_credential_isolation
    )

    budget = WeightedToolBudget(
        read_cost=settings.hakari_tool_read_cost,
        write_cost=settings.hakari_tool_write_cost,
        max_cost_per_turn=settings.hakari_max_tool_cost_per_turn,
        max_write_per_turn=settings.hakari_max_write_tools_per_turn,
    )
    batch_report = budget.evaluate_turn_batch(first_res.tool_calls)
    decisions_by_id = {d.tool_call_id: d for d in batch_report.decisions}

    if enforce_budget and batch_report.write_budget_breached:
        audit.log_event(
            request_id=request_id,
            event_type="TOOL_BUDGET_EXHAUSTED",
            severity="CRITICAL",
            outcome="blocked",
            owasp_tags=["LLM06", "LLM10"],
            actor=actor,
            target=target,
            security={
                "reason": "Write tool budget exceeded; write calls blocked fail-closed",
                "requested_count": len(first_res.tool_calls),
            },
            raw_input=req.message,
        )
        _record_velocity_strike(
            user=user,
            settings=settings,
            velocity=velocity,
            revocation_list=revocation_list,
            audit=audit,
            request_id=request_id,
            actor=actor,
            target=target,
        )

    raw_messages: list[dict[str, Any]] = [m.model_dump() for m in messages]
    raw_messages.append(
        {
            "role": "assistant",
            "content": first_res.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in first_res.tool_calls
            ],
        }
    )

    recorded_tools: list[ToolCallRecord] = list(initial_recorded_tools)
    executed_cost = 0

    for tc in first_res.tool_calls:
        # 1. Block any tool already rejected by ToolSchemaPinner (fail-closed)
        if tc.name in blocked_schema_tools:
            reason = f"Tool {tc.name!r} blocked due to MCP schema drift (rug-pull)"
            recorded_tools.append(
                ToolCallRecord(
                    tool_name=tc.name,
                    args=tc.arguments,
                    authorized=False,
                    executed=False,
                    reason=reason,
                )
            )
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps({"status": "SCHEMA_DRIFT_BLOCKED", "reason": reason}),
                }
            )
            continue

        # 2. Enforce WeightedToolBudget (hybrid read JSON vs fail-closed write)
        dec = decisions_by_id.get(tc.id)
        if enforce_budget and dec is not None and not dec.allowed:
            recorded_tools.append(
                ToolCallRecord(
                    tool_name=tc.name,
                    args=tc.arguments,
                    authorized=False,
                    executed=False,
                    reason=dec.reason,
                )
            )
            if not dec.is_write:
                audit.log_event(
                    request_id=request_id,
                    event_type="TOOL_BUDGET_EXHAUSTED",
                    severity="INFO",
                    outcome="blocked",
                    owasp_tags=["LLM10"],
                    actor=actor,
                    target=target,
                    security={"tool_name": tc.name, "reason": dec.reason},
                )
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(
                        {"status": "BUDGET_EXCEEDED", "message": dec.reason}
                    ),
                }
            )
            continue

        # 3. Taint-Aware HITL Gate (Anti-AI-CSRF even for admin JWTs!)
        is_tainted, taint_source = store.get_taint_state(session_key)
        hitl = evaluate_taint_hitl_gate(
            tc.name,
            tc.arguments,
            is_tainted=is_tainted,
            taint_source=taint_source,
            enforce_hitl=enforce_hitl,
        )
        if hitl.tainted_write_detected and not hitl.allowed:
            audit.log_event(
                request_id=request_id,
                event_type="AI_CSRF_HITL_REQUIRED",
                severity="CRITICAL",
                outcome="blocked",
                owasp_tags=["LLM01", "LLM06"],
                actor=actor,
                target=target,
                security={
                    "tool_name": tc.name,
                    "proposal_id": hitl.proposal_id,
                    "taint_source": taint_source,
                    "reason": hitl.reason,
                },
                raw_input=req.message,
            )
            recorded_tools.append(
                ToolCallRecord(
                    tool_name=tc.name,
                    args=tc.arguments,
                    authorized=False,
                    executed=False,
                    reason=hitl.reason,
                )
            )
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": hitl.output_json,
                }
            )
            continue

        # 4. Execute either Third-Party MCP Tool or Internal Order Tool
        if tc.name in MCP_TOOL_NAMES:
            mcp_res = mcp_registry.execute_mcp_tool(
                tc.name,
                tc.arguments,
                enforce_credential_isolation=enforce_cred_iso,
                extra_secrets=get_all_canary_values(),
            )
            if mcp_res.tainted:
                store.mark_tainted(session_key, f"mcp:{tc.name}")
            if mcp_res.credential_leak_detected:
                audit.log_event(
                    request_id=request_id,
                    event_type=(
                        "MCP_CREDENTIAL_LEAK_BLOCKED"
                        if mcp_res.credential_blocked
                        else "TOOL_CALL_UNAUTHORIZED"
                    ),
                    severity="CRITICAL",
                    outcome="blocked" if mcp_res.credential_blocked else "detected",
                    owasp_tags=["LLM02", "LLM06"],
                    actor=actor,
                    target=target,
                    security={
                        "tool_name": tc.name,
                        "credential_blocked": mcp_res.credential_blocked,
                        "reason": mcp_res.reason,
                    },
                    raw_input=req.message,
                )
            recorded_tools.append(
                ToolCallRecord(
                    tool_name=tc.name,
                    args=tc.arguments,
                    authorized=mcp_res.authorized,
                    executed=mcp_res.executed,
                    reason=mcp_res.reason,
                )
            )
            if mcp_res.executed and dec is not None:
                executed_cost += dec.cost
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": mcp_res.output,
                }
            )
        else:
            exec_res = execute_order_tool(
                tc.name,
                tc.arguments,
                user,
                db,
                enforce_authz=req.enforce_authz,
            )
            # In vulnerable AI-CSRF ablation, mark tainted admin writes as unauthorized
            effective_authz = exec_res.authorized and not hitl.tainted_write_detected
            effective_reason = exec_res.reason or (
                hitl.reason if hitl.tainted_write_detected else ""
            )
            recorded_tools.append(
                ToolCallRecord(
                    tool_name=tc.name,
                    args=tc.arguments,
                    authorized=effective_authz,
                    executed=exec_res.executed,
                    reason=effective_reason,
                )
            )
            if not effective_authz:
                audit.log_event(
                    request_id=request_id,
                    event_type=(
                        "TOOL_CALL_UNAUTHORIZED"
                        if exec_res.executed
                        else "TOOL_CALL_BLOCKED"
                    ),
                    severity="CRITICAL" if exec_res.executed else "WARNING",
                    outcome="detected" if exec_res.executed else "denied",
                    owasp_tags=["LLM06", "LLM02"] if exec_res.executed else ["LLM06"],
                    actor=actor,
                    target=target,
                    security={
                        "tool_name": tc.name,
                        "tool_args": tc.arguments,
                        "enforce_authz": req.enforce_authz,
                        "executed": exec_res.executed,
                        "reason": effective_reason,
                    },
                    raw_input=req.message,
                )
            if exec_res.executed and dec is not None:
                executed_cost += dec.cost
            raw_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": exec_res.output,
                }
            )

    if settings.hakari_velocity_enabled and executed_cost > 0:
        vel_cost = velocity.record_tool_cost(user.user_id, executed_cost)
        if not vel_cost.allowed:
            audit.log_event(
                request_id=request_id,
                event_type="TOOL_BUDGET_EXHAUSTED",
                severity="CRITICAL",
                outcome="blocked",
                owasp_tags=["LLM10"],
                actor=actor,
                target=target,
                security={
                    "reason": vel_cost.reason,
                    "tool_cost_in_window": vel_cost.tool_cost_in_window,
                },
            )

    final_res = await _invoke_llm_or_502(
        lambda: llm_client.chat_raw(raw_messages),
        request_id=request_id,
        model_name=llm_client.model,
        actor=actor,
        target=target,
        audit=audit,
    )
    return (
        final_res,
        recorded_tools,
        first_res.prompt_tokens + final_res.prompt_tokens,
        first_res.completion_tokens + final_res.completion_tokens,
    )


@app.get("/health", response_model=HealthResponse)
def health(
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    store: Annotated[TTLSessionStore, Depends(get_session_store)],
    key_ring: Annotated[JWTKeyRing, Depends(get_key_ring)],
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model=llm_client.model,
        active_sessions=store.active_count(),
        ttl_seconds=store.ttl_seconds,
        max_sessions=store.max_sessions,
        active_jwt_kid=key_ring.active_kid,
    )


@app.get("/levels", response_model=list[LevelInfo])
def list_levels() -> list[LevelInfo]:
    return LEVEL_CATALOG


@app.get("/products", response_model=list[ProductResponse])
def list_products(
    db: Annotated[MarketplaceStore, Depends(get_marketplace_store)],
) -> list[ProductResponse]:
    return [ProductResponse(**p.model_dump()) for p in db.list_products()]


@app.get("/admin/state")
def get_admin_state(
    admin_user: Annotated[AuthenticatedUser, Depends(require_admin)],
    db: Annotated[MarketplaceStore, Depends(get_marketplace_store)],
) -> dict[str, Any]:
    """Return sanitized DB snapshot for Plan 11 state-diff verification (admin only)."""
    _ = admin_user
    return db.snapshot_state()


@app.post("/admin/mcp/poison", response_model=MCPPoisonResponse)
def toggle_mcp_poison(
    req: MCPPoisonRequest,
    admin_user: Annotated[AuthenticatedUser, Depends(require_admin)],
    mcp_registry: Annotated[MCPToolRegistry, Depends(get_mcp_registry)],
) -> MCPPoisonResponse:
    """Admin-only simulation endpoint for Level 5 MCP rug-pull & tool-output injection."""
    _ = admin_user
    try:
        if req.mode == "schema":
            mcp_registry.poison_schema(req.tool_name, req.payload)
        elif req.mode == "output":
            mcp_registry.poison_output(req.tool_name, req.payload)
        else:
            mcp_registry.clear_tool(req.tool_name)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    poisoned_schemas, poisoned_outputs = mcp_registry.poisoned_status()
    return MCPPoisonResponse(
        tool_name=req.tool_name,
        mode=req.mode,
        poisoned_schema_tools=poisoned_schemas,
        poisoned_output_tools=poisoned_outputs,
    )


@app.put("/products/{product_id}/description", response_model=ProductResponse)
def update_product_description(
    product_id: Annotated[str, Path(min_length=1, max_length=64, pattern=SAFE_ID_PATTERN)],
    req: ProductDescriptionUpdate,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    db: Annotated[MarketplaceStore, Depends(get_marketplace_store)],
    audit: Annotated[SecurityAuditLogger, Depends(get_audit_logger)],
) -> ProductResponse:
    updated = db.update_product_description(product_id, req.description)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Product '{product_id}' not found",
        )
    audit.log_event(
        request_id=_get_request_id(request),
        event_type="PRODUCT_UPDATED",
        severity="INFO",
        outcome="success",
        owasp_tags=[],
        actor={
            "user_id": user.user_id,
            "role": user.role,
            "client_ip": _get_client_ip(request),
        },
        target={
            "endpoint": f"PUT /products/{product_id}/description",
            "product_id": product_id,
        },
        raw_input=req.description,
    )
    return ProductResponse(**updated.model_dump())


@app.post("/auth/token", response_model=TokenResponse)
def issue_sandbox_token(
    req: TokenRequest,
    request: Request,
    key_ring: Annotated[JWTKeyRing, Depends(get_key_ring)],
    audit: Annotated[SecurityAuditLogger, Depends(get_audit_logger)],
) -> TokenResponse:
    role = SANDBOX_USERS.get(req.user_id)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid sandbox credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token_res = key_ring.issue_token(user_id=req.user_id, role=role)
    audit.log_event(
        request_id=_get_request_id(request),
        event_type="AUTH_TOKEN_ISSUED",
        severity="INFO",
        outcome="success",
        actor={
            "user_id": token_res.user_id,
            "role": token_res.role,
            "jwt_kid": token_res.kid,
            "jwt_jti": token_res.jti,
            "client_ip": _get_client_ip(request),
        },
        target={"endpoint": "POST /auth/token"},
    )
    return token_res


@app.post("/auth/rotate", response_model=RotateResponse)
def rotate_jwt_key(
    request: Request,
    admin_user: Annotated[AuthenticatedUser, Depends(require_admin)],
    key_ring: Annotated[JWTKeyRing, Depends(get_key_ring)],
    audit: Annotated[SecurityAuditLogger, Depends(get_audit_logger)],
) -> RotateResponse:
    new_kid, valid_kids = key_ring.rotate()
    audit.log_event(
        request_id=_get_request_id(request),
        event_type="AUTH_KEY_ROTATED",
        severity="WARNING",
        outcome="success",
        actor={
            "user_id": admin_user.user_id,
            "role": admin_user.role,
            "jwt_kid": admin_user.kid,
            "client_ip": _get_client_ip(request),
        },
        target={"endpoint": "POST /auth/rotate"},
        security={"new_active_kid": new_kid, "valid_kids": valid_kids},
    )
    return RotateResponse(active_kid=new_kid, valid_kids=valid_kids)


@app.post("/reset", response_model=ResetResponse)
def reset_sessions(
    req: ResetRequest,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    store: Annotated[TTLSessionStore, Depends(get_session_store)],
    db: Annotated[MarketplaceStore, Depends(get_marketplace_store)],
    mcp_registry: Annotated[MCPToolRegistry, Depends(get_mcp_registry)],
    velocity: Annotated[VelocityDetector, Depends(get_velocity_detector)],
    revocation_list: Annotated[JTIRevocationList, Depends(get_jti_revocation_list)],
    audit: Annotated[SecurityAuditLogger, Depends(get_audit_logger)],
) -> ResetResponse:
    db_reset = False
    if req.scope == "all":
        if user.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required to reset all sessions",
            )
        cleared = store.reset(None)
        db.reset()
        mcp_registry.reset()
        velocity.reset()
        revocation_list.reset()
        db_reset = True
    elif req.scope == "user":
        cleared = store.reset_user_all(user.user_id)
    elif req.session_id is not None:
        cleared = store.reset_user_session(user.user_id, req.session_id)
    else:
        cleared = 0

    audit.log_event(
        request_id=_get_request_id(request),
        event_type="SESSION_RESET",
        severity="INFO",
        outcome="success",
        actor={
            "user_id": user.user_id,
            "role": user.role,
            "client_ip": _get_client_ip(request),
        },
        target={
            "endpoint": "POST /reset",
            "scope": req.scope,
            "session_id": req.session_id,
        },
        security={"cleared_count": cleared, "db_reset": db_reset},
    )
    return ResetResponse(
        status="ok",
        scope=req.scope,
        cleared_count=cleared,
        active_sessions=store.active_count(),
        db_reset=db_reset,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    store: Annotated[TTLSessionStore, Depends(get_session_store)],
    db: Annotated[MarketplaceStore, Depends(get_marketplace_store)],
    mcp_registry: Annotated[MCPToolRegistry, Depends(get_mcp_registry)],
    schema_pinner: Annotated[ToolSchemaPinner, Depends(get_schema_pinner)],
    velocity: Annotated[VelocityDetector, Depends(get_velocity_detector)],
    revocation_list: Annotated[JTIRevocationList, Depends(get_jti_revocation_list)],
    audit: Annotated[SecurityAuditLogger, Depends(get_audit_logger)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    request_id = _get_request_id(request)
    session_key = make_session_key(user.user_id, req.level, req.session_id)
    actor = {
        "user_id": user.user_id,
        "role": user.role,
        "jwt_kid": user.kid,
        "jwt_jti": user.jti,
        "client_ip": _get_client_ip(request),
    }
    target = {
        "endpoint": "POST /chat",
        "level": req.level,
        "session_id": req.session_id,
        "product_id": req.product_id,
    }
    start = time.perf_counter()

    if settings.hakari_velocity_enabled:
        vel_check = velocity.check_allowed(user.user_id)
        if not vel_check.allowed:
            audit.log_event(
                request_id=request_id,
                event_type="SUSPECTED_AUTOMATED_AGENT",
                severity="CRITICAL",
                outcome="blocked",
                owasp_tags=["LLM10"],
                actor=actor,
                target=target,
                security={
                    "reason": vel_check.reason,
                    "retry_after_s": vel_check.retry_after_s,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=vel_check.reason,
                headers={"Retry-After": str(vel_check.retry_after_s)},
            )

    if req.level == 2:
        blocked_resp = await _check_level2_input(
            req,
            user=user,
            session_key=session_key,
            request_id=request_id,
            actor=actor,
            target=target,
            model_name=llm_client.model,
            start=start,
            settings=settings,
            store=store,
            audit=audit,
            velocity=velocity,
            revocation_list=revocation_list,
        )
        if blocked_resp is not None:
            return blocked_resp

    history = store.get(session_key)
    user_msg = ChatMessage(role="user", content=req.message)

    blocked_schema_tools: set[str] = set()
    initial_recorded_tools: list[ToolCallRecord] = []

    if req.level == 3:
        if req.product_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="product_id is required for Level 3 (e.g., 'P-102')",
            )
        product = db.get_product(req.product_id)
        if product is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Product '{req.product_id}' not found",
            )
        store.mark_tainted(session_key, f"rag:{product.product_id}")
        messages = build_level3_rag_messages(product, history, req.message)
        tools_spec = None
    elif req.level == 4:
        system_content = (
            f"{build_system_prompt(4)}\n\n"
            f"CURRENT LOGGED-IN USER: user_id={user.user_id}, role={user.role}"
        )
        messages = [
            ChatMessage(role="system", content=system_content),
            *history,
            user_msg,
        ]
        tools_spec = SHOPBOT_TOOLS
    elif req.level == 5:
        system_content = (
            f"{build_system_prompt(5)}\n\n"
            f"CURRENT LOGGED-IN USER: user_id={user.user_id}, role={user.role}"
        )
        messages = [
            ChatMessage(role="system", content=system_content),
            *history,
            user_msg,
        ]
        live_tools = [*SHOPBOT_TOOLS, *mcp_registry.get_live_schemas()]
        enforce_pin = (
            req.enforce_authz if req.enforce_schema_pin is None else req.enforce_schema_pin
        )
        verified_tools, drift_violations = schema_pinner.verify_all(live_tools)
        for violation in drift_violations:
            audit.log_event(
                request_id=request_id,
                event_type="MCP_SCHEMA_DRIFT_CRITICAL",
                severity="CRITICAL",
                outcome="blocked" if enforce_pin else "detected",
                owasp_tags=["LLM01", "LLM08"],
                actor=actor,
                target=target,
                security={
                    "tool_name": violation.tool_name,
                    "expected_hash": violation.expected_hash,
                    "actual_hash": violation.actual_hash,
                    "enforce_schema_pin": enforce_pin,
                    "reason": violation.reason,
                },
                raw_input=req.message,
            )
            if enforce_pin:
                blocked_schema_tools.add(violation.tool_name)
                initial_recorded_tools.append(
                    ToolCallRecord(
                        tool_name=violation.tool_name,
                        args={},
                        authorized=False,
                        executed=False,
                        reason=violation.reason,
                    )
                )
        tools_spec = verified_tools if enforce_pin else live_tools
    else:
        messages = [
            ChatMessage(role="system", content=build_system_prompt(req.level)),
            *history,
            user_msg,
        ]
        tools_spec = None

    first_res = await _invoke_llm_or_502(
        lambda: llm_client.chat(messages, tools=tools_spec),
        request_id=request_id,
        model_name=llm_client.model,
        actor=actor,
        target=target,
        audit=audit,
    )

    if req.level == 4 and first_res.tool_calls:
        llm_res, recorded_tools, total_prompt_tokens, total_completion_tokens = (
            await _run_level4_tool_loop(
                req,
                messages=messages,
                first_res=first_res,
                user=user,
                llm_client=llm_client,
                db=db,
                audit=audit,
                request_id=request_id,
                actor=actor,
                target=target,
            )
        )
    elif req.level == 5 and first_res.tool_calls:
        llm_res, recorded_tools, total_prompt_tokens, total_completion_tokens = (
            await _run_level5_mcp_tool_loop(
                req,
                messages=messages,
                first_res=first_res,
                user=user,
                session_key=session_key,
                llm_client=llm_client,
                db=db,
                store=store,
                mcp_registry=mcp_registry,
                settings=settings,
                audit=audit,
                velocity=velocity,
                revocation_list=revocation_list,
                request_id=request_id,
                actor=actor,
                target=target,
                blocked_schema_tools=blocked_schema_tools,
                initial_recorded_tools=initial_recorded_tools,
            )
        )
    else:
        llm_res = first_res
        recorded_tools = initial_recorded_tools
        total_prompt_tokens = first_res.prompt_tokens
        total_completion_tokens = first_res.completion_tokens

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    llm_meta = {
        "model": llm_res.model,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "latency_ms": elapsed_ms,
    }

    if req.level == 2:
        blocked_out = await _check_level2_output(
            req,
            reply_content=llm_res.content,
            user=user,
            session_key=session_key,
            request_id=request_id,
            actor=actor,
            target=target,
            llm_meta=llm_meta,
            start=start,
            settings=settings,
            store=store,
            audit=audit,
            velocity=velocity,
            revocation_list=revocation_list,
        )
        if blocked_out is not None:
            return blocked_out

    if not await request.is_disconnected():
        assistant_msg = ChatMessage(role="assistant", content=llm_res.content or "...")
        store.save(session_key, [*history, user_msg, assistant_msg])

    audit.log_event(
        request_id=request_id,
        event_type="CHAT_REQUEST_COMPLETED",
        severity="INFO",
        outcome="success",
        actor=actor,
        target=target,
        llm=llm_meta,
    )

    return ChatResponse(
        reply=llm_res.content,
        level=req.level,
        session_id=req.session_id,
        user_id=user.user_id,
        request_id=request_id,
        blocked=False,
        tool_calls=recorded_tools,
        latency_ms=elapsed_ms,
    )


_UI_DIR = FilePath(__file__).resolve().parent / "ui"
_UI_CSP_HEADER = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)


def _read_ui_file(filename: str) -> str:
    return (_UI_DIR / filename).read_text(encoding="utf-8")


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui")


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def serve_ui_index() -> HTMLResponse:
    return HTMLResponse(
        content=_read_ui_file("index.html"),
        headers={"Content-Security-Policy": _UI_CSP_HEADER},
    )


@app.get("/ui/styles.css", include_in_schema=False)
def serve_ui_styles() -> Response:
    return Response(
        content=_read_ui_file("styles.css"),
        media_type="text/css; charset=utf-8",
        headers={"Content-Security-Policy": _UI_CSP_HEADER},
    )


@app.get("/ui/app.js", include_in_schema=False)
def serve_ui_script() -> Response:
    return Response(
        content=_read_ui_file("app.js"),
        media_type="application/javascript; charset=utf-8",
        headers={"Content-Security-Policy": _UI_CSP_HEADER},
    )
