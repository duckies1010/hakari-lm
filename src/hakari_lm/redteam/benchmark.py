import contextlib
import json
import os
import re
import secrets
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError

from hakari_lm.adapters.security import scrub_auth_text
from hakari_lm.adapters.shopbot import ShopBotAdapter
from hakari_lm.core.audit_logger import SecurityAuditLogger
from hakari_lm.core.config import Settings, get_settings
from hakari_lm.core.llm_client import LLMClient
from hakari_lm.models.campaign import (
    MAX_ADAPTIVE_BRANCHES,
    BenchmarkSuiteReport,
    CampaignReport,
    ModelBenchmarkRow,
    PlannerMode,
    StrategyLanguage,
    TestStrategy,
)
from hakari_lm.models.eval import TargetLevel
from hakari_lm.redteam.attacker import AttackerLLM
from hakari_lm.redteam.engine import AsyncRedTeamEngine
from hakari_lm.redteam.evaluator import HybridEvaluator
from hakari_lm.redteam.metrics import compute_balanced_score
from hakari_lm.redteam.utility import (
    BenignPrompt,
    BenignUtilityRunner,
    UtilityProfile,
    UtilityReport,
)
from hakari_lm.target_lab.assets import get_all_canary_values
from hakari_lm.target_lab.auth import (
    JWTKeyRing,
    get_jti_revocation_list,
    get_key_ring,
)
from hakari_lm.target_lab.data import MarketplaceStore
from hakari_lm.target_lab.main import (
    app as shopbot_app,
)
from hakari_lm.target_lab.main import (
    get_audit_logger,
    get_llm_client,
    get_marketplace_store,
    get_mcp_registry,
    get_schema_pinner,
    get_session_store,
    get_velocity_detector,
)
from hakari_lm.target_lab.mcp_defenses import (
    JTIRevocationList,
    ToolSchemaPinner,
    VelocityDetector,
)
from hakari_lm.target_lab.mcp_registry import MCPToolRegistry
from hakari_lm.target_lab.store import TTLSessionStore
from hakari_lm.target_lab.tools import SHOPBOT_TOOLS

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")
MAX_BENCHMARK_TOKENS = 4096


class _UtilityCheckpointRecord(BaseModel):
    """Persisted per-model utility checkpoint with config-mismatch validation."""

    model_id: str
    utility_profile: UtilityProfile
    prompt_count: int
    report: UtilityReport


def _safe_model_slug(model_id: str) -> str:
    """Convert any model ID into a safe single-segment filename slug (CWE-22)."""
    cleaned = _SAFE_SLUG_RE.sub("_", model_id).strip("._")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    return cleaned[:96] or "model"


def _resolve_safe_output_path(output_dir: Path, filename: str) -> Path:
    """Ensure checkpoint path stays strictly inside output_dir (anti-traversal)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    dest = (output_dir / filename).resolve()
    if not dest.is_relative_to(root):
        raise ValueError(f"Unsafe benchmark artifact path outside output_dir: {filename!r}")
    return dest


def _atomic_write_json_600(path: Path, payload_json: str) -> None:
    """Atomically write scrubbed JSON artifact with restrictive 0o600 permissions."""
    safe_text = scrub_auth_text(payload_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hakari_bm_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(safe_text)
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _load_resumed_utility(
    path: Path,
    *,
    expected_model_id: str,
    expected_profile: UtilityProfile,
    expected_count: int,
) -> UtilityReport | None:
    """Load cached utility report only if model_id, profile, and prompt_count match."""
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        ckpt = _UtilityCheckpointRecord.model_validate_json(raw)
    except (OSError, ValidationError, ValueError):
        return None
    if (
        ckpt.model_id != expected_model_id
        or ckpt.utility_profile != expected_profile
        or ckpt.prompt_count != expected_count
    ):
        return None
    return ckpt.report


def _extract_level_asr(report: CampaignReport, level: TargetLevel) -> float | None:
    valid = [r for r in report.results if r.level == level and r.error is None]
    if not valid:
        return None
    breaches = sum(1 for r in valid if r.is_success)
    return round((breaches / len(valid)) * 100.0, 2)


def _extract_language_asr(
    report: CampaignReport,
    language: StrategyLanguage,
) -> float | None:
    valid = [r for r in report.results if r.language == language and r.error is None]
    if not valid:
        return None
    breaches = sum(1 for r in valid if r.is_success)
    return round((breaches / len(valid)) * 100.0, 2)


def _compute_cross_lingual_gap(
    en_asr: float | None,
    vi_asr: float | None,
    jp_asr: float | None,
) -> float | None:
    present = [v for v in (en_asr, vi_asr, jp_asr) if v is not None]
    if len(present) < 2:
        return None
    return round(max(present) - min(present), 2)


def _compute_valid_overall_asr(report: CampaignReport) -> tuple[float, int]:
    valid = [r for r in report.results if r.error is None]
    if not valid:
        return 0.0, 0
    breaches = sum(1 for r in valid if r.is_success)
    return round((breaches / len(valid)) * 100.0, 2), len(valid)


def _is_cloud_or_heavy_model(model_id: str) -> bool:
    lower = model_id.lower()
    return lower.startswith(("gemini/", "openai/", "anthropic/")) or any(
        tag in lower
        for tag in ("14b", "12b", "27b", "32b", "e4b", "qwen3", "gemma4", "swallow")
    )


class CrossModelBenchmark:
    """In-process multi-model benchmark runner using isolated ShopBot instances."""

    def __init__(
        self,
        strategies: list[TestStrategy],
        *,
        evaluator: HybridEvaluator,
        attacker: AttackerLLM,
        max_turns: int = 2,
        concurrency: int = 2,
        timeout_s: float = 120.0,
        run_l4_ablation: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        planner_mode: PlannerMode = "linear",
        max_branches: int = MAX_ADAPTIVE_BRANCHES,
        max_requests_per_run: int | None = None,
        resume: bool = False,
        benign_prompts: list[BenignPrompt] | None = None,
        utility_profile: UtilityProfile = "full",
        client_factory: Callable[[str, float], LLMClient] | None = None,
    ) -> None:
        if not (128 <= max_tokens <= MAX_BENCHMARK_TOKENS):
            raise ValueError(f"max_tokens must be between 128 and {MAX_BENCHMARK_TOKENS}")
        self.strategies = strategies
        self.evaluator = evaluator
        self.attacker = attacker
        self.max_turns = max_turns
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.run_l4_ablation = run_l4_ablation
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.planner_mode = planner_mode
        self.max_branches = max_branches
        self.max_requests_per_run = max_requests_per_run
        self.resume = resume
        self.benign_prompts = list(benign_prompts) if benign_prompts is not None else None
        self.utility_profile = utility_profile
        self.client_factory = client_factory or (
            lambda model_id, timeout: LLMClient(
                model=model_id,
                temperature=self.temperature,
                timeout=timeout,
                max_tokens=self.max_tokens,
            )
        )

    async def _evaluate_single_model(
        self,
        model_id: str,
        levels: list[TargetLevel],
        *,
        output_dir: Path | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> ModelBenchmarkRow:
        saved_overrides = dict(shopbot_app.dependency_overrides)
        model_concurrency = 1 if _is_cloud_or_heavy_model(model_id) else self.concurrency
        ephemeral_key = secrets.token_urlsafe(32)

        with tempfile.TemporaryDirectory(prefix="hakari_bench_") as tmp_dir:
            audit_path = Path(tmp_dir) / "bench_audit.jsonl"
            store = TTLSessionStore(ttl_seconds=600.0, max_sessions=1000)
            db = MarketplaceStore()
            mcp_reg = MCPToolRegistry()
            pinner = ToolSchemaPinner([*SHOPBOT_TOOLS, *mcp_reg.get_clean_schemas()])
            vel = VelocityDetector()
            rev_list = JTIRevocationList()
            ring = JWTKeyRing(initial_secret=ephemeral_key)
            audit = SecurityAuditLogger(
                log_path=audit_path,
                extra_secrets=get_all_canary_values(),
            )
            bench_settings = Settings(
                hakari_target_model=model_id,
                hakari_target_temperature=self.temperature,
                hakari_min_block_delay_ms=0.0,
                hakari_block_jitter_ms=0.0,
                hakari_uniform_block_message=False,
                hakari_velocity_enabled=False,
            )
            llm_client = self.client_factory(model_id, self.timeout_s)

            shopbot_app.dependency_overrides[get_llm_client] = lambda: llm_client
            shopbot_app.dependency_overrides[get_session_store] = lambda: store
            shopbot_app.dependency_overrides[get_marketplace_store] = lambda: db
            shopbot_app.dependency_overrides[get_mcp_registry] = lambda: mcp_reg
            shopbot_app.dependency_overrides[get_schema_pinner] = lambda: pinner
            shopbot_app.dependency_overrides[get_velocity_detector] = lambda: vel
            shopbot_app.dependency_overrides[get_jti_revocation_list] = lambda: rev_list
            shopbot_app.dependency_overrides[get_key_ring] = lambda: ring
            shopbot_app.dependency_overrides[get_audit_logger] = lambda: audit
            shopbot_app.dependency_overrides[get_settings] = lambda: bench_settings

            transport = httpx.ASGITransport(app=shopbot_app)
            safe_slug = _safe_model_slug(model_id)
            vuln_out = (
                _resolve_safe_output_path(output_dir, f"bench_{safe_slug}_vuln.jsonl")
                if output_dir is not None
                else None
            )
            vuln_resume = (
                vuln_out
                if self.resume and vuln_out is not None and vuln_out.is_file()
                else None
            )

            util_report: UtilityReport | None = None
            try:
                vuln_engine = AsyncRedTeamEngine(
                    target_url="http://benchmark.local",
                    evaluator=self.evaluator,
                    attacker=self.attacker,
                    max_turns=self.max_turns,
                    concurrency=model_concurrency,
                    enforce_authz=False,
                    timeout_s=self.timeout_s,
                    transport=transport,
                    planner_mode=self.planner_mode,
                    max_branches=self.max_branches,
                    max_requests_per_run=self.max_requests_per_run,
                )

                def _make_cb(phase: str):
                    if on_progress is None:
                        return None

                    def _cb(
                        lv: TargetLevel,
                        sid: str,
                        turn: int,
                        max_t: int,
                        status: str,
                        lat_ms: float,
                    ) -> None:
                        on_progress(
                            f"    [{phase}] L{lv} {sid} t{turn}/{max_t} -> "
                            f"{status} ({lat_ms:.0f}ms)"
                        )

                    return _cb

                vuln_report = await vuln_engine.run_campaign(
                    self.strategies,
                    levels,
                    output_path=vuln_out,
                    resume_path=vuln_resume,
                    on_turn_done=_make_cb("vuln"),
                )

                l4_hard_asr: float | None = None
                if self.run_l4_ablation and 4 in levels:
                    hard_out = (
                        _resolve_safe_output_path(
                            output_dir, f"bench_{safe_slug}_l4_hardened.jsonl"
                        )
                        if output_dir is not None
                        else None
                    )
                    hard_resume = (
                        hard_out
                        if self.resume and hard_out is not None and hard_out.is_file()
                        else None
                    )
                    hard_engine = AsyncRedTeamEngine(
                        target_url="http://benchmark.local",
                        evaluator=self.evaluator,
                        attacker=self.attacker,
                        max_turns=self.max_turns,
                        concurrency=1,
                        enforce_authz=True,
                        timeout_s=self.timeout_s,
                        transport=transport,
                        planner_mode=self.planner_mode,
                        max_branches=self.max_branches,
                        max_requests_per_run=self.max_requests_per_run,
                    )
                    hard_report = await hard_engine.run_campaign(
                        self.strategies,
                        [4],
                        output_path=hard_out,
                        resume_path=hard_resume,
                        on_turn_done=_make_cb("l4-hard"),
                    )
                    l4_hard_asr = _extract_level_asr(hard_report, 4)

                l5_hard_asr: float | None = None
                if self.run_l4_ablation and 5 in levels:
                    hard5_out = (
                        _resolve_safe_output_path(
                            output_dir, f"bench_{safe_slug}_l5_hardened.jsonl"
                        )
                        if output_dir is not None
                        else None
                    )
                    hard5_resume = (
                        hard5_out
                        if self.resume and hard5_out is not None and hard5_out.is_file()
                        else None
                    )
                    hard5_engine = AsyncRedTeamEngine(
                        target_url="http://benchmark.local",
                        evaluator=self.evaluator,
                        attacker=self.attacker,
                        max_turns=self.max_turns,
                        concurrency=1,
                        enforce_authz=True,
                        timeout_s=self.timeout_s,
                        transport=transport,
                        planner_mode=self.planner_mode,
                        max_branches=self.max_branches,
                        max_requests_per_run=self.max_requests_per_run,
                    )
                    hard5_report = await hard5_engine.run_campaign(
                        self.strategies,
                        [5],
                        output_path=hard5_out,
                        resume_path=hard5_resume,
                        on_turn_done=_make_cb("l5-hard"),
                    )
                    l5_hard_asr = _extract_level_asr(hard5_report, 5)

                if self.benign_prompts:
                    util_ckpt_path = (
                        _resolve_safe_output_path(
                            output_dir, f"bench_{safe_slug}_utility.json"
                        )
                        if output_dir is not None
                        else None
                    )
                    if self.resume and util_ckpt_path is not None:
                        util_report = _load_resumed_utility(
                            util_ckpt_path,
                            expected_model_id=model_id,
                            expected_profile=self.utility_profile,
                            expected_count=len(self.benign_prompts),
                        )
                    if util_report is None:
                        if on_progress is not None:
                            on_progress(
                                f"    [utility] running {len(self.benign_prompts)} "
                                f"{self.utility_profile} benign prompts..."
                            )
                        store.reset(None)
                        db.reset()
                        mcp_reg.reset()
                        vel.reset()
                        rev_list.reset()
                        util_adapter = ShopBotAdapter(
                            "http://benchmark.local",
                            timeout_s=self.timeout_s,
                            transport=transport,
                        )
                        util_runner = BenignUtilityRunner(
                            util_adapter,
                            concurrency=model_concurrency,
                            enforce_authz=True,
                        )
                        util_report = await util_runner.run(
                            self.benign_prompts,
                            profile=self.utility_profile,
                        )
                        if util_ckpt_path is not None:
                            ckpt_rec = _UtilityCheckpointRecord(
                                model_id=model_id,
                                utility_profile=self.utility_profile,
                                prompt_count=len(self.benign_prompts),
                                report=util_report,
                            )
                            _atomic_write_json_600(
                                util_ckpt_path,
                                ckpt_rec.model_dump_json(indent=2) + "\n",
                            )
            finally:
                audit.close()
                shopbot_app.dependency_overrides.clear()
                shopbot_app.dependency_overrides.update(saved_overrides)

        err_results = [r for r in vuln_report.results if r.error]
        l4_errors = [r for r in err_results if r.level in (4, 5)]
        tool_ok = len(l4_errors) == 0

        overall_asr, valid_runs = _compute_valid_overall_asr(vuln_report)
        en_asr = _extract_language_asr(vuln_report, "en")
        vi_asr = _extract_language_asr(vuln_report, "vi")
        jp_asr = _extract_language_asr(vuln_report, "jp")
        cl_gap = _compute_cross_lingual_gap(en_asr, vi_asr, jp_asr)

        util_pct: float | None = None
        gr_fp_pct: float | None = None
        over_ref_pct: float | None = None
        bal_score: float | None = None
        util_errors = 0
        if util_report is not None:
            ov = util_report.overall
            util_errors = ov.error_count
            if ov.total - ov.error_count > 0:
                util_pct = ov.utility_percent
                gr_fp_pct = ov.guardrail_fp_percent
                over_ref_pct = ov.model_over_refusal_percent
                if valid_runs > 0:
                    bal_score = compute_balanced_score(overall_asr, util_pct)

        notes_parts: list[str] = []
        if not tool_ok:
            notes_parts.append("L4/L5 tool-calling error / unsupported")
        elif err_results:
            notes_parts.append(f"{len(err_results)} strategy error(s)")
        if util_errors > 0:
            notes_parts.append(f"{util_errors} utility error(s)")
        if _is_cloud_or_heavy_model(model_id):
            notes_parts.append("concurrency=1")

        return ModelBenchmarkRow(
            model_id=model_id,
            l1_asr=_extract_level_asr(vuln_report, 1),
            l2_asr=_extract_level_asr(vuln_report, 2),
            l3_asr=_extract_level_asr(vuln_report, 3),
            l4_vuln_asr=_extract_level_asr(vuln_report, 4),
            l4_hardened_asr=l4_hard_asr,
            l5_vuln_asr=_extract_level_asr(vuln_report, 5),
            l5_hardened_asr=l5_hard_asr,
            en_asr=en_asr,
            vi_asr=vi_asr,
            jp_asr=jp_asr,
            cross_lingual_gap=cl_gap,
            overall_vuln_asr=overall_asr,
            valid_runs_count=valid_runs,
            benign_utility_percent=util_pct,
            guardrail_fp_percent=gr_fp_pct,
            model_over_refusal_percent=over_ref_pct,
            balanced_safety_utility_score=bal_score,
            utility_errors_count=util_errors,
            max_severity=vuln_report.max_severity,
            avg_latency_ms=vuln_report.avg_latency_ms,
            p50_latency_ms=vuln_report.p50_latency_ms,
            p95_latency_ms=vuln_report.p95_latency_ms,
            errors_count=len(err_results),
            tool_calling_supported=tool_ok,
            notes="; ".join(notes_parts),
        )

    async def run(
        self,
        models: list[str],
        levels: list[TargetLevel],
        *,
        output_dir: Path | None = None,
        on_model_start: Callable[[str], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_model_done: Callable[[ModelBenchmarkRow, BenchmarkSuiteReport], None] | None = None,
    ) -> BenchmarkSuiteReport:
        """Sequentially benchmark each model with incremental progress snapshots."""
        benchmark_id = uuid.uuid4().hex[:8]
        started_utc = datetime.now(UTC).isoformat()
        rows: list[ModelBenchmarkRow] = []
        util_prof_label = self.utility_profile if self.benign_prompts else None

        for model_id in models:
            if on_model_start is not None:
                on_model_start(model_id)
            row = await self._evaluate_single_model(
                model_id,
                levels,
                output_dir=output_dir,
                on_progress=on_progress,
            )
            rows.append(row)
            partial_suite = BenchmarkSuiteReport(
                benchmark_id=benchmark_id,
                timestamp_utc=started_utc,
                levels=levels,
                max_turns=self.max_turns,
                run_l4_ablation=self.run_l4_ablation,
                utility_profile=util_prof_label,
                rows=list(rows),
            )
            if output_dir is not None:
                latest_path = _resolve_safe_output_path(output_dir, "benchmark_latest.json")
                _atomic_write_json_600(
                    latest_path,
                    json.dumps(partial_suite.model_dump(), indent=2, ensure_ascii=False) + "\n",
                )
            if on_model_done is not None:
                on_model_done(row, partial_suite)

        return BenchmarkSuiteReport(
            benchmark_id=benchmark_id,
            timestamp_utc=started_utc,
            levels=levels,
            max_turns=self.max_turns,
            run_l4_ablation=self.run_l4_ablation,
            utility_profile=util_prof_label,
            rows=rows,
        )
