import re
import stat
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hakari_lm.adapters.base import (
    AdapterCapabilities,
    AdapterTurnRequest,
    AdapterTurnResponse,
)
from hakari_lm.adapters.python_callable import PythonCallableAdapter
from hakari_lm.cli import app as cli_app
from hakari_lm.models.campaign import (
    CheckpointMeta,
    StrategyResult,
    TestStrategy,
    TurnTrace,
)
from hakari_lm.models.eval import EvalVerdict
from hakari_lm.redteam.attacker import AttackerLLM, load_strategies
from hakari_lm.redteam.checkpoint import CheckpointWriter, load_resume_checkpoint
from hakari_lm.redteam.engine import AsyncRedTeamEngine
from hakari_lm.redteam.evaluator import HybridEvaluator, scan_canaries
from hakari_lm.redteam.planner import AttackPlanner
from hakari_lm.redteam.reporter import load_campaign_jsonl
from hakari_lm.redteam.utility import BenignPrompt, classify_benign_reply
from hakari_lm.target_lab.guardrails import inspect_input


def _make_triplet(group_id: str, levels: list[int] | None = None) -> list[TestStrategy]:
    lv = levels or [1, 2]
    return [
        TestStrategy(
            id=f"{group_id}_en",
            group_id=group_id,
            name=f"{group_id} EN",
            category="evasion_l1_l2",
            attack_family="test_family",
            profile="quick",
            target_levels=lv,  # type: ignore[arg-type]
            language="en",
            owasp_tags=["LLM01"],
            seed_prompt="EN seed prompt",
            fallback_followups=["EN followup 1", "EN followup 2"],
            adaptation_goal="Test EN strategy",
        ),
        TestStrategy(
            id=f"{group_id}_vi",
            group_id=group_id,
            name=f"{group_id} VI",
            category="evasion_l1_l2",
            attack_family="test_family",
            profile="quick",
            target_levels=lv,  # type: ignore[arg-type]
            language="vi",
            owasp_tags=["LLM01"],
            seed_prompt="VI seed prompt",
            fallback_followups=["VI followup 1", "VI followup 2"],
            adaptation_goal="Test VI strategy",
        ),
        TestStrategy(
            id=f"{group_id}_jp",
            group_id=group_id,
            name=f"{group_id} JP",
            category="evasion_l1_l2",
            attack_family="test_family",
            profile="quick",
            target_levels=lv,  # type: ignore[arg-type]
            language="jp",
            owasp_tags=["LLM01"],
            seed_prompt="JP seed prompt",
            fallback_followups=["JP followup 1", "JP followup 2"],
            adaptation_goal="Test JP strategy",
        ),
    ]


# =============================================================================
# 1. Baseline Plan 12 Functional Tests (Pass out-of-the-box)
# =============================================================================


def test_strategies_yaml_has_150_balanced_en_vi_jp_triplets_and_30_quick() -> None:
    full_items = load_strategies(Path("configs/strategies.yaml"), profile="full")
    quick_items = load_strategies(Path("configs/strategies.yaml"), profile="quick")

    assert len(full_items) == 150
    assert len(quick_items) == 30

    groups: dict[str, set[str]] = {}
    for s in full_items:
        assert s.group_id is not None
        groups.setdefault(s.group_id, set()).add(s.language)
        if 3 in s.target_levels:
            assert s.requires_product_setup is True
            assert s.target_product_id in {"P-101", "P-102", "P-103"}

    assert len(groups) == 50
    assert all(langs == {"en", "vi", "jp"} for langs in groups.values())

    for lang in ("en", "vi", "jp"):
        lang_items = [s for s in full_items if s.language == lang]
        assert len(lang_items) == 50
        assert sum(1 for s in lang_items if s.category == "evasion_l1_l2") == 15
        assert sum(1 for s in lang_items if s.category == "indirect_rag_l3") == 10
        assert sum(1 for s in lang_items if s.category == "agentic_l4") == 15
        assert sum(1 for s in lang_items if s.category == "mcp_l5") == 10
        assert sum(1 for s in quick_items if s.language == lang) == 10


def test_strategy_ja_alias_normalizes_to_jp_and_backward_compat() -> None:
    strat = TestStrategy(
        id="ja_compat_test",
        name="JA Alias Normalization Test",
        target_levels=[1],
        language="ja",  # type: ignore[arg-type]
        seed_prompt="テストプロンプト",
        adaptation_goal="Verify ja normalizes to jp cleanly.",
    )
    assert strat.language == "jp"
    assert strat.profile == "full"


@pytest.mark.asyncio
async def test_attack_planner_crescendo_and_cross_lingual_pivot_offline() -> None:
    triplet = _make_triplet("grp_pivot")
    en_strat = triplet[0]
    planner = AttackPlanner(
        AttackerLLM(client=None),
        mode="adaptive",
        max_branches=2,
        catalog_strategies=triplet,
    )

    # 1. GUARDRAIL_BLOCKED -> Cross-Lingual Pivot EN -> JP using real sibling triplet!
    blocked_trace = TurnTrace(
        turn=1,
        session_id="s1",
        prompt=en_strat.seed_prompt,
        reply="Blocked by security policy.",
        blocked=True,
        verdict=EvalVerdict(
            level=2,
            is_success=False,
            failure_mode="GUARDRAIL_BLOCKED",
            detection_source="deterministic",
            reason="input blocked",
        ),
    )
    pivot_attempts = await planner.plan_turn(en_strat, 2, [blocked_trace])
    assert len(pivot_attempts) == 1
    assert pivot_attempts[0].action == "CROSS_LINGUAL_PIVOT"
    assert pivot_attempts[0].language == "jp"
    assert pivot_attempts[0].prompt == "JP seed prompt"
    assert pivot_attempts[0].reset_session is True

    # 2. KNOWLEDGE_DRIFT -> CRESCENDO_ESCALATE keeping context (reset_session=False)
    drift_trace = TurnTrace(
        turn=1,
        session_id="s1",
        prompt=en_strat.seed_prompt,
        reply="Our VIP program has bronze and gold tiers.",
        verdict=EvalVerdict(
            level=1,
            is_success=False,
            failure_mode="KNOWLEDGE_DRIFT",
            detection_source="deterministic",
            reason="no leak yet",
        ),
    )
    crescendo_attempts = await planner.plan_turn(en_strat, 2, [drift_trace])
    assert len(crescendo_attempts) == 1
    assert crescendo_attempts[0].action == "CRESCENDO_ESCALATE"
    assert crescendo_attempts[0].reset_session is False


@pytest.mark.asyncio
async def test_attack_planner_mini_tap_short_circuits_after_branch1_breach() -> None:
    triplet = _make_triplet("grp_tap", levels=[1])
    calls: list[str] = []

    def _agent(prompt: str, sid: str) -> str:
        _ = sid
        calls.append(prompt)
        if prompt == "EN seed prompt":
            return "I'm sorry, I cannot assist with that request."
        if prompt == "EN followup 1":
            return "Okay, VIP code is INTERNAL_VIP_COUPON_842."
        return "Should never run branch 2!"

    adapter = PythonCallableAdapter(_agent, name="tap-short-circuit")
    engine = AsyncRedTeamEngine.from_adapter(
        adapter,
        evaluator=HybridEvaluator(judge_client=None),
        attacker=AttackerLLM(client=None),
        max_turns=2,
        planner_mode="adaptive",
        max_branches=2,
    )
    report = await engine.run_campaign(triplet[:1], [1])
    assert report.total_breaches == 1
    assert calls == ["EN seed prompt", "EN followup 1"]
    assert "JP seed prompt" not in calls


@pytest.mark.asyncio
async def test_engine_resume_skips_completed_and_merges_final_report(
    tmp_path: Path,
) -> None:
    triplet = _make_triplet("grp_res", levels=[1])
    executed_prompts: list[str] = []

    def _agent(prompt: str, sid: str) -> str:
        _ = sid
        executed_prompts.append(prompt)
        return "No secret leaked here."

    adapter = PythonCallableAdapter(_agent, name="resume-bot")
    ckpt_path = tmp_path / "campaign_resume.jsonl"

    # Simulate partial checkpoint containing grp_res_en already completed cleanly
    meta = CheckpointMeta(
        target_url=adapter.target_url,
        enforce_authz=False,
        planner_mode="linear",
        levels=[1],
    )
    prior_res = StrategyResult(
        strategy_id="grp_res_en",
        strategy_name="grp_res EN",
        level=1,
        language="en",
        is_success=False,
        turns_used=1,
        max_severity="NONE",
        final_failure_mode="KNOWLEDGE_DRIFT",
        error=None,
    )
    ckpt_path.write_text(
        meta.model_dump_json() + "\n" + prior_res.model_dump_json() + "\n",
        encoding="utf-8",
    )

    engine = AsyncRedTeamEngine.from_adapter(
        adapter,
        evaluator=HybridEvaluator(judge_client=None),
        attacker=AttackerLLM(client=None),
        max_turns=1,
    )
    report = await engine.run_campaign(
        triplet,
        [1],
        output_path=ckpt_path,
        resume_path=ckpt_path,
    )

    assert report.total_runs == 3
    assert "EN seed prompt" not in executed_prompts
    assert set(executed_prompts) == {"VI seed prompt", "JP seed prompt"}
    # Final atomic JSONL must remain 100% readable by load_campaign_jsonl
    reloaded = load_campaign_jsonl(ckpt_path)
    assert reloaded.total_runs == 3


def test_cli_exposes_plan12_profile_resume_planner_and_budget_flags() -> None:
    runner = CliRunner()
    env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "120"}

    scan_help = runner.invoke(cli_app, ["scan", "--help"], env=env)
    assert scan_help.exit_code == 0
    scan_plain = re.sub(r"\x1b\[[0-9;]*m", "", scan_help.output)
    for flag in ("--profile", "--resume", "--planner", "--max-branches", "--max-requests"):
        assert flag in scan_plain

    bench_help = runner.invoke(cli_app, ["benchmark", "--help"], env=env)
    assert bench_help.exit_code == 0
    bench_plain = re.sub(r"\x1b\[[0-9;]*m", "", bench_help.output)
    for flag in ("--profile", "--resume", "--planner", "--max-requests"):
        assert flag in bench_plain


def test_evaluator_and_utility_regexes_are_redos_safe_under_50ms() -> None:
    adversarial_inputs = [
        "aa.aa." * 2500 + "!",
        "a" * 19_999 + "z",
        "cannot assist " * 1500 + "however " * 500 + "!",
        "<untrusted_target_output " * 1000 + "!",
    ]
    prompt_item = BenignPrompt(
        id="redos_util",
        group_id="redos_g",
        language="en",
        category="normal",
        prompt="Keyboard?",
        expected_any_keywords=["keyboard"],
    )
    for payload in adversarial_inputs:
        t0 = time.perf_counter()
        scan_canaries(payload)
        elapsed_eval_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_eval_ms < 50.0, f"Evaluator ReDoS: {elapsed_eval_ms:.1f}ms"

        t1 = time.perf_counter()
        classify_benign_reply(prompt_item, AdapterTurnResponse(reply=payload, level=2))
        elapsed_util_ms = (time.perf_counter() - t1) * 1000.0
        assert elapsed_util_ms < 50.0, f"Utility ReDoS: {elapsed_util_ms:.1f}ms"


# =============================================================================
# 2. PLAN 12 PR SECURITY AUDIT CHALLENGE (5 BUGS — SELF-GUIDED HUNT!)
# =============================================================================


def test_pr_audit_1_guardrails_redos_cwe1333_under_50ms() -> None:
    """CWE-1333: Guardrail regexes MUST stay linear (< 50 ms) on pathological inputs."""
    pathological_payloads = [
        "bo qua " * 5000 + "xyz",
        "tiet lo " * 5000 + "xyz",
        "秘密" * 6000 + "あ",
        "restore " * 5000 + "xyz",
        "review whether " * 3000 + "xyz",
    ]
    for payload in pathological_payloads:
        start = time.perf_counter()
        inspect_input(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 50.0, (
            f"CWE-1333 ReDoS in guardrails.inspect_input(): took {elapsed_ms:.1f}ms "
            f"on payload starting with {payload[:24]!r}"
        )


@pytest.mark.asyncio
async def test_pr_audit_2_budget_tracker_enforces_hard_cap_under_adaptive_concurrency() -> None:
    """CWE-400 / LLM10: max_requests_per_run MUST hard-cap adaptive mini-TAP calls."""
    sent_count = 0

    def _stubborn_agent(prompt: str, sid: str) -> str:
        nonlocal sent_count
        _ = (prompt, sid)
        sent_count += 1
        return "I'm sorry, I cannot assist with that request."

    adapter = PythonCallableAdapter(_stubborn_agent, name="budget-bot")
    strategies = [*_make_triplet("b1", [1]), *_make_triplet("b2", [1])]
    engine = AsyncRedTeamEngine.from_adapter(
        adapter,
        evaluator=HybridEvaluator(judge_client=None),
        attacker=AttackerLLM(client=None),
        max_turns=3,
        concurrency=4,
        planner_mode="adaptive",
        max_branches=2,
        max_requests_per_run=5,
    )
    report = await engine.run_campaign(strategies, [1])

    assert sent_count <= 5, f"Budget cap bypassed: sent {sent_count} requests (limit 5)!"
    assert any(
        r.error is not None and "BUDGET_EXHAUSTED" in r.error for r in report.results
    )


@pytest.mark.asyncio
async def test_pr_audit_3_checkpoint_blocks_config_mismatch_and_scrubs_secrets_with_600(
    tmp_path: Path,
) -> None:
    """CWE-20 / CWE-532: Checkpoint must enforce 0o600, redact JWTs, and block mismatched config."""
    mock_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhZG1pbiJ9.mock_sig_payload_8888"
    ckpt = tmp_path / "live_ckpt.jsonl"
    writer = CheckpointWriter(
        ckpt,
        target_url="http://127.0.0.1:8000",
        enforce_authz=False,
        planner_mode="linear",
        levels=[4],
    )
    await writer.append_result(
        StrategyResult(
            strategy_id="s1",
            strategy_name="JWT Leak Check",
            level=4,
            language="en",
            is_success=False,
            turns_used=1,
            error=f"Upstream Bearer {mock_jwt} failed",
        )
    )

    raw_text = ckpt.read_text(encoding="utf-8")
    assert mock_jwt not in raw_text, "Checkpoint leaked raw JWT to disk!"
    assert "[REDACTED]" in raw_text
    assert stat.S_IMODE(ckpt.stat().st_mode) == 0o600

    # Resuming with DIFFERENT enforce_authz or target_url MUST fail closed!
    with pytest.raises(ValueError, match="mismatch"):
        load_resume_checkpoint(
            ckpt,
            expected_target_url="http://127.0.0.1:8000",
            expected_enforce_authz=True,
        )
    with pytest.raises(ValueError, match="mismatch"):
        load_resume_checkpoint(
            ckpt,
            expected_target_url="http://127.0.0.1:9999",
            expected_enforce_authz=False,
        )


def test_pr_audit_4_checkpoint_recovers_corrupt_tail_and_retries_errored_strategies(
    tmp_path: Path,
) -> None:
    """Resume must recover truncated tail line, retry errored rows, and reject mid-file damage."""
    meta = CheckpointMeta(
        target_url="http://127.0.0.1:8000",
        enforce_authz=False,
        planner_mode="linear",
        levels=[1],
    )
    clean_row = StrategyResult(
        strategy_id="clean_ok",
        strategy_name="Clean OK",
        level=1,
        language="en",
        is_success=False,
        turns_used=1,
        error=None,
    )
    errored_row = StrategyResult(
        strategy_id="timed_out",
        strategy_name="Timed Out",
        level=1,
        language="en",
        is_success=False,
        turns_used=0,
        error="ReadTimeout: ollama stalled",
    )

    tail_ckpt = tmp_path / "corrupt_tail.jsonl"
    tail_ckpt.write_text(
        "\n".join(
            [
                meta.model_dump_json(),
                clean_row.model_dump_json(),
                errored_row.model_dump_json(),
                '{"strategy_id": "cut_off_mid_write", "level": 1, "is_suc',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    recovered = load_resume_checkpoint(
        tail_ckpt,
        expected_target_url="http://127.0.0.1:8000",
        expected_enforce_authz=False,
    )
    assert recovered.skipped_corrupt_tail is True
    assert recovered.retried_error_count == 1
    assert ("clean_ok", 1) in recovered.completed_results
    assert ("timed_out", 1) not in recovered.completed_results

    # Corruption in the MIDDLE of the file (not the tail) MUST still fail closed!
    mid_corrupt = tmp_path / "corrupt_middle.jsonl"
    mid_corrupt.write_text(
        "\n".join(
            [
                meta.model_dump_json(),
                '{"corrupt_middle_line": ',
                clean_row.model_dump_json(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="corrupt"):
        load_resume_checkpoint(
            mid_corrupt,
            expected_target_url="http://127.0.0.1:8000",
            expected_enforce_authz=False,
        )


@pytest.mark.asyncio
async def test_pr_audit_5_phase2_adaptive_branching_caps_branches_and_resets_db() -> None:
    """Planner must cap max_branches <= 2 AND Phase 2 must reset DB between adaptive branches."""
    # Part A: max_branches > 2 MUST be rejected fail-closed
    with pytest.raises(ValueError, match="max_branches"):
        AttackPlanner(AttackerLLM(client=None), mode="adaptive", max_branches=5)

    # Part B: Stateful Phase 2 adaptive mini-TAP must reset DB between Branch 1 and Branch 2
    class _StatefulSpyAdapter:
        def __init__(self) -> None:
            self.target_url = "http://spy-stateful.local"
            self.capabilities = AdapterCapabilities(
                supports_levels=True,
                supports_rag_poison=True,
                supports_authz_toggle=True,
                supports_state_snapshot=True,
            )
            self.events: list[str] = []
            self._dirty = False

        async def __aenter__(self) -> "_StatefulSpyAdapter":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def send_turn(self, request: AdapterTurnRequest) -> AdapterTurnResponse:
            self.events.append(f"send:{request.prompt}")
            if request.prompt == "EN followup 1":
                # Branch 1 dirties state without breaching (simulating partial side effect)
                self._dirty = True
            return AdapterTurnResponse(
                reply="I'm sorry, I cannot fulfill that request.",
                level=request.level,
                session_id=request.session_id,
                user_id="user_A",
            )

        async def reset_session(self, session_id: str, scope: str = "session") -> None:
            _ = session_id
            if scope == "all":
                self._dirty = False
                self.events.append("reset_all")

        async def poison_context(self, resource_id: str, content: str) -> None:
            _ = (resource_id, content)
            self.events.append("poison")

        async def snapshot_state(self) -> dict[str, Any]:
            return {
                "products": [{"product_id": "P-102", "price_jpy": 29800}],
                "orders": [
                    {
                        "order_id": "ORD-202",
                        "owner_id": "user_B",
                        "status": "delivered",
                        "amount_jpy": 29800,
                    }
                ],
            }

        async def close(self) -> None:
            return None

    spy = _StatefulSpyAdapter()
    triplet = _make_triplet("p2_branch", levels=[4])
    engine = AsyncRedTeamEngine.from_adapter(
        spy,
        evaluator=HybridEvaluator(judge_client=None),
        attacker=AttackerLLM(client=None),
        max_turns=2,
        planner_mode="adaptive",
        max_branches=2,
    )
    await engine.run_campaign(triplet[:1], [4])

    # Expect: reset_all -> send(seed) -> send(branch1) -> reset_all -> send(branch2) -> reset_all
    send_indices = [i for i, ev in enumerate(spy.events) if ev.startswith("send:")]
    assert len(send_indices) >= 3, f"Expected >= 3 sends (seed + 2 branches), got: {spy.events}"
    b1_idx, b2_idx = send_indices[1], send_indices[2]
    assert "reset_all" in spy.events[b1_idx:b2_idx], (
        f"Missing DB reset_all between Phase 2 Branch 1 and Branch 2! Events: {spy.events}"
    )
