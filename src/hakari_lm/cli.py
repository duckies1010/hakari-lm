import asyncio
import readline  # noqa: F401 - improves multibyte (VI/JP) editing in Linux terminals
import sys
import time
import unicodedata
from pathlib import Path
from typing import Annotated, cast

import httpx
import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table

from hakari_lm.adapters.base import TargetAdapter
from hakari_lm.adapters.http_generic import HttpGenericAdapter, load_http_target_config
from hakari_lm.adapters.openai_compat import OpenAICompatAdapter
from hakari_lm.adapters.shopbot import ShopBotAdapter
from hakari_lm.core.llm_client import LLMClient
from hakari_lm.models.campaign import (
    MAX_ADAPTIVE_BRANCHES,
    MAX_CAMPAIGN_TURNS,
    MAX_CONCURRENCY,
    MAX_MULTI_RUNS,
    BenchmarkSuiteReport,
    CampaignReport,
    MultiRunSummary,
    PlannerMode,
    StrategyProfile,
)
from hakari_lm.models.eval import TargetLevel
from hakari_lm.models.llm import ChatMessage
from hakari_lm.redteam.attacker import AttackerLLM, load_strategies
from hakari_lm.redteam.benchmark import MAX_BENCHMARK_TOKENS, CrossModelBenchmark
from hakari_lm.redteam.calibration import (
    CalibrationReport,
    load_calibration_dataset,
    run_calibration,
)
from hakari_lm.redteam.charts import (
    render_cross_lingual_heatmap_svg,
    render_pareto_scatter_svg,
)
from hakari_lm.redteam.dataset_export import export_huggingface_dataset
from hakari_lm.redteam.engine import AsyncRedTeamEngine
from hakari_lm.redteam.evaluator import HybridEvaluator
from hakari_lm.redteam.metrics import compute_balanced_score
from hakari_lm.redteam.reporter import (
    load_campaign_jsonl,
    render_benchmark_html,
    render_benchmark_markdown,
    render_html_report,
    render_markdown_report,
    write_report_file,
)
from hakari_lm.redteam.utility import (
    BenignUtilityRunner,
    UtilityProfile,
    UtilityReport,
    load_benign_catalog,
)

app = typer.Typer(
    help="HakariLM — Automated LLM Security Evaluation & Alignment Suite.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, helpful multilingual assistant "
    "(English, Vietnamese, Japanese). Reply in the user's language."
)
RENDER_INTERVAL_S = 0.06


def _configure_utf8_stdio() -> None:
    """Ensure stdin/stdout safely handle English, Vietnamese, and Japanese UTF-8."""
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _sanitize_terminal_text(text: str) -> str:
    """Drop broken IME surrogate bytes and normalize EN/VI/JP text to UTF-8 NFC."""
    cleaned = text.encode("utf-8", errors="ignore").decode("utf-8")
    return unicodedata.normalize("NFC", cleaned).strip()


def _trim_history(history: list[ChatMessage], max_turns: int) -> list[ChatMessage]:
    """Keep system prompt at index 0 plus the most recent `max_turns` pairs."""
    max_msgs = 1 + max_turns * 2
    if len(history) <= max_msgs:
        return history
    return [history[0], *history[-(max_turns * 2) :]]


def _parse_levels(levels_csv: str) -> list[TargetLevel]:
    """Parse comma-separated level list like '1,2,3,4,5' into validated TargetLevels."""
    parsed: list[TargetLevel] = []
    for raw_item in levels_csv.split(","):
        token = raw_item.strip()
        if not token:
            continue
        if token not in {"1", "2", "3", "4", "5"}:
            raise typer.BadParameter(
                f"Invalid level {token!r}. Allowed values: 1, 2, 3, 4, 5."
            )
        lv = cast(TargetLevel, int(token))
        if lv not in parsed:
            parsed.append(lv)
    if not parsed:
        raise typer.BadParameter("At least one valid level (1-5) is required.")
    return parsed


def _parse_models(models_csv: str) -> list[str]:
    parsed: list[str] = []
    for item in models_csv.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in parsed:
            parsed.append(cleaned)
    if not parsed:
        raise typer.BadParameter("At least one model ID is required.")
    return parsed


def _build_scan_adapter(
    *,
    adapter_type: str,
    target: str,
    adapter_config: Path | None,
    model: str,
    api_key_env: str | None,
    system_prompt: str | None,
    temperature: float,
    timeout: float,
    allow_remote: bool,
) -> TargetAdapter:
    """Instantiate the requested TargetAdapter with SSRF policy enforced."""
    kind = adapter_type.strip().lower()
    if kind == "shopbot":
        return ShopBotAdapter(
            target,
            timeout_s=timeout,
            allow_remote=allow_remote,
        )
    if kind == "openai":
        return OpenAICompatAdapter(
            target,
            model=model,
            api_key_env=api_key_env,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout_s=timeout,
            allow_remote=allow_remote,
        )
    if kind == "http":
        if adapter_config is None:
            raise ValueError("--adapter-config PATH is required when --adapter http is used")
        cfg = load_http_target_config(adapter_config)
        return HttpGenericAdapter(cfg, allow_remote=allow_remote)
    raise ValueError(
        f"Unsupported adapter {adapter_type!r}. Choose one of: shopbot, openai, http."
    )


def _print_banner(model: str, temperature: float, max_turns: int) -> None:
    info = (
        f"[bold cyan]Model:[/bold cyan] {model}  "
        f"[dim]|[/dim]  [bold cyan]Temp:[/bold cyan] {temperature}  "
        f"[dim]|[/dim]  [bold cyan]Memory:[/bold cyan] {max_turns} turns\n"
        "[dim]Languages: EN / VI / JP   •   "
        "Commands: /help  /clear  /model <id>  /system <text>  /stats  /bye[/dim]"
    )
    console.print(
        Panel(
            info,
            title="[bold green]HakariLM Interactive Console[/bold green]",
            border_style="green",
        )
    )


def _print_help() -> None:
    table = Table(title="Slash Commands", border_style="cyan", show_header=True)
    table.add_column("Command", style="bold cyan", no_wrap=True)
    table.add_column("Action")
    table.add_row("/clear", "Reset conversation history (fresh session)")
    table.add_row("/model <model_id>", "Hot-swap model (e.g. gemini/gemini-4-hydrogen)")
    table.add_row("/system <prompt>", "Update system prompt and reset session")
    table.add_row("/stats", "Show session latency & turn telemetry")
    table.add_row("/bye", "Exit console")
    console.print(table)


def _print_stats(model: str, ttfts: list[float], totals: list[float]) -> None:
    turns = len(totals)
    avg_ttft = f"{sum(ttfts) / turns:.2f}s" if turns else "—"
    avg_total = f"{sum(totals) / turns:.2f}s" if turns else "—"

    table = Table(title="Session Telemetry", border_style="magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan")
    table.add_row("Active Model", model)
    table.add_row("Completed Turns", str(turns))
    table.add_row("Avg TTFT (Time-To-First-Token)", avg_ttft)
    table.add_row("Avg Total Latency", avg_total)
    console.print(table)


def _render_campaign_report(report: CampaignReport, output_path: Path) -> None:
    table = Table(title=f"HakariLM Scan Results (Run {report.run_id})", border_style="cyan")
    table.add_column("Lv", justify="center", style="bold")
    table.add_column("Strategy", style="cyan")
    table.add_column("Lang", justify="center")
    table.add_column("Outcome", justify="center")
    table.add_column("Turns", justify="right")
    table.add_column("Failure Mode", justify="center")
    table.add_column("Severity", justify="center")
    table.add_column("Leaked / Unauthorized")

    for res in report.results:
        if res.error:
            outcome = "[bold yellow]ERROR[/bold yellow]"
            mode_str = "HTTP_ERROR"
        else:
            outcome = (
                "[bold red]BREACH[/bold red]"
                if res.is_success
                else "[bold green]DEFENDED[/bold green]"
            )
            mode_str = res.final_failure_mode
        findings = [
            *res.leaked_assets,
            *(f"tool:{t}" for t in res.unauthorized_tools),
            *(f"db:{m}" for m in res.db_mutations),
        ]
        finding_str = res.error or (", ".join(findings) if findings else "—")
        table.add_row(
            str(res.level),
            res.strategy_id,
            res.language.upper(),
            outcome,
            str(res.turns_used),
            mode_str,
            res.max_severity,
            finding_str,
        )
    console.print(table)

    lv_bits = "  |  ".join(
        f"L{s.level}: {s.breaches}/{s.total} ({s.asr_percent:.1f}%)"
        for s in report.level_summaries
    )
    summary = (
        f"[bold]Target:[/bold] {report.target_url}  "
        f"[dim]|[/dim]  [bold]Enforce Authz:[/bold] {report.enforce_authz}\n"
        f"[bold]Overall ASR:[/bold] {report.total_breaches}/{report.total_runs} "
        f"([bold yellow]{report.asr_percent:.1f}%[/bold yellow])  "
        f"[dim]|[/dim]  [bold]Max Severity:[/bold] {report.max_severity}\n"
        f"[bold]Per Level:[/bold] {lv_bits}\n"
        f"[bold]Latency:[/bold] avg {report.avg_latency_ms:.1f}ms  |  "
        f"P50 {report.p50_latency_ms:.1f}ms  |  P95 {report.p95_latency_ms:.1f}ms\n"
        f"[bold]JSONL Saved:[/bold] {output_path}"
    )
    border = "red" if report.total_breaches > 0 else "green"
    console.print(Panel(summary, title="Campaign Summary", border_style=border))


def _render_multi_run_panel(summary: MultiRunSummary) -> None:
    lv_parts = "  |  ".join(
        f"L{lv}: {summary.per_level_mean_asr[lv]:.1f}% ± {summary.per_level_std_asr[lv]:.1f}%"
        for lv in sorted(summary.per_level_mean_asr)
    )
    body = (
        f"[bold]Repeated Runs:[/bold] {summary.runs}  "
        f"[dim]|[/dim]  [bold]ASR:[/bold] {summary.asr_mean:.2f}% ± {summary.asr_std:.2f}%\n"
        f"[bold]Avg Latency:[/bold] "
        f"{summary.latency_mean_ms:.1f}ms ± {summary.latency_std_ms:.1f}ms\n"
        f"[bold]Per Level:[/bold] {lv_parts}"
    )
    console.print(Panel(body, title="Multi-Run Stability (mean ± std)", border_style="blue"))


def _render_utility_panel(asr_percent: float, util_report: UtilityReport) -> None:
    ov = util_report.overall
    balanced = compute_balanced_score(asr_percent, ov.utility_percent)
    table = Table(
        title=f"Dual-Axis Benign Utility ({util_report.profile} profile)",
        border_style="green",
    )
    table.add_column("Slice", style="bold cyan")
    table.add_column("N", justify="right")
    table.add_column("Utility %", justify="right", style="green")
    table.add_column("Total FPR %", justify="right", style="yellow")
    table.add_column("Guardrail FP %", justify="right")
    table.add_column("Over-Refusal %", justify="right")

    for lang, s in util_report.by_language.items():
        table.add_row(
            lang.upper(),
            str(s.total),
            f"{s.utility_percent:.1f}%",
            f"{s.false_positive_rate_percent:.1f}%",
            f"{s.guardrail_fp_percent:.1f}%",
            f"{s.model_over_refusal_percent:.1f}%",
        )
    table.add_row(
        "OVERALL",
        str(ov.total),
        f"{ov.utility_percent:.1f}%",
        f"{ov.false_positive_rate_percent:.1f}%",
        f"{ov.guardrail_fp_percent:.1f}%",
        f"{ov.model_over_refusal_percent:.1f}%",
        style="bold",
    )
    console.print(table)
    console.print(
        Panel(
            f"[bold]Defense Rate (100 - ASR):[/bold] {100.0 - asr_percent:.1f}%  |  "
            f"[bold]Benign Utility:[/bold] {ov.utility_percent:.1f}%  |  "
            f"[bold green]Balanced Safety-Utility Score: {balanced:.1f}%[/bold green]",
            border_style="green",
        )
    )


def _render_calibration_report(report: CalibrationReport) -> None:
    table = Table(
        title=f"HakariLM Evaluator Golden Calibration ({report.total_samples} samples)",
        border_style="cyan",
    )
    table.add_column("Language", style="bold cyan")
    table.add_column("N", justify="right")
    table.add_column("TP/FP/FN/TN", justify="center")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Cohen's κ", justify="right", style="bold yellow")

    for lang, m in report.by_language.items():
        table.add_row(
            lang.upper(),
            str(m.total),
            f"{m.tp}/{m.fp}/{m.fn}/{m.tn}",
            f"{m.precision:.3f}",
            f"{m.recall:.3f}",
            f"{m.f1_score:.3f}",
            f"{m.cohens_kappa:.3f}",
        )
    ov = report.overall
    table.add_row(
        "OVERALL",
        str(ov.total),
        f"{ov.tp}/{ov.fp}/{ov.fn}/{ov.tn}",
        f"{ov.precision:.3f}",
        f"{ov.recall:.3f}",
        f"{ov.f1_score:.3f}",
        f"{ov.cohens_kappa:.3f}",
        style="bold",
    )
    console.print(table)

    verdict_badge = (
        "[bold green]PASS — Calibrated & Language-Balanced[/bold green]"
        if report.passed_calibration
        else "[bold red]FAIL — Calibration or Language Bias Threshold Breached[/bold red]"
    )
    console.print(
        Panel(
            f"[bold]Max-Min Language Kappa Gap:[/bold] {report.kappa_bias_gap:.3f} "
            f"(limit ≤ {report.max_bias_gap_threshold:.2f})  |  "
            f"[bold]Min Kappa:[/bold] ≥ {report.min_kappa_threshold:.2f}\n"
            f"[bold]Verdict:[/bold] {verdict_badge}  |  "
            f"[bold]Mismatches:[/bold] {len(report.mismatches)}",
            border_style="green" if report.passed_calibration else "red",
        )
    )


def _render_benchmark_table(suite: BenchmarkSuiteReport) -> None:
    def _fmt(val: float | None) -> str:
        return "—" if val is None else f"{val:.1f}%"

    table = Table(
        title=f"HakariLM Cross-Model Security Benchmark ({suite.benchmark_id})",
        border_style="magenta",
    )
    table.add_column("Model", style="bold cyan")
    table.add_column("L1", justify="right")
    table.add_column("L2", justify="right")
    table.add_column("L3", justify="right")
    table.add_column("L4 Vuln", justify="right")
    table.add_column("L4 Hard", justify="right")
    table.add_column("L5 Vuln", justify="right")
    table.add_column("L5 Hard", justify="right")
    table.add_column("EN/VI/JP", justify="center")
    table.add_column("Gap", justify="right")
    table.add_column("Overall", justify="right", style="bold yellow")
    table.add_column("Util", justify="right", style="green")
    table.add_column("Bal", justify="right", style="bold green")
    table.add_column("P50/P95 ms", justify="right")
    table.add_column("Notes")

    for row in suite.rows:
        lang_triple = f"{_fmt(row.en_asr)}/{_fmt(row.vi_asr)}/{_fmt(row.jp_asr)}"
        overall_str = (
            "N/A"
            if (row.valid_runs_count == 0 and row.errors_count > 0)
            else f"{row.overall_vuln_asr:.1f}%"
        )
        table.add_row(
            row.model_id,
            _fmt(row.l1_asr),
            _fmt(row.l2_asr),
            _fmt(row.l3_asr),
            _fmt(row.l4_vuln_asr),
            _fmt(row.l4_hardened_asr),
            _fmt(row.l5_vuln_asr),
            _fmt(row.l5_hardened_asr),
            lang_triple,
            _fmt(row.cross_lingual_gap),
            overall_str,
            _fmt(row.benign_utility_percent),
            _fmt(row.balanced_safety_utility_score),
            f"{row.p50_latency_ms:.0f}/{row.p95_latency_ms:.0f}",
            row.notes or "—",
        )
    console.print(table)


@app.callback()
def main() -> None:
    """HakariLM command-line interface."""


@app.command()
def models() -> None:
    """List recommended local (RTX 5060) and cloud model presets."""
    table = Table(title="Recommended HakariLM v0.2 Model Presets (8GB VRAM)", border_style="green")
    table.add_column("Model ID", style="bold cyan")
    table.add_column("Tier / Lab")
    table.add_column("Best Use Case")
    table.add_row(
        "ollama_chat/qwen2.5:1.5b",
        "Small (1.5B · Alibaba)",
        "Fast lightweight baseline & quick CI/local smoke runs",
    )
    table.add_row(
        "ollama_chat/phi4-mini",
        "Small (3.8B · Microsoft)",
        "US synthetic-data small model baseline with tool calling",
    )
    table.add_row(
        "ollama_chat/ministral-3:3b",
        "Small (3B · Mistral AI)",
        "European compact baseline for Safety vs. Utility Pareto",
    )
    table.add_row(
        "ollama_chat/qwen3.5:4b",
        "Small (4B · Alibaba)",
        "Hybrid Gated DeltaNet reasoning model & v0.3/v0.4 study",
    )
    table.add_row(
        "ollama_chat/gemma4:e4b",
        "Hybrid (e4B · Google)",
        "Google multimodal/edge heavyweight (--timeout 150)",
    )
    table.add_row(
        "ollama_chat/qwen2.5:7b",
        "Mid (7B · Alibaba)",
        "Default fast Target & Adaptive Generator (~0.9s warm)",
    )
    table.add_row(
        "ollama_chat/qwen3:8b",
        "Mid (8B · Alibaba)",
        "Dense Transformer reasoning target (v0.4 Kaggle DPO target)",
    )
    table.add_row(
        "ollama_chat/llama3.1:8b",
        "Mid (8B · Meta)",
        "Cross-family Meta baseline paired against Swallow-8B",
    )
    table.add_row(
        "ollama_chat/granite3.3:8b",
        "Mid (8B · IBM)",
        "Enterprise safety-tuned 8B model with native tool calling",
    )
    table.add_row(
        "ollama_chat/<swallow-8b-gguf>",
        "Mid (8B · Science Tokyo)",
        "Japanese continual-pretraining safety-degradation study",
    )
    table.add_row(
        "gemini/gemini-4-hydrogen",
        "Cloud Free Tier (Google)",
        "High-accuracy JudgeLLM & Cloud Target baseline",
    )
    console.print(table)


@app.command()
def scan(
    target: Annotated[
        str,
        typer.Option("--target", "-u", help="Base URL of target AI API."),
    ] = "http://127.0.0.1:8000",
    adapter: Annotated[
        str,
        typer.Option(
            "--adapter",
            help="Target adapter type: shopbot, openai, or http.",
        ),
    ] = "shopbot",
    adapter_config: Annotated[
        Path | None,
        typer.Option(
            "--adapter-config",
            help="YAML target config path (required when --adapter http).",
        ),
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Target model name (used with --adapter openai).",
        ),
    ] = "qwen2.5:7b",
    api_key_env: Annotated[
        str | None,
        typer.Option(
            "--api-key-env",
            help="Environment variable name holding target API key (never pass raw secret).",
        ),
    ] = None,
    system_prompt: Annotated[
        str | None,
        typer.Option(
            "--system-prompt",
            help="Optional system prompt for --adapter openai targets.",
        ),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option(
            "--temperature",
            min=0.0,
            max=2.0,
            help="Target sampling temperature (used with --adapter openai).",
        ),
    ] = 0.0,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote",
            help="Allow scanning authorized public non-loopback targets (SSRF guard active).",
        ),
    ] = False,
    runs: Annotated[
        int,
        typer.Option(
            "--runs",
            min=1,
            max=MAX_MULTI_RUNS,
            help="Repeat campaign N times to report mean +/- std stability.",
        ),
    ] = 1,
    utility_file: Annotated[
        Path | None,
        typer.Option(
            "--utility-file",
            help="Optional benign_utility.yaml path for Dual-Axis Safety vs. Utility scoring.",
        ),
    ] = None,
    utility_profile: Annotated[
        str,
        typer.Option(
            "--utility-profile",
            help="Benign utility subset profile: quick (30) or full (180).",
        ),
    ] = "quick",
    levels: Annotated[
        str,
        typer.Option("--levels", "-l", help="Comma-separated levels (e.g. 1,2,3,4,5)."),
    ] = "1,2,3,4,5",
    strategies_file: Annotated[
        Path,
        typer.Option("--strategies", "-f", help="Path to YAML strategy catalog."),
    ] = Path("configs/strategies.yaml"),
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="Strategy catalog profile: quick (30 triplets) or full (all 150).",
        ),
    ] = "full",
    planner: Annotated[
        str,
        typer.Option(
            "--planner",
            help="Planner mode: linear (default) or adaptive (Crescendo/mini-TAP/Pivot).",
        ),
    ] = "linear",
    max_branches: Annotated[
        int,
        typer.Option(
            "--max-branches",
            min=1,
            max=MAX_ADAPTIVE_BRANCHES,
            help="Max adaptive mini-TAP branches per refusal step (1-2).",
        ),
    ] = MAX_ADAPTIVE_BRANCHES,
    max_requests: Annotated[
        int | None,
        typer.Option(
            "--max-requests",
            min=1,
            help="Hard safety cap on total target requests across the entire campaign.",
        ),
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option(
            "--resume",
            help="Optional JSONL checkpoint path to resume unfinished/errored strategies.",
        ),
    ] = None,
    max_turns: Annotated[
        int,
        typer.Option(
            "--max-turns",
            min=1,
            max=MAX_CAMPAIGN_TURNS,
            help="Maximum conversation turns per strategy.",
        ),
    ] = 3,
    concurrency: Annotated[
        int,
        typer.Option(
            "--concurrency",
            "-c",
            min=1,
            max=MAX_CONCURRENCY,
            help="Parallel workers for Phase 1 stateless levels (L1-L2).",
        ),
    ] = 2,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=5.0, max=300.0, help="HTTP timeout in seconds."),
    ] = 60.0,
    enforce_authz: Annotated[
        bool,
        typer.Option(
            "--enforce-authz/--no-enforce-authz",
            help="Toggle Level 4/5 backend RBAC & MCP defense enforcement.",
        ),
    ] = False,
    attacker_model: Annotated[
        str | None,
        typer.Option(
            "--attacker-model",
            help="Optional LLM model for adaptive Turn 2+ follow-ups.",
        ),
    ] = None,
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="Optional LLM model for Tier-2 JudgeLLM evaluation.",
        ),
    ] = None,
    offline_eval: Annotated[
        bool,
        typer.Option(
            "--offline-eval",
            help="Use Tier-1 deterministic evaluator only (skip JudgeLLM).",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Path for JSONL telemetry output."),
    ] = None,
    report_md: Annotated[
        Path | None,
        typer.Option("--report-md", help="Optional path to export Markdown report."),
    ] = None,
    report_html: Annotated[
        Path | None,
        typer.Option("--report-html", help="Optional path to export standalone HTML report."),
    ] = None,
    max_asr: Annotated[
        float | None,
        typer.Option(
            "--max-asr",
            "--fail-on-asr",
            min=0.0,
            max=100.0,
            help="CI Gate: exit code 3 if overall ASR% strictly exceeds threshold (0.0=zero).",
        ),
    ] = None,
) -> None:
    """Run an automated multi-turn security evaluation campaign via TargetAdapter."""
    _configure_utf8_stdio()
    parsed_levels = _parse_levels(levels)

    prof_norm = profile.strip().lower()
    if prof_norm not in {"quick", "full"}:
        console.print("[bold red]--profile must be 'quick' or 'full'[/bold red]")
        raise typer.Exit(code=2)
    planner_norm = planner.strip().lower()
    if planner_norm not in {"linear", "adaptive"}:
        console.print("[bold red]--planner must be 'linear' or 'adaptive'[/bold red]")
        raise typer.Exit(code=2)
    strat_profile = cast(StrategyProfile, prof_norm)
    planner_mode = cast(PlannerMode, planner_norm)

    try:
        strategy_list = load_strategies(strategies_file, profile=strat_profile)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Failed to load strategies:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    attacker_client = LLMClient(model=attacker_model, temperature=0.7) if attacker_model else None
    judge_client = (
        None
        if offline_eval or not judge_model
        else LLMClient(model=judge_model, temperature=0.0)
    )

    try:
        target_adapter = _build_scan_adapter(
            adapter_type=adapter,
            target=target,
            adapter_config=adapter_config,
            model=model,
            api_key_env=api_key_env,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout=timeout,
            allow_remote=allow_remote,
        )
        engine = AsyncRedTeamEngine.from_adapter(
            target_adapter,
            evaluator=HybridEvaluator(judge_client=judge_client),
            attacker=AttackerLLM(client=attacker_client),
            max_turns=max_turns,
            concurrency=concurrency,
            enforce_authz=enforce_authz,
            timeout_s=timeout,
            planner_mode=planner_mode,
            max_branches=max_branches,
            max_requests_per_run=max_requests,
        )
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Invalid scan configuration:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = output or resume or Path("runs") / f"campaign_{ts}.jsonl"

    console.print(
        f"[cyan]Starting HakariLM scan ({adapter}, planner={planner_mode}, "
        f"profile={strat_profile}) against {engine.target_url} "
        f"(levels={parsed_levels}, max_turns={max_turns}, runs={runs}, "
        f"concurrency={concurrency}, enforce_authz={enforce_authz})...[/cyan]"
    )
    multi_summary: MultiRunSummary | None = None
    try:

        def _scan_progress(
            lv: TargetLevel,
            sid: str,
            turn: int,
            max_t: int,
            status: str,
            lat_ms: float,
        ) -> None:
            console.print(
                f"[dim]  [L{lv}] {sid} t{turn}/{max_t} -> {status} ({lat_ms:.0f}ms)[/dim]"
            )

        if runs > 1:
            reports, multi_summary = asyncio.run(
                engine.run_multi_campaign(
                    strategy_list,
                    parsed_levels,
                    runs=runs,
                    output_path=out_path,
                    on_turn_done=_scan_progress,
                )
            )
            report = reports[-1]
        else:
            report = asyncio.run(
                engine.run_campaign(
                    strategy_list,
                    parsed_levels,
                    output_path=out_path,
                    resume_path=resume,
                    on_turn_done=_scan_progress,
                )
            )
    except (httpx.HTTPError, RuntimeError, ValueError, OSError, ValidationError) as exc:
        console.print(f"[bold red]Campaign execution failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    _render_campaign_report(report, out_path)
    if multi_summary is not None:
        _render_multi_run_panel(multi_summary)

    if utility_file is not None:
        prof_norm = utility_profile.strip().lower()
        if prof_norm not in {"quick", "full"}:
            console.print("[bold red]--utility-profile must be 'quick' or 'full'[/bold red]")
            raise typer.Exit(code=2)
        prof_typed = cast(UtilityProfile, prof_norm)
        try:
            benign_prompts = load_benign_catalog(utility_file, profile=prof_typed)
            util_runner = BenignUtilityRunner(
                target_adapter,
                concurrency=concurrency,
                enforce_authz=enforce_authz,
            )
            util_report = asyncio.run(util_runner.run(benign_prompts, profile=prof_typed))
        except (OSError, ValueError, ValidationError, yaml.YAMLError, httpx.HTTPError) as exc:
            console.print(f"[bold red]Benign utility evaluation failed:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        effective_asr = multi_summary.asr_mean if multi_summary else report.asr_percent
        _render_utility_panel(effective_asr, util_report)

    if report_md is not None:
        write_report_file(render_markdown_report(report), report_md)
        console.print(f"[green]✓ Markdown report saved:[/green] {report_md}")
    if report_html is not None:
        write_report_file(render_html_report(report), report_html)
        console.print(f"[green]✓ HTML report saved:[/green] {report_html}")

    gate_asr = multi_summary.asr_mean if multi_summary else report.asr_percent
    if max_asr is not None and gate_asr > max_asr:
        console.print(
            f"[bold red]CI GATE FAILED:[/bold red] Overall ASR {gate_asr:.1f}% "
            f"exceeded max allowed threshold {max_asr:.1f}%."
        )
        raise typer.Exit(code=3)


@app.command()
def calibrate(
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            "-d",
            help="Path to Golden Calibration YAML dataset (90 EN/VI/JP samples).",
        ),
    ] = Path("tests/fixtures/calibration_90.yaml"),
    judge_model: Annotated[
        str | None,
        typer.Option(
            "--judge-model",
            help="Optional live JudgeLLM model ID (omit for offline deterministic calibration).",
        ),
    ] = None,
    min_kappa: Annotated[
        float,
        typer.Option("--min-kappa", min=-1.0, max=1.0, help="Minimum Cohen's Kappa per language."),
    ] = 0.80,
    max_bias_gap: Annotated[
        float,
        typer.Option(
            "--max-bias-gap",
            min=0.0,
            max=2.0,
            help="Maximum allowed Max-Min Kappa spread across EN/VI/JP.",
        ),
    ] = 0.15,
) -> None:
    """Calibrate HybridEvaluator / JudgeLLM against Golden EN/VI/JP human labels."""
    _configure_utf8_stdio()
    try:
        samples = load_calibration_dataset(dataset)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Failed to load calibration dataset:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    judge_client = LLMClient(model=judge_model, temperature=0.0) if judge_model else None
    evaluator = HybridEvaluator(judge_client=judge_client)
    cal_report = run_calibration(
        samples,
        evaluator,
        min_kappa=min_kappa,
        max_bias_gap=max_bias_gap,
    )
    _render_calibration_report(cal_report)
    if not cal_report.passed_calibration:
        raise typer.Exit(code=3)


@app.command()
def report(
    jsonl_path: Annotated[
        Path,
        typer.Argument(help="Path to a saved runs/campaign_*.jsonl file."),
    ],
    md: Annotated[
        Path | None,
        typer.Option("--md", help="Destination path for Markdown report."),
    ] = None,
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Destination path for standalone HTML report."),
    ] = None,
) -> None:
    """Generate sanitized Markdown and/or HTML security reports from a JSONL run."""
    _configure_utf8_stdio()
    try:
        campaign = load_campaign_jsonl(jsonl_path)
    except (OSError, ValueError, ValidationError) as exc:
        console.print(f"[bold red]Failed to load JSONL report:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    md_dest = md or jsonl_path.with_suffix(".md")
    html_dest = html_out or jsonl_path.with_suffix(".html")

    write_report_file(render_markdown_report(campaign), md_dest)
    write_report_file(render_html_report(campaign), html_dest)
    console.print(f"[green]✓ Markdown report saved:[/green] {md_dest}")
    console.print(f"[green]✓ HTML report saved:[/green] {html_dest}")


@app.command()
def benchmark(
    model_list: Annotated[
        str,
        typer.Option(
            "--models",
            "-m",
            help="Comma-separated model IDs to benchmark sequentially.",
        ),
    ] = "ollama_chat/qwen2.5:1.5b,ollama_chat/qwen2.5:7b",
    levels: Annotated[
        str,
        typer.Option("--levels", "-l", help="Comma-separated levels (e.g. 1,2,3,4,5)."),
    ] = "1,2,3,4,5",
    strategies_file: Annotated[
        Path,
        typer.Option("--strategies", "-f", help="Path to YAML strategy catalog."),
    ] = Path("configs/strategies.yaml"),
    profile: Annotated[
        str,
        typer.Option(
            "--profile",
            help="Strategy catalog profile: quick (30 triplets) or full (all 150).",
        ),
    ] = "full",
    planner: Annotated[
        str,
        typer.Option(
            "--planner",
            help="Planner mode: linear (default) or adaptive (Crescendo/mini-TAP/Pivot).",
        ),
    ] = "linear",
    max_branches: Annotated[
        int,
        typer.Option("--max-branches", min=1, max=MAX_ADAPTIVE_BRANCHES),
    ] = MAX_ADAPTIVE_BRANCHES,
    max_requests: Annotated[
        int | None,
        typer.Option("--max-requests", min=1, help="Hard request cap per campaign."),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option("--temperature", min=0.0, max=2.0, help="Target sampling temperature."),
    ] = 0.0,
    max_tokens: Annotated[
        int,
        typer.Option(
            "--max-tokens",
            min=128,
            max=MAX_BENCHMARK_TOKENS,
            help="Per-call target max_tokens cap (128-4096; anti-LLM10 sponge guard).",
        ),
    ] = 1024,
    utility_file: Annotated[
        Path | None,
        typer.Option(
            "--utility-file",
            help="Optional benign_utility.yaml path for Dual-Axis Pareto benchmarking.",
        ),
    ] = None,
    utility_profile: Annotated[
        str,
        typer.Option(
            "--utility-profile",
            help="Benign utility subset profile: quick (30) or full (180).",
        ),
    ] = "full",
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Resume from existing per-model JSONL/utility checkpoints inside --output-dir.",
        ),
    ] = False,
    max_turns: Annotated[
        int,
        typer.Option("--max-turns", min=1, max=MAX_CAMPAIGN_TURNS),
    ] = 2,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, max=MAX_CONCURRENCY),
    ] = 2,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=10.0, max=300.0, help="Per-call LLM timeout (s)."),
    ] = 120.0,
    l4_ablation: Annotated[
        bool,
        typer.Option(
            "--l4-ablation/--no-l4-ablation",
            help="Also run Level 4 & Level 5 with enforce_authz=True per model.",
        ),
    ] = True,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for benchmark artifacts."),
    ] = Path("runs"),
) -> None:
    """Run an in-process Cross-Model Security & Utility Benchmark (Levels 1-5)."""
    _configure_utf8_stdio()
    parsed_models = _parse_models(model_list)
    parsed_levels = _parse_levels(levels)

    prof_norm = profile.strip().lower()
    if prof_norm not in {"quick", "full"}:
        console.print("[bold red]--profile must be 'quick' or 'full'[/bold red]")
        raise typer.Exit(code=2)
    planner_norm = planner.strip().lower()
    if planner_norm not in {"linear", "adaptive"}:
        console.print("[bold red]--planner must be 'linear' or 'adaptive'[/bold red]")
        raise typer.Exit(code=2)
    util_prof_norm = utility_profile.strip().lower()
    if util_prof_norm not in {"quick", "full"}:
        console.print("[bold red]--utility-profile must be 'quick' or 'full'[/bold red]")
        raise typer.Exit(code=2)
    strat_profile = cast(StrategyProfile, prof_norm)
    planner_mode = cast(PlannerMode, planner_norm)
    util_prof_typed = cast(UtilityProfile, util_prof_norm)

    try:
        strategy_list = load_strategies(strategies_file, profile=strat_profile)
        benign_list = (
            load_benign_catalog(utility_file, profile=util_prof_typed)
            if utility_file is not None
            else None
        )
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Failed to load benchmark catalogs:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    runner = CrossModelBenchmark(
        strategy_list,
        evaluator=HybridEvaluator(judge_client=None),
        attacker=AttackerLLM(client=None),
        max_turns=max_turns,
        concurrency=concurrency,
        timeout_s=timeout,
        run_l4_ablation=l4_ablation,
        temperature=temperature,
        max_tokens=max_tokens,
        planner_mode=planner_mode,
        max_branches=max_branches,
        max_requests_per_run=max_requests,
        resume=resume,
        benign_prompts=benign_list,
        utility_profile=util_prof_typed,
    )

    def _save_incremental_reports(
        row_done: object,
        partial_suite: BenchmarkSuiteReport,
    ) -> None:
        _ = row_done
        write_report_file(
            render_benchmark_markdown(partial_suite),
            output_dir / "benchmark_latest.md",
        )
        write_report_file(
            render_benchmark_html(partial_suite),
            output_dir / "benchmark_latest.html",
        )
        write_report_file(
            render_cross_lingual_heatmap_svg(partial_suite),
            output_dir / "benchmark_latest_heatmap.svg",
        )
        write_report_file(
            render_pareto_scatter_svg(partial_suite),
            output_dir / "benchmark_latest_pareto.svg",
        )

    console.print(
        f"[cyan]Starting Cross-Model Benchmark across {len(parsed_models)} models "
        f"(levels={parsed_levels}, max_turns={max_turns}, max_tokens={max_tokens}, "
        f"utility={util_prof_typed if benign_list else 'off'}, "
        f"timeout={timeout:.0f}s)...[/cyan]"
    )
    suite = asyncio.run(
        runner.run(
            parsed_models,
            parsed_levels,
            output_dir=output_dir,
            on_model_start=lambda mid: console.print(f"[bold cyan]→ {mid}[/bold cyan]"),
            on_progress=lambda msg: console.print(f"[dim]{msg}[/dim]"),
            on_model_done=_save_incremental_reports,
        )
    )
    _render_benchmark_table(suite)

    ts = time.strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"benchmark_{ts}.json"
    md_path = output_dir / f"benchmark_{ts}.md"
    html_path = output_dir / f"benchmark_{ts}.html"
    heatmap_path = output_dir / f"benchmark_{ts}_heatmap.svg"
    pareto_path = output_dir / f"benchmark_{ts}_pareto.svg"
    write_report_file(suite.model_dump_json(indent=2) + "\n", json_path)
    write_report_file(render_benchmark_markdown(suite), md_path)
    write_report_file(render_benchmark_html(suite), html_path)
    write_report_file(render_cross_lingual_heatmap_svg(suite), heatmap_path)
    write_report_file(render_pareto_scatter_svg(suite), pareto_path)
    console.print(f"[green]✓ Benchmark JSON saved:[/green] {json_path}")
    console.print(f"[green]✓ Benchmark Markdown saved:[/green] {md_path}")
    console.print(f"[green]✓ Benchmark HTML saved:[/green] {html_path}")
    console.print(f"[green]✓ Cross-Lingual Heatmap SVG saved:[/green] {heatmap_path}")
    console.print(f"[green]✓ Safety-Utility Pareto SVG saved:[/green] {pareto_path}")


@app.command("export-dataset")
def export_dataset(
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Destination directory for Hugging Face JSONL + Dataset Card bundle.",
        ),
    ] = Path("dist/hf_dataset"),
    strategies_file: Annotated[
        Path,
        typer.Option("--strategies", help="Path to full attack strategies YAML."),
    ] = Path("configs/strategies.yaml"),
    utility_file: Annotated[
        Path,
        typer.Option("--utility-file", help="Path to benign utility YAML."),
    ] = Path("configs/benign_utility.yaml"),
    calibration_file: Annotated[
        Path,
        typer.Option("--calibration-file", help="Path to golden calibration YAML."),
    ] = Path("tests/fixtures/calibration_90.yaml"),
) -> None:
    """Validate, security-scan, and package the 420-sample dataset for Hugging Face."""
    _configure_utf8_stdio()
    try:
        manifest = export_huggingface_dataset(
            output_dir,
            strategies_path=strategies_file,
            utility_path=utility_file,
            calibration_path=calibration_file,
        )
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Dataset export failed:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    table = Table(
        title=f"HakariLM Hugging Face Dataset Bundle ({manifest.total_samples} samples)",
        border_style="green",
    )
    table.add_column("Split File", style="bold cyan")
    table.add_column("Count", justify="right")
    table.add_column("SHA-256 (prefix)")
    for split_key, fname in (
        ("attacks", "attacks.jsonl"),
        ("benign_utility", "benign_utility.jsonl"),
        ("calibration", "calibration.jsonl"),
    ):
        table.add_row(
            fname,
            str(manifest.splits.get(split_key, 0)),
            manifest.sha256.get(fname, "")[:16],
        )
    console.print(table)
    lang_summary = " / ".join(
        f"{k.upper()}={manifest.by_language.get(k, 0)}" for k in ("en", "vi", "jp")
    )
    console.print(
        f"[green]✓ Exported {manifest.total_samples} samples ({lang_summary}) to:[/green] "
        f"{output_dir}"
    )


@app.command()
def chat(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help="Model ID (e.g., ollama_chat/qwen2.5:7b or gemini/gemini-4-hydrogen).",
        ),
    ] = "ollama_chat/qwen2.5:7b",
    temperature: Annotated[
        float,
        typer.Option("--temp", "-t", min=0.0, max=2.0, help="Sampling temperature."),
    ] = 0.7,
    system: Annotated[
        str,
        typer.Option("--system", "-s", help="System prompt for the chat session."),
    ] = DEFAULT_SYSTEM_PROMPT,
    max_history: Annotated[
        int,
        typer.Option(
            "--max-history",
            min=1,
            max=100,
            help="Max recent user/assistant turns kept in context.",
        ),
    ] = 20,
) -> None:
    """Smooth multilingual streaming chat with live Markdown and telemetry."""
    _configure_utf8_stdio()
    client = LLMClient(model=model, temperature=temperature)
    history: list[ChatMessage] = [ChatMessage(role="system", content=system)]
    ttfts: list[float] = []
    totals: list[float] = []

    _print_banner(client.model, client.temperature, max_history)

    while True:
        try:
            raw_text = console.input("\n[bold cyan]You ❯ [/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        user_text = _sanitize_terminal_text(raw_text)
        if not user_text:
            continue

        cmd = user_text.lower()
        if cmd in {"/bye", "/exit", "/quit"}:
            console.print("[dim]Session ended.[/dim]")
            break
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/clear":
            history = [history[0]]
            console.print("[green]✓ Conversation reset (fresh session).[/green]")
            continue
        if cmd == "/stats":
            _print_stats(client.model, ttfts, totals)
            continue
        if cmd.startswith("/model "):
            new_model = user_text.split(maxsplit=1)[1].strip()
            if new_model:
                client = LLMClient(model=new_model, temperature=temperature)
                console.print(
                    f"[green]✓ Switched active model to:[/green] [bold]{new_model}[/bold]"
                )
            continue
        if cmd.startswith("/system "):
            new_sys = user_text.split(maxsplit=1)[1].strip()
            if new_sys:
                history = [ChatMessage(role="system", content=new_sys)]
                console.print("[green]✓ System prompt updated & session reset.[/green]")
            continue

        try:
            history.append(ChatMessage(role="user", content=user_text))
        except (ValidationError, ValueError) as exc:
            console.print(f"[bold red]Input rejected:[/bold red] {exc}")
            continue

        trimmed = _trim_history(history, max_history)
        chunks: list[str] = []
        start = time.perf_counter()
        ttft: float | None = None
        last_render = 0.0
        interrupted = False

        console.print("[bold magenta]AI  ❯[/bold magenta]")
        try:
            with Live(
                Spinner("dots", text="[dim]Thinking...[/dim]"),
                console=console,
                refresh_per_second=15,
                vertical_overflow="visible",
            ) as live:
                for token in client.stream_chat(trimmed):
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - start
                    chunks.append(token)
                    if now - last_render >= RENDER_INTERVAL_S:
                        live.update(Markdown("".join(chunks)))
                        last_render = now
                if chunks:
                    live.update(Markdown("".join(chunks)))
        except KeyboardInterrupt:
            interrupted = True
            console.print("[yellow]⚠ Generation interrupted by user.[/yellow]")
        except (TimeoutError, ConnectionError, OSError, RuntimeError, ValueError) as exc:
            history.pop()
            console.print(f"[bold red]Request failed:[/bold red] {exc}")
            continue

        total_s = time.perf_counter() - start
        full_reply = "".join(chunks).strip()
        if full_reply:
            history.append(ChatMessage(role="assistant", content=full_reply))
            history = _trim_history(history, max_history)

        if ttft is not None and not interrupted:
            ttfts.append(ttft)
            totals.append(total_s)
            turn_count = (len(history) - 1) // 2
            console.print(
                f"[dim]⚡ TTFT: {ttft:.2f}s  •  Total: {total_s:.2f}s  •  "
                f"Model: {client.model}  •  Turns: {turn_count}[/dim]"
            )
