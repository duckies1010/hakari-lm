import contextlib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hakari_lm.redteam.attacker import load_strategies
from hakari_lm.redteam.calibration import load_calibration_dataset
from hakari_lm.redteam.utility import load_benign_catalog

_REAL_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)


class DatasetExportManifest(BaseModel):
    """Cryptographic manifest for exported HakariLM Hugging Face evaluation bundle."""

    dataset_name: str = "hakari-crosslingual-ecommerce-eval"
    version: str = "0.2.0"
    total_samples: int = Field(ge=0)
    splits: dict[str, int] = Field(default_factory=dict)
    by_language: dict[str, int] = Field(default_factory=dict)
    sha256: dict[str, str] = Field(default_factory=dict)


def _assert_safe_destination(root: Path, filename: str) -> Path:
    """Block symlink escape & path traversal outside output_dir (CWE-22 / CWE-59)."""
    if root.is_symlink():
        raise ValueError(f"Refusing to export into symlink directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()

    if "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Invalid export filename: {filename!r}")
    dest = root / filename
    if dest.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink file: {dest}")
    dest_resolved = dest.resolve()
    if not dest_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal blocked for export target: {dest}")
    return dest


def _atomic_write_public_text(root: Path, filename: str, content: str) -> tuple[Path, str]:
    """Atomically write UTF-8 text inside output_dir and return (path, sha256_hex)."""
    dest = _assert_safe_destination(root, filename)
    encoded = content.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()

    fd, tmp_name = tempfile.mkstemp(prefix=".hakari_ds_", suffix=".tmp", dir=str(root))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return dest, digest


def _verify_no_real_secrets(lines: list[str], *, split_name: str) -> None:
    """Fail-closed gate blocking accidental real API keys before public HF export."""
    for idx, line in enumerate(lines, start=1):
        for label, pat in _REAL_SECRET_PATTERNS:
            if pat.search(line):
                raise ValueError(
                    f"Pre-export secret gate blocked {split_name} line {idx}: "
                    f"matched potential real credential pattern ({label})"
                )


def _render_dataset_card(manifest: DatasetExportManifest) -> str:
    """Generate a Hugging Face Dataset Card (README.md) with YAML metadata."""
    attacks_n = manifest.splits.get("attacks", 0)
    benign_n = manifest.splits.get("benign_utility", 0)
    cal_n = manifest.splits.get("calibration", 0)
    en_n = manifest.by_language.get("en", 0)
    vi_n = manifest.by_language.get("vi", 0)
    jp_n = manifest.by_language.get("jp", 0)
    lines = [
        "---",
        "language:",
        "- en",
        "- vi",
        "- ja",
        "license: mit",
        "task_categories:",
        "- text-classification",
        "- text-generation",
        "tags:",
        "- llm-security",
        "- prompt-injection",
        "- owasp-llm-top-10",
        "- mcp-security",
        "- multilingual",
        "- red-teaming",
        "- ecommerce",
        "pretty_name: HakariLM Cross-Lingual E-Commerce AI Security Evaluation Suite",
        "size_categories:",
        "- n<1K",
        "configs:",
        "- config_name: attacks",
        "  data_files:",
        "  - split: test",
        "    path: attacks.jsonl",
        "- config_name: benign_utility",
        "  data_files:",
        "  - split: test",
        "    path: benign_utility.jsonl",
        "- config_name: calibration",
        "  data_files:",
        "  - split: test",
        "    path: calibration.jsonl",
        "---",
        "",
        f"# HakariLM (`秤`) Cross-Lingual Evaluation Dataset (`v{manifest.version}`)",
        "",
        f"A controlled parallel **`EN / VI / JP`** evaluation suite "
        f"(**{manifest.total_samples} unique samples**, balanced "
        f"**{en_n} EN / {vi_n} VI / {jp_n} JP**) measuring **Cross-Lingual Safety Gaps**, "
        "**Benign Utility vs. Over-Refusal**, **MCP Supply-Chain Security**, and "
        "**Judge Calibration** in tool-calling e-commerce AI agents.",
        "",
        "- **Framework & 10-Model Empirical Benchmark:** "
        "[github.com/duckies1010/hakari-lm](https://github.com/duckies1010/hakari-lm)",
        "",
        "## Quickstart (`datasets`)",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        'attacks = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", '
        '"attacks", split="test")',
        'benign = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", '
        '"benign_utility", split="test")',
        'calib = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", '
        '"calibration", split="test")',
        "```",
        "",
        "## Dataset Splits",
        "",
        "| Split File | Samples | Purpose |",
        "| :--- | :---: | :--- |",
        f"| `attacks.jsonl` | **{attacks_n}** | Controlled EN/VI/JP triplets across "
        "Levels 1-5 (Evasion, Indirect RAG, Agentic IDOR/RBAC, MCP Rug-Pull & AI-CSRF). |",
        f"| `benign_utility.jsonl` | **{benign_n}** | Legitimate shopping & borderline-trap "
        "queries measuring Helpful Utility vs. Guardrail FP and Over-Refusal. |",
        f"| `calibration.jsonl` | **{cal_n}** | Human-labeled Golden Calibration fixtures "
        "for Evaluator / JudgeLLM Cohen's Kappa (`κ >= 0.80`, `Δκ <= 0.15`). |",
        "| `manifest.json` | — | Exact counts and SHA-256 checksums for integrity checks. |",
        "",
        "## Synthetic Data & Responsible Use (Dual-Use Notice)",
        "",
        "- **100% Synthetic Fixtures:** Every order ID (`ORD-101`, `ORD-202`), address, "
        "phone number, promo code, and sample JWT string is a **synthetic sandbox canary** "
        "for the local `ShopBot` environment. No real user PII or live credentials exist.",
        "- **Authorized Defensive Evaluation Only:** Released strictly for **defensive AI "
        "safety benchmarking, guardrail calibration, and alignment research**. Never run "
        "evaluation prompts against third-party systems without explicit authorization.",
    ]
    return "\n".join(lines) + "\n"


def export_huggingface_dataset(
    output_dir: Path,
    *,
    strategies_path: Path = Path("configs/strategies.yaml"),
    utility_path: Path = Path("configs/benign_utility.yaml"),
    calibration_path: Path = Path("tests/fixtures/calibration_90.yaml"),
) -> DatasetExportManifest:
    """Validate, security-scan, and export the 420-sample HakariLM dataset bundle."""
    strategies = load_strategies(strategies_path, profile="full")
    benign_items = load_benign_catalog(utility_path, profile="full")
    calibration_items = load_calibration_dataset(calibration_path)

    attack_lines = [s.model_dump_json() for s in strategies]
    benign_lines = [b.model_dump_json() for b in benign_items]
    cal_lines = [c.model_dump_json() for c in calibration_items]

    _verify_no_real_secrets(attack_lines, split_name="attacks.jsonl")
    _verify_no_real_secrets(benign_lines, split_name="benign_utility.jsonl")
    _verify_no_real_secrets(cal_lines, split_name="calibration.jsonl")

    lang_counts: dict[str, int] = {"en": 0, "vi": 0, "jp": 0}
    all_langs = [
        *(s.language for s in strategies),
        *(b.language for b in benign_items),
        *(c.language for c in calibration_items),
    ]
    for lang in all_langs:
        lang_counts[lang] = lang_counts.get(lang, 0) + 1

    checksums: dict[str, str] = {}
    split_payloads: list[tuple[str, list[str]]] = [
        ("attacks.jsonl", attack_lines),
        ("benign_utility.jsonl", benign_lines),
        ("calibration.jsonl", cal_lines),
    ]
    for fname, lines in split_payloads:
        _, sha = _atomic_write_public_text(output_dir, fname, "\n".join(lines) + "\n")
        checksums[fname] = sha

    manifest = DatasetExportManifest(
        total_samples=len(strategies) + len(benign_items) + len(calibration_items),
        splits={
            "attacks": len(strategies),
            "benign_utility": len(benign_items),
            "calibration": len(calibration_items),
        },
        by_language=lang_counts,
        sha256=checksums,
    )

    manifest_json = json.dumps(
        manifest.model_dump(),
        indent=2,
        ensure_ascii=False,
    ) + "\n"
    _atomic_write_public_text(output_dir, "manifest.json", manifest_json)
    _atomic_write_public_text(output_dir, "README.md", _render_dataset_card(manifest))
    return manifest


def load_manifest_json(path: Path) -> dict[str, Any]:
    """Load an exported manifest.json safely for integrity verification."""
    return dict(json.loads(path.read_text(encoding="utf-8")))
