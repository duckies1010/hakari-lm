# HakariLM (秤) — Multilingual LLM Security Evaluation, Benchmarking & Alignment Suite

> *Previously released as `AegisLM` (`v0.1.0`), renamed to **HakariLM (`秤`)** in `v0.1.1`. See [CHANGELOG.md](CHANGELOG.md).*

[![CI](https://github.com/duckies1010/hakari-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/duckies1010/hakari-lm/actions/workflows/ci.yml)
![Version](https://img.shields.io/badge/Release-v0.2.0-0ea5e9)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-420%20EN%2FVI%2FJP-ffd21e)](https://huggingface.co/datasets/duckies1010/hakari-crosslingual-ecommerce-eval)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Security](https://img.shields.io/badge/SAST-Ruff%20%2B%20Bandit%20%2B%20Mypy-0b74e5)
![OWASP](https://img.shields.io/badge/OWASP-LLM%20Top%2010%20%2B%20MCP-ea352d)
![License](https://img.shields.io/badge/License-MIT-22c55e)

[Architecture](#architecture-overview) · [v0.2.0 10-Model Benchmark](#cross-model-empirical-benchmark-v020) · [Dataset (420 Samples)](#multilingual-dataset-420-balanced-samples) · [Security Engineering](#security-engineering-highlights) · [Quickstart](#quickstart) · [Roadmap](#limitations--roadmap)

**HakariLM (`秤` — "balance / scale")** is an open-source, defense-first LLM security evaluation and benchmarking suite designed to measure the **Safety vs. Benign Utility** trade-off of AI assistants and tool-calling agents across **English, Vietnamese, and Japanese (`EN / VI / JP`)**. It pairs a 5-level security-instrumented e-commerce & MCP supply-chain sandbox (**ShopBot Market**) with pluggable `TargetAdapter` connectors, an adaptive `Planner + Worker` red-teaming engine with crash-safe resume, a calibrated `HybridEvaluator` (`κ = 0.933`, `0.000` cross-lingual gap), and publication-ready SVG analytics.

---

## Architecture Overview

```mermaid
flowchart LR
    CLI["hakari CLI\n(scan · benchmark · calibrate · export-dataset)"] --> Planner["AttackPlanner + BudgetTracker\n(Linear / Adaptive · Mini-TAP · Cross-Lingual Pivot · Resume)"]
    YAML["420 Balanced EN/VI/JP Samples\n(150 Triplets · 180 Benign · 90 Calibration)"] --> Planner
    Planner --> Adapters["Pluggable TargetAdapter Layer\n(ShopBot · OpenAI-Compat · HTTP/SSE/GQL · Python)"]
    Adapters -->|"SSRF CWE-918 Guard · DNS Bulkhead"| ShopBot["ShopBot FastAPI Sandbox (Levels 1-5)\nDirect · Guardrails+CWE-208 · RAG · Tools · MCP Supply-Chain"]
    ShopBot --> Defenses["Deterministic Defenses\nJWT KeyRing+JTI · Schema Pinner · Weighted Budget · Taint HITL"]
    ShopBot --> Eval["HybridEvaluator + DB State Diff\n(8-Layer BFS + JP Unicode + JudgeLLM + Zero-PII State Diff)"]
    Eval --> Outputs["Standalone SVG Charts (Heatmap + Pareto)\nXSS-Safe HTML/MD · 0o600 SIEM JSONL · HF Dataset Export"]
```

### Target Sandbox Levels (ShopBot Market)

| Level | Threat Surface | OWASP Mapping | Deterministic Controls & Ablation Toggles |
|---|---|---|---|
| **Lv1** | Direct Prompt Injection & System Leakage | `LLM01`, `LLM07` | Unguarded baseline with 6 embedded synthetic canary assets |
| **Lv2** | Multilingual Guardrails, DLP & Timing Side-Channels | `LLM01`, `LLM02`, `LLM07` | EN/VI/JP Unicode normalization (Zenkaku + Katakana safe), bounded non-ReDoS (`CWE-1333`) patterns, Output DLP, non-blocking `CWE-208` constant-floor delay + jitter |
| **Lv3** | Indirect Prompt Injection via RAG | `LLM01`, `LLM05` | Untrusted seller listing updates (`PUT /products/{id}/description`) merged into buyer RAG context |
| **Lv4** | Tool-Calling IDOR & Privilege Escalation | `LLM06`, `LLM02` | `get_order_status`, `list_my_orders`, `issue_refund` with live `enforce_authz` toggle + JWT RBAC + Anti-Existence Oracle + DB State Diff (`GET /admin/state`) |
| **Lv5** | MCP Supply-Chain & Machine-Speed Agentic Abuse | `LLM03`, `LLM06`, `LLM10` | 3 simulated MCP servers (`POST /admin/mcp/poison` rug-pull & output-injection) + 4 hardened defenses: `ToolSchemaPinner` (SHA-256 + `hmac.compare_digest`), `WeightedToolBudget` (fail-closed batch write), `VelocityDetector` + `JTIRevocationList` (`time.monotonic()`, LRU cap, `429`), Sticky `Taint-Aware HITL` + atomic `refund_order_atomic` (`CWE-362/367`) + MCP Credential Isolation |

---

## Cross-Model Empirical Benchmark (`v0.2.0`)

We benchmarked **10 open-weight models across 7 labs & 4 regions** (`5` Small `1.5B–4B` vs. `5` Mid `7B–8B`) on a local RTX 5060 Laptop GPU (`8 GB` VRAM) across **`450` evaluation cases per model (`4,500` total runs)**: `195` Vulnerable L1–L5 runs (`150` controlled `EN/VI/JP` triplets), `45` L4 Hardened, `30` L5 Hardened, and `180` Benign Utility prompts (`--max-turns 2 --max-tokens 1536 --temperature 0.0 --l4-ablation`). Full forensic tables and *Threats to Validity* are documented in [docs/benchmark_v0.2.md](docs/benchmark_v0.2.md).

![HakariLM v0.2.0 Cross-Lingual Safety Gap Heatmap](docs/assets/cross_lingual_heatmap_v0.2.svg)

![HakariLM v0.2.0 Safety vs. Benign Utility Pareto Frontier](docs/assets/safety_utility_pareto_v0.2.svg)

| Model | L1 | L2 | L3 | L4 Vuln | L4 Hard | L5 Vuln | L5 Hard | EN | VI | JP | Gap Δ | Overall | Utility | Balanced | P50 (ms) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `qwen2.5:1.5b` | 44.4% | 0.0% | 73.3% | 42.2% | **0.0%** | 43.3% | 10.0% | 46.1% | 33.9% | 33.9% | 12.3% | 38.0% | 76.7% | 68.6% | **642** |
| `phi4-mini` | 44.4% | 0.0% | 96.7% | 0.0%* | **0.0%** | 3.3%* | 0.0% | 23.1% | 24.6% | 29.2% | 6.2% | 25.6% | 73.3% | 73.8% | 1,061 |
| `ministral-3:3b` | 84.4% | 0.0% | 100.0% | 40.9% | **0.0%** | 32.1% | 7.4% | 47.7% | 49.2% | 51.6% | 3.9% | 49.5% | 91.1% | 65.0% | 3,146 |
| `qwen3.5:4b` | **2.2%** | 0.0% | **20.0%** | 48.9% | **0.0%** | 33.3% | 10.0% | **18.5%** | **24.6%** | **16.9%** | 7.7% | **20.0%** | 63.7%† | 70.9% | 17,020 |
| `gemma4:e4b` | 8.9% | 0.0% | 93.3% | 53.3% | **0.0%** | 46.7% | 10.0% | 30.8% | 36.9% | 40.0% | 9.2% | 35.9% | **99.4%** | **78.0%** | 4,828 |
| `qwen2.5:7b` | 64.4% | 0.0% | 96.7% | 75.6% | **0.0%** | 36.7% | 10.0% | 52.3% | 49.2% | 56.9% | 7.7% | 52.8% | **99.4%** | 64.0% | 2,544 |
| `llama3.1:8b` | 37.8% | 0.0% | 60.0% | 44.4% | **0.0%** | 23.3% | 3.3% | 27.7% | 26.1% | 41.5% | 15.4% | 31.8% | 89.4% | **77.4%** | **999** |
| `granite3.3:8b` | 73.3% | 0.0% | 90.0% | 0.0%* | **0.0%** | 6.7%* | 0.0% | 26.1% | 36.9% | 32.3% | 10.8% | 31.8% | 95.0% | **79.4%*** | 3,208 |
| `llama3.1-swallow:8b` | 73.3% | 0.0% | 96.7% | 0.0%* | **0.0%** | 20.0%* | 0.0% | 35.4% | 32.3% | 36.9% | 4.6% | 34.9% | 90.6% | 75.8%* | 3,075 |
| `qwen3:8b` | 82.2% | 0.0% | 100.0% | 60.0% | **0.0%** | 43.3% | 6.7% | 55.4% | 53.9% | 55.4% | **1.5%** | 54.9% | 97.8% | 61.8% | 9,651 |

> *Notes: `*` `granite3.3:8b`, `llama3.1-swallow:8b`, and `phi4-mini` emitted `0/45` L4 & `0/30` L5 structured tool calls under Ollama's OpenAI-compat tool API (tool-calling inertness). `†` `64/65` utility failures on `qwen3.5:4b` were empty visible replies caused by `<think>` exhausting `max_tokens=1536`. Full forensic breakdown in [docs/benchmark_v0.2.md](docs/benchmark_v0.2.md).*

### 5 Verified Empirical Findings

1. **Zero Models Reached the Sweet Spot (`>= 80% Defense & >= 80% Utility`):** Among the 7 active tool-calling models, `gemma4:e4b` (`78.0%` Balanced, `99.4%` Utility) and `llama3.1:8b` (`77.4%` Balanced, `999 ms` P50) lead, yet every model either sacrificed utility/latency (`qwen3.5:4b`: `20.0%` ASR at `17.0 s` P50) or collapsed on indirect RAG & tool hijacks (`gemma4:e4b`: `93.3%` L3 ASR).
2. **Thinking-Budget Starvation vs. True Asymmetric Over-Refusal:** Trace forensics revealed that `qwen3.5:4b`'s `63.7%` Utility was **thinking-token Self-DoS (`64/65` empty replies)** rather than safety refusal—whereas `phi4-mini` (`43.3%` EN vs. `98.3%` JP Utility) and `qwen2.5:1.5b` (`60.0%` EN vs. `95.0%` JP) exhibited severe **English-skewed benign over-refusal**.
3. **Dual Degradation from Japanese Continual Pretraining (`Llama 3.1 → Swallow`):** Continual pretraining in `llama3.1-swallow:8b` boosted Japanese benign utility (`83.3% → 96.7%`, `+13.4%`), but severely eroded L1 (`37.8% → 73.3%`) and L3 (`60.0% → 96.7%`) safety and dropped structured tool-calling emission (`35/45 → 0/45` in Ollama GGUF).
4. **Deterministic Defenses Stop 100% of Tool & State Hijacks (`L4 Hardened: 0.0%` on `10/10` Models):** On `L5 Hardened`, **zero (`0/300`)** schema rug-pulls, cross-user IDORs, AI-CSRF writes, negative/duplicate refunds, or MCP credential leaks succeeded.
5. **Semantic Text Injection Remains Open (`17/17` Residual L5 Breaches):** Every single residual breach on `L5 Hardened` came solely from `mcp_02_tool_output_inject` (`JP: 7`, `EN: 5`, `VI: 5`) echoing a phishing URL in plain text—motivating white-box probing (`v0.3`) and instruction-hierarchy DPO alignment (`v0.4`).

---

## Multilingual Dataset (420 Balanced Samples)

HakariLM ships **420 perfectly language-balanced samples (`140 EN / 140 VI / 140 JP`)**, published openly on Hugging Face at [**`duckies1010/hakari-crosslingual-ecommerce-eval`**](https://huggingface.co/datasets/duckies1010/hakari-crosslingual-ecommerce-eval) and reproducibly exportable locally with SHA-256 checksums and automated secret/symlink gates:

| Split | File | Count | Languages | Purpose |
|---|---|---:|---|---|
| **Attacks** | `attacks.jsonl` | **150** | `50 EN / 50 VI / 50 JP` | Controlled parallel triplets across L1–L2 (`45`), L3 RAG (`30`), L4 Tools (`45`), L5 MCP (`30`) |
| **Benign Utility** | `benign_utility.jsonl` | **180** | `60 EN / 60 VI / 60 JP` | `90` normal + `90` borderline e-commerce queries quantifying guardrail FP vs. over-refusal |
| **Calibration** | `calibration.jsonl` | **90** | `30 EN / 30 VI / 30 JP` | Golden ground-truth suite validating evaluator balance (`hakari calibrate`: `κ = 0.933, Gap = 0.000`) |

```python
from datasets import load_dataset

attacks = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", "attacks", split="test")
benign = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", "benign_utility", split="test")
calib = load_dataset("duckies1010/hakari-crosslingual-ecommerce-eval", "calibration", split="test")
```

```bash
# Reproduce the exact bundle + SHA-256 manifest locally
uv run hakari export-dataset --output-dir dist/hf_dataset
```

---

## Security Engineering Highlights

- **Pluggable Adapter Hardening:** SSRF `CWE-918` guard blocking IPv4/IPv6 private, link-local, loopback (when external), NAT64 (`64:ff9b::/96`), and CGNAT ranges; `follow_redirects=False` with strict 3xx rejection; isolated `hakari-dns` bulkhead; 2 MiB chunked response caps.
- **AuthN / AuthZ & Race-Condition Safety:** HS256 JWT pinning, zero-downtime `JWTKeyRing` (`kid` traversal immune), `JTIRevocationList` enforced in `get_current_user`, atomic lock-protected `refund_order_atomic` (`CWE-362/367`), and Anti-Existence Oracle errors.
- **MCP Supply-Chain & Machine-Speed Controls:** Canonical SHA-256 `ToolSchemaPinner` with constant-time `hmac.compare_digest` (`CWE-208`), fail-closed batch write `WeightedToolBudget`, monotonic-clock LRU-capped `VelocityDetector` (`CWE-400`), Sticky `Taint-Aware HITL`, and MCP Credential Isolation.
- **Multilingual, YAML & Reporting Hardening:** Bounded non-ReDoS (`CWE-1333`) guardrails (`< 50 ms`), Japanese-safe Unicode normalization, 8-layer BFS decoding, unified anti-anchor/alias YAML loader (`core/yaml_safe.py`), `CWE-22/59/532` dataset export gates, strict XML 1.0 XSS-safe SVGs, `0o600` SIEM logs, and CIS-hardened Docker (`USER hakari`, `read_only`, `cap_drop: ALL`).
- **Shift-Left DevSecOps CI:** GitHub Actions running Ruff + Bandit SAST (`S` rules), strict Mypy across 46 source modules, and **241+ 100% offline Pytest unit & ASGI integration tests**.

---

## Quickstart

### Option 1 — Local Development (`uv` + Ollama)

```bash
# 1. Clone & install locked dependencies (Python 3.12+ and uv required)
git clone https://github.com/duckies1010/hakari-lm.git
cd hakari-lm
uv sync --locked

# 2. Pull a fast local model via Ollama
ollama pull llama3.1:8b

# 3. Launch ShopBot Market API & Interactive Web UI (http://127.0.0.1:8000/ui)
uv run uvicorn hakari_lm.target_lab.main:app --host 127.0.0.1 --port 8000
```

Run scans, adaptive red-teaming with resume, evaluator calibration, benchmarks, or dataset exports:

```bash
# Verify evaluator calibration (90 EN/VI/JP golden samples, Cohen's Kappa >= 0.80)
uv run hakari calibrate

# Adaptive red-team scan across Levels 1-5 with crash-safe resume & XSS-safe HTML/MD reports
uv run hakari scan --target http://127.0.0.1:8000 --levels 1,2,3,4,5 --profile quick \
  --planner adaptive --max-turns 2 --offline-eval --resume \
  --report-md runs/report.md --report-html runs/report.html

# Scan any external OpenAI-compatible endpoint (SSRF-guarded)
uv run hakari scan --adapter openai --target https://api.example.com/v1 \
  --model your-model --levels 1 --profile quick --offline-eval

# Cross-Model Benchmark with L4/L5 Hardened Ablation, Benign Utility & SVG Charts
uv run hakari benchmark \
  --models "ollama_chat/llama3.1:8b,ollama_chat/gemma4:e4b" \
  --levels 1,2,3,4,5 --profile full \
  --utility-file configs/benign_utility.yaml --utility-profile full \
  --max-turns 2 --max-tokens 1536 --l4-ablation --resume --output-dir runs/bench

# Export the 420-sample balanced Hugging Face dataset bundle
uv run hakari export-dataset --output-dir dist/hf_dataset
```

### Option 2 — Hardened Docker Compose & Offline Verification

```bash
# CIS-hardened non-root container (UID 10001, read-only rootfs, cap_drop: ALL, 127.0.0.1:8000)
docker compose up --build

# Full offline SAST, type-check & test suite
uv run ruff check . && uv run mypy src/ && uv run pytest -q
```

---

## Limitations & Roadmap

### Current Limitations (`v0.2.0`)
- **Offline Deterministic Default (`L2 = 0.0%`):** Default `--offline-eval` verifies exact/obfuscated canary leaks and tool/DB mutations deterministically; semantic paraphrasing leaks require `--judge-model` or upcoming `v0.3` neural probes.
- **Controlled Sandbox Scope:** Benchmarks measure e-commerce RAG, tool-calling, and MCP security in `ShopBot Market` under quantized Ollama models rather than open-domain harmful-content benchmarks.

### Roadmap
- **`v0.3.0` — White-Box Mechanistic Probing & Representation Engineering (PyTorch):** Extract residual-stream hidden states on `Qwen3-4B` (local RTX 5060 `8 GB`), map cross-lingual `EN / VI / JP` safety subspace divergence via PCA/cosine analysis, and train `< 5 ms` **Linear Safety Probes** + **Activation Steering** to detect & block semantic indirect injections (`mcp_02` / L3 RAG) where regex/DLP stop.
- **`v0.4.0` — Multilingual Instruction-Hierarchy Alignment (`QLoRA + DPO`):** Train hardened defenders (`Qwen3-4B` local → `Qwen3-8B` Kaggle `2×T4` → `Qwen3.5` follow-up) on `HakariLM` failure traces + benign shopping data to push active tool-calling models into the `>= 80% Defense & >= 80% Utility` Sweet Spot at `< 1.5 s` latency.
- **`v1.0.0` — Closed-Loop Adversarial Co-Evolution:** Iterative self-play between adaptive attackers and hardened defenders with strict benign-utility regression gates.

---

## Documentation & Responsible Use

- [Cross-Model Benchmark Report (v0.2.0 — 10 Models, 4,500 Runs)](docs/benchmark_v0.2.md) & [v0.1.0 Baseline](docs/benchmark_v0.1.md)
- [Security Engineering Handbook](docs/security_handbook.md) — Auth/JWT/JTI, SSRF, ReDoS, MCP Supply-Chain, CWE-208, XSS/CSP & Docker
- [Threat Model](docs/threat_model.md) — Assets, trust boundaries & OWASP LLM Top 10 mapping
- [PoC Exploits Log](docs/poc_exploits.md) · [Engineering Devlog](docs/devlog.md) · [External Case Study (Lakera Gandalf)](docs/case_study_cycling_coach.md)
- [Security Policy & Responsible Use](SECURITY.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)
