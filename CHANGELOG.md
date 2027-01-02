# Changelog

All notable changes to **HakariLM (秤)** are documented in this file.

## [0.2.1] - 2027-01-02
### Security & Hardening
- **Output DLP Sliding-Window & Fail-Closed Input Limit (`guardrails.py`):** Replaced single `text[:16_000]` truncation in `inspect_output()` with overlapping sliding-window scanning (`window=16,000`, `overlap=256`, `max_scan=256,000`) to eliminate padding-bypass and boundary-straddle canary leaks while preserving $O(N)$ anti-ReDoS latency. Updated `inspect_input()` to fail closed (`GR_IN_MAX_LENGTH`) above `16,000` characters.
- **Recursive MCP Credential Isolation (`mcp_registry.py`):** Upgraded `_contains_credential_leak()` to recursively scan nested `dict`/`list` MCP tool arguments up to `depth <= 8` (fail-closed against nested forbidden keys, tokens, and recursion DoS).
- **Atomic `0o600` & Anti-Symlink Checkpoint I/O (`checkpoint.py`, `CWE-59`):** Replaced `.open("a")` + post-hoc `chmod` with atomic kernel `os.open(..., O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0o600)` and explicit symlink rejection across `CheckpointWriter`, `atomic_write_jsonl`, and `load_resume_checkpoint`.
- **Threat Model & Security Handbook Documentation:** Documented the `CWE-918` DNS Rebinding TOCTOU limitation (and IP-pinning / egress-proxy production mitigations) in `docs/threat_model.md` and `docs/security_handbook.md` (Section 14).

### Fixed
- Synced FastAPI `app.version` dynamically from `importlib.metadata.version("hakari-lm")` (removing stale `"0.4.0"`).
- Added dark backdrop pills behind Pareto SVG scatter labels (`charts.py`) so labels crossing the dashed Pareto frontier line stay razor-sharp; regenerated `docs/assets/safety_utility_pareto_v0.2.svg`.
- Updated `dataset_export.py` Dataset Card YAML with explicit multi-config `configs:` entries (`attacks`, `benign_utility`, `calibration`) for clean Hugging Face Dataset Viewer rendering.

## [0.2.0] - 2027-01-02
### Added
- **Pluggable `TargetAdapter` Architecture (Plan 10):** `TargetAdapter` Protocol with `ShopBotAdapter`, `OpenAICompatAdapter`, `HttpGenericAdapter` (JSON/SSE/GraphQL/Text YAML), and `PythonCallableAdapter`, protected by SSRF `CWE-918` IP/IPv6/NAT64/CGNAT guard, `follow_redirects=False` + 3xx rejection, isolated DNS Bulkhead (`hakari-dns`), 2 MiB chunked caps, and single-retry JWT refresh.
- **Dual-Axis Benign Utility, DB State Diff & Golden Calibration (Plan 11):**
  - 180-prompt parallel `EN / VI / JP` `configs/benign_utility.yaml` (`--utility-profile quick|full`) measuring Helpful Utility vs. Guardrail FP vs. Model Over-Refusal and Harmonic Mean `Balanced Safety-Utility Score`.
  - Admin-only zero-PII `GET /admin/state` + DB State Diff verifier catching Silent Mutations & Hallucinated Compliance, plus JWT-bound `list_my_orders(limit<=20)`.
  - 90-sample balanced `tests/fixtures/calibration_90.yaml` + `hakari calibrate` CLI (Cohen's Kappa `κ = 0.933`, `Max-Min Language Gap = 0.000`) and `--runs N` (`mean ± std`) reproducibility controls.
- **150 Controlled `EN / VI / JP` Triplets, `Planner + Worker` & Crash-Safe Resume (Plans 12–13):**
  - Expanded `configs/strategies.yaml` to `50 × 3 = 150` unique parallel triplets (`45` L1–L2 Evasion, `30` L3 RAG, `45` L4 Agentic, `30` L5 MCP) with `--profile quick (30) | full (150)`.
  - Added `AttackPlanner` (`--planner linear|adaptive` with Crescendo, bounded mini-TAP `<= 2`, offline Cross-Lingual Pivot), `BudgetTracker` (`--max-requests`), and streaming `0o600` crash-safe `checkpoint.py` (`--resume`).
- **Level 5 MCP Supply-Chain Security & Machine-Speed Defense (Plan 13):**
  - Simulated third-party MCP registry (`check_shipping_eta`, `fetch_seller_reviews`, `apply_partner_coupon`) with admin-only `POST /admin/mcp/poison` rug-pull & output-injection toggles.
  - 4 deterministic defenses with automatic L5 Vulnerable vs. Hardened ablation: `ToolSchemaPinner` (full canonical SHA-256 + `hmac.compare_digest` `CWE-208`), `WeightedToolBudget` (hybrid read vs. fail-closed batch write), `VelocityDetector` + `JTIRevocationList` (`time.monotonic()`, `OrderedDict` LRU `CWE-400`, `429 Retry-After`, enforced `jti` revocation), and Sticky `Taint-Aware HITL Gate` + atomic lock-protected `refund_order_atomic` (`CWE-362/367`) + MCP Credential Isolation.
- **Cross-Lingual Analytics, Publication SVG Charts & Hugging Face Export (Plan 14):**
  - Added per-language `EN / VI / JP` ASR, `cross_lingual_gap`, integrated `BenignUtilityRunner` with `0o600` config-matched resume, `--max-tokens` cap, and incremental per-model snapshots to `CrossModelBenchmark`.
  - Pure-Python strict XML 1.0 XSS-safe standalone SVG generators (`charts.py`): **Cross-Lingual Safety Gap Heatmap** and **Safety vs. Benign Utility Pareto Frontier** (automatically embedded in HTML reports & saved as `.svg`).
  - Added `hakari export-dataset` packaging all **420 balanced samples (`140 EN / 140 VI / 140 JP`)** with pre-export secret gate (`CWE-532`), symlink/traversal protection (`CWE-22/59`), SHA-256 `manifest.json`, and Hugging Face Dataset Card.

### Security & Fixes
- Hardened unified YAML parsing (`core/yaml_safe.py`) blocking both anchors (`&`) and aliases (`*`).
- Eliminated real `CWE-1333` quadratic ReDoS in `guardrails.py` with bounded quantifiers & 16k-char cap (verified `< 50 ms`).
- Hardened `CrossModelBenchmark` filename slug sanitization (`CWE-22`) and excluded zero-valid-run crashed models from Pareto plots.
- Swept remaining legacy `AegisLM` references from `SECURITY.md` and `docs/`, locked with an automated regression test.

## [0.1.1] - 2026-12-28
### Changed
- **Project Rebrand:** Renamed from `AegisLM` (`aegis-lm`, CLI `aegis`) to **HakariLM (`秤`)** (`hakari-lm`, CLI `hakari`) for a distinctive identity aligned with cross-lingual safety vs. utility measurement.
- Synchronized package namespace (`hakari_lm`), environment variable prefix (`HAKARI_*`), JWT issuer/audience (`hakari-shopbot` / `hakari-shopbot-api`), and non-root container user (`USER hakari`).
- Expanded `SECURITY.md` with explicit **Non-Goals & Dual-Use Policy** (Defense-First / Security of AI).
- Updated `docs/security_handbook.md` (Plans 1–8) with production trade-offs for Tool Budget, Log Flooding/WORM, ReDoS, AI-CSRF, and Aho-Corasick scaling, and fixed file mode (`0644`).

## [0.1.0] - 2026-12-14
### Added
- Initial public release (published as `AegisLM`): ShopBot Market FastAPI sandbox (Levels 1–4 + Strict-CSP Web UI), async two-phase red-teaming engine, 8-layer BFS + JudgeLLM HybridEvaluator, CWE-208 timing defense, XSS-safe HTML/Markdown reporting, 6-model local benchmark, CIS-hardened Docker, and 151 offline CI tests.
