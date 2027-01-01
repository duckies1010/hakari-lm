# Changelog

All notable changes to **HakariLM (秤)** are documented in this file.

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
