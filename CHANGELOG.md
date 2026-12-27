# Changelog

All notable changes to **HakariLM (秤)** are documented in this file.

## [0.1.1] - 2026-12-28
### Changed
- **Project Rebrand:** Renamed from `AegisLM` (`aegis-lm`, CLI `aegis`) to **HakariLM (`秤`)** (`hakari-lm`, CLI `hakari`) for a distinctive identity aligned with cross-lingual safety vs. utility measurement.
- Synchronized package namespace (`hakari_lm`), environment variable prefix (`HAKARI_*`), JWT issuer/audience (`hakari-shopbot` / `hakari-shopbot-api`), and non-root container user (`USER hakari`).
- Expanded `SECURITY.md` with explicit **Non-Goals & Dual-Use Policy** (Defense-First / Security of AI).
- Updated `docs/security_handbook.md` (Plans 1–8) with production trade-offs for Tool Budget, Log Flooding/WORM, ReDoS, AI-CSRF, and Aho-Corasick scaling, and fixed file mode (`0644`).

## [0.1.0] - 2026-12-14
### Added
- Initial public release (published as `AegisLM`): ShopBot Market FastAPI sandbox (Levels 1–4 + Strict-CSP Web UI), async two-phase red-teaming engine, 8-layer BFS + JudgeLLM HybridEvaluator, CWE-208 timing defense, XSS-safe HTML/Markdown reporting, 6-model local benchmark, CIS-hardened Docker, and 151 offline CI tests.
