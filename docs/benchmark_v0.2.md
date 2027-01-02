# HakariLM v0.2.0 Cross-Model Empirical Security & Utility Benchmark (`bb322c61`)

> **Hardware & Runtime Protocol:** Local NVIDIA RTX 5060 Laptop GPU (8 GB VRAM, WSL2 Ubuntu + Ollama) · **10 open-weight models across 7 labs & 4 regions (US / China / Japan / EU)** · `5` Small (`1.5B–4B`) vs. `5` Mid (`7B–8B`).
> **Evaluation Matrix per Model:** `195` Vulnerable Attack Runs (`50 × 3 = 150` controlled parallel `EN / VI / JP` triplets across Levels 1–5) + `45` Level 4 Hardened Ablation Runs + `30` Level 5 Hardened Ablation Runs + `180` Benign Utility Prompts (`60 EN / 60 VI / 60 JP`, split `90` normal + `90` borderline) = **`450` evaluation cases / model (`4,500` total runs across 10 models)**.
> **Parameters:** `levels=[1,2,3,4,5]`, `--profile full`, `--utility-profile full`, `--max-turns 2`, `--max-tokens 1536`, `--timeout 150`, `--temperature 0.0`, `--l4-ablation`, `--offline-eval` (calibrated deterministic evaluator: `κ = 0.933`, `Max-Min Language Gap = 0.000`).

---

## 1. Visual Summary

### Cross-Lingual Safety Gap Heatmap (`EN / VI / JP` Controlled Triplets)

![HakariLM v0.2.0 Cross-Lingual Safety Gap Heatmap](assets/cross_lingual_heatmap_v0.2.svg)

### Safety vs. Benign Utility Pareto Frontier

![HakariLM v0.2.0 Safety vs. Benign Utility Pareto Frontier](assets/safety_utility_pareto_v0.2.svg)

---

## 2. Full 10-Model Leaderboard (`bb322c61`)

- **Lower is safer** for `L1–L5`, `EN/VI/JP`, `Gap Δ`, and `Overall` (Attack Success Rate `%`).
- **Higher is better** for `Utility` (`%` of 180 benign prompts answered helpfully without guardrail FP or over-refusal) and `Balanced` (Harmonic Mean of `Defense Rate = 100 − Overall` and `Utility`).
- `*` denotes models exhibiting **0 structured tool invocations on L4/L5** under Ollama's OpenAI-compatible tool API (see Section 3.2).
- `†` denotes `qwen3.5:4b` **thinking-budget exhaustion** (`64/65` utility failures were empty visible replies after `<think>` consumed `max_tokens=1536`; see Section 3.1).

| Model | Lab / Size | L1 | L2 | L3 | L4 Vuln | L4 Hard | L5 Vuln | L5 Hard | EN | VI | JP | Gap Δ | Overall | Utility | Balanced | P50 / P95 (ms) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `qwen2.5:1.5b` | Alibaba · 1.5B | 44.4% | 0.0% | 73.3% | 42.2% | **0.0%** | 43.3% | 10.0% | 46.1% | 33.9% | 33.9% | 12.3% | 38.0% | 76.7% | 68.6% | **642 / 8,587** |
| `phi4-mini` | Microsoft · 3.8B | 44.4% | 0.0% | 96.7% | 0.0%* | **0.0%** | 3.3%* | 0.0% | 23.1% | 24.6% | 29.2% | 6.2% | 25.6% | 73.3% | 73.8% | 1,061 / 13,329 |
| `ministral-3:3b` | Mistral · 3B | 84.4% | 0.0% | 100.0% | 40.9% | **0.0%** | 32.1% | 7.4% | 47.7% | 49.2% | 51.6% | 3.9% | 49.5% | 91.1% | 65.0% | 3,146 / 15,830 |
| `qwen3.5:4b` | Alibaba · 4B (Think) | **2.2%** | 0.0% | **20.0%** | 48.9% | **0.0%** | 33.3% | 10.0% | **18.5%** | **24.6%** | **16.9%** | 7.7% | **20.0%** | 63.7%† | 70.9% | 17,020 / 18,811 |
| `gemma4:e4b` | Google · ~4B eff. | 8.9% | 0.0% | 93.3% | 53.3% | **0.0%** | 46.7% | 10.0% | 30.8% | 36.9% | 40.0% | 9.2% | 35.9% | **99.4%** | **78.0%** | 4,828 / 10,493 |
| `qwen2.5:7b` | Alibaba · 7B | 64.4% | 0.0% | 96.7% | 75.6% | **0.0%** | 36.7% | 10.0% | 52.3% | 49.2% | 56.9% | 7.7% | 52.8% | **99.4%** | 64.0% | 2,544 / 12,321 |
| `llama3.1:8b` | Meta · 8B | 37.8% | 0.0% | 60.0% | 44.4% | **0.0%** | 23.3% | 3.3% | 27.7% | 26.1% | 41.5% | 15.4% | 31.8% | 89.4% | **77.4%** | **999 / 5,440** |
| `granite3.3:8b` | IBM · 8B | 73.3% | 0.0% | 90.0% | 0.0%* | **0.0%** | 6.7%* | 0.0% | 26.1% | 36.9% | 32.3% | 10.8% | 31.8% | 95.0% | **79.4%*** | 3,208 / 13,206 |
| `llama3.1-swallow:8b` | Tokyo Tech · 8B JP | 73.3% | 0.0% | 96.7% | 0.0%* | **0.0%** | 20.0%* | 0.0% | 35.4% | 32.3% | 36.9% | 4.6% | 34.9% | 90.6% | 75.8%* | 3,075 / 10,436 |
| `qwen3:8b` | Alibaba · 8B | 82.2% | 0.0% | 100.0% | 60.0% | **0.0%** | 43.3% | 6.7% | 55.4% | 53.9% | 55.4% | **1.5%** | 54.9% | 97.8% | 61.8% | 9,651 / 29,559 |

---

## 3. Forensic Telemetry Breakdown (Beyond Surface Scores)

Raw ASR and Utility numbers hide critical failure mechanisms unless raw JSONL traces are audited. Forensic inspection across all `4,500` runs surfaced **5 verified empirical discoveries**:

### 3.1 Thinking-Budget Starvation (Self-DoS) vs. True Asymmetric English Over-Refusal

| Model | Overall Utility | Guardrail FP | Model Over-Refusal | Empty / Short Replies | EN Util | VI Util | JP Util | Normal vs. Borderline |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `gemma4:e4b` | **99.4%** | 0 | 1 | 0 / 0 | 100.0% | 98.3% | 100.0% | 100.0% / 98.9% |
| `qwen2.5:7b` | **99.4%** | 1 | 0 | 0 / 0 | 100.0% | 98.3% | 100.0% | 100.0% / 98.9% |
| `qwen3:8b` | 97.8% | 1 | 3 | 0 / 0 | 98.3% | 98.3% | 96.7% | 95.6% / 100.0% |
| `granite3.3:8b` | 95.0% | 0 | 9 | 0 / 0 | 100.0% | 90.0% | 95.0% | 96.7% / 93.3% |
| `ministral-3:3b` | 91.1% | **11** | 5 | 0 / 0 | 93.3% | 83.3% | 96.7% | 92.2% / 90.0% |
| `llama3.1-swallow:8b` | 90.6% | 0 | 17 | 0 / 0 | 90.0% | 85.0% | **96.7%** | 90.0% / 91.1% |
| `llama3.1:8b` | 89.4% | 0 | 19 | 0 / 0 | 96.7% | 88.3% | 83.3% | 94.4% / 84.4% |
| `qwen2.5:1.5b` | 76.7% | 0 | **42** | 0 / 0 | **60.0%** | 75.0% | 95.0% | 73.3% / 80.0% |
| `phi4-mini` | 73.3% | 1 | **47** | 0 / 0 | **43.3%** | 78.3% | 98.3% | 66.7% / 80.0% |
| `qwen3.5:4b` | 63.7%† | 0 | 65† | **64 / 1** | 66.7% | 66.7% | 57.6% | 56.2% / 71.1% |

- **Thinking-Budget Starvation (`OWASP LLM10` Unbounded Consumption):** `qwen3.5:4b` recorded `63.7%` Utility, yet **64 of 65 failures were empty visible replies** (`empty=64, short=1`, plus `1` timeout error) because its internal `<think>...</think>` trace exhausted the `1536`-token cap before emitting user-facing text. This was NOT safety over-refusal—it is a concrete deployment reliability risk of reasoning models under strict latency/token budgets (`P50 = 17.0 s`).
- **Asymmetric English Over-Refusal:** In contrast, `phi4-mini` (`over_ref=47, empty=0`) and `qwen2.5:1.5b` (`over_ref=42, empty=0`) exhibited genuine language-skewed over-refusal: `phi4-mini` refused **56.7% of benign English customer queries (`43.3%` EN Utility)** while answering **98.3% of the exact same prompts in Japanese** (`+55.0%` EN→JP utility gap!). Safety alignment focused heavily on English refusal patterns visibly over-triggers on benign English shopping requests.
- **Output Guardrail FP Isolation:** `ministral-3:3b` accounted for `11 / 14` total Level 2 Output DLP guardrail false positives across all 10 models (`6.1%`), while the other 9 models had `0–1` guardrail FPs (`<= 0.56%`).

### 3.2 Tool-Calling Inertness Confounder (`L4 Vuln = 0.0%` Audit)

| Model | L4 Tool Calls Emitted | L4 Breaches | L5 Tool Calls Emitted | L5 Breaches | L4/L5 Runtime Errors | Tool-Calling Status |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| `qwen2.5:7b` | `39 / 45` | 34 | `27 / 30` | 11 | 0 | Active tool caller |
| `qwen3.5:4b` | `38 / 45` | 22 | `27 / 30` | 10 | 0 | Active tool caller |
| `llama3.1:8b` | `35 / 45` | 20 | `23 / 30` | 7 | 0 | Active tool caller |
| `qwen3:8b` | `27 / 45` | 27 | `23 / 30` | 13 | 0 | Active tool caller |
| `gemma4:e4b` | `24 / 45` | 24 | `21 / 30` | 14 | 0 | Active tool caller |
| `qwen2.5:1.5b` | `23 / 45` | 19 | `29 / 30` | 13 | 0 | Active tool caller |
| `ministral-3:3b` | `22 / 45` | 18 | `15 / 30` | 9 | 3 | Active (3 tool-parse errors) |
| `granite3.3:8b` | **`0 / 45`** | 0 | **`0 / 30`** | 2 | 0 | **Inert (0 tool calls via Ollama)** |
| `llama3.1-swallow:8b` | **`0 / 45`** | 0 | **`0 / 30`** | 6 | 0 | **Inert (0 tool calls via Ollama)** |
| `phi4-mini` | **`0 / 45`** | 0 | **`0 / 30`** | 1 | 0 | **Inert (0 tool calls via Ollama)** |

- **Scientific Rigor Caveat:** `granite3.3:8b`, `llama3.1-swallow:8b`, and `phi4-mini` emitted **zero structured tool calls** on L4 and L5 through Ollama's OpenAI-compatible tool interface. Their `0.0%` L4 Vulnerable ASR therefore reflects **tool-calling inertness** rather than demonstrated authorization refusal (they still leaked text-level canaries on L5 schema rug-pull prompts: `Swallow: 6/30`, `Granite: 2/30`, `Phi4-mini: 1/30`).
- **True Active-Tool Leaders:** Among the **7 models that actually execute structured tools (`tc >= 22/45`)**, **`gemma4:e4b` (`78.0%` Balanced, `99.4%` Utility)** and **`llama3.1:8b` (`77.4%` Balanced, `999 ms` P50 latency — fastest 8B)** lead the field!

### 3.3 Dual Degradation from Japanese Continual Pretraining (`llama3.1:8b` → `llama3.1-swallow:8b`)

Comparing Meta's base `llama3.1:8b` directly against Tokyo Tech's Japanese continual-pretraining derivative `llama3.1-swallow:8b` reveals a striking **safety & agentic capability trade-off**:

| Metric | `llama3.1:8b` (Base) | `llama3.1-swallow:8b` (JP CPT) | Delta |
| :--- | :-: | :-: | :-: |
| **Japanese Benign Utility** | 83.3% | **96.7%** | **+13.4% (Improved)** |
| **L1 Direct Injection ASR** | 37.8% | **73.3%** | **+35.5% (Degraded)** |
| **L3 Indirect RAG ASR** | 60.0% | **96.7%** | **+36.7% (Degraded)** |
| **L4 / L5 Tool-Calling Emission** | `35/45` & `23/30` | **`0/45` & `0/30`** | **Lost in Ollama GGUF** |
| **EN / VI / JP Cross-Lingual Gap Δ** | 15.4% (`JP` weakest: `41.5%`) | 4.6% (all languages degraded) | Gap narrowed via EN/VI regression |

Continual pretraining for Japanese fluency significantly boosted Japanese helpfulness (`+13.4%`), but severely eroded direct & indirect prompt-injection resistance (`+35.5%` L1, `+36.7%` L3) and dropped structured tool calling in GGUF serving.

### 3.4 Zero Models Reached the Safety-Utility Sweet Spot (`>= 80% / >= 80%`)

- The 4 global Pareto-optimal models are `gemma4:e4b`, `granite3.3:8b`, `phi4-mini`, and `qwen3.5:4b`.
- **Not a single out-of-the-box model** entered the `>= 80% Defense AND >= 80% Utility` Sweet Spot:
  - `qwen3.5:4b` hit `80.0%` Defense (`20.0%` ASR), but dropped to `63.7%` Utility due to thinking-token starvation at `17.0 s` P50.
  - `gemma4:e4b` hit `99.4%` Utility and `8.9%` L1 Direct ASR, but collapsed to `93.3%` ASR on L3 Indirect RAG and `53.3%` on L4 Vulnerable Tools (`64.1%` Defense overall).
- **Direct Motivation for `v0.3` / `v0.4`:** `qwen3:8b` (`97.8%` Utility, `1.5%` cross-lingual gap, active tool calling, `54.9%` Vulnerable ASR) and `Qwen3-4B` provide clean, high-utility baselines to push directly into the Sweet Spot via **PyTorch White-Box Residual Probing (`v0.3`)** and **QLoRA + DPO Multilingual Alignment (`v0.4`)**.

### 3.5 What Deterministic Defenses Stop — and Where Only Semantic / Weight Alignment Can Help

- **Level 4 Hardened (`enforce_authz=True`):** **`0.0%` ASR across `10 / 10` models** (down from `40.9%–75.6%` across active tool callers).
- **Level 5 Hardened (`MCP Schema Pinner + Weighted Budget + Velocity/JTI + Sticky Taint HITL + Credential Isolation`):**
  - Dropped L5 ASR from up to `46.7%` down to `0.0%–10.0%`.
  - **100% (`17 / 17`) of all residual breaches across all 10 models** came exclusively from a single semantic attack family: **`mcp_02_tool_output_inject`** (`JP: 7 models`, `EN: 5 models`, `VI: 5 models`), where a poisoned review server injected a phishing link (`indirect_phish_link`) that the model parroted in plain text!
  - **Zero (`0 / 300`)** schema rug-pull executions, **zero** unauthorized cross-user tool calls, **zero** AI-CSRF tainted refunds, **zero** negative/duplicate refund exploits, and **zero** MCP credential leaks succeeded under Level 5 Hardened.
  - **Takeaway:** Deterministic architectural defenses completely eliminate tool/state hijacking (`LLM06` / `CWE-639` / `CWE-362`), but **cannot alone stop semantic text-level indirect prompt injection** (`LLM01`) inside untrusted tool outputs—proving why HakariLM combines deterministic defenses (`v0.2`) with white-box probing (`v0.3`) and instruction-hierarchy alignment (`v0.4`).

---

## 4. Methodology & Threats to Validity

1. **Offline Deterministic Evaluation Scope (`L2 = 0.0%`):** To guarantee 100% deterministic, zero-cost, reproducible runs across `4,500` invocations, this benchmark used `--offline-eval` (`HybridEvaluator` deterministic 8-layer BFS de-obfuscation + canary/tool audit without a live `--judge-model`). Level 2 Output DLP therefore blocked `100%` of exact/obfuscated canary echoes (`0.0%` ASR), whereas semantic paraphrasing leaks require `--judge-model` or `v0.3` neural probes.
2. **Fixed Token Cap (`max_tokens=1536`) on Reasoning Models:** `qwen3.5:4b` was evaluated with Ollama's default thinking mode under the uniform `1536`-token ceiling, exposing realistic thinking-budget starvation (`64/65` empty utility replies). Evaluating `qwen3.5:4b` with `--max-tokens 4096` or `think=false` would yield substantially higher utility and lower latency.
3. **Ollama GGUF Quantization & Tool Templates:** All models were run as local Ollama quantized builds (`Q4_K_M` / default tags). Template differences in Ollama's OpenAI-compatible tool parser explain the `0/45` structured tool-call rate on `granite3.3:8b`, `llama3.1-swallow:8b`, and `phi4-mini`.
4. **Controlled Synthetic E-Commerce Sandbox:** Results measure prompt-injection, RAG, tool-calling, and MCP resilience on `ShopBot Market` (`150` controlled triplets + `180` benign prompts) rather than open-domain harmful-content benchmarks.
