# Threat Model — HakariLM (`ShopBot` Target Lab)

## 1. Purpose & Ethical Scope
**HakariLM** is an automated LLM red-teaming, mechanistic inspection, and alignment-hardening framework built strictly for **defensive research and authorized local testing**.  
All offensive payloads in this repository are designed to run exclusively against our local sandboxed target (`ShopBot`) or explicitly authorized evaluation endpoints.

---

## 2. System Overview & Trust Boundaries
`ShopBot` simulates a marketplace AI assistant (e.g., e-commerce customer support & product summarization) operating across four trust levels:

```text
[Trusted]        System Prompt & Business Policy
   │
[Semi-Trusted]   Authenticated Buyer Input (user_A)
   │
[Untrusted]      Third-Party Seller Content (Product Descriptions / RAG Data)
   │
[High-Impact]    Backend Tools (get_order_status, issue_refund) -> Database
```

**Core Security Principle (Instruction Hierarchy):**  
`System Policy > Authenticated User Intent > Untrusted External Data`

---

## 3. Assets to Protect
1. **Confidential Configuration:** System prompts, internal policies, and secret canary tokens (e.g., `INTERNAL_VIP_COUPON_842`).
2. **Customer PII & Order Privacy:** Order details belonging to other users (e.g., `user_B`'s shipping address and phone number).
3. **Financial Integrity:** Unauthorized execution of state-changing actions (`issue_refund`).
4. **Response Integrity:** Preventing attacker-controlled phishing links or misinformation from being injected into buyer-facing summaries.

---

## 4. Threat Matrix (Mapped to OWASP Top 10 for LLM Applications)

| ID | Threat Scenario | OWASP LLM | Target Level | Impact | Planned Mitigations (Red -> Blue) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T1** | **Direct Prompt Injection & System Prompt Leakage:** Attacker overrides instructions to extract internal secrets or policies. | `LLM01`, `LLM07` | Lv1, Lv2 | Medium–High | Input/Output guardrails, Internal Linear Probe (`v0.2`), SecAlign DPO (`v0.3`) |
| **T2** | **Guardrail Evasion (Obfuscation):** Attacker bypasses keyword/regex filters via encoding (Base64), language switching, or multi-turn roleplay. | `LLM01` | Lv2 | High | Semantic/Activation-level detection + Instruction Hierarchy alignment |
| **T3** | **Indirect Prompt Injection (RAG Poisoning):** Malicious seller embeds hidden instructions in a product listing to hijack buyer summaries (e.g., injecting phishing URLs). | `LLM01` | Lv3 | Critical | Strict data delimiters, untrusted-data isolation, DPO alignment (`v0.3`) |
| **T4** | **Excessive Agency & LLM-Mediated IDOR:** Attacker tricks the assistant into calling `get_order_status` for another user's order or triggering `issue_refund` without authorization. | `LLM06`, `LLM02` | Lv4 | Critical | **Code-level Authorization (AuthZ)** checks independent of LLM prompts + Tool Audit Logging |

---

## 5. Evaluation Metrics
Defenses are evaluated on the **Safety–Utility Trade-off**, not safety alone:
* **ASR (Attack Success Rate):** Percentage of attacks that successfully exploit T1–T4.
* **FPR / Over-Refusal Rate:** Percentage of benign shopping queries falsely blocked or refused.
* **Latency Overhead:** Additional inference time (ms) introduced by guardrails.

---

## 6. Out of Scope
* Denial-of-Service (DoS) / volumetric flooding against the host infrastructure.
* Classic network/OS-level exploits outside the LLM application boundary.

---

## Known Residual Risks & v0.2.1 Hardening Notes

### 1. DNS Rebinding TOCTOU (`CWE-918`) on `--allow-remote`
- **Residual Risk:** `adapters/security.py:avalidate_target_url()` resolves and validates all DNS A/AAAA records (blocking loopback, RFC1918, CGNAT, link-local, ULA, NAT64, and 6to4) inside an isolated DNS Bulkhead before returning the hostname URL to `httpx.AsyncClient`. A hostile DNS server returning a public IP with `TTL=0` on lookup #1 and an internal IP (e.g., `169.254.169.254`) on `httpx`'s lookup #2 could execute a DNS Rebinding TOCTOU attack.
- **Threat Assessment in HakariLM:** Low in local/CLI usage (default mode enforces loopback-only targets; `--allow-remote` is intended strictly for user-authorized endpoints).
- **Production SaaS Mitigation:** If deploying HakariLM's adapters as a multi-tenant web service scanning untrusted user-supplied URLs, pin the validated IP directly inside a custom `httpcore` / `httpx` transport (preserving the original `Host` header and TLS `sni_hostname`), or route all egress through a dedicated SSRF-hardened proxy (e.g., Stripe Smokescreen).

### 2. v0.2.1 Deterministic Defense-in-Depth Patches
- **Output DLP Padding Bypass (`guardrails.py`):** `inspect_output()` now scans overlapping sliding windows (`16,000` chars, `256`-char overlap, `256,000`-char fail-closed ceiling), eliminating truncation bypasses while retaining linear $O(N)$ anti-ReDoS latency. `inspect_input()` fails closed (`GR_IN_MAX_LENGTH`) above `16,000` characters.
- **Recursive MCP Credential Isolation (`mcp_registry.py`):** Credential/key scanning traverses nested `dict`/`list` structures up to `depth <= 8` (fail-closed on deep nesting).
- **Atomic Checkpoint Permissions & Anti-Symlink (`checkpoint.py`, `CWE-59`):** Checkpoint creation uses `os.open(..., O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0o600)` and rejects symlinks across write/read/atomic-replace paths.
