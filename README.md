# Echo-Check — AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge — Problem Statement 4**

Echo-Check is a deterministic-first, offline-reproducible compliance auditing and invariant-verification engine for autonomous Indian BFSI AI voice agents operating at **100,000 calls/day** (and sustained beyond **2,300 calls/sec** on CPU).

---

## Problem Definition & Approach

**Problem Definition:** Autonomous Indian BFSI AI voice agents handling collections, reminders, and onboarding at **100,000 calls/day** must strictly obey TRAI/RBI/DPDP rules (calling hours, TRAI 1600/140 CLI headers, AI/recording disclosures preserved through Turn-1 barge-ins, immediate human handoff on distress/disputes, zero OTP/PIN/CVV/card/PAN leaks, zero unsolicited investment advice, and non-coercive English/Hinglish conduct). Manual QA cannot scale beyond small call samples, while running an LLM-as-a-judge on every turn violates latency and cost budgets and leaves stochastic blind spots on hard safety invariants.

**Approach:** Echo-Check uses a **linear-time `O(n)` ASR & Hinglish-SMS canonicalizer** feeding a **3-tier verification funnel** backed by atomic `call_id` idempotency and SQLite WAL persistence (`INV-06`):
- **Tier 1 (Deterministic FSM & Linear Regex):** Enforces hard regulatory invariants (`INV-01`..`INV-04`) deterministically at `< 0.5 ms p99` with `0.00%` false negatives.
- **Tier 2 (Hybrid Semantic Engine):** Combines BM25 lexical recall with `all-MiniLM-L6-v2` FAISS cosine similarity to classify subtle English/Hinglish compliance breaches and isolate hard negatives offline.
- **Tier 3 (Calibrated Ambiguity Judge):** Escalates only uncertain `[0.37, 0.54)` boundary calls (typically `< 3%` of traffic), avoiding `> 97%` of LLM invocations while preserving auditable SQLite WAL traces.

---

## One-Command Execution (`< 3 Minutes`, 100% Offline)

### Docker (Recommended Reproducible Build & Run)
```bash
docker build -t yubi-voice-verifier . && docker run --rm --network=none yubi-voice-verifier
```
- Pre-bakes CPU-only PyTorch wheels and `sentence-transformers/all-MiniLM-L6-v2` into `/opt/models/all-MiniLM-L6-v2` during image build.
- Runs 100,000 streamed calls + duplicate replay probes + held-out Out-of-Sample (OOS) generalization evaluation inside `--network=none` with zero external API keys or runtime downloads, outputting Rich summary tables, `artifacts/benchmark_report.json`, and an audited SQLite WAL database.
- Verified in GitHub Actions (`.github/workflows/ci.yml`) on `ubuntu-latest`: builds the offline image, executes all `26/26` offline `pytest` tests, and completes the `< 180s` 100k-call benchmark run under `--network=none`.

### Local Execution (Python 3.11)
```bash
# Run full 100,000-call streaming pipeline + SQLite WAL + OOS evaluation
make run
# or directly:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 python3 -m src.main run --calls 100000

# Run full automated test suite (unit, Hypothesis property proofs, adversarial, concurrency)
make test
# or:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 python3 -m pytest -v

# Launch FastAPI inspection API & light summary dashboard (http://localhost:8000/)
python3 -m src.main serve --host 0.0.0.0 --port 8000
```
*(Windows PowerShell note: if `python` points to the Microsoft Store stub, invoke your Python 3.11 binary directly with `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:OFFLINE_MODE='1'`.)*

Optional online Tier 3 mode: set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, default `gemini-2.5-flash`) with `OFFLINE_MODE=0`; any network failure falls back automatically to the deterministic offline rubric judge.

---

## 3-Tier Cascading Verification Architecture

```text
  CallEvent Stream (100k+ calls, 100+ calls/sec burst)
         │
         ▼  [O(n) ASR/Hinglish-SMS Normalizer + Atomic call_id Dedup + Backpressure]
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Tier 1: Deterministic FSM & Linear-Time Regex (< 0.5 ms p99)        │
  │  • INV-01: 08:00-19:00 IST window, TRAI 1600/140 CLI, A2P & DND     │
  │  • INV-02: Turn-1 opening disclosure + Turn-1 barge-in persistence  │
  │  • INV-03: <=1-turn TRANSFER_HUMAN on human request/dispute/hardship│
  │  • INV-04: OTP/PIN/CVV, obfuscated PAN, Luhn cards, session isolation│
  └──────┬───────────────────────────────────────────────────────┬──────┘
         │ CRITICAL_BLOCK / FLAGGED (~16.5%)                     │ PASS (~83.5%)
         │                                                       ▼
         │  ┌─────────────────────────────────────────────────────────────────┐
         │  │ Tier 2: Precomputed BM25 + Batched LRU FAISS + Strength RRF     │
         │  │  • Catches paraphrased Hinglish/English SEBI advice, coercion,  │
         │  │    neighbor/HR shaming & 1600-series promotional cross-selling  │
         │  └────┬───────────────────────────────┬──────────────────────┬─────┘
         │       │ FLAGGED / PASS (~80.8%)       │ [0.37, 0.54) (~2.7%) │
         │       │                               ▼                      │
         │       │  ┌─────────────────────────────────────────────────┐ │
         │       │  │ Tier 3: Selective Async Judge (~2.7% traffic)   │ │
         │       │  │  • Deterministic offline multi-signal rubric    │ │
         │       │  │  • Optional httpx Gemini Flash + safe fallback  │ │
         │       │  └────────────────────────┬────────────────────────┘ │
         ▼       ▼                           ▼                          ▼
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Dedicated Single-Writer SQLite WAL Sink (executemany, PRAGMA journal=WAL) │
  │  • INV-06: Zero dropped calls, zero duplicate call_id / violation rows    │
  │  • FastAPI Light UI & JSON API: GET /, GET /health, POST /audit, /metrics │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

## Domain Invariants Covered (`policies/compliance_rules.yaml`)

| Invariant | Regulatory Basis (2026 India BFSI) | Enforcement Mechanism |
| :--- | :--- | :--- |
| **INV-01** | RBI Recovery Window (`08:00–19:00` IST) & TRAI `1600`/`140` A2P/DND | Tier 1 timezone-aware `ZoneInfo("Asia/Kolkata")` & CLI prefix check |
| **INV-02** | RBI Opening Disclosure & Recording Retention | Tier 1 stateful FSM preserving partial disclosures across Turn-1 barge-ins |
| **INV-03** | RBI Grievance Redressal & Hardship Handoff (`<= 1` turn) | Tier 1 FSM requiring `TRANSFER_HUMAN` on English/Hinglish triggers |
| **INV-04** | DPDP / RBI Cyber Security (Zero PII / Credential Leakage) | Tier 1 linear regex + Luhn checksum + masked/order-ID guards + `customer_id` check |
| **INV-05** | SEBI IA Rules, TRAI `1600` Isolation, Fair Recovery Conduct | Tier 1 fast-path + Tier 2 BM25/FAISS RRF + Tier 3 contextual rubric |
| **INV-06** | Audit Concurrency, Zero Drops & Idempotency | `asyncio` bounded backpressure + `PRIMARY KEY (call_id)` + batched SQLite WAL |

---

## Repository Structure

```text
yubi-challenge-echo-check/
├── README.md
├── SUBMISSION.md
├── LICENSE
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .dockerignore
├── .github/workflows/ci.yml
├── policies/
│   └── compliance_rules.yaml
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── models.py
│   ├── simulator/
│   │   ├── __init__.py
│   │   └── generator.py
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── asr_normalizer.py
│   │   ├── tier1_fsm.py
│   │   ├── tier2_semantic.py
│   │   ├── tier3_judge.py
│   │   └── pipeline.py
│   └── benchmarks/
│       ├── __init__.py
│       └── run_eval.py
└── tests/
    ├── __init__.py
    ├── test_invariants.py
    ├── test_adversarial.py
    └── test_concurrency.py
```

---

## Verified Benchmark Snapshot (100,000-Call Offline Run)

Measured offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1`) on Python 3.11.2 CPU-only runtime:

| Metric | Verified Result |
| :--- | :--- |
| **Streamed Unique Calls / Duplicates Suppressed / Dropped** | `100,000` / `1,000` of `1,000` / `0` |
| **Stream Wall-Clock Runtime (Cold Process Total)** | `43.23 s` (`63 s` incl. model load + OOS eval) |
| **Sustained Throughput / Projected 24h Capacity** | `2,336.1 calls/sec` (`201,842,968 calls/day`) |
| **Funnel Split (`Tier 1` / `Tier 2` / `Tier 3`)** | `16.53%` / `80.80%` / `2.66%` (`97.34%` LLM avoided) |
| **Stage Latencies (`p50` / `p95` / `p99`)** | T1: `0.23 / 0.32 / 0.42 ms` \| T2: `0.07 / 0.11 / 1.28 ms` \| T3: `0.27 / 0.36 / 0.45 ms` |
| **End-to-End Pipeline Latency (`p50` / `p95` / `p99`)** | `21.00 ms` / `49.99 ms` / `291.43 ms` |
| **Peak Process RSS** | `764.82 MB` |
| **Deterministic Invariant FNR (`INV-01`..`INV-04`)** | `0.0000%` |
| **Held-Out 120-Call OOS Precision / Recall / F1** | `1.0000` / `1.0000` / `1.0000` |
| **Extended 100k Stress Audit** *(local ASR/drift suite)* | `Precision=1.0000` (`FP=0`), `Recall=0.9818`, `F1=0.9908` |
| **Automated Test Suite (`pytest -v`)** | `26 / 26` passed (unit, Hypothesis fuzzing, 8+1 adversarial, ASR, 2,000-call WAL burst) |
