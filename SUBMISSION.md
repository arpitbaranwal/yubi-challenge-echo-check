# Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification

- **Candidate Name:** Arpit Baranwal
- **Institution & Roll Identifier:** VIT Bhopal University | `23BAI11052`
- **GitHub Repository Link:** `https://github.com/arpitbaranwal/yubi-challenge-echo-check`
- **Target Commit Hash:** `3699a7eba40bd340abcf490765648d632db84af7`

---

## 1. Problem Definition
Autonomous BFSI AI voice agents operating at **100,000 calls/day** (bursting above **100 calls/sec**) must strictly obey 2026 Indian RBI, TRAI, SEBI, and DPDP rules. Auditing every transcript via an LLM alone fails latency budgets, inflates API cost, and introduces non-deterministic omissions. Echo-Check enforces hard invariants deterministically before routing residual semantic risk offline.

## 2. Solution Approach with Usecase
Compliance teams replay call streams (`python -m src.main run`) or submit live calls (`POST /audit`). Tier 1 enforces zero-tolerance binary invariants (`CRITICAL_BLOCK`), Tier 2 scores paraphrased English/Hinglish conduct offline (`FLAGGED`/`PASS`), and ~2.7% borderline nudges escalate to Tier 3. Every call commits idempotently to SQLite WAL (`audit_verdicts`, `violations`), cutting LLM evaluations by **97.34%** while preserving full evidence spans and zero dropped events.

## 3. User Interface Design
FastAPI (`src/main.py`) exposes `/health`, `/audit`, `/metrics`, and a bright slate/white HTML dashboard at `/` displaying KPI totals, invariant breakdowns, duplicate suppression counts, and XSS-escaped incident spans. CLI runs emit Rich terminal tables and machine-readable JSON reports (`artifacts/benchmark_report.json`).

## 4. System Architecture & Technical Approach
A bounded `asyncio` pipeline (`src/engine/pipeline.py`) ingests `CallEvent`s via `asyncio.Semaphore`-gated 128-call micro-batches:
- **Tier 1 (`tier1_fsm.py`, `asr_normalizer.py`):** Prefix-trie regexes, $O(n)$ ASR phonetic/Hinglish-SMS/spoken-digit canonicalization, Luhn checks, `ZoneInfo("Asia/Kolkata")` IST enforcement, and an explicit Call FSM (`INIT -> DISCLOSED -> ACTIVE_CONVERSATION / HANDOFF_PENDING -> TRANSFERRED`).
- **Tier 2 (`tier2_semantic.py`):** Precomputed `BM25Okapi` vocabulary lookup tables with English/Hinglish stopword filtering cascading into batched, LRU-cached `faiss.IndexFlatIP` (`all-MiniLM-L6-v2` offline), fused via strength-gated RRF and asymmetric benign-margin penalties, scoping `promo_mixing_1600` to `1600`-series calls.
- **Tier 3 (`tier3_judge.py`):** Deterministic offline multi-signal contextual rubric with optional `httpx` Gemini Flash fallback.
- **Persistence:** Single dedicated SQLite WAL writer (`executemany` chunks of 500, `busy_timeout=5000`).

## 5. Invariants, Concurrency & Edge Conditions
Declarative rules (`policies/compliance_rules.yaml`) enforce:
- **INV-01:** `[08:00, 19:00)` IST window (unless consented), TRAI `1600`+A2P service/recovery, `140` non-DND promotional.
- **INV-02:** Turn-1 AI, lender, and recording disclosures preserved across customer barge-ins before account discussion.
- **INV-03:** `TRANSFER_HUMAN` within `<= 1` turn on English/Hinglish requests, disputes, or medical hardship.
- **INV-04:** Zero OTP/PIN/CVV solicitation (guarding advisories and postal PINs), obfuscated PAN, Aadhaar (guarding order IDs), Luhn cards, and `customer_id` isolation.
- **INV-05:** Zero SEBI advice, `1600` promo cross-selling, or Hinglish/English shaming.
- **INV-06:** Zero drops and `call_id` idempotency (`PRIMARY KEY`, `INSERT OR IGNORE`).
Verified via **26 `pytest` proofs**: Hypothesis fuzzing (PAN, Luhn, UTC/IST, barge-in FSM), 8+1 adversarial classes, ASR/spoken-PII checks, and a 2,000-call burst (`200` duplicate collisions).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OFFLINE_MODE=1`) on Python 3.11.2 CPU-only Windows host (no GPU) across **100,000 streamed calls** (+1,000 duplicate probes) and **120 held-out OOS calls** (seeded synthetic `CallGenerator`), plus a **100,000-call 5-bucket stress audit** (local stress audit: hard negatives, ASR drift, zero-keyword paraphrases, boundaries):
- **Throughput & Runtime:** `43.23 s` stream (`63 s` cold incl. model load + OOS), `2,336.1 calls/sec` (`201,842,968 calls/day`), `764.82 MB` peak RSS.
- **Routing & Avoidance:** `16.53%` T1 / `80.80%` T2 / `2.66%` T3 (**97.34% LLM avoidance**).
- **Latency (`p50/p95/p99` ms):** T1 `0.23/0.32/0.42`, T2 `0.07/0.11/1.28`, T3 `0.27/0.36/0.45`, E2E `21.00/49.99/291.43`.
- **Integrity, OOS & Stress Accuracy:** `100,000` WAL rows, `1,000/1,000` duplicates suppressed, `0` dropped; 120-call OOS `F1=1.0000`; 100k local stress audit **`Precision=1.0000`, `Recall=0.9818`, `F1=0.9908`, `0.0000%` Tier-1 FNR**; `26/26` `pytest` passed.

## 7. Trade-Off Analysis & Scalability Limits (10x Scale)
Micro-batching (`128` calls) yields `2,336 calls/s` throughput while trading queue-batch tail (`291.4 ms` E2E p99); the offline rubric prioritizes deterministic zero-network SLAs over live LLM nuance on noisy ASR. At **10x scale (1M+ calls/day, multi-node bursts)**, single-writer SQLite WAL locking, in-memory `_seen_call_ids`, and single-node CPU embeddings saturate first. Horizontal scaling requires Kafka/Redpanda partitioned by `call_id`, Redis sliding-window dedup, stateless ONNX/GPU embedding workers, and Postgres/ClickHouse append-only verdict sinks.

## 8. AI Assistance Audit Log (Mandatory)
Built with Google Antigravity AI coding assistance; all invariants, benchmarks, and tests were independently executed and verified. Two real bugs caught and fixed:
1. **RRF Rank-Inflation & 140-Series Scoping:** Unweighted RRF (`1/(k+rank)`) inflated clean mixed Hinglish disclosures (`36/200` escalated to Tier 3) while unscoped `promo_mixing_1600` risked flagging compliant `140` calls. Fixed via `1600`-only scoping, Hinglish stopword filtering, strength-gated RRF, and benign-margin penalties.
2. **100k Scale Stall (`>150 s` timeout):** Profiling traced `2.5x–3.1x` `tracemalloc` hook drag and per-turn `BM25Okapi.get_scores` loops. Precomputing exact vocabulary lookup vectors, semaphore batching, and OS RSS queries cut 100k runtime to `34.88 s` (`43.23 s` after ASR normalization).
