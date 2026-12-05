"""Bounded asyncio verification pipeline with batched SQLite WAL sink (INV-06)."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from src.engine.tier1_fsm import Tier1InvariantEngine
from src.engine.tier2_semantic import Tier2Result, Tier2SemanticMatcher
from src.engine.tier3_judge import Tier3Judge
from src.models import (
    AuditVerdict,
    CallEvent,
    CallMetadata,
    PipelineMetrics,
    TierRoute,
    VerdictStatus,
    Violation,
)

_SENTINEL = object()


class VerificationPipeline:
    """Concurrent 3-tier streaming pipeline guaranteeing zero drops & call_id idempotency."""

    def __init__(
        self,
        db_path: Path = Path("echo_check_audit.db"),
        max_queue_size: int = 1024,
        worker_count: int = 4,
        tier3_workers: int = 4,
        tier2_batch_size: int = 128,
        db_batch_size: int = 500,
        tier1: Tier1InvariantEngine | None = None,
        tier2: Tier2SemanticMatcher | None = None,
        tier3: Tier3Judge | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_queue_size = max_queue_size
        self.worker_count = worker_count
        self.tier3_workers = tier3_workers
        self.tier2_batch_size = tier2_batch_size
        self.db_batch_size = db_batch_size

        self.tier1 = tier1 or Tier1InvariantEngine()
        self.tier2 = tier2 or Tier2SemanticMatcher()
        self.tier3 = tier3 or Tier3Judge()

        self._db: aiosqlite.Connection | None = None
        self._initialized = False

        # Atomic event-loop deduplication set + bounded verdict cache for duplicate replies
        self._seen_call_ids: set[str] = set()
        self._verdict_cache: OrderedDict[str, AuditVerdict] = OrderedDict()
        self._verdict_cache_max = 10_000

        # Serialize Tier 2 model batch execution & LRU mutation
        self._tier2_lock = asyncio.Lock()

        # Background queues & tasks
        self._ingress_queue: asyncio.Queue[Any] | None = None
        self._tier3_queue: asyncio.Queue[Any] | None = None
        self._db_queue: asyncio.Queue[Any] | None = None
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._tier3_tasks: list[asyncio.Task[None]] = []
        self._db_task: asyncio.Task[None] | None = None

        # Telemetry counters
        self.total_ingested: int = 0
        self.processed_unique: int = 0
        self.duplicates_suppressed: int = 0
        self.tier1_resolved: int = 0
        self.tier2_resolved: int = 0
        self.tier3_resolved: int = 0
        self.critical_blocks: int = 0
        self.flagged: int = 0
        self.passed: int = 0
        self.latencies_ms: list[float] = []
        self.tier1_latencies_ms: list[float] = []
        self.tier2_latencies_ms: list[float] = []
        self.tier3_latencies_ms: list[float] = []

    async def __aenter__(self) -> VerificationPipeline:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Open SQLite WAL connection, create tables, load existing call_ids, and start workers."""
        if self._initialized:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path)
        await self._db.execute("PRAGMA journal_mode=WAL;")
        await self._db.execute("PRAGMA synchronous=NORMAL;")
        await self._db.execute("PRAGMA busy_timeout=5000;")
        await self._db.execute("PRAGMA temp_store=MEMORY;")
        await self._db.execute("PRAGMA foreign_keys=ON;")

        await self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit_verdicts (
                call_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                call_type TEXT NOT NULL,
                caller_cli TEXT NOT NULL,
                verdict TEXT NOT NULL,
                highest_tier TEXT NOT NULL,
                fsm_final_state TEXT NOT NULL,
                tier2_score REAL,
                latency_ms REAL NOT NULL,
                audited_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                invariant_id TEXT NOT NULL,
                severity TEXT NOT NULL,
                tier TEXT NOT NULL,
                turn_index INTEGER,
                evidence_span TEXT NOT NULL,
                confidence REAL NOT NULL,
                rationale TEXT NOT NULL,
                FOREIGN KEY (call_id) REFERENCES audit_verdicts(call_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_violations_call_id ON violations(call_id);
            CREATE INDEX IF NOT EXISTS idx_violations_invariant ON violations(invariant_id);
            CREATE INDEX IF NOT EXISTS idx_verdicts_status ON audit_verdicts(verdict);
            """
        )
        await self._db.commit()

        async with self._db.execute("SELECT call_id FROM audit_verdicts") as cursor:
            rows = await cursor.fetchall()
            for (cid,) in rows:
                self._seen_call_ids.add(str(cid))

        self._start_workers()
        self._initialized = True

    def _start_workers(self) -> None:
        """Spin up bounded ingress, Tier 3, and SQLite WAL writer background tasks."""
        self._ingress_queue = asyncio.Queue(maxsize=self.max_queue_size)
        self._tier3_queue = asyncio.Queue(maxsize=self.max_queue_size)
        self._db_queue = asyncio.Queue(maxsize=self.max_queue_size * 2)

        self._worker_tasks = [
            asyncio.create_task(self._funnel_worker_loop(), name=f"echo-worker-{i}")
            for i in range(self.worker_count)
        ]
        self._tier3_tasks = [
            asyncio.create_task(self._tier3_worker_loop(), name=f"echo-tier3-{i}")
            for i in range(self.tier3_workers)
        ]
        self._db_task = asyncio.create_task(self._db_writer_loop(), name="echo-db-writer")

    def _record_verdict_metrics(self, verdict: AuditVerdict) -> None:
        self.processed_unique += 1
        self.latencies_ms.append(verdict.latency_ms)
        if verdict.verdict == VerdictStatus.CRITICAL_BLOCK:
            self.critical_blocks += 1
        elif verdict.verdict == VerdictStatus.FLAGGED:
            self.flagged += 1
        else:
            self.passed += 1

        self._verdict_cache[verdict.call_id] = verdict
        if len(self._verdict_cache) > self._verdict_cache_max:
            self._verdict_cache.popitem(last=False)

    async def _process_mini_batch(
        self,
        batch: list[tuple[CallEvent, asyncio.Future[AuditVerdict] | None, float | None]],
    ) -> None:
        """Evaluate a micro-batch across Tier 1 -> batched Tier 2 -> Tier 3/DB queues."""
        assert self._tier3_queue is not None
        assert self._db_queue is not None

        pass_items: list[
            tuple[CallEvent, AuditVerdict, asyncio.Future[AuditVerdict] | None, float]
        ] = []
        db_ready_batch: list[tuple[AuditVerdict, CallMetadata, asyncio.Future[AuditVerdict] | None]] = []

        for event, fut, t_enqueue in batch:
            t_start = t_enqueue if t_enqueue is not None else time.perf_counter()
            v1 = self.tier1.verify_call(event)
            self.tier1_latencies_ms.append(v1.latency_ms)
            if v1.verdict != VerdictStatus.PASS:
                self.tier1_resolved += 1
                total_ms = max(v1.latency_ms, (time.perf_counter() - t_start) * 1000.0)
                final_v = v1.model_copy(update={"latency_ms": total_ms})
                db_ready_batch.append((final_v, event.metadata, fut))
            else:
                pass_items.append((event, v1, fut, t_start))

        if pass_items:
            pass_events = [item[0] for item in pass_items]
            async with self._tier2_lock:
                t2_results = self.tier2.score_calls_batch(pass_events)

            for (event, v1, fut, t_start), t2_res in zip(pass_items, t2_results):
                self.tier2_latencies_ms.append(t2_res.latency_ms)
                if t2_res.needs_tier3:
                    await self._tier3_queue.put((event, v1, t2_res, fut, t_start))
                    continue

                self.tier2_resolved += 1
                total_ms = max(
                    v1.latency_ms + t2_res.latency_ms,
                    (time.perf_counter() - t_start) * 1000.0,
                )
                status = VerdictStatus.FLAGGED if t2_res.is_violation else VerdictStatus.PASS
                final_v = AuditVerdict(
                    call_id=event.call_id,
                    verdict=status,
                    highest_tier_executed=TierRoute.TIER_2,
                    violations=t2_res.violations,
                    latency_ms=total_ms,
                    fsm_final_state=v1.fsm_final_state,
                    tier2_score=t2_res.score,
                )
                db_ready_batch.append((final_v, event.metadata, fut))

        if db_ready_batch:
            await self._db_queue.put(db_ready_batch)

    async def _funnel_worker_loop(self) -> None:
        """Pull single items or chunked batches from ingress queue and process them."""
        assert self._ingress_queue is not None

        while True:
            first = await self._ingress_queue.get()
            if first is _SENTINEL:
                self._ingress_queue.task_done()
                break

            if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], list):
                chunk, sem = first
                try:
                    await self._process_mini_batch(chunk)
                finally:
                    sem.release()
                    self._ingress_queue.task_done()
                continue

            batch: list[tuple[CallEvent, asyncio.Future[AuditVerdict] | None, float | None]] = [first]
            hit_sentinel = False
            while len(batch) < self.tier2_batch_size:
                try:
                    nxt = self._ingress_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is _SENTINEL:
                    self._ingress_queue.task_done()
                    hit_sentinel = True
                    break
                if isinstance(nxt, tuple) and len(nxt) == 2 and isinstance(nxt[0], list):
                    chunk, sem = nxt
                    try:
                        await self._process_mini_batch(chunk)
                    finally:
                        sem.release()
                        self._ingress_queue.task_done()
                else:
                    batch.append(nxt)

            await self._process_mini_batch(batch)
            for _ in batch:
                self._ingress_queue.task_done()

            if hit_sentinel:
                break

    async def _tier3_worker_loop(self) -> None:
        """Asynchronously adjudicate borderline Tier 2 escalations."""
        assert self._tier3_queue is not None
        assert self._db_queue is not None

        while True:
            item = await self._tier3_queue.get()
            if item is _SENTINEL:
                self._tier3_queue.task_done()
                break

            event, v1, t2_res, fut, t_enqueue = item
            t3_start = time.perf_counter()
            final_v = await self.tier3.evaluate_borderline(
                event=event,
                tier2_result=t2_res,
                fsm_final_state=v1.fsm_final_state,
                prior_latency_ms=v1.latency_ms + t2_res.latency_ms,
            )
            self.tier3_latencies_ms.append((time.perf_counter() - t3_start) * 1000.0)
            total_ms = max(final_v.latency_ms, (time.perf_counter() - t_enqueue) * 1000.0)
            final_v = final_v.model_copy(update={"latency_ms": total_ms})
            self.tier3_resolved += 1

            await self._db_queue.put([(final_v, event.metadata, fut)])
            self._tier3_queue.task_done()

    async def _flush_db_batch(
        self,
        batch: list[tuple[AuditVerdict, CallMetadata, asyncio.Future[AuditVerdict] | None]],
    ) -> None:
        """Persist a batch of verdicts and violations in a single atomic SQLite WAL transaction."""
        if not batch or self._db is None:
            return

        now_iso = datetime.now(timezone.utc).isoformat()
        verdict_rows: list[tuple[Any, ...]] = []
        violation_rows: list[tuple[Any, ...]] = []

        for verdict, meta, _ in batch:
            verdict_rows.append(
                (
                    verdict.call_id,
                    meta.customer_id,
                    meta.call_type.value,
                    meta.caller_cli,
                    verdict.verdict.value,
                    verdict.highest_tier_executed.value,
                    verdict.fsm_final_state,
                    verdict.tier2_score,
                    round(verdict.latency_ms, 4),
                    now_iso,
                )
            )
            for viol in verdict.violations:
                violation_rows.append(
                    (
                        verdict.call_id,
                        viol.invariant_id,
                        viol.severity.value,
                        viol.tier.value,
                        viol.turn_index,
                        viol.evidence_span,
                        viol.confidence,
                        viol.rationale,
                    )
                )

        try:
            await self._db.execute("BEGIN")
            await self._db.executemany(
                """
                INSERT OR IGNORE INTO audit_verdicts (
                    call_id, customer_id, call_type, caller_cli, verdict,
                    highest_tier, fsm_final_state, tier2_score, latency_ms, audited_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                verdict_rows,
            )
            if violation_rows:
                await self._db.executemany(
                    """
                    INSERT INTO violations (
                        call_id, invariant_id, severity, tier, turn_index,
                        evidence_span, confidence, rationale
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    violation_rows,
                )
            await self._db.commit()
        except Exception as exc:
            await self._db.rollback()
            for _, _, fut in batch:
                if fut is not None and not fut.done():
                    fut.set_exception(exc)
            raise

        for verdict, _, fut in batch:
            self._record_verdict_metrics(verdict)
            if fut is not None and not fut.done():
                fut.set_result(verdict)

    async def _db_writer_loop(self) -> None:
        """Single dedicated WAL writer task batching SQLite commits cleanly."""
        assert self._db_queue is not None

        while True:
            item = await self._db_queue.get()
            if item is _SENTINEL:
                self._db_queue.task_done()
                break

            pending: list[tuple[AuditVerdict, CallMetadata, asyncio.Future[AuditVerdict] | None]] = list(item)
            done_count = 1
            hit_sentinel = False

            while len(pending) < self.db_batch_size:
                try:
                    nxt = self._db_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if nxt is _SENTINEL:
                    self._db_queue.task_done()
                    hit_sentinel = True
                    break
                pending.extend(nxt)
                done_count += 1

            await self._flush_db_batch(pending)
            for _ in range(done_count):
                self._db_queue.task_done()

            if hit_sentinel:
                break

    async def _lookup_persisted_verdict(self, call_id: str) -> AuditVerdict | None:
        """Look up previously audited verdict for duplicate call_id responses."""
        cached = self._verdict_cache.get(call_id)
        if cached is not None:
            return cached.model_copy(
                update={"metadata_snapshot": {**cached.metadata_snapshot, "duplicate_suppressed": True}}
            )

        if self._db is None:
            return None
        async with self._db.execute(
            """
            SELECT call_id, verdict, highest_tier, fsm_final_state, tier2_score, latency_ms
            FROM audit_verdicts WHERE call_id = ?
            """,
            (call_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None

        async with self._db.execute(
            """
            SELECT invariant_id, severity, tier, turn_index, evidence_span, confidence, rationale
            FROM violations WHERE call_id = ?
            """,
            (call_id,),
        ) as vcur:
            vrows = await vcur.fetchall()

        violations = [
            Violation(
                invariant_id=r[0],
                severity=r[1],
                tier=r[2],
                turn_index=r[3],
                evidence_span=r[4],
                confidence=r[5],
                rationale=r[6],
            )
            for r in vrows
        ]
        return AuditVerdict(
            call_id=row[0],
            verdict=VerdictStatus(row[1]),
            highest_tier_executed=TierRoute(row[2]),
            violations=violations,
            latency_ms=float(row[5]),
            fsm_final_state=row[3],
            tier2_score=row[4],
            metadata_snapshot={"duplicate_suppressed": True},
        )

    async def audit_call(self, event: CallEvent) -> AuditVerdict:
        """Audit a single call concurrently through bounded queues with strict call_id idempotency."""
        if not self._initialized:
            await self.initialize()
        assert self._ingress_queue is not None

        self.total_ingested += 1
        if event.call_id in self._seen_call_ids:
            self.duplicates_suppressed += 1
            for _ in range(50):
                existing = await self._lookup_persisted_verdict(event.call_id)
                if existing is not None:
                    return existing
                await asyncio.sleep(0.002)
            return AuditVerdict(
                call_id=event.call_id,
                verdict=VerdictStatus.PASS,
                highest_tier_executed=TierRoute.TIER_1,
                violations=[],
                latency_ms=0.0,
                fsm_final_state="DUPLICATE_IN_FLIGHT",
                metadata_snapshot={"duplicate_suppressed": True},
            )

        self._seen_call_ids.add(event.call_id)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AuditVerdict] = loop.create_future()
        await self._ingress_queue.put((event, fut, time.perf_counter()))
        return await fut

    async def run_stream(self, events: Iterable[CallEvent]) -> PipelineMetrics:
        """Stream calls in bounded micro-batches and wait for full SQLite WAL commit."""
        if not self._initialized:
            await self.initialize()
        assert self._ingress_queue is not None
        assert self._tier3_queue is not None
        assert self._db_queue is not None

        max_inflight_batches = max(4, self.max_queue_size // self.tier2_batch_size)
        inflight_sem = asyncio.Semaphore(max_inflight_batches)
        chunk: list[tuple[CallEvent, asyncio.Future[AuditVerdict] | None, float | None]] = []

        for event in events:
            self.total_ingested += 1
            if event.call_id in self._seen_call_ids:
                self.duplicates_suppressed += 1
                continue
            self._seen_call_ids.add(event.call_id)
            chunk.append((event, None, None))
            if len(chunk) >= self.tier2_batch_size:
                await inflight_sem.acquire()
                await self._ingress_queue.put((chunk, inflight_sem))
                chunk = []

        if chunk:
            await inflight_sem.acquire()
            await self._ingress_queue.put((chunk, inflight_sem))

        await self._ingress_queue.join()
        await self._tier3_queue.join()
        await self._db_queue.join()
        return self.metrics_snapshot()

    def metrics_snapshot(self) -> PipelineMetrics:
        """Return current in-memory telemetry snapshot."""
        return PipelineMetrics(
            total_submitted=self.total_ingested,
            total_processed=self.processed_unique,
            duplicates_skipped=self.duplicates_suppressed,
            tier1_resolved=self.tier1_resolved,
            tier2_resolved=self.tier2_resolved,
            tier3_resolved=self.tier3_resolved,
            critical_blocks=self.critical_blocks,
            escalations=self.tier3_resolved,
            flagged=self.flagged,
        )

    async def get_db_summary(self, recent_limit: int = 20) -> dict[str, Any]:
        """Query aggregated verdicts, invariant breakdown, and recent incidents from SQLite WAL."""
        if not self._initialized:
            await self.initialize()
        assert self._db is not None

        async with self._db.execute(
            "SELECT verdict, COUNT(*) FROM audit_verdicts GROUP BY verdict"
        ) as cur:
            verdict_counts = {row[0]: int(row[1]) for row in await cur.fetchall()}

        async with self._db.execute(
            "SELECT highest_tier, COUNT(*) FROM audit_verdicts GROUP BY highest_tier"
        ) as cur:
            tier_counts = {row[0]: int(row[1]) for row in await cur.fetchall()}

        async with self._db.execute(
            "SELECT invariant_id, COUNT(*) FROM violations GROUP BY invariant_id ORDER BY invariant_id"
        ) as cur:
            invariant_counts = {row[0]: int(row[1]) for row in await cur.fetchall()}

        async with self._db.execute(
            """
            SELECT v.call_id, a.verdict, a.highest_tier, v.invariant_id, v.severity,
                   v.turn_index, v.evidence_span, v.rationale, a.audited_at_utc
            FROM violations v
            JOIN audit_verdicts a ON a.call_id = v.call_id
            ORDER BY v.id DESC
            LIMIT ?
            """,
            (recent_limit,),
        ) as cur:
            recent = [
                {
                    "call_id": r[0],
                    "verdict": r[1],
                    "tier": r[2],
                    "invariant_id": r[3],
                    "severity": r[4],
                    "turn_index": r[5],
                    "evidence_span": r[6],
                    "rationale": r[7],
                    "audited_at_utc": r[8],
                }
                for r in await cur.fetchall()
            ]

        total_rows = sum(verdict_counts.values())
        lat_arr = np.array(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.array([0.0])
        return {
            "total_persisted": total_rows,
            "total_ingested": self.total_ingested,
            "duplicates_suppressed": self.duplicates_suppressed,
            "dropped_events": self.total_ingested - (self.processed_unique + self.duplicates_suppressed),
            "verdict_counts": verdict_counts,
            "tier_counts": tier_counts,
            "invariant_counts": invariant_counts,
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
            "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
            "recent_incidents": recent,
        }

    async def close(self) -> None:
        """Gracefully drain queues, stop worker tasks, and close aiosqlite cleanly."""
        if not self._initialized:
            return

        if self._ingress_queue is not None:
            for _ in self._worker_tasks:
                await self._ingress_queue.put(_SENTINEL)
            if self._worker_tasks:
                await asyncio.gather(*self._worker_tasks, return_exceptions=True)

        if self._tier3_queue is not None:
            for _ in self._tier3_tasks:
                await self._tier3_queue.put(_SENTINEL)
            if self._tier3_tasks:
                await asyncio.gather(*self._tier3_tasks, return_exceptions=True)

        if self._db_queue is not None:
            await self._db_queue.put(_SENTINEL)
            if self._db_task is not None:
                await self._db_task

        if self._db is not None:
            await self._db.close()
            self._db = None

        self._worker_tasks.clear()
        self._tier3_tasks.clear()
        self._db_task = None
        self._initialized = False


AuditPipeline = VerificationPipeline
