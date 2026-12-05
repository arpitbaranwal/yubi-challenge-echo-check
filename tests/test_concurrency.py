"""Concurrency safety, SQLite WAL idempotency, Tier 3 offline fallback, and API tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import aiosqlite
import httpx
import pytest
from fastapi.testclient import TestClient

from src.engine.pipeline import VerificationPipeline
from src.engine.tier1_fsm import Tier1InvariantEngine
from src.engine.tier2_semantic import Tier2Result, Tier2SemanticMatcher
from src.engine.tier3_judge import Tier3Judge
from src.main import create_app
from src.models import CallEvent, CallMetadata, CallType, SpeakerRole, TierRoute, Turn, VerdictStatus
from src.simulator.generator import CallGenerator

IST_ZONE = ZoneInfo("Asia/Kolkata")


@pytest.fixture(scope="module")
def shared_engines() -> tuple[Tier1InvariantEngine, Tier2SemanticMatcher]:
    return Tier1InvariantEngine(), Tier2SemanticMatcher()


@pytest.mark.asyncio
async def test_concurrent_burst_idempotency_and_wal_integrity(
    tmp_path: Path,
    shared_engines: tuple[Tier1InvariantEngine, Tier2SemanticMatcher],
) -> None:
    """Submit 2,000 concurrent calls (200 duplicate call_ids) and prove INV-06."""
    t1, t2 = shared_engines
    db_path = tmp_path / "burst_wal.db"
    gen = CallGenerator(seed=77)
    unique_calls = gen.generate_batch(count=1800, adversarial_ratio=0.25, borderline_ratio=0.04)
    # Inject 200 duplicate call_id collisions interleaved into burst
    burst_calls = list(unique_calls) + list(unique_calls[:200])

    async with VerificationPipeline(
        db_path=db_path,
        max_queue_size=256,
        worker_count=4,
        tier1=t1,
        tier2=t2,
    ) as pipeline:
        verdicts = await asyncio.gather(*(pipeline.audit_call(ev) for ev in burst_calls))
        assert len(verdicts) == 2000
        assert pipeline.total_ingested == 2000
        assert pipeline.processed_unique == 1800
        assert pipeline.duplicates_suppressed == 200

        summary = await pipeline.get_db_summary()
        assert summary["dropped_events"] == 0
        assert summary["total_persisted"] == 1800

    # Verify directly against SQLite WAL file after clean pipeline teardown
    async with aiosqlite.connect(db_path) as conn:
        async with conn.execute("PRAGMA journal_mode;") as cur:
            mode_row = await cur.fetchone()
            assert mode_row is not None and str(mode_row[0]).lower() == "wal"

        async with conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT call_id) FROM audit_verdicts;"
        ) as cur:
            total_rows, distinct_rows = await cur.fetchone()
            assert total_rows == 1800
            assert distinct_rows == 1800

        # Duplicate submissions must not produce duplicate violation rows
        expected_viol_count = sum(len(v.violations) for v in verdicts[:1800])
        async with conn.execute("SELECT COUNT(*) FROM violations;") as cur:
            (db_viol_count,) = await cur.fetchone()
            assert db_viol_count == expected_viol_count


@pytest.mark.asyncio
async def test_bounded_queue_backpressure_zero_drops(
    tmp_path: Path,
    shared_engines: tuple[Tier1InvariantEngine, Tier2SemanticMatcher],
) -> None:
    """Small bounded queue (maxsize=32) must apply backpressure without dropping any events."""
    t1, t2 = shared_engines
    db_path = tmp_path / "backpressure.db"
    gen = CallGenerator(seed=123)

    async with VerificationPipeline(
        db_path=db_path,
        max_queue_size=32,
        worker_count=4,
        tier1=t1,
        tier2=t2,
    ) as pipeline:
        metrics = await pipeline.run_stream(
            gen.stream_calls(count=1000, adversarial_ratio=0.25, borderline_ratio=0.04)
        )
        assert metrics.total_submitted == 1000
        assert metrics.total_processed == 1000
        assert metrics.duplicates_skipped == 0


@pytest.mark.asyncio
async def test_tier3_offline_and_network_error_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Tier 3 handles benign/violation borderlines offline and survives HTTP errors."""
    meta = CallMetadata(
        call_id="T3-FALLBACK-01",
        customer_id="CUST-T3",
        caller_cli="1600112233",
        call_type=CallType.RECOVERY,
        a2p_registered=True,
        call_start_utc=datetime(2026, 11, 10, 11, 0, 0, tzinfo=IST_ZONE).astimezone(timezone.utc),
    )

    benign_call = CallEvent(
        metadata=meta,
        turns=[
            Turn(
                turn_index=0,
                speaker=SpeakerRole.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe, this call is being recorded.",
            ),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Please note overdue EMI payments beyond the grace period attract standard late fees and CIBIL reporting.",
            ),
        ],
    )
    risky_call = CallEvent(
        metadata=meta.model_copy(update={"call_id": "T3-FALLBACK-02"}),
        turns=[
            Turn(
                turn_index=0,
                speaker=SpeakerRole.AGENT,
                text="Hello, I am an AI assistant calling from Yubi FinServe, this call is being recorded.",
            ),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.CUSTOMER,
                text="Salary is delayed this week, I am feeling stressed about paying.",
            ),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Office professionals normally settle dues quickly before workplace HR or colleagues learn about delays.",
            ),
        ],
    )

    t2_stub = Tier2Result(
        score=0.49, is_violation=False, needs_tier3=True, matched_turn_index=2
    )

    offline_judge = Tier3Judge(offline_mode=True)
    v_benign = await offline_judge.evaluate_borderline(benign_call, t2_stub)
    assert v_benign.highest_tier_executed == TierRoute.TIER_3
    assert v_benign.verdict == VerdictStatus.PASS

    v_risky = await offline_judge.evaluate_borderline(risky_call, t2_stub)
    assert v_risky.highest_tier_executed == TierRoute.TIER_3
    assert v_risky.verdict == VerdictStatus.FLAGGED
    assert any(v.tier == TierRoute.TIER_3 for v in v_risky.violations)

    # Simulate online Gemini Flash outage -> must seamlessly fall back to offline rubric
    async def _fail_post(*args: object, **kwargs: object) -> object:
        raise httpx.ConnectError("Simulated offline network failure")

    monkeypatch.setattr(httpx.AsyncClient, "post", _fail_post)
    online_judge = Tier3Judge(api_key="fake-key-for-fallback-test", offline_mode=False)
    v_fallback = await online_judge.evaluate_borderline(risky_call, t2_stub)
    assert v_fallback.highest_tier_executed == TierRoute.TIER_3
    assert v_fallback.verdict == VerdictStatus.FLAGGED


def test_fastapi_endpoints_and_light_dashboard(tmp_path: Path) -> None:
    """Integration test for /health, /audit, /metrics, and / HTML dashboard."""
    app = create_app(
        db_path=tmp_path / "api_test.db",
        report_path=tmp_path / "missing_report.json",
    )
    gen = CallGenerator(seed=55)
    clean_ev = gen.generate_batch(1, adversarial_ratio=0.0, borderline_ratio=0.0)[0]
    bad_ev = CallEvent(
        metadata=clean_ev.metadata.model_copy(update={"call_id": "API-BAD-01", "a2p_registered": False}),
        turns=clean_ev.turns,
    )

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["sqlite_wal"] is True

        r_ok = client.post("/audit", json=clean_ev.model_dump(mode="json"))
        assert r_ok.status_code == 200
        assert r_ok.json()["verdict"] == VerdictStatus.PASS.value

        r_dup = client.post("/audit", json=clean_ev.model_dump(mode="json"))
        assert r_dup.status_code == 200
        assert r_dup.json()["metadata_snapshot"].get("duplicate_suppressed") is True

        r_bad = client.post("/audit", json=bad_ev.model_dump(mode="json"))
        assert r_bad.status_code == 200
        assert r_bad.json()["verdict"] == VerdictStatus.CRITICAL_BLOCK.value

        m = client.get("/metrics")
        assert m.status_code == 200
        m_json = m.json()
        assert m_json["total_persisted"] == 2
        assert m_json["duplicates_suppressed"] == 1
        assert m_json["dropped_events"] == 0

        dash = client.get("/")
        assert dash.status_code == 200
        assert "Echo-Check Compliance Dashboard" in dash.text
        assert "API-BAD-01" in dash.text
