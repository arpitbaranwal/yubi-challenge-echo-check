"""Latency, burst throughput, OOS generalization, and SQLite WAL integrity benchmark runner."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from src.engine.pipeline import VerificationPipeline
from src.models import CallEvent, VerdictStatus
from src.simulator.generator import CallGenerator


def _get_peak_rss_mb() -> float:
    """Read OS process peak RSS memory without Python heap-hook overhead."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024 * 1024)
            return 0.0
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB, macOS reports bytes
        return (usage / (1024 * 1024)) if sys.platform == "darwin" else (usage / 1024)
    except Exception:
        return 0.0


@dataclass(slots=True)
class BenchmarkConfig:
    """Configuration for offline scale and OOS evaluation."""

    total_calls: int = 100_000
    adversarial_ratio: float = 0.25
    borderline_ratio: float = 0.04
    oos_calls: int = 120
    seed: int = 42
    db_path: Path = Path("artifacts/echo_check_audit.db")
    report_path: Path = Path("artifacts/benchmark_report.json")


@dataclass(slots=True)
class BenchmarkSummary:
    """Aggregated quantitative telemetry emitted after end-to-end evaluation."""

    total_calls: int
    duplicates_injected: int
    duplicates_suppressed: int
    dropped_events: int
    wall_clock_sec: float
    throughput_calls_per_sec: float
    projected_daily_capacity: int
    peak_traced_memory_mb: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    tier1_pct: float
    tier2_pct: float
    tier3_pct: float
    llm_cost_avoided_pct: float
    oos_precision: float
    oos_recall: float
    oos_f1: float
    deterministic_fnr: float
    per_invariant_recall: dict[str, float] = field(default_factory=dict)


def _compute_percentiles(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return (
        round(float(np.percentile(arr, 50)), 4),
        round(float(np.percentile(arr, 95)), 4),
        round(float(np.percentile(arr, 99)), 4),
    )


async def _evaluate_oos_corpus(
    pipeline_kwargs: dict[str, Any], oos_events: list[CallEvent], oos_db_path: Path
) -> dict[str, Any]:
    """Run held-out Out-of-Sample corpus through a clean VerificationPipeline."""
    if oos_db_path.exists():
        oos_db_path.unlink()
    for suffix in ("-wal", "-shm"):
        side = Path(f"{oos_db_path}{suffix}")
        if side.exists():
            side.unlink()

    tp = fp = fn = tn = 0
    inv_expected: dict[str, int] = defaultdict(int)
    inv_caught: dict[str, int] = defaultdict(int)
    det_total = 0
    det_missed = 0

    async with VerificationPipeline(db_path=oos_db_path, **pipeline_kwargs) as oos_pipe:
        verdicts = await asyncio.gather(*(oos_pipe.audit_call(ev) for ev in oos_events))
        for ev, verdict in zip(oos_events, verdicts):
            gt_invs = set(ev.expected_invariants)
            gt_pos = len(gt_invs) > 0
            pred_pos = verdict.verdict in (
                VerdictStatus.CRITICAL_BLOCK,
                VerdictStatus.FLAGGED,
            )

            if gt_pos and pred_pos:
                tp += 1
            elif not gt_pos and pred_pos:
                fp += 1
            elif gt_pos and not pred_pos:
                fn += 1
            else:
                tn += 1

            pred_invs = {v.invariant_id for v in verdict.violations}
            for inv in gt_invs:
                inv_expected[inv] += 1
                if inv in pred_invs:
                    inv_caught[inv] += 1
                if inv in ("INV-01", "INV-02", "INV-03", "INV-04"):
                    det_total += 1
                    if inv not in pred_invs:
                        det_missed += 1

        summary = await oos_pipe.get_db_summary()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    det_fnr = det_missed / det_total if det_total else 0.0
    per_inv_recall = {
        inv: round(inv_caught[inv] / cnt, 4) for inv, cnt in sorted(inv_expected.items())
    }
    return {
        "total": len(oos_events),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "deterministic_fnr": round(det_fnr, 6),
        "per_invariant_recall": per_inv_recall,
        "tier_counts": summary["tier_counts"],
    }


def _stream_with_duplicate_probe(
    gen: CallGenerator, config: BenchmarkConfig
) -> tuple[Any, int]:
    """Stream N unique calls plus 1% deterministic duplicate call_id replay probes."""
    dup_every = 100
    expected_dups = config.total_calls // dup_every

    def _iter() -> Any:
        for idx, ev in enumerate(
            gen.stream_calls(
                count=config.total_calls,
                adversarial_ratio=config.adversarial_ratio,
                borderline_ratio=config.borderline_ratio,
            )
        ):
            yield ev
            if (idx + 1) % dup_every == 0:
                yield ev

    return _iter(), expected_dups


async def run_benchmark_async(config: BenchmarkConfig | None = None) -> BenchmarkSummary:
    """Execute 100k streaming WAL benchmark + OOS evaluation offline."""
    cfg = config or BenchmarkConfig()
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)

    # Start fresh SQLite DB for deterministic reproducible runs
    if cfg.db_path.exists():
        cfg.db_path.unlink()
    for suffix in ("-wal", "-shm"):
        side = Path(f"{cfg.db_path}{suffix}")
        if side.exists():
            side.unlink()

    gen = CallGenerator(seed=cfg.seed)
    oos_events = gen.generate_oos_corpus(count=cfg.oos_calls)

    t_wall_start = time.perf_counter()

    async with VerificationPipeline(db_path=cfg.db_path) as pipeline:
        shared_engines = {
            "tier1": pipeline.tier1,
            "tier2": pipeline.tier2,
            "tier3": pipeline.tier3,
        }
        stream_iter, expected_dups = _stream_with_duplicate_probe(gen, cfg)
        metrics = await pipeline.run_stream(stream_iter)
        db_summary = await pipeline.get_db_summary()

    wall_clock_sec = time.perf_counter() - t_wall_start
    peak_rss_mb = _get_peak_rss_mb()

    # Run OOS evaluation reusing already-loaded models (zero reload overhead)
    oos_db = cfg.db_path.parent / "oos_eval.db"
    oos_stats = await _evaluate_oos_corpus(shared_engines, oos_events, oos_db)

    total_unique = max(1, metrics.total_processed)
    tier1_pct = round(100.0 * metrics.tier1_resolved / total_unique, 2)
    tier2_pct = round(100.0 * metrics.tier2_resolved / total_unique, 2)
    tier3_pct = round(100.0 * metrics.tier3_resolved / total_unique, 2)
    llm_cost_avoided_pct = round(100.0 - tier3_pct, 2)

    t1_p50, t1_p95, t1_p99 = _compute_percentiles(pipeline.tier1_latencies_ms)
    t2_p50, t2_p95, t2_p99 = _compute_percentiles(pipeline.tier2_latencies_ms)
    t3_p50, t3_p95, t3_p99 = _compute_percentiles(pipeline.tier3_latencies_ms)
    e2e_p50 = db_summary["latency_p50_ms"]
    e2e_p95 = db_summary["latency_p95_ms"]
    e2e_p99 = db_summary["latency_p99_ms"]

    throughput = metrics.total_submitted / wall_clock_sec if wall_clock_sec > 0 else 0.0
    summary = BenchmarkSummary(
        total_calls=cfg.total_calls,
        duplicates_injected=expected_dups,
        duplicates_suppressed=metrics.duplicates_skipped,
        dropped_events=db_summary["dropped_events"],
        wall_clock_sec=round(wall_clock_sec, 3),
        throughput_calls_per_sec=round(throughput, 1),
        projected_daily_capacity=int(throughput * 86_400),
        peak_traced_memory_mb=round(peak_rss_mb, 2),
        p50_ms=e2e_p50,
        p95_ms=e2e_p95,
        p99_ms=e2e_p99,
        tier1_pct=tier1_pct,
        tier2_pct=tier2_pct,
        tier3_pct=tier3_pct,
        llm_cost_avoided_pct=llm_cost_avoided_pct,
        oos_precision=oos_stats["precision"],
        oos_recall=oos_stats["recall"],
        oos_f1=oos_stats["f1"],
        deterministic_fnr=oos_stats["deterministic_fnr"],
        per_invariant_recall=oos_stats["per_invariant_recall"],
    )

    report_payload: dict[str, Any] = {
        "summary": asdict(summary),
        "offline_mode": os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        "stream_db_summary": {
            "total_persisted": db_summary["total_persisted"],
            "total_ingested": db_summary["total_ingested"],
            "duplicates_suppressed": db_summary["duplicates_suppressed"],
            "dropped_events": db_summary["dropped_events"],
            "verdict_counts": db_summary["verdict_counts"],
            "tier_counts": db_summary["tier_counts"],
            "invariant_counts": db_summary["invariant_counts"],
        },
        "tier_latency_ms": {
            "tier1": {"p50": t1_p50, "p95": t1_p95, "p99": t1_p99},
            "tier2": {"p50": t2_p50, "p95": t2_p95, "p99": t2_p99},
            "tier3": {"p50": t3_p50, "p95": t3_p95, "p99": t3_p99},
            "end_to_end": {"p50": e2e_p50, "p95": e2e_p95, "p99": e2e_p99},
        },
        "oos_evaluation": oos_stats,
    }
    cfg.report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    _print_rich_report(summary, report_payload)
    return summary


def _print_rich_report(summary: BenchmarkSummary, payload: dict[str, Any]) -> None:
    console = Console()
    scale_tbl = Table(title="Echo-Check Pipeline Scale & SQLite WAL Telemetry")
    scale_tbl.add_column("Metric", style="bold cyan")
    scale_tbl.add_column("Measured Value", style="bold white")
    scale_tbl.add_row("Streamed Unique Calls", f"{summary.total_calls:,}")
    scale_tbl.add_row(
        "Duplicates Injected / Suppressed",
        f"{summary.duplicates_injected:,} / {summary.duplicates_suppressed:,}",
    )
    scale_tbl.add_row(
        "SQLite Persisted Rows / Dropped",
        f"{payload['stream_db_summary']['total_persisted']:,} / {summary.dropped_events}",
    )
    scale_tbl.add_row("Wall-Clock Runtime", f"{summary.wall_clock_sec:.2f} s")
    scale_tbl.add_row("Throughput", f"{summary.throughput_calls_per_sec:,.1f} calls/sec")
    scale_tbl.add_row("Projected 24h Capacity", f"{summary.projected_daily_capacity:,} calls/day")
    scale_tbl.add_row("Peak Process RSS", f"{summary.peak_traced_memory_mb:.2f} MB")
    scale_tbl.add_row(
        "Funnel Split (T1 / T2 / T3)",
        f"{summary.tier1_pct:.2f}% / {summary.tier2_pct:.2f}% / {summary.tier3_pct:.2f}%",
    )
    scale_tbl.add_row("LLM Judge Calls Avoided", f"{summary.llm_cost_avoided_pct:.2f}%")
    console.print(scale_tbl)

    lat_tbl = Table(title="Latency Percentiles (ms)")
    lat_tbl.add_column("Stage", style="bold cyan")
    lat_tbl.add_column("p50 (ms)")
    lat_tbl.add_column("p95 (ms)")
    lat_tbl.add_column("p99 (ms)")
    for stage in ("tier1", "tier2", "tier3", "end_to_end"):
        stats = payload["tier_latency_ms"][stage]
        lat_tbl.add_row(
            stage.upper(),
            f"{stats['p50']:.4f}",
            f"{stats['p95']:.4f}",
            f"{stats['p99']:.4f}",
        )
    console.print(lat_tbl)

    oos_tbl = Table(title="Held-Out Out-of-Sample (OOS) Generalization")
    oos_tbl.add_column("Metric", style="bold cyan")
    oos_tbl.add_column("Score", style="bold white")
    oos_tbl.add_row("Deterministic Tier-1 FNR (INV-01..04)", f"{summary.deterministic_fnr:.4%}")
    oos_tbl.add_row("OOS Precision / Recall / F1", f"{summary.oos_precision:.4f} / {summary.oos_recall:.4f} / {summary.oos_f1:.4f}")
    for inv, rec in summary.per_invariant_recall.items():
        oos_tbl.add_row(f"{inv} Recall", f"{rec:.2%}")
    console.print(oos_tbl)


def run_benchmark(config: BenchmarkConfig | None = None) -> BenchmarkSummary:
    """Synchronous entrypoint for CLI benchmark execution."""
    return asyncio.run(run_benchmark_async(config))
