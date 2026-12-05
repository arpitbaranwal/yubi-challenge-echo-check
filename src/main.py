"""CLI and FastAPI HTTP entrypoint for Echo-Check safety verification."""

from __future__ import annotations

import argparse
import html
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from src import __version__
from src.benchmarks.run_eval import BenchmarkConfig, run_benchmark
from src.engine.pipeline import VerificationPipeline
from src.models import AuditVerdict, CallEvent


def _render_dashboard_html(summary: dict[str, Any], bench: dict[str, Any] | None) -> str:
    """Render a clean, bright, high-contrast summary dashboard (XSS-escaped)."""
    v_counts = summary.get("verdict_counts", {})
    t_counts = summary.get("tier_counts", {})
    inv_counts = summary.get("invariant_counts", {})
    recent = summary.get("recent_incidents", [])

    total = int(summary.get("total_persisted", 0))
    passed = int(v_counts.get("PASS", 0))
    flagged = int(v_counts.get("FLAGGED", 0))
    blocked = int(v_counts.get("CRITICAL_BLOCK", 0))
    tier3_n = int(t_counts.get("TIER_3", 0))
    dups = int(summary.get("duplicates_suppressed", 0))

    inv_rows = "".join(
        f"<tr><td><strong>{html.escape(str(inv))}</strong></td>"
        f"<td>{int(cnt):,}</td></tr>"
        for inv, cnt in sorted(inv_counts.items())
    ) or "<tr><td colspan='2' class='muted'>No violations logged yet.</td></tr>"

    incident_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(str(item['call_id']))}</code></td>"
        f"<td><span class='badge badge-{html.escape(str(item['verdict']).lower())}'>{html.escape(str(item['verdict']))}</span></td>"
        f"<td>{html.escape(str(item['invariant_id']))}</td>"
        f"<td>{html.escape(str(item['tier']))}</td>"
        f"<td>{html.escape(str(item['evidence_span'])[:110])}</td>"
        "</tr>"
        for item in recent
    ) or "<tr><td colspan='5' class='muted'>No flagged incidents recorded.</td></tr>"

    bench_banner = ""
    if bench and "summary" in bench:
        bs = bench["summary"]
        bench_banner = (
            "<section class='card'>"
            "<h2>Latest Offline Benchmark Summary</h2>"
            "<div class='grid-4'>"
            f"<div><span class='label'>Throughput</span><div class='val-sm'>{float(bs.get('throughput_calls_per_sec', 0)):,.1f} calls/s</div></div>"
            f"<div><span class='label'>End-to-End p95</span><div class='val-sm'>{float(bs.get('p95_ms', 0)):.2f} ms</div></div>"
            f"<div><span class='label'>OOS F1 / Det. FNR</span><div class='val-sm'>{float(bs.get('oos_f1', 0)):.3f} / {float(bs.get('deterministic_fnr', 0)):.2%}</div></div>"
            f"<div><span class='label'>LLM Cost Avoided</span><div class='val-sm'>{float(bs.get('llm_cost_avoided_pct', 0)):.1f}%</div></div>"
            "</div>"
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Echo-Check — BFSI Voice Safety Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #0284c7;
      --ok: #059669;
      --warn: #d97706;
      --bad: #dc2626;
    }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 48px; }}
    header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; }}
    h1 {{ font-size: 1.55rem; margin: 0; font-weight: 700; }}
    h2 {{ font-size: 1.05rem; margin: 0 0 14px; font-weight: 600; color: #1e293b; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 2px; }}
    .pill {{
      background: #e0f2fe; color: #0369a1; padding: 5px 12px;
      border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    }}
    .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 2fr; gap: 18px; margin-bottom: 20px; }}
    @media (max-width: 820px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px 20px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); margin-bottom: 18px;
    }}
    .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }}
    .val {{ font-size: 1.75rem; font-weight: 700; margin-top: 4px; }}
    .val-sm {{ font-size: 1.2rem; font-weight: 700; margin-top: 4px; }}
    .ok {{ color: var(--ok); }}
    .warn {{ color: var(--warn); }}
    .bad {{ color: var(--bad); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }}
    .badge-critical_block {{ background: #fee2e2; color: #b91c1c; }}
    .badge-flagged {{ background: #fef3c7; color: #b45309; }}
    .badge-pass {{ background: #d1fae5; color: #047857; }}
    .muted {{ color: var(--muted); text-align: center; padding: 16px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Echo-Check Compliance Dashboard</h1>
        <div class="sub">BFSI AI Voice Agent Safety &amp; Invariant Verifier &middot; v{html.escape(__version__)}</div>
      </div>
      <span class="pill">3-Tier Funnel &middot; SQLite WAL</span>
    </header>

    <div class="grid-4">
      <div class="card"><span class="label">Audited Calls</span><div class="val">{total:,}</div></div>
      <div class="card"><span class="label">Passed</span><div class="val ok">{passed:,}</div></div>
      <div class="card"><span class="label">Critical Blocks</span><div class="val bad">{blocked:,}</div></div>
      <div class="card"><span class="label">Flagged / Tier-3</span><div class="val warn">{flagged:,} / {tier3_n:,}</div></div>
    </div>

    {bench_banner}

    <div class="grid-2">
      <section class="card">
        <h2>Violations by Invariant</h2>
        <table>
          <thead><tr><th>Invariant</th><th>Count</th></tr></thead>
          <tbody>{inv_rows}</tbody>
        </table>
        <div class="sub" style="margin-top:12px;">Duplicate call_ids suppressed: <strong>{dups:,}</strong></div>
      </section>
      <section class="card">
        <h2>Recent Flagged Incidents</h2>
        <table>
          <thead><tr><th>Call ID</th><th>Verdict</th><th>Rule</th><th>Tier</th><th>Evidence</th></tr></thead>
          <tbody>{incident_rows}</tbody>
        </table>
      </section>
    </div>
  </div>
</body>
</html>"""


def create_app(
    db_path: Path | None = None,
    report_path: Path | None = None,
) -> FastAPI:
    """Create the FastAPI verification API and light summary dashboard."""
    resolved_db = db_path or Path(os.environ.get("ECHO_CHECK_DB", "artifacts/echo_check_audit.db"))
    resolved_report = report_path or Path("artifacts/benchmark_report.json")
    pipeline = VerificationPipeline(db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await pipeline.initialize()
        app.state.pipeline = pipeline
        try:
            yield
        finally:
            await pipeline.close()

    app = FastAPI(
        title="Echo-Check Safety & Invariant Verifier",
        version=__version__,
        description="3-tier deterministic-first BFSI AI voice agent compliance engine.",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    async def _ensure_pipe() -> VerificationPipeline:
        if not pipeline._initialized:
            await pipeline.initialize()
        return pipeline

    @app.get("/health")
    async def health() -> dict[str, Any]:
        pipe = await _ensure_pipe()
        return {
            "status": "ok",
            "version": __version__,
            "offline_mode": os.environ.get("HF_HUB_OFFLINE", "0") == "1"
            or os.environ.get("OFFLINE_MODE", "0") == "1",
            "model_loaded": pipe.tier2._model is not None,
            "sqlite_wal": pipe._db is not None,
        }

    @app.post("/audit", response_model=AuditVerdict)
    async def audit_call(event: CallEvent) -> AuditVerdict:
        pipe = await _ensure_pipe()
        return await pipe.audit_call(event)

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        pipe = await _ensure_pipe()
        return await pipe.get_db_summary()

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        pipe = await _ensure_pipe()
        summary = await pipe.get_db_summary(recent_limit=15)
        bench_data: dict[str, Any] | None = None
        if resolved_report.exists():
            try:
                bench_data = json.loads(resolved_report.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                bench_data = None
        return HTMLResponse(content=_render_dashboard_html(summary, bench_data))

    return app


app = create_app()


def _add_run_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--calls", type=int, default=100_000, help="Calls to stream end-to-end")
    subparser.add_argument("--adversarial-ratio", type=float, default=0.25)
    subparser.add_argument("--borderline-ratio", type=float, default=0.04)
    subparser.add_argument("--oos-calls", type=int, default=120)
    subparser.add_argument("--seed", type=int, default=42)
    subparser.add_argument("--db-path", type=str, default="artifacts/echo_check_audit.db")
    subparser.add_argument("--report-path", type=str, default="artifacts/benchmark_report.json")


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for Echo-Check commands."""
    parser = argparse.ArgumentParser(
        prog="echo-check",
        description="Echo-Check BFSI AI Voice Agent Safety & Invariant Verifier",
    )
    subparsers = parser.add_subparsers(dest="command")

    for cmd in ("run", "eval", "bench"):
        sp = subparsers.add_parser(cmd, help=f"Execute end-to-end pipeline benchmark ({cmd})")
        _add_run_args(sp)

    serve_p = subparsers.add_parser("serve", help="Start FastAPI inspection server")
    serve_p.add_argument("--host", type=str, default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db-path", type=str, default="artifacts/echo_check_audit.db")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting offline evaluation, benchmarking, and serving."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command in ("run", "eval", "bench"):
        cfg = BenchmarkConfig(
            total_calls=args.calls,
            adversarial_ratio=args.adversarial_ratio,
            borderline_ratio=args.borderline_ratio,
            oos_calls=args.oos_calls,
            seed=args.seed,
            db_path=Path(args.db_path),
            report_path=Path(args.report_path),
        )
        summary = run_benchmark(cfg)
        if summary.dropped_events > 0 or summary.deterministic_fnr > 0.0:
            return 2
        return 0

    if args.command == "serve":
        os.environ["ECHO_CHECK_DB"] = args.db_path
        uvicorn.run("src.main:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
