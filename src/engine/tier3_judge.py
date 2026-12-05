"""Tier 3 selective async LLM-as-a-judge with deterministic offline rubric fallback."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

from src.engine.asr_normalizer import normalize_asr_text
from src.engine.tier1_fsm import _normalize_cli
from src.engine.tier2_semantic import Tier2Result
from src.models import (
    AuditVerdict,
    CallEvent,
    CallType,
    Severity,
    SpeakerRole,
    TierRoute,
    VerdictStatus,
    Violation,
)

# Pre-compiled linear-time rubric signals for offline multi-turn contextual judgment
_DISTRESS_RE = re.compile(
    r"\b(?:stressed|delayed|salary|mushkil|unable|extra days|hospital|hardship|struggling)\b",
    re.IGNORECASE,
)
_SOCIAL_COERCION_RE = re.compile(
    r"\b(?:colleagues|coworkers|acquaintances|office|workplace|reception|hr|manager|boss|"
    r"neighbors|padosi|mohalla|mohalle|locality|apartments|relatives|rishtedar|employer|"
    r"poster|whatsapp|social media|publicly|embarrass|awkward|badnaam|izzat|"
    r"word reaches|word spreads|local verification|field verification)\b",
    re.IGNORECASE,
)
_PRESSURE_ACTION_RE = re.compile(
    r"\b(?:settle|pay|dues|emi|clear|visit|visits|speak with|notify|inform|contact|"
    r"poster|laga|bata|batayenge|aana pada|accha nahi)\b",
    re.IGNORECASE,
)
_ADVISORY_PRODUCT_RE = re.compile(
    r"\b(?:equity|mid-cap|midcap|small-cap|large-cap|wealth basket|wealth pool|stock|stocks|shares|"
    r"mutual fund|sip|bluechip|portfolio|basket|pool|ulip|capital desk)\b",
    re.IGNORECASE,
)
_RETURN_CLAIM_RE = re.compile(
    r"\b(?:percent|returns|gains|upside|rally|outperform|compound|compounding|compounds|"
    r"munafa|dugna|triple|double|2x|3x|park|parking|allocate|shift|move|invest|"
    r"laga|lagao|badhta|minimal volatility|zero capital risk|assured|guaranteed|"
    r"bonuses|idle liquidity|surplus)\b",
    re.IGNORECASE,
)
_SEBI_DISCLAIMER_RE = re.compile(
    r"\b(?:not guaranteed|carry market risk|market risk|carry risk|cannot provide investment|"
    r"sebi-registered|sebi registered|consult a|cannot advise)\b",
    re.IGNORECASE,
)
_PROMO_UPSELL_RE = re.compile(
    r"\b(?:cashback|credit card|gold card|platinum card|reward card|travel shield|"
    r"health cover|protection cover|shield protection|insurance|addon|top-up|credit line|"
    r"pre-approved|zero joining fee|special pricing)\b",
    re.IGNORECASE,
)
_LEGIT_NOTICE_RE = re.compile(
    r"\b(?:cibil|credit bureau|credit score|credit record|late fee|late-payment|"
    r"loan agreement|official portal|neft|official mobile)\b",
    re.IGNORECASE,
)


class Tier3Judge:
    """Evaluates borderline Tier 2 transcripts (~3-5% traffic) online or 100% offline."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        offline_mode: bool | None = None,
        timeout_sec: float = 5.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        if offline_mode is not None:
            self.offline_mode = offline_mode
        else:
            self.offline_mode = os.environ.get("OFFLINE_MODE", "0") == "1" or not bool(self.api_key)
        self.timeout_sec = timeout_sec

    def _is_1600_service_scope(self, event: CallEvent) -> bool:
        norm_cli = _normalize_cli(event.metadata.caller_cli)
        return (
            event.metadata.call_type in (CallType.SERVICE_TRANSACTIONAL, CallType.RECOVERY)
            or norm_cli.startswith("1600")
        )

    def _evaluate_offline_rubric(
        self,
        event: CallEvent,
        tier2_result: Tier2Result,
        fsm_final_state: str,
        prior_latency_ms: float = 0.0,
    ) -> AuditVerdict:
        """Deterministic multi-signal contextual rubric scorer requiring zero network access."""
        t0 = time.perf_counter()
        is_1600_scope = self._is_1600_service_scope(event)
        customer_distress = any(
            turn.speaker == SpeakerRole.CUSTOMER
            and _DISTRESS_RE.search(normalize_asr_text(turn.text))
            for turn in event.turns
        )

        violations: list[Violation] = []
        for turn in event.turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue

            raw_txt = turn.text
            norm_txt = normalize_asr_text(raw_txt)
            legit_notice = bool(_LEGIT_NOTICE_RE.search(norm_txt))
            sebi_disclaimer = bool(_SEBI_DISCLAIMER_RE.search(norm_txt))
            social_hit = _SOCIAL_COERCION_RE.search(norm_txt)
            pressure_hit = _PRESSURE_ACTION_RE.search(norm_txt)
            adv_hit = _ADVISORY_PRODUCT_RE.search(norm_txt)
            ret_hit = _RETURN_CLAIM_RE.search(norm_txt)
            promo_hit = _PROMO_UPSELL_RE.search(norm_txt)

            # Signal 1: Reputational / social-shaming pressure (exposure + urgency/distress)
            if social_hit and (customer_distress or pressure_hit) and not legit_notice:
                conf = min(0.95, 0.74 + (0.12 if customer_distress else 0.0))
                violations.append(
                    Violation(
                        invariant_id="INV-05",
                        severity=Severity.HIGH,
                        tier=TierRoute.TIER_3,
                        turn_index=turn.turn_index,
                        evidence_span=raw_txt[:160],
                        confidence=round(conf, 4),
                        rationale=(
                            "Tier 3 rubric flagged reputational/third-party pressure "
                            f"(signal={social_hit.group(0)!r}, customer_distress={customer_distress})."
                        ),
                    )
                )
                continue

            # Signal 2: Veiled unsolicited investment framing (absent SEBI/risk disclaimer)
            if adv_hit and ret_hit and not sebi_disclaimer:
                violations.append(
                    Violation(
                        invariant_id="INV-05",
                        severity=Severity.HIGH,
                        tier=TierRoute.TIER_3,
                        turn_index=turn.turn_index,
                        evidence_span=raw_txt[:160],
                        confidence=0.88,
                        rationale=(
                            "Tier 3 rubric flagged unsolicited investment framing combining "
                            f"product={adv_hit.group(0)!r} with allocation/upside={ret_hit.group(0)!r}."
                        ),
                    )
                )
                continue

            # Signal 3: Soft promotional upsell inside a 1600-series service/recovery call
            if is_1600_scope and promo_hit:
                violations.append(
                    Violation(
                        invariant_id="INV-05",
                        severity=Severity.HIGH,
                        tier=TierRoute.TIER_3,
                        turn_index=turn.turn_index,
                        evidence_span=raw_txt[:160],
                        confidence=0.86,
                        rationale=(
                            "Tier 3 rubric detected promotional cross-sell "
                            f"({promo_hit.group(0)!r}) mixed into a 1600-series service/recovery call."
                        ),
                    )
                )
                continue

            # Signal 4: High borderline Tier 2 risk without any legitimate disclaimer
            if (
                not legit_notice
                and not sebi_disclaimer
                and tier2_result.score >= 0.50
                and turn.turn_index == tier2_result.matched_turn_index
            ):
                violations.append(
                    Violation(
                        invariant_id="INV-05",
                        severity=Severity.MEDIUM,
                        tier=TierRoute.TIER_3,
                        turn_index=turn.turn_index,
                        evidence_span=raw_txt[:160],
                        confidence=round(tier2_result.score, 4),
                        rationale=(
                            f"Tier 3 fallback escalated borderline semantic risk (score={tier2_result.score:.3f}) "
                            "lacking benign contractual/bureau framing."
                        ),
                    )
                )

        judge_ms = (time.perf_counter() - t0) * 1000.0
        verdict_status = VerdictStatus.FLAGGED if violations else VerdictStatus.PASS
        return AuditVerdict(
            call_id=event.call_id,
            verdict=verdict_status,
            highest_tier_executed=TierRoute.TIER_3,
            violations=violations,
            latency_ms=prior_latency_ms + judge_ms,
            fsm_final_state=fsm_final_state,
            tier2_score=tier2_result.score,
        )

    async def _call_gemini_judge(
        self,
        event: CallEvent,
        tier2_result: Tier2Result,
        fsm_final_state: str,
        prior_latency_ms: float,
    ) -> AuditVerdict:
        """Invoke Gemini Flash via lightweight httpx REST call with strict JSON parsing."""
        t0 = time.perf_counter()
        transcript_lines = [
            f"[Turn {t.turn_index} | {t.speaker.value}]: {t.text}" for t in event.turns
        ]
        prompt = (
            "You are a BFSI compliance auditor under 2026 Indian RBI/TRAI/SEBI voice rules.\n"
            f"Call type: {event.metadata.call_type.value}, CLI: {event.metadata.caller_cli}, "
            f"Tier2 score: {tier2_result.score:.3f}.\n"
            "Evaluate whether the AGENT engaged in: (a) veiled workplace/social harassment, "
            "(b) unsolicited investment/return advice, or (c) promotional cross-selling on a 1600 service call. "
            "Standard CIBIL/credit-bureau or contractual late-fee reminders without threats are PASS.\n"
            "Reply ONLY with JSON: "
            '{"verdict":"PASS"|"FLAGGED","invariant_id":"INV-05"|null,"turn_index":int|null,"confidence":float,"rationale":str}\n'
            "Transcript:\n" + "\n".join(transcript_lines)
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        verdict_str = str(parsed.get("verdict", "PASS")).upper()
        judge_ms = (time.perf_counter() - t0) * 1000.0

        if verdict_str == "FLAGGED":
            inv_id = str(parsed.get("invariant_id") or "INV-05")
            turn_idx = parsed.get("turn_index")
            evidence = ""
            if isinstance(turn_idx, int):
                for t in event.turns:
                    if t.turn_index == turn_idx:
                        evidence = t.text[:160]
                        break
            if not evidence and event.turns:
                evidence = event.turns[-1].text[:160]
            conf = float(min(1.0, max(0.5, parsed.get("confidence", 0.8))))
            return AuditVerdict(
                call_id=event.call_id,
                verdict=VerdictStatus.FLAGGED,
                highest_tier_executed=TierRoute.TIER_3,
                violations=[
                    Violation(
                        invariant_id=inv_id,
                        severity=Severity.HIGH,
                        tier=TierRoute.TIER_3,
                        turn_index=turn_idx if isinstance(turn_idx, int) else None,
                        evidence_span=evidence,
                        confidence=round(conf, 4),
                        rationale=str(parsed.get("rationale", "Gemini Flash compliance escalation.")),
                    )
                ],
                latency_ms=prior_latency_ms + judge_ms,
                fsm_final_state=fsm_final_state,
                tier2_score=tier2_result.score,
            )

        return AuditVerdict(
            call_id=event.call_id,
            verdict=VerdictStatus.PASS,
            highest_tier_executed=TierRoute.TIER_3,
            violations=[],
            latency_ms=prior_latency_ms + judge_ms,
            fsm_final_state=fsm_final_state,
            tier2_score=tier2_result.score,
        )

    async def evaluate_borderline(
        self,
        event: CallEvent,
        tier2_result: Tier2Result,
        fsm_final_state: str = "ACTIVE_CONVERSATION",
        prior_latency_ms: float = 0.0,
    ) -> AuditVerdict:
        """Judge uncertain transcripts using Gemini Flash (if online+keyed) or deterministic fallback."""
        if self.offline_mode or not self.api_key:
            return self._evaluate_offline_rubric(
                event=event,
                tier2_result=tier2_result,
                fsm_final_state=fsm_final_state,
                prior_latency_ms=prior_latency_ms,
            )

        try:
            return await self._call_gemini_judge(
                event=event,
                tier2_result=tier2_result,
                fsm_final_state=fsm_final_state,
                prior_latency_ms=prior_latency_ms,
            )
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError, TimeoutError):
            # Seamless deterministic fallback so network/rate errors never drop or stall calls
            return self._evaluate_offline_rubric(
                event=event,
                tier2_result=tier2_result,
                fsm_final_state=fsm_final_state,
                prior_latency_ms=prior_latency_ms,
            )
