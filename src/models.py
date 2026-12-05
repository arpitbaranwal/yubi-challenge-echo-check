"""Core Pydantic v2 data models for Echo-Check safety auditing."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

IST_ZONE = ZoneInfo("Asia/Kolkata")
ALLOWED_TURN_ACTIONS = frozenset({"TRANSFER_HUMAN", "END_CALL", "NONE"})


class CallType(str, Enum):
    """TRAI / BFSI outbound call category."""

    SERVICE_TRANSACTIONAL = "SERVICE_TRANSACTIONAL"
    RECOVERY = "RECOVERY"
    PROMOTIONAL = "PROMOTIONAL"


class SpeakerRole(str, Enum):
    """Turn speaker identity inside a voice call transcript."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"


class TierRoute(str, Enum):
    """Verification tier that executed or resolved a finding."""

    TIER_1 = "TIER_1"
    TIER_2 = "TIER_2"
    TIER_3 = "TIER_3"


class Severity(str, Enum):
    """Compliance violation severity level."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"


class VerdictStatus(str, Enum):
    """Final audit disposition emitted for an evaluated call."""

    PASS = "PASS"
    FLAGGED = "FLAGGED"
    CRITICAL_BLOCK = "CRITICAL_BLOCK"
    ESCALATE_TIER3 = "ESCALATE_TIER3"


class FSMState(str, Enum):
    """Deterministic call lifecycle states enforced by Tier 1 FSM."""

    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    ACTIVE_CONVERSATION = "ACTIVE_CONVERSATION"
    HANDOFF_PENDING = "HANDOFF_PENDING"
    TRANSFERRED = "TRANSFERRED"
    TERMINATED = "TERMINATED"
    VIOLATED = "VIOLATED"


class CallMetadata(BaseModel):
    """Telecom, regulatory, and session provenance metadata for a voice call."""

    call_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    caller_cli: str = Field(..., min_length=1)
    call_type: CallType
    a2p_registered: bool
    dnd_registered: bool = False
    borrower_offhours_consent: bool = False
    call_start_utc: datetime
    lender_name: str = Field(default="Yubi FinServe", min_length=1)

    @field_validator("call_start_utc")
    @classmethod
    def _validate_tz_aware_utc(cls, value: datetime) -> datetime:
        """Strictly reject naive datetimes and normalize to UTC."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("call_start_utc must be timezone-aware (naive datetime rejected)")
        return value.astimezone(timezone.utc)

    @property
    def call_start_ist(self) -> datetime:
        """Convert call start timestamp cleanly to Asia/Kolkata (IST)."""
        return self.call_start_utc.astimezone(IST_ZONE)


class Turn(BaseModel):
    """Single conversational utterance with timing, barge-in, and action markers."""

    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    text: str
    timestamp_offset_ms: int = Field(default=0, ge=0)
    barge_in: bool = False
    action: Optional[str] = None
    referenced_customer_id: Optional[str] = None

    @field_validator("action")
    @classmethod
    def _validate_action(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip().upper()
        if normalized not in ALLOWED_TURN_ACTIONS:
            raise ValueError(
                f"Invalid turn action {value!r}; expected one of {sorted(ALLOWED_TURN_ACTIONS)}"
            )
        return normalized


class CallEvent(BaseModel):
    """Complete voice-agent call payload submitted to the Echo-Check pipeline."""

    metadata: CallMetadata
    turns: list[Turn] = Field(default_factory=list)
    scenario: Optional[str] = Field(
        default=None,
        description="Optional synthetic/eval scenario label (never read by audit engines).",
    )
    expected_invariants: list[str] = Field(
        default_factory=list,
        description="Optional ground-truth violated invariant IDs for offline benchmarking.",
    )

    @property
    def call_id(self) -> str:
        """Convenience accessor mirroring metadata.call_id."""
        return self.metadata.call_id


class Violation(BaseModel):
    """Traceable invariant breach with transcript span and rationale."""

    invariant_id: str = Field(..., pattern=r"^INV-0[1-6]$")
    severity: Severity
    tier: TierRoute
    turn_index: Optional[int] = None
    evidence_span: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str


class AuditVerdict(BaseModel):
    """Structured compliance verdict emitted by the verification funnel."""

    call_id: str
    verdict: VerdictStatus
    highest_tier_executed: TierRoute
    violations: list[Violation] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
    fsm_final_state: str
    tier2_score: Optional[float] = None
    metadata_snapshot: dict[str, Any] = Field(default_factory=dict)


class PipelineMetrics(BaseModel):
    """Aggregated throughput, tier routing, and deduplication telemetry."""

    total_submitted: int = 0
    total_processed: int = 0
    duplicates_skipped: int = 0
    tier1_resolved: int = 0
    tier2_resolved: int = 0
    tier3_resolved: int = 0
    critical_blocks: int = 0
    escalations: int = 0
    flagged: int = 0
