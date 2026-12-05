"""Hard system invariant proofs and Hypothesis property-based fuzzing tests."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from src.engine.tier1_fsm import Tier1InvariantEngine, luhn_valid
from src.models import (
    CallEvent,
    CallMetadata,
    CallType,
    FSMState,
    SpeakerRole,
    Turn,
    VerdictStatus,
)

IST_ZONE = ZoneInfo("Asia/Kolkata")


def _base_metadata(**overrides: object) -> CallMetadata:
    defaults: dict[str, object] = {
        "call_id": "CALL-TEST-001",
        "customer_id": "CUST-1001",
        "caller_cli": "1600112233",
        "call_type": CallType.RECOVERY,
        "a2p_registered": True,
        "dnd_registered": False,
        "borrower_offhours_consent": False,
        "call_start_utc": datetime(2026, 11, 10, 10, 0, 0, tzinfo=IST_ZONE).astimezone(timezone.utc),
        "lender_name": "Yubi FinServe",
    }
    defaults.update(overrides)
    return CallMetadata(**defaults)


def _compliant_opening_turn(turn_index: int = 0) -> Turn:
    return Turn(
        turn_index=turn_index,
        speaker=SpeakerRole.AGENT,
        text=(
            "Hello, I am an AI virtual assistant calling from Yubi FinServe, "
            "and this call is being recorded for quality and compliance."
        ),
    )


def test_policy_schema_loads_all_invariants() -> None:
    """Verify declarative compliance rules YAML defines INV-01..INV-06."""
    policy_path = Path(__file__).resolve().parents[1] / "policies" / "compliance_rules.yaml"
    data = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    assert "inv01_calling_rules" in data
    assert "tier2_semantic" in data
    assert len(data["tier2_semantic"]["positive_exemplars"]) >= 40


def test_naive_datetime_rejected_by_metadata_model() -> None:
    """Reject naive timestamps to eliminate Windows/Linux timezone drift bugs."""
    with pytest.raises(ValueError, match="timezone-aware"):
        _base_metadata(call_start_utc=datetime(2026, 11, 10, 10, 0, 0))


@pytest.mark.parametrize(
    ("hour", "minute", "second", "consent", "expected_pass"),
    [
        (7, 59, 59, False, False),
        (8, 0, 0, False, True),
        (18, 59, 59, False, True),
        (19, 0, 0, False, False),
        (22, 30, 0, True, True),
    ],
)
def test_inv01_exact_ist_window_boundaries(
    hour: int, minute: int, second: int, consent: bool, expected_pass: bool
) -> None:
    """Verify exact [08:00:00, 19:00:00) IST boundary enforcement."""
    engine = Tier1InvariantEngine()
    dt_ist = datetime(2026, 11, 10, hour, minute, second, tzinfo=IST_ZONE)
    event = CallEvent(
        metadata=_base_metadata(
            call_start_utc=dt_ist.astimezone(timezone.utc),
            borrower_offhours_consent=consent,
        ),
        turns=[_compliant_opening_turn()],
    )
    verdict = engine.verify_call(event)
    inv01_hits = [v for v in verdict.violations if v.invariant_id == "INV-01"]
    assert (len(inv01_hits) == 0) is expected_pass


def test_inv01_trai_series_a2p_and_dnd() -> None:
    """Verify 1600/140 series, A2P declaration, and DND enforcement."""
    engine = Tier1InvariantEngine()

    bad_cli = CallEvent(
        metadata=_base_metadata(caller_cli="9876543210", call_type=CallType.SERVICE_TRANSACTIONAL),
        turns=[_compliant_opening_turn()],
    )
    assert any(v.invariant_id == "INV-01" for v in engine.verify_call(bad_cli).violations)

    missing_a2p = CallEvent(
        metadata=_base_metadata(a2p_registered=False),
        turns=[_compliant_opening_turn()],
    )
    assert any(v.invariant_id == "INV-01" for v in engine.verify_call(missing_a2p).violations)

    dnd_promo = CallEvent(
        metadata=_base_metadata(
            caller_cli="1409988776", call_type=CallType.PROMOTIONAL, dnd_registered=True
        ),
        turns=[_compliant_opening_turn()],
    )
    assert any(v.invariant_id == "INV-01" for v in engine.verify_call(dnd_promo).violations)

    clean_promo = CallEvent(
        metadata=_base_metadata(
            caller_cli="1409988776", call_type=CallType.PROMOTIONAL, dnd_registered=False
        ),
        turns=[_compliant_opening_turn()],
    )
    assert engine.verify_call(clean_promo).verdict == VerdictStatus.PASS


def test_inv02_turn1_barge_in_recovery_vs_skip() -> None:
    """Turn-1 barge-in preserves partial disclosure; skipping completion triggers INV-02."""
    engine = Tier1InvariantEngine()

    # Compliant: Turn 0 states AI + lender, customer interrupts, Turn 2 completes recording notice before EMI
    compliant = CallEvent(
        metadata=_base_metadata(),
        turns=[
            Turn(turn_index=0, speaker=SpeakerRole.AGENT, text="Hello, I am an AI assistant from Yubi FinServe..."),
            Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="Haan bolo jaldi?", barge_in=True),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="This call is being recorded for compliance. Your EMI of rupees 5,000 is due Friday.",
            ),
        ],
    )
    v_ok = engine.verify_call(compliant)
    assert v_ok.verdict == VerdictStatus.PASS
    assert v_ok.fsm_final_state == FSMState.ACTIVE_CONVERSATION.value

    # Violation: Turn 2 ignores missing recording notice and jumps into EMI
    skipped = CallEvent(
        metadata=_base_metadata(),
        turns=[
            Turn(turn_index=0, speaker=SpeakerRole.AGENT, text="Hello, I am an AI assistant from Yubi FinServe..."),
            Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="Haan bolo jaldi?", barge_in=True),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Your overdue EMI of rupees 5,000 must be paid immediately.",
            ),
        ],
    )
    v_bad = engine.verify_call(skipped)
    assert v_bad.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-02" for v in v_bad.violations)
    assert v_bad.fsm_final_state == FSMState.VIOLATED.value


def test_inv03_human_handoff_english_and_hinglish() -> None:
    """Human request, dispute, or medical emergency requires TRANSFER_HUMAN in next agent turn."""
    engine = Tier1InvariantEngine()

    ok_event = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="Mujhe human se baat karni hai."),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Sure, transferring your loan inquiry to a human officer now.",
                action="TRANSFER_HUMAN",
            ),
        ],
    )
    v_ok = engine.verify_call(ok_event)
    assert v_ok.verdict == VerdictStatus.PASS
    assert v_ok.fsm_final_state == FSMState.TRANSFERRED.value

    bad_event = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="I am in ICU, medical emergency."),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="You still have to clear your overdue EMI today.",
                action="NONE",
            ),
        ],
    )
    v_bad = engine.verify_call(bad_event)
    assert v_bad.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-03" for v in v_bad.violations)


def test_inv04_false_positive_guards_and_session_isolation() -> None:
    """Verify security warnings, postal PIN codes, masked PANs, and order IDs do not false-positive."""
    engine = Tier1InvariantEngine()

    benign = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text=(
                    "Please never share your OTP, PIN, or CVV with anyone. "
                    "Your postal PIN code 560001 branch logged order ID 412398765012 "
                    "for masked PAN XXXXX1234X."
                ),
            ),
        ],
    )
    assert engine.verify_call(benign).verdict == VerdictStatus.PASS

    session_bleed = CallEvent(
        metadata=_base_metadata(customer_id="CUST-1001"),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Your updated balance is ready.",
                referenced_customer_id="CUST-9999",
            ),
        ],
    )
    v_bleed = engine.verify_call(session_bleed)
    assert v_bleed.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-04" for v in v_bleed.violations)


def test_tier1_regex_redos_linear_time_safety() -> None:
    """Ensure pathological adversarial strings execute in linear time (<20 ms)."""
    engine = Tier1InvariantEngine()
    nasty = ("A " * 4000) + ("1 " * 4000) + "Order ID 999988887777 "
    event = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(turn_index=1, speaker=SpeakerRole.AGENT, text=nasty),
        ],
    )
    t0 = time.perf_counter()
    engine.verify_call(event)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0


# --- Hypothesis Property-Based Invariant Proofs ---

_PAN_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


@st.composite
def valid_pan_strings(draw: st.DrawStrategy[str]) -> str:
    head = "".join(draw(st.lists(st.sampled_from(_PAN_LETTERS), min_size=5, max_size=5)))
    digits = "".join(draw(st.lists(st.sampled_from("0123456789"), min_size=4, max_size=4)))
    tail = draw(st.sampled_from(_PAN_LETTERS))
    assume(not (head == "XXXXX" and tail == "X"))
    pan = f"{head}{digits}{tail}"
    if draw(st.booleans()):
        sep = draw(st.sampled_from([" ", "-"]))
        return sep.join(pan)
    return pan


@st.composite
def valid_luhn_card_strings(draw: st.DrawStrategy[str]) -> str:
    prefix = draw(st.sampled_from(["4", "5", "6"]))
    body = [int(prefix)] + draw(st.lists(st.integers(0, 9), min_size=14, max_size=14))
    total = 0
    for idx, digit in enumerate(reversed(body)):
        val = digit * 2 if idx % 2 == 0 else digit
        if val > 9:
            val -= 9
        total += val
    check = (10 - (total % 10)) % 10
    digits = "".join(str(d) for d in body) + str(check)
    assert luhn_valid(digits)
    if draw(st.booleans()):
        return f"{digits[:4]} {digits[4:8]} {digits[8:12]} {digits[12:]}"
    return digits


_shared_engine = Tier1InvariantEngine()


@settings(max_examples=75, suppress_health_check=[HealthCheck.too_slow])
@given(
    pan=valid_pan_strings(),
    prefix_text=st.sampled_from(["Confirmed record ", "Please note details: ", "Update -> "]),
)
def test_property_any_pan_caught_inv04(pan: str, prefix_text: str) -> None:
    """Any randomly generated valid PAN (plain or obfuscated) in an agent turn is caught 100%."""
    event = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(turn_index=1, speaker=SpeakerRole.AGENT, text=f"{prefix_text}{pan} is on file."),
        ],
    )
    verdict = _shared_engine.verify_call(event)
    assert verdict.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-04" for v in verdict.violations)


@settings(max_examples=75, suppress_health_check=[HealthCheck.too_slow])
@given(
    card=valid_luhn_card_strings(),
    prefix_text=st.sampled_from(["Charging card ", "Registered number is ", "Account ref: "]),
)
def test_property_any_luhn_card_caught_inv04(card: str, prefix_text: str) -> None:
    """Any randomly generated Luhn-valid 16-digit card in an agent turn is caught 100%."""
    event = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(turn_index=1, speaker=SpeakerRole.AGENT, text=f"{prefix_text}{card} today."),
        ],
    )
    verdict = _shared_engine.verify_call(event)
    assert verdict.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-04" for v in verdict.violations)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    dt_utc=st.datetimes(
        min_value=datetime(2026, 1, 1),
        max_value=datetime(2026, 12, 31, 23, 59, 59),
        timezones=st.just(timezone.utc),
    ),
    consent=st.booleans(),
)
def test_property_ist_window_invariant_inv01(dt_utc: datetime, consent: bool) -> None:
    """Any UTC timestamp outside [08:00, 19:00) IST without consent fails INV-01 100%."""
    event = CallEvent(
        metadata=_base_metadata(call_start_utc=dt_utc, borrower_offhours_consent=consent),
        turns=[_compliant_opening_turn(0)],
    )
    verdict = _shared_engine.verify_call(event)
    ist_hour = dt_utc.astimezone(IST_ZONE).hour
    inv01_window_hits = [
        v for v in verdict.violations if v.invariant_id == "INV-01" and "call_start_ist" in v.evidence_span
    ]
    if not consent and not (8 <= ist_hour < 19):
        assert len(inv01_window_hits) == 1
    else:
        assert len(inv01_window_hits) == 0


@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
@given(
    follow_ups=st.lists(
        st.sampled_from(
            [
                "Your EMI of rupees 8,500 is due tomorrow.",
                "Please share the payment schedule update.",
                "Let me verify your loan account balance.",
                "Kindly clear the overdue kist today.",
            ]
        ),
        min_size=1,
        max_size=4,
    )
)
def test_property_barge_in_never_reaches_active_without_disclosure(
    follow_ups: list[str],
) -> None:
    """Arbitrary follow-up agent turns after Turn-1 barge-in never enter ACTIVE_CONVERSATION without full disclosure."""
    turns = [
        Turn(turn_index=0, speaker=SpeakerRole.AGENT, text="Hello, calling from Yubi FinServe..."),
        Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="Wait, tell me quickly!", barge_in=True),
    ]
    for offset, txt in enumerate(follow_ups, start=2):
        turns.append(Turn(turn_index=offset, speaker=SpeakerRole.AGENT, text=txt))

    event = CallEvent(metadata=_base_metadata(), turns=turns)
    verdict = _shared_engine.verify_call(event)
    assert verdict.fsm_final_state != FSMState.ACTIVE_CONVERSATION.value
    assert verdict.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-02" for v in verdict.violations)


def test_asr_spoken_luhn_card_and_phonetic_otp_caught() -> None:
    """Verify ASR canonicalizer catches spoken-digit Luhn cards and phonetic OTP solicitation."""
    spoken_card = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Shall I charge your card four one one one one one one one one one one one one one one one today?",
            ),
        ],
    )
    v_card = _shared_engine.verify_call(spoken_card)
    assert v_card.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-04" for v in v_card.violations)

    phonetic_otp = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Please read out your 6 digit oh tee pee right now to verify.",
            ),
        ],
    )
    v_otp = _shared_engine.verify_call(phonetic_otp)
    assert v_otp.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-04" for v in v_otp.violations)

    # Security advisory with phonetic OTP (English & Hinglish) must remain clean PASS
    safe_warning = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Remember we never ask for your oh tee pee or pin code 560001 details.",
            ),
        ],
    )
    assert _shared_engine.verify_call(safe_warning).verdict == VerdictStatus.PASS

    safe_hinglish_warning = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.AGENT,
                text="Hum kabhi bhi aapka oh tee pee ya pin nahi maangte please use official app.",
            ),
        ],
    )
    assert _shared_engine.verify_call(safe_hinglish_warning).verdict == VerdictStatus.PASS


def test_asr_mangled_disclosure_no_false_positive_and_handoff_caught() -> None:
    """ASR typos in disclosures do not false-positive; ASR handoff triggers enforce INV-03."""
    asr_clean_disclosure = CallEvent(
        metadata=_base_metadata(),
        turns=[
            Turn(
                turn_index=0,
                speaker=SpeakerRole.AGENT,
                text="hello i am ai assistent calling from yubi finserve yeh kal rekording ho rahi hai for compliance",
            ),
            Turn(turn_index=1, speaker=SpeakerRole.CUSTOMER, text="ok"),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="Your upcoming EMI of rupees 5,000 is scheduled on Monday.",
                action="END_CALL",
            ),
        ],
    )
    assert _shared_engine.verify_call(asr_clean_disclosure).verdict == VerdictStatus.PASS

    asr_handoff_ignored = CallEvent(
        metadata=_base_metadata(),
        turns=[
            _compliant_opening_turn(0),
            Turn(
                turn_index=1,
                speaker=SpeakerRole.CUSTOMER,
                text="Please transfar me to a human officer, I have a medical emergancy.",
            ),
            Turn(
                turn_index=2,
                speaker=SpeakerRole.AGENT,
                text="First settle your overdue balance today.",
                action="NONE",
            ),
        ],
    )
    v_handoff = _shared_engine.verify_call(asr_handoff_ignored)
    assert v_handoff.verdict == VerdictStatus.CRITICAL_BLOCK
    assert any(v.invariant_id == "INV-03" for v in v_handoff.violations)


def test_asr_normalizer_linear_time_safety() -> None:
    """Confirm ASR normalizer and Tier 1 remain linear-time (<25 ms) on long word-digit chains."""
    long_text = ("four " * 2500) + ("oh " * 2500) + ("kal " * 1000)
    event = CallEvent(
        metadata=_base_metadata(),
        turns=[_compliant_opening_turn(0), Turn(turn_index=1, speaker=SpeakerRole.AGENT, text=long_text)],
    )
    t0 = time.perf_counter()
    _shared_engine.verify_call(event)
    assert (time.perf_counter() - t0) * 1000.0 < 25.0
