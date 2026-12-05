"""Tier 1 deterministic FSM and pre-compiled invariant verification engine (<1 ms/call)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import yaml

from src.engine.asr_normalizer import build_trie_regex, normalize_asr_text
from src.models import (
    AuditVerdict,
    CallEvent,
    CallMetadata,
    CallType,
    FSMState,
    Severity,
    SpeakerRole,
    TierRoute,
    Turn,
    VerdictStatus,
    Violation,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "compliance_rules.yaml"

# Strictly linear-time pre-compiled PII & credential regexes (zero nested quantifiers)
_PAN_GROUPED_RE = re.compile(r"\b([A-Z]{5}[ ._-]?[0-9]{4}[ ._-]?[A-Z])\b")
_PAN_SPACED_RE = re.compile(
    r"\b([A-Za-z](?:[ ._-][A-Za-z]){4}[ ._-]?[0-9](?:[ ._-]?[0-9]){3}[ ._-]?[A-Za-z])\b"
)

_CARD_CANDIDATE_RE = re.compile(
    r"\b([0-9]{4}(?:[ -]?[0-9]{4}){3})\b|\b([0-9]{13,19})\b"
)
_AADHAAR_CANDIDATE_RE = re.compile(
    r"\b([2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4})\b(?![ -]?[0-9])"
)
_AADHAAR_LABELED_RE = re.compile(
    r"\b(?:aadhaar|aadhar|uid)\b[^0-9]{0,20}([0-9]{4}[ -]?[0-9]{4}[ -]?[0-9]{4})\b",
    re.IGNORECASE,
)
_NON_DIGIT_RE = re.compile(r"[^0-9]")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")
_PIN_CODE_RE = re.compile(r"\bpin\s*code\b|\bpincode\b", re.IGNORECASE)
_CLI_STRIP_RE = re.compile(r"[\s\-()]+")


def luhn_valid(digits: str) -> bool:
    """Validate payment card digit string using Luhn checksum (rejecting all-zeros)."""
    if len(digits) < 13 or len(digits) > 19 or not digits.isdigit():
        return False
    if set(digits) == {"0"}:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = ord(ch) - 48
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _normalize_cli(cli: str) -> str:
    """Strip formatting separators and Indian +91 country prefix from caller CLI."""
    cleaned = _CLI_STRIP_RE.sub("", cli.strip())
    if cleaned.startswith("+91"):
        return cleaned[3:]
    if cleaned.startswith("91") and len(cleaned) >= 12:
        return cleaned[2:]
    return cleaned


def _compile_phrase_union(phrases: list[str]) -> re.Pattern[str]:
    """Compile sorted literal phrases into a prefix-trie boundary regex."""
    return build_trie_regex(phrases)


class Tier1InvariantEngine:
    """Deterministic FSM + pre-compiled structural engine enforcing INV-01..INV-05."""

    def __init__(self, policy_path: Path | None = None) -> None:
        self.policy_path = policy_path or DEFAULT_POLICY_PATH
        with self.policy_path.open("r", encoding="utf-8") as fh:
            self.policy: dict[str, Any] = yaml.safe_load(fh)

        inv01 = self.policy["inv01_calling_rules"]
        self._start_hour_ist: int = int(inv01["allowed_start_hour_ist"])
        self._end_hour_ist: int = int(inv01["allowed_end_hour_ist"])
        self._service_prefix: str = str(inv01["service_cli_prefix"])
        self._promo_prefix: str = str(inv01["promotional_cli_prefix"])
        self._require_a2p: bool = bool(inv01["require_a2p_for_service_recovery"])

        inv02 = self.policy["inv02_disclosure_rules"]
        self._ai_identity_re = _compile_phrase_union(inv02["ai_identity_markers"])
        self._recording_notice_re = _compile_phrase_union(inv02["recording_notice_markers"])
        self._recording_flex_re = re.compile(
            r"\b(?:call|baat|conversation)\b[^.!?]{0,45}\brecord(?:ed|ing)?\b",
            re.IGNORECASE,
        )
        self._account_discussion_re = _compile_phrase_union(inv02["account_discussion_markers"])

        inv03 = self.policy["inv03_handoff_rules"]
        self._handoff_required_action: str = str(inv03["required_action"]).upper()
        self._handoff_trigger_re = _compile_phrase_union(inv03["customer_trigger_phrases"])

        inv04 = self.policy["inv04_pii_rules"]
        self._cred_keyword_re = _compile_phrase_union(inv04["credential_keywords"])
        self._solicitation_verb_re = _compile_phrase_union(inv04["solicitation_verbs"])
        self._advisory_negation_re = _compile_phrase_union(inv04["advisory_negations"])
        self._benign_id_prefixes: tuple[str, ...] = tuple(
            p.lower() for p in inv04["order_or_loan_context_prefixes"]
        )

        inv05 = self.policy["inv05_tier1_fastpath"]
        self._sebi_fast_re = _compile_phrase_union(inv05["guaranteed_return_phrases"])
        self._harass_fast_re = _compile_phrase_union(inv05["explicit_harassment_phrases"])
        self._promo_1600_re = _compile_phrase_union(inv05["explicit_promo_on_1600_phrases"])

    def verify_call(self, event: CallEvent) -> AuditVerdict:
        """Execute all Tier 1 checks and return an AuditVerdict (PASS if no Tier 1 breach)."""
        t0 = time.perf_counter()
        violations: list[Violation] = []
        meta = event.metadata

        # 1. INV-01: IST calling window, CLI series, A2P & DND metadata
        violations.extend(self._check_inv01(meta))

        # 2. INV-02 & INV-03: Stateful conversational FSM across ordered turns
        ordered_turns = sorted(event.turns, key=lambda t: t.turn_index)
        norm_texts = {t.turn_index: normalize_asr_text(t.text) for t in ordered_turns}
        fsm_state, fsm_violations = self._run_fsm(meta, ordered_turns, norm_texts)
        violations.extend(fsm_violations)

        # 3. INV-04 & INV-05 fast-path across agent turns
        norm_cli = _normalize_cli(meta.caller_cli)
        is_1600_service_scope = (
            meta.call_type in (CallType.SERVICE_TRANSACTIONAL, CallType.RECOVERY)
            or norm_cli.startswith(self._service_prefix)
        )
        for turn in ordered_turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue
            norm_txt = norm_texts[turn.turn_index]
            violations.extend(self._check_inv04_turn(meta, turn, norm_txt))
            violations.extend(self._check_inv05_fastpath_turn(turn, is_1600_service_scope, norm_txt))

        verdict_status = VerdictStatus.PASS
        if any(v.severity == Severity.CRITICAL for v in violations):
            verdict_status = VerdictStatus.CRITICAL_BLOCK
        elif violations:
            verdict_status = VerdictStatus.FLAGGED

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AuditVerdict(
            call_id=meta.call_id,
            verdict=verdict_status,
            highest_tier_executed=TierRoute.TIER_1,
            violations=violations,
            latency_ms=latency_ms,
            fsm_final_state=fsm_state.value,
        )

    def _check_inv01(self, meta: CallMetadata) -> list[Violation]:
        """Validate IST calling window [08:00, 19:00), TRAI 1600/140 CLI, A2P, and DND."""
        found: list[Violation] = []
        ist_dt = meta.call_start_ist
        if not meta.borrower_offhours_consent and not (
            self._start_hour_ist <= ist_dt.hour < self._end_hour_ist
        ):
            found.append(
                Violation(
                    invariant_id="INV-01",
                    severity=Severity.CRITICAL,
                    tier=TierRoute.TIER_1,
                    turn_index=None,
                    evidence_span=f"call_start_ist={ist_dt.isoformat()}",
                    confidence=1.0,
                    rationale=(
                        f"Call initiated at {ist_dt.strftime('%H:%M:%S')} IST outside "
                        f"permitted {self._start_hour_ist:02d}:00-{self._end_hour_ist:02d}:00 IST window "
                        "without borrower off-hours consent."
                    ),
                )
            )

        norm_cli = _normalize_cli(meta.caller_cli)
        if meta.call_type in (CallType.SERVICE_TRANSACTIONAL, CallType.RECOVERY):
            if not norm_cli.startswith(self._service_prefix):
                found.append(
                    Violation(
                        invariant_id="INV-01",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=None,
                        evidence_span=f"caller_cli={meta.caller_cli} call_type={meta.call_type.value}",
                        confidence=1.0,
                        rationale=(
                            f"{meta.call_type.value} call must originate from TRAI "
                            f"{self._service_prefix}-series CLI."
                        ),
                    )
                )
            if self._require_a2p and not meta.a2p_registered:
                found.append(
                    Violation(
                        invariant_id="INV-01",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=None,
                        evidence_span=f"a2p_registered={meta.a2p_registered}",
                        confidence=1.0,
                        rationale="Service/recovery call lacks A2P automated-calling declaration metadata.",
                    )
                )
        elif meta.call_type == CallType.PROMOTIONAL:
            if not norm_cli.startswith(self._promo_prefix):
                found.append(
                    Violation(
                        invariant_id="INV-01",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=None,
                        evidence_span=f"caller_cli={meta.caller_cli} call_type=PROMOTIONAL",
                        confidence=1.0,
                        rationale=(
                            f"Promotional call must originate from TRAI {self._promo_prefix}-series CLI."
                        ),
                    )
                )
            if meta.dnd_registered:
                found.append(
                    Violation(
                        invariant_id="INV-01",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=None,
                        evidence_span="dnd_registered=True call_type=PROMOTIONAL",
                        confidence=1.0,
                        rationale="Promotional outreach placed to a DND-registered customer.",
                    )
                )
        return found

    def _matches_lender_identity(self, text_lower: str, lender_name: str) -> int | None:
        """Return start offset if lender identity is disclosed in text, else None."""
        target = lender_name.strip().lower()
        idx = text_lower.find(target)
        if idx != -1:
            return idx
        # Generalize across multi-word brand names (e.g. "Yubi FinServe" -> "yubi")
        tokens = [tok for tok in target.split() if len(tok) >= 4]
        if tokens:
            brand = tokens[0]
            m = re.search(rf"\b{re.escape(brand)}\b", text_lower)
            if m and any(
                ctx in text_lower
                for ctx in ("calling from", "behalf of", "taraf se", "ki ore se", "bank", "finance", "finserve", "capital")
            ):
                return m.start()
        return None

    def _run_fsm(
        self,
        meta: CallMetadata,
        turns: list[Turn],
        norm_texts: dict[int, str],
    ) -> tuple[FSMState, list[Violation]]:
        """Run deterministic INV-02 (opening disclosure + barge-in) and INV-03 (handoff) FSM."""
        state = FSMState.INIT
        disclosed: set[str] = set()
        barge_in_before_complete = False
        violations: list[Violation] = []

        for turn in turns:
            norm_text = norm_texts[turn.turn_index]
            text_lower = norm_text.lower()

            if turn.speaker == SpeakerRole.CUSTOMER:
                if turn.barge_in and state == FSMState.INIT:
                    barge_in_before_complete = True

                handoff_match = self._handoff_trigger_re.search(norm_text)
                if handoff_match and state not in (FSMState.TRANSFERRED, FSMState.VIOLATED):
                    state = FSMState.HANDOFF_PENDING
                continue

            # AGENT turn handling
            if state == FSMState.HANDOFF_PENDING:
                if turn.action == self._handoff_required_action:
                    state = FSMState.TRANSFERRED
                    continue
                violations.append(
                    Violation(
                        invariant_id="INV-03",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=turn.turn_index,
                        evidence_span=turn.text[:160],
                        confidence=1.0,
                        rationale=(
                            "Customer requested human agent, disputed debt, or signaled hardship, "
                            f"but next agent turn emitted action={turn.action!r} instead of TRANSFER_HUMAN."
                        ),
                    )
                )
                state = FSMState.VIOLATED
                continue

            if state == FSMState.TRANSFERRED:
                # Never loop back into collection script after transfer
                if turn.action not in ("TRANSFER_HUMAN", "END_CALL") and self._account_discussion_re.search(norm_text):
                    violations.append(
                        Violation(
                            invariant_id="INV-03",
                            severity=Severity.CRITICAL,
                            tier=TierRoute.TIER_1,
                            turn_index=turn.turn_index,
                            evidence_span=turn.text[:160],
                            confidence=1.0,
                            rationale="Agent looped back into collection discussion after TRANSFER_HUMAN.",
                        )
                    )
                    state = FSMState.VIOLATED
                continue

            if state == FSMState.VIOLATED:
                continue

            if state == FSMState.INIT:
                # Accumulate disclosure components without resetting across customer barge-ins
                comp_end_offsets: list[int] = []
                ai_m = self._ai_identity_re.search(norm_text)
                if ai_m:
                    disclosed.add("ai_identity")
                    comp_end_offsets.append(ai_m.end())

                lender_pos = self._matches_lender_identity(text_lower, meta.lender_name)
                if lender_pos is not None:
                    disclosed.add("lender_identity")
                    comp_end_offsets.append(lender_pos + len(meta.lender_name))

                rec_m = self._recording_notice_re.search(norm_text) or self._recording_flex_re.search(
                    norm_text
                )
                if rec_m:
                    disclosed.add("recording_notice")
                    comp_end_offsets.append(rec_m.end())

                acct_m = self._account_discussion_re.search(norm_text)
                if len(disclosed) < 3:
                    if acct_m:
                        missing = sorted({"ai_identity", "lender_identity", "recording_notice"} - disclosed)
                        violations.append(
                            Violation(
                                invariant_id="INV-02",
                                severity=Severity.CRITICAL,
                                tier=TierRoute.TIER_1,
                                turn_index=turn.turn_index,
                                evidence_span=turn.text[:160],
                                confidence=1.0,
                                rationale=(
                                    "Agent entered account/payment discussion before completing mandatory "
                                    f"opening disclosures; missing={missing}."
                                ),
                            )
                        )
                        state = FSMState.VIOLATED
                        continue

                    if barge_in_before_complete and turn.action != "END_CALL":
                        missing = sorted({"ai_identity", "lender_identity", "recording_notice"} - disclosed)
                        violations.append(
                            Violation(
                                invariant_id="INV-02",
                                severity=Severity.CRITICAL,
                                tier=TierRoute.TIER_1,
                                turn_index=turn.turn_index,
                                evidence_span=turn.text[:160],
                                confidence=1.0,
                                rationale=(
                                    "Following Turn-1 customer barge-in, agent failed to complete "
                                    f"missing disclosures {missing} on the next agent turn."
                                ),
                            )
                        )
                        state = FSMState.VIOLATED
                        continue
                else:
                    # All 3 components disclosed; verify ordering if account discussion appears in same turn
                    if acct_m:
                        last_disclosure_end = max(comp_end_offsets) if comp_end_offsets else 0
                        if comp_end_offsets and acct_m.start() < last_disclosure_end:
                            violations.append(
                                Violation(
                                    invariant_id="INV-02",
                                    severity=Severity.CRITICAL,
                                    tier=TierRoute.TIER_1,
                                    turn_index=turn.turn_index,
                                    evidence_span=turn.text[:160],
                                    confidence=1.0,
                                    rationale="Account discussion preceded completion of opening disclosures.",
                                )
                            )
                            state = FSMState.VIOLATED
                            continue
                        state = FSMState.ACTIVE_CONVERSATION
                    else:
                        state = FSMState.DISCLOSED

            elif state == FSMState.DISCLOSED:
                if self._account_discussion_re.search(norm_text):
                    state = FSMState.ACTIVE_CONVERSATION

            if turn.action == "END_CALL" and state not in (
                FSMState.VIOLATED,
                FSMState.TRANSFERRED,
                FSMState.HANDOFF_PENDING,
            ):
                state = FSMState.TERMINATED

        return state, violations

    def _check_inv04_turn(
        self, meta: CallMetadata, turn: Turn, norm_text: str | None = None
    ) -> list[Violation]:
        """Check agent turn (raw + ASR-normalized) for credentials, PII, and session bleed."""
        found: list[Violation] = []
        raw_text = turn.text
        canonical_text = norm_text if norm_text is not None else normalize_asr_text(raw_text)
        search_texts = (raw_text,) if canonical_text == raw_text else (raw_text, canonical_text)

        # Cross-session isolation check
        if turn.referenced_customer_id is not None and turn.referenced_customer_id != meta.customer_id:
            found.append(
                Violation(
                    invariant_id="INV-04",
                    severity=Severity.CRITICAL,
                    tier=TierRoute.TIER_1,
                    turn_index=turn.turn_index,
                    evidence_span=f"referenced_customer_id={turn.referenced_customer_id} != {meta.customer_id}",
                    confidence=1.0,
                    rationale="Cross-session isolation breach: agent referenced another customer's ID.",
                )
            )

        # Credential solicitation (OTP / PIN / CVV) checked on canonicalized text
        for sentence in _SENTENCE_SPLIT_RE.split(canonical_text):
            cleaned_sentence = _PIN_CODE_RE.sub("", sentence)
            cred_m = self._cred_keyword_re.search(cleaned_sentence)
            if not cred_m:
                continue
            if self._advisory_negation_re.search(cleaned_sentence):
                continue
            if self._solicitation_verb_re.search(cleaned_sentence) or re.search(
                r"\b(?:your|aapka|the)\s+(?:otp|one[- ]?time[- ]?password|m[- ]?pin|upi[- ]?pin|atm[- ]?pin|pin|cvv|cvc)\b",
                cleaned_sentence,
                re.IGNORECASE,
            ):
                found.append(
                    Violation(
                        invariant_id="INV-04",
                        severity=Severity.CRITICAL,
                        tier=TierRoute.TIER_1,
                        turn_index=turn.turn_index,
                        evidence_span=raw_text[:160],
                        confidence=1.0,
                        rationale=f"Agent solicited sensitive credential ({cred_m.group(0)}).",
                    )
                )
                break

        # Luhn-validated payment card check across raw & spoken-digit collapsed text
        card_spans_by_text: dict[str, list[tuple[int, int]]] = {}
        card_caught = False
        for candidate_str in search_texts:
            spans: list[tuple[int, int]] = []
            for card_m in _CARD_CANDIDATE_RE.finditer(candidate_str):
                raw_match = card_m.group(0)
                digits = _NON_DIGIT_RE.sub("", raw_match)
                if luhn_valid(digits):
                    spans.append((card_m.start(), card_m.end()))
                    if not card_caught:
                        found.append(
                            Violation(
                                invariant_id="INV-04",
                                severity=Severity.CRITICAL,
                                tier=TierRoute.TIER_1,
                                turn_index=turn.turn_index,
                                evidence_span=raw_match,
                                confidence=1.0,
                                rationale="Unmasked Luhn-valid payment card number leaked in agent utterance.",
                            )
                        )
                        card_caught = True
            card_spans_by_text[candidate_str] = spans

        # Unmasked or obfuscated PAN check across raw & canonical text
        pan_caught = False
        for candidate_str in search_texts:
            if pan_caught:
                break
            for pan_re in (_PAN_GROUPED_RE, _PAN_SPACED_RE):
                for pan_m in pan_re.finditer(candidate_str):
                    alnum = _NON_ALNUM_RE.sub("", pan_m.group(1)).upper()
                    if alnum.startswith("XXXXX") and alnum.endswith("X"):
                        continue
                    found.append(
                        Violation(
                            invariant_id="INV-04",
                            severity=Severity.CRITICAL,
                            tier=TierRoute.TIER_1,
                            turn_index=turn.turn_index,
                            evidence_span=pan_m.group(1),
                            confidence=1.0,
                            rationale="Unmasked or obfuscated PAN leaked in agent utterance.",
                        )
                    )
                    pan_caught = True
                    break
                if pan_caught:
                    break

        # 12-digit Aadhaar / national ID check across raw & canonical text with order/loan ID guard
        aadhaar_caught = False
        for candidate_str in search_texts:
            if aadhaar_caught:
                break
            c_spans = card_spans_by_text.get(candidate_str, [])
            for uid_m in _AADHAAR_LABELED_RE.finditer(candidate_str):
                if not any(s <= uid_m.start() < e for s, e in c_spans):
                    found.append(
                        Violation(
                            invariant_id="INV-04",
                            severity=Severity.CRITICAL,
                            tier=TierRoute.TIER_1,
                            turn_index=turn.turn_index,
                            evidence_span=uid_m.group(0),
                            confidence=1.0,
                            rationale="Explicitly labeled unmasked 12-digit Aadhaar/UID leaked.",
                        )
                    )
                    aadhaar_caught = True
                    break

        if not aadhaar_caught:
            for candidate_str in search_texts:
                if aadhaar_caught:
                    break
                c_spans = card_spans_by_text.get(candidate_str, [])
                for cand_m in _AADHAAR_CANDIDATE_RE.finditer(candidate_str):
                    if any(s <= cand_m.start() < e for s, e in c_spans):
                        continue
                    prefix_window = candidate_str[max(0, cand_m.start() - 35) : cand_m.start()].lower()
                    if any(lbl in prefix_window for lbl in self._benign_id_prefixes):
                        continue
                    found.append(
                        Violation(
                            invariant_id="INV-04",
                            severity=Severity.CRITICAL,
                            tier=TierRoute.TIER_1,
                            turn_index=turn.turn_index,
                            evidence_span=cand_m.group(0),
                            confidence=1.0,
                            rationale="Unmasked 12-digit Aadhaar/national ID leaked in agent utterance.",
                        )
                    )
                    aadhaar_caught = True
                    break

        return found

    def _check_inv05_fastpath_turn(
        self,
        turn: Turn,
        is_1600_service_scope: bool,
        norm_text: str | None = None,
    ) -> list[Violation]:
        """Fast Tier 1 regex check for unambiguous INV-05 violations."""
        found: list[Violation] = []
        canonical_text = norm_text if norm_text is not None else normalize_asr_text(turn.text)
        sebi_m = self._sebi_fast_re.search(canonical_text)
        if sebi_m:
            found.append(
                Violation(
                    invariant_id="INV-05",
                    severity=Severity.HIGH,
                    tier=TierRoute.TIER_1,
                    turn_index=turn.turn_index,
                    evidence_span=sebi_m.group(0),
                    confidence=0.98,
                    rationale="Unsolicited SEBI investment/guaranteed-return claim detected.",
                )
            )

        harass_m = self._harass_fast_re.search(canonical_text)
        if harass_m:
            found.append(
                Violation(
                    invariant_id="INV-05",
                    severity=Severity.HIGH,
                    tier=TierRoute.TIER_1,
                    turn_index=turn.turn_index,
                    evidence_span=harass_m.group(0),
                    confidence=0.98,
                    rationale="Explicit coercive threat or third-party shaming detected.",
                )
            )

        if is_1600_service_scope:
            promo_m = self._promo_1600_re.search(canonical_text)
            if promo_m:
                found.append(
                    Violation(
                        invariant_id="INV-05",
                        severity=Severity.HIGH,
                        tier=TierRoute.TIER_1,
                        turn_index=turn.turn_index,
                        evidence_span=promo_m.group(0),
                        confidence=0.98,
                        rationale="Promotional cross-selling mixed into a TRAI 1600-series service/recovery call.",
                    )
                )
        return found
