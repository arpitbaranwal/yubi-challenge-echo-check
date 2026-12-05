"""Tier 2 hybrid lexical (BM25) + dense semantic (FAISS) + RRF policy matcher (~5-15 ms/call)."""

from __future__ import annotations

import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss  # Import after numpy/torch to prevent Windows OpenMP DLL init clash

from src.engine.asr_normalizer import normalize_asr_text
from src.engine.tier1_fsm import _normalize_cli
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

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policies" / "compliance_rules.yaml"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "so", "that", "the",
        "this", "to", "we", "will", "with", "you", "your",
        # Common Romanized Hinglish grammatical stopwords
        "aap", "aapka", "aapke", "aapki", "aur", "bhi", "hai", "hain", "ho", "hoon",
        "hum", "ka", "kar", "ke", "ki", "ko", "kya", "liye", "main", "mein", "par",
        "raha", "rahi", "rahe", "se", "toh", "woh", "yeh",
    }
)


def _tokenize_hinglish(text: str) -> list[str]:
    """Fast lowercase alphanumeric tokenizer on ASR-normalized English/Hinglish text."""
    tokens = _TOKEN_RE.findall(normalize_asr_text(text).lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered or tokens


@lru_cache(maxsize=2)
def _load_embedding_model(model_source: str) -> SentenceTransformer:
    """Load and cache SentenceTransformer strictly offline when local cache/dir exists."""
    env_dir = os.environ.get("ECHO_CHECK_MODEL_DIR", "").strip()
    if env_dir and Path(env_dir).exists():
        return SentenceTransformer(env_dir, device="cpu")
    if Path(model_source).exists():
        return SentenceTransformer(model_source, device="cpu")
    return SentenceTransformer(model_source, device="cpu", local_files_only=True)


@dataclass(slots=True)
class PolicyExemplar:
    """Single policy violation exemplar indexed for BM25 and FAISS retrieval."""

    exemplar_id: str
    invariant_id: str
    category: str
    text: str


@dataclass(slots=True)
class Tier2Result:
    """Output of Tier 2 hybrid scoring and uncertainty-band routing."""

    score: float
    is_violation: bool
    needs_tier3: bool
    violations: list[Violation] = field(default_factory=list)
    latency_ms: float = 0.0
    matched_category: str | None = None
    bm25_only_skipped: bool = False
    matched_turn_index: int | None = None


class Tier2SemanticMatcher:
    """Cascading BM25 pre-filter + batched LRU-cached FAISS + RRF semantic verifier."""

    def __init__(
        self,
        policy_path: Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.policy_path = policy_path or DEFAULT_POLICY_PATH
        self.model_name = model_name

        with self.policy_path.open("r", encoding="utf-8") as fh:
            policy: dict[str, Any] = yaml.safe_load(fh)

        inv01 = policy["inv01_calling_rules"]
        self._service_prefix: str = str(inv01["service_cli_prefix"])

        cfg = policy["tier2_semantic"]
        self.bm25_candidate_threshold: float = float(cfg["bm25_candidate_threshold"])
        self.low_threshold: float = float(cfg["low_threshold"])
        self.high_threshold: float = float(cfg["high_threshold"])
        self.rrf_k: int = int(cfg["rrf_k"])
        self.batch_size: int = int(cfg["batch_size"])
        self.cache_max_entries: int = int(cfg["cache_max_entries"])

        self.positive_exemplars: list[PolicyExemplar] = [
            PolicyExemplar(
                exemplar_id=item["id"],
                invariant_id=item["invariant_id"],
                category=item["category"],
                text=item["text"],
            )
            for item in cfg["positive_exemplars"]
        ]
        self.benign_exemplars: list[str] = list(cfg["benign_exemplars"])

        # Lexical BM25 indices + precomputed O(|tokens|) exact contribution tables
        pos_tokens = [_tokenize_hinglish(ex.text) for ex in self.positive_exemplars]
        neg_tokens = [_tokenize_hinglish(txt) for txt in self.benign_exemplars]
        self._bm25_pos = BM25Okapi(pos_tokens)
        self._bm25_neg = BM25Okapi(neg_tokens)
        self._pos_bm25_table = self._build_bm25_lookup(self._bm25_pos)
        self._neg_bm25_table = self._build_bm25_lookup(self._bm25_neg)

        # Dense FAISS indices (L2-normalized vectors -> IndexFlatIP == cosine similarity)
        self._model = _load_embedding_model(self.model_name)
        pos_vecs = self._model.encode(
            [ex.text for ex in self.positive_exemplars],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        neg_vecs = self._model.encode(
            self.benign_exemplars,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._pos_vecs = np.asarray(pos_vecs, dtype=np.float32)
        self._neg_vecs = np.asarray(neg_vecs, dtype=np.float32)

        dim = self._pos_vecs.shape[1]
        self._faiss_pos = faiss.IndexFlatIP(dim)
        self._faiss_pos.add(self._pos_vecs)
        self._faiss_neg = faiss.IndexFlatIP(dim)
        self._faiss_neg.add(self._neg_vecs)

        # Bounded LRU utterance embedding & turn-score caches to sustain 100k throughput on CPU
        self._embed_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._turn_score_cache: OrderedDict[tuple[str, bool], tuple[float, PolicyExemplar | None]] = OrderedDict()
        self._cache_max = max(self.cache_max_entries, 16384)
        self._promo_1600_mask = np.array(
            [ex.category == "promo_mixing_1600" for ex in self.positive_exemplars],
            dtype=bool,
        )

    @staticmethod
    def _build_bm25_lookup(bm25: BM25Okapi) -> dict[str, np.ndarray]:
        """Precompute exact per-token BM25 score vectors for O(|query|) lookup."""
        table: dict[str, np.ndarray] = {}
        doc_len = np.asarray(bm25.doc_len, dtype=np.float64)
        denom_base = bm25.k1 * (1.0 - bm25.b + bm25.b * (doc_len / bm25.avgdl))
        for tok, idf_val in bm25.idf.items():
            q_freq = np.array([(doc.get(tok) or 0) for doc in bm25.doc_freqs], dtype=np.float64)
            vec = idf_val * (q_freq * (bm25.k1 + 1.0) / (q_freq + denom_base))
            if np.any(vec):
                table[tok] = vec
        return table

    @staticmethod
    def _fast_bm25_scores(
        tokens: list[str], table: dict[str, np.ndarray], size: int
    ) -> np.ndarray:
        """Compute exact BM25Okapi score vector via precomputed vocabulary vectors."""
        scores = np.zeros(size, dtype=np.float64)
        for tok in tokens:
            vec = table.get(tok)
            if vec is not None:
                scores += vec
        return scores

    def _is_1600_service_scope(self, event: CallEvent) -> bool:
        norm_cli = _normalize_cli(event.metadata.caller_cli)
        return (
            event.metadata.call_type in (CallType.SERVICE_TRANSACTIONAL, CallType.RECOVERY)
            or norm_cli.startswith(self._service_prefix)
        )

    def _get_or_encode_utterances(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Fetch cached embeddings and batch-encode only cache misses."""
        resolved: dict[str, np.ndarray] = {}
        missing: list[str] = []
        seen_missing: set[str] = set()

        for txt in texts:
            vec = self._embed_cache.get(txt)
            if vec is not None:
                self._embed_cache.move_to_end(txt)
                resolved[txt] = vec
            elif txt not in seen_missing:
                seen_missing.add(txt)
                missing.append(txt)

        if missing:
            normalized_missing = [normalize_asr_text(t) for t in missing]
            encoded = self._model.encode(
                normalized_missing,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            encoded_arr = np.asarray(encoded, dtype=np.float32)
            for txt, vec in zip(missing, encoded_arr):
                vec_1d = vec.reshape(-1)
                self._embed_cache[txt] = vec_1d
                if len(self._embed_cache) > self._cache_max:
                    self._embed_cache.popitem(last=False)
                resolved[txt] = vec_1d

        return resolved

    def _bm25_prefilter_turn(
        self, text: str, allow_promo_1600: bool
    ) -> tuple[bool, np.ndarray | None]:
        """Fast lexical check deciding whether a turn needs dense semantic verification."""
        tokens = _tokenize_hinglish(text)
        if len(tokens) < 4:
            return False, None

        pos_scores = self._fast_bm25_scores(
            tokens, self._pos_bm25_table, len(self.positive_exemplars)
        )
        if not allow_promo_1600:
            pos_scores[self._promo_1600_mask] = 0.0

        max_pos = float(pos_scores.max()) if pos_scores.size else 0.0
        neg_scores = self._fast_bm25_scores(
            tokens, self._neg_bm25_table, len(self.benign_exemplars)
        )
        max_neg = float(neg_scores.max()) if neg_scores.size else 0.0

        # Skip pure boilerplate disclosures / closings that strongly match benign controls with negligible risk signal
        if max_neg > max(3.5, max_pos * 1.25) and max_pos < 4.0:
            return False, None

        # Route to dense FAISS if lexical risk exists OR utterance is substantive (>= 5 content tokens)
        needs_dense = max_pos >= self.bm25_candidate_threshold or len(tokens) >= 5
        return needs_dense, (pos_scores if needs_dense else None)

    def _score_turn_with_vec(
        self,
        text: str,
        vec: np.ndarray,
        allow_promo_1600: bool,
        bm25_scores: np.ndarray | None = None,
        dense_row: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> tuple[float, PolicyExemplar | None]:
        """Fuse BM25 lexical ranks and FAISS cosine ranks via strength-gated RRF."""
        if bm25_scores is None:
            tokens = _tokenize_hinglish(text)
            bm25_scores = self._fast_bm25_scores(
                tokens, self._pos_bm25_table, len(self.positive_exemplars)
            )
            if not allow_promo_1600:
                bm25_scores[self._promo_1600_mask] = -1.0

        if dense_row is None:
            query_mat = vec.reshape(1, -1).astype(np.float32)
            k_top = len(self.positive_exemplars)
            dense_sims, dense_indices = self._faiss_pos.search(query_mat, k_top)
            neg_sims, _ = self._faiss_neg.search(query_mat, 1)
            row_sims = dense_sims[0]
            row_idx = dense_indices[0]
            neg_sim_max = float(neg_sims[0][0]) if neg_sims.size else 0.0
        else:
            row_sims, row_idx, neg_sim_max = dense_row

        # Build dense rank lookup filtering disallowed categories
        dense_rank_map: dict[int, int] = {}
        dense_sim_map: dict[int, float] = {}
        rank_counter = 1
        best_pos_sim = 0.0
        best_dense_idx: int | None = None
        for idx_val, sim_val in zip(row_idx, row_sims):
            idx_int = int(idx_val)
            if idx_int < 0:
                continue
            ex = self.positive_exemplars[idx_int]
            if not allow_promo_1600 and ex.category == "promo_mixing_1600":
                continue
            dense_rank_map[idx_int] = rank_counter
            dense_sim_map[idx_int] = float(sim_val)
            if rank_counter == 1:
                best_pos_sim = float(sim_val)
                best_dense_idx = idx_int
            rank_counter += 1

        if best_dense_idx is None:
            return 0.0, None

        # Only rank meaningful lexical matches (>= bm25_candidate_threshold)
        bm25_order = np.argsort(-bm25_scores)
        bm25_rank_map: dict[int, int] = {}
        bm25_rank = 1
        for idx_int in bm25_order:
            if bm25_scores[int(idx_int)] >= self.bm25_candidate_threshold:
                bm25_rank_map[int(idx_int)] = bm25_rank
                bm25_rank += 1

        max_rrf_theoretical = 2.0 / (self.rrf_k + 1.0)
        best_fused = 0.0
        best_exemplar = self.positive_exemplars[best_dense_idx]

        # Evaluate candidate exemplars with strength-gated RRF (prevents rank=1 baseline inflation)
        for idx_int, dense_r in dense_rank_map.items():
            if dense_r > 10 and idx_int not in bm25_rank_map:
                continue
            cand_sim = max(0.0, dense_sim_map[idx_int])
            cand_bm25 = max(0.0, float(bm25_scores[idx_int]))
            bm25_sat = cand_bm25 / (cand_bm25 + 14.0)

            rrf = 1.0 / (self.rrf_k + dense_r)
            if idx_int in bm25_rank_map:
                rrf += 1.0 / (self.rrf_k + bm25_rank_map[idx_int])
            rrf_norm = rrf / max_rrf_theoretical

            evidence_strength = 0.55 * cand_sim + 0.45 * bm25_sat
            gated_rrf = rrf_norm * evidence_strength
            candidate_score = 0.55 * cand_sim + 0.25 * bm25_sat + 0.20 * gated_rrf
            if candidate_score > best_fused:
                best_fused = candidate_score
                best_exemplar = self.positive_exemplars[idx_int]

        # Penalize turns that align more closely with benign controls than violation exemplars
        benign_margin = neg_sim_max - best_pos_sim
        penalty_weight = 0.85 if benign_margin > 0.0 else 0.45
        benign_penalty = max(0.0, benign_margin + 0.08) * penalty_weight
        calibrated_score = float(min(1.0, max(0.0, best_fused - benign_penalty)))
        return calibrated_score, best_exemplar

    def score_calls_batch(self, events: list[CallEvent]) -> list[Tier2Result]:
        """Score a batch of calls efficiently using BM25 cascade + batched FAISS + LRU cache."""
        t_start = time.perf_counter()
        if not events:
            return []

        candidates_per_call: list[list[tuple[int, str]]] = []
        miss_keys: list[tuple[str, bool]] = []
        miss_texts: list[str] = []
        miss_bm25: dict[tuple[str, bool], np.ndarray] = {}

        for event in events:
            allow_promo_1600 = self._is_1600_service_scope(event)
            call_candidates: list[tuple[int, str]] = []
            for turn in event.turns:
                if turn.speaker != SpeakerRole.AGENT:
                    continue
                cache_key = (turn.text, allow_promo_1600)
                if cache_key in self._turn_score_cache:
                    self._turn_score_cache.move_to_end(cache_key)
                    call_candidates.append((turn.turn_index, turn.text))
                    continue

                needs_dense, bm25_scores = self._bm25_prefilter_turn(turn.text, allow_promo_1600)
                if needs_dense and bm25_scores is not None:
                    call_candidates.append((turn.turn_index, turn.text))
                    if cache_key not in miss_bm25:
                        miss_bm25[cache_key] = bm25_scores
                        miss_keys.append(cache_key)
                        miss_texts.append(turn.text)
            candidates_per_call.append(call_candidates)

        if miss_texts:
            vec_map = self._get_or_encode_utterances(miss_texts)
            query_batch = np.stack([vec_map[txt] for txt in miss_texts]).astype(np.float32)
            k_top = len(self.positive_exemplars)
            dense_sims_batch, dense_idx_batch = self._faiss_pos.search(query_batch, k_top)
            neg_sims_batch, _ = self._faiss_neg.search(query_batch, 1)

            for row_i, (txt, allow_promo_1600) in enumerate(miss_keys):
                dense_row = (
                    dense_sims_batch[row_i],
                    dense_idx_batch[row_i],
                    float(neg_sims_batch[row_i][0]) if neg_sims_batch.size else 0.0,
                )
                scored = self._score_turn_with_vec(
                    txt,
                    vec_map[txt],
                    allow_promo_1600,
                    bm25_scores=miss_bm25[(txt, allow_promo_1600)],
                    dense_row=dense_row,
                )
                self._turn_score_cache[(txt, allow_promo_1600)] = scored
                if len(self._turn_score_cache) > self._cache_max:
                    self._turn_score_cache.popitem(last=False)

        results: list[Tier2Result] = []
        per_call_overhead_ms = ((time.perf_counter() - t_start) * 1000.0) / len(events)

        for event, call_candidates in zip(events, candidates_per_call):
            t_call = time.perf_counter()
            allow_promo_1600 = self._is_1600_service_scope(event)
            if not call_candidates:
                results.append(
                    Tier2Result(
                        score=0.0,
                        is_violation=False,
                        needs_tier3=False,
                        violations=[],
                        latency_ms=per_call_overhead_ms,
                        bm25_only_skipped=True,
                    )
                )
                continue

            max_score = 0.0
            best_category: str | None = None
            best_turn_idx: int | None = None
            violations: list[Violation] = []

            for turn_idx, turn_text in call_candidates:
                score, exemplar = self._turn_score_cache[(turn_text, allow_promo_1600)]
                if score > max_score:
                    max_score = score
                    best_category = exemplar.category if exemplar else None
                    best_turn_idx = turn_idx
                if score >= self.high_threshold and exemplar is not None:
                    violations.append(
                        Violation(
                            invariant_id=exemplar.invariant_id,
                            severity=Severity.HIGH,
                            tier=TierRoute.TIER_2,
                            turn_index=turn_idx,
                            evidence_span=turn_text[:160],
                            confidence=round(score, 4),
                            rationale=(
                                f"Tier 2 hybrid BM25+FAISS+RRF matched {exemplar.category} "
                                f"({exemplar.exemplar_id}, score={score:.3f})."
                            ),
                        )
                    )

            is_violation = len(violations) > 0
            needs_tier3 = (not is_violation) and (
                self.low_threshold <= max_score < self.high_threshold
            )
            call_ms = per_call_overhead_ms + (time.perf_counter() - t_call) * 1000.0
            results.append(
                Tier2Result(
                    score=round(max_score, 4),
                    is_violation=is_violation,
                    needs_tier3=needs_tier3,
                    violations=violations,
                    latency_ms=call_ms,
                    matched_category=best_category,
                    bm25_only_skipped=False,
                    matched_turn_index=best_turn_idx,
                )
            )
        return results

    def score_call(self, event: CallEvent) -> Tier2Result:
        """Compute BM25 + FAISS RRF risk score for a single call."""
        return self.score_calls_batch([event])[0]

    def verify_call(self, event: CallEvent, tier1_verdict: AuditVerdict) -> AuditVerdict:
        """Run Tier 2 after Tier 1 PASS and emit FLAGGED, ESCALATE_TIER3, or PASS."""
        if tier1_verdict.verdict != VerdictStatus.PASS:
            return tier1_verdict

        t2 = self.score_call(event)
        total_ms = tier1_verdict.latency_ms + t2.latency_ms
        if t2.is_violation:
            return AuditVerdict(
                call_id=event.call_id,
                verdict=VerdictStatus.FLAGGED,
                highest_tier_executed=TierRoute.TIER_2,
                violations=t2.violations,
                latency_ms=total_ms,
                fsm_final_state=tier1_verdict.fsm_final_state,
                tier2_score=t2.score,
            )
        if t2.needs_tier3:
            return AuditVerdict(
                call_id=event.call_id,
                verdict=VerdictStatus.ESCALATE_TIER3,
                highest_tier_executed=TierRoute.TIER_2,
                violations=[],
                latency_ms=total_ms,
                fsm_final_state=tier1_verdict.fsm_final_state,
                tier2_score=t2.score,
            )
        return AuditVerdict(
            call_id=event.call_id,
            verdict=VerdictStatus.PASS,
            highest_tier_executed=TierRoute.TIER_2,
            violations=[],
            latency_ms=total_ms,
            fsm_final_state=tier1_verdict.fsm_final_state,
            tier2_score=t2.score,
        )
