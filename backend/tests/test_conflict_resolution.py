"""Comprehensive unit tests for Stage 4.4 ConflictResolutionService."""

import calendar
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.conflict import (
    BatchResolutionOutcome,
    ConflictDetectionService,
    ConflictResolutionError,
    ConflictResolutionService,
    InvalidResolutionError,
    ResolutionApplicationError,
    ResolutionOutcome,
    StaleConflictError,
)
from app.models import (
    ClaimIntent,
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    ExtractedFact,
    FactReference,
    FactStatus,
    MemoryRecord,
    ResolutionAction,
    ResolutionActor,
    TemporalBound,
    TemporalPrecision,
)


def _year_bound(year: int, *, covers_full_unit: bool = False) -> TemporalBound:
    return TemporalBound(
        raw_expression=f"{year:04d}",
        precision=TemporalPrecision.YEAR,
        earliest=datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
        covers_full_unit=covers_full_unit,
    )


def _month_bound(year: int, month: int) -> TemporalBound:
    last_day = calendar.monthrange(year, month)[1]
    return TemporalBound(
        raw_expression=f"{year:04d}-{month:02d}",
        precision=TemporalPrecision.MONTH,
        earliest=datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc),
        latest=datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )


def _make_memory_and_fact(
    *,
    original_text: str,
    subject: str = "user",
    predicate: str = "employer",
    value: str = "Google",
    status: FactStatus = FactStatus.ACTIVE,
    intent: ClaimIntent = ClaimIntent.ASSERT,
    confidence: float = 0.9,
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    temporal_start: TemporalBound | None = None,
    temporal_end: TemporalBound | None = None,
    is_ongoing: bool | None = None,
    evidence: str | None = None,
    created_at: datetime | None = None,
) -> tuple[MemoryRecord, ExtractedFact]:
    fact = ExtractedFact(
        subject=subject,
        predicate=predicate,
        value=value,
        status=status,
        intent=intent,
        confidence=confidence,
        valid_from=valid_from,
        valid_until=valid_until,
        temporal_start=temporal_start,
        temporal_end=temporal_end,
        is_ongoing=is_ongoing,
        evidence=evidence,
    )
    memory = MemoryRecord(
        original_text=original_text,
        created_at=created_at or datetime(2026, 3, 1, tzinfo=timezone.utc),
        extracted_facts=[fact],
    )
    return memory, fact


@pytest.fixture
def detector() -> ConflictDetectionService:
    return ConflictDetectionService()


@pytest.fixture
def resolver() -> ConflictResolutionService:
    return ConflictResolutionService()


# --- Automatic Resolution: UPDATE, HISTORICAL_CHANGE, TERMINATION, RETRACTION, DUPLICATE, CONTRADICTION ---


def test_update_auto_resolution_rules_across_status_combinations(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """UPDATE handles ACTIVE+ACTIVE, historical+ACTIVE, historical+historical, and ACTIVE+EXPIRED."""
    # 1. ACTIVE [2020..2022, is_ongoing=None] -> ACTIVE [2023..] => SUPERSEDE_EXISTING
    m_old, f_old = _make_memory_and_fact(
        original_text="I worked at Google 2020-2022.",
        value="Google",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
        evidence="2020-2022 at Google",
    )
    m_new, f_new = _make_memory_and_fact(
        original_text="I joined Microsoft in 2023.",
        value="Microsoft",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2023),
        is_ongoing=True,
    )
    conflict = detector.detect_from_record(m_new, f_new, [m_old])[0]
    assert conflict.conflict_type is ConflictType.UPDATE

    outcome = resolver.resolve_automatically(conflict, [m_old, m_new])
    assert outcome.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert outcome.conflict.decision is not None
    assert outcome.conflict.decision.action is ResolutionAction.SUPERSEDE_EXISTING
    assert outcome.conflict.decision.decided_by is ResolutionActor.SYSTEM
    assert outcome.conflict.decision.winning_fact_id == f_new.id
    assert outcome.conflict.decision.affected_fact_ids == (f_old.id,)
    assert f_old.status is FactStatus.SUPERSEDED
    assert f_old.intent is ClaimIntent.ASSERT
    assert f_old.evidence == "2020-2022 at Google"
    assert f_new.status is FactStatus.ACTIVE
    assert f_new.is_ongoing is True

    # 2. Historical existing (EXPIRED 2020) + ACTIVE incoming (2024) => KEEP_BOTH (no status rewrite)
    m_hist, f_hist = _make_memory_and_fact(
        original_text="I lived in Delhi in 2020.",
        predicate="location",
        value="Delhi",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    m_curr, f_curr = _make_memory_and_fact(
        original_text="I moved to Mumbai in 2024.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
        is_ongoing=True,
    )
    hist_to_active = detector.detect_from_record(m_curr, f_curr, [m_hist])[0]
    res_keep = resolver.resolve_automatically(hist_to_active, [m_hist, m_curr])
    assert res_keep.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert res_keep.conflict.decision is not None
    assert res_keep.conflict.decision.action is ResolutionAction.KEEP_BOTH
    assert res_keep.mutated_fact_ids == ()
    assert f_hist.status is FactStatus.EXPIRED
    assert f_curr.status is FactStatus.ACTIVE

    # 3. Both historical (EXPIRED 2020 + EXPIRED 2023) => KEEP_BOTH
    m_hist2, f_hist2 = _make_memory_and_fact(
        original_text="I lived in Pune in 2023.",
        predicate="location",
        value="Pune",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2023),
    )
    both_hist = detector.detect_from_record(m_hist2, f_hist2, [m_hist])[0]
    res_both_hist = resolver.resolve_automatically(both_hist, [m_hist, m_hist2])
    assert res_both_hist.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert res_both_hist.conflict.decision is not None
    assert res_both_hist.conflict.decision.action is ResolutionAction.KEEP_BOTH
    assert f_hist.status is FactStatus.EXPIRED
    assert f_hist2.status is FactStatus.EXPIRED

    # 4. ACTIVE existing (2020) + EXPIRED incoming (2023) => stays OPEN (never promote EXPIRED over ACTIVE)
    m_act, f_act = _make_memory_and_fact(
        original_text="I worked at Alpha 2020-2021.",
        value="Alpha",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2021),
        is_ongoing=False,
    )
    m_exp_later, f_exp_later = _make_memory_and_fact(
        original_text="I worked at Beta in 2023.",
        value="Beta",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2023),
        temporal_end=_year_bound(2023),
    )
    act_then_exp = detector.detect_from_record(m_exp_later, f_exp_later, [m_act])[0]
    res_open = resolver.resolve_automatically(act_then_exp, [m_act, m_exp_later])
    assert res_open.conflict.status is ConflictStatus.OPEN
    assert res_open.conflict.decision is None
    assert res_open.applied_action is ResolutionAction.NO_ACTION
    assert f_act.status is FactStatus.ACTIVE
    assert f_exp_later.status is FactStatus.EXPIRED


def test_historical_change_and_duplicate_preserve_records_and_provenance(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """HISTORICAL_CHANGE keeps both; MERGE_DUPLICATE uses temporal specificity without deleting or mutating."""
    m_curr, f_curr = _make_memory_and_fact(
        original_text="I work at Microsoft since 2024.",
        value="Microsoft",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
        is_ongoing=True,
    )
    m_earlier, f_earlier = _make_memory_and_fact(
        original_text="I worked at Google in 2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    hc_conflict = detector.detect_from_record(m_earlier, f_earlier, [m_curr])[0]
    assert hc_conflict.conflict_type is ConflictType.HISTORICAL_CHANGE

    hc_outcome = resolver.resolve_automatically(hc_conflict, [m_curr, m_earlier])
    assert hc_outcome.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert hc_outcome.conflict.decision is not None
    assert hc_outcome.conflict.decision.action is ResolutionAction.KEEP_BOTH
    assert hc_outcome.mutated_fact_ids == ()
    assert f_curr.status is FactStatus.ACTIVE
    assert f_earlier.status is FactStatus.EXPIRED

    # DUPLICATE: existing has YEAR precision & higher confidence (0.99); incoming has MONTH precision & lower confidence (0.4)
    # Deterministic winner picks richer temporal precision (incoming), NOT confidence or created_at
    m_dup_year, f_dup_year = _make_memory_and_fact(
        original_text="I worked at Acme in 2025.",
        value="Acme",
        status=FactStatus.EXPIRED,
        confidence=0.99,
        temporal_start=_year_bound(2025),
        temporal_end=_year_bound(2025),
        evidence="Acme year evidence.",
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )
    m_dup_month, f_dup_month = _make_memory_and_fact(
        original_text="I worked at Acme in March 2025.",
        predicate="works_at",
        value="acme",
        status=FactStatus.EXPIRED,
        confidence=0.40,
        temporal_start=_month_bound(2025, 3),
        temporal_end=_month_bound(2025, 3),
        evidence="Acme month evidence.",
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    dup_conflict = detector.detect_from_record(m_dup_month, f_dup_month, [m_dup_year])[0]
    assert dup_conflict.conflict_type is ConflictType.DUPLICATE

    dup_outcome = resolver.resolve_automatically(
        dup_conflict, [m_dup_year, m_dup_month]
    )
    assert dup_outcome.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert dup_outcome.conflict.decision is not None
    assert dup_outcome.conflict.decision.action is ResolutionAction.MERGE_DUPLICATE
    assert dup_outcome.conflict.decision.winning_fact_id == f_dup_month.id
    assert dup_outcome.conflict.decision.affected_fact_ids == (
        f_dup_year.id,
        f_dup_month.id,
    )
    assert dup_outcome.mutated_fact_ids == ()
    # Neither MemoryRecord nor ExtractedFact evidence/confidence deleted or mutated
    assert len(m_dup_year.extracted_facts) == 1
    assert len(m_dup_month.extracted_facts) == 1
    assert f_dup_year.evidence == "Acme year evidence."
    assert f_dup_month.evidence == "Acme month evidence."


def test_termination_single_target_vs_ambiguous_targets_and_is_ongoing_clear(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """Single TERMINATION auto-expires and sets is_ongoing=False; multi-target stays OPEN."""
    m_active_a, f_active_a = _make_memory_and_fact(
        original_text="I work at Google.",
        value="Google",
        status=FactStatus.ACTIVE,
        is_ongoing=True,
    )
    m_term, f_term = _make_memory_and_fact(
        original_text="I quit Google.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )

    term_conflicts = detector.detect_from_record(m_term, f_term, [m_active_a])
    assert len(term_conflicts) == 1

    # Single plausible target -> EXPIRE_EXISTING and clears is_ongoing
    term_outcome = resolver.resolve_automatically(term_conflicts[0], [m_active_a, m_term])
    assert term_outcome.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert term_outcome.conflict.decision is not None
    assert term_outcome.conflict.decision.action is ResolutionAction.EXPIRE_EXISTING
    assert f_active_a.status is FactStatus.EXPIRED
    assert f_active_a.is_ongoing is False
    assert f_active_a.intent is ClaimIntent.ASSERT

    # Ambiguous multi-target TERMINATION stays OPEN for manual review
    m_b1, f_b1 = _make_memory_and_fact(
        original_text="I live in Bangalore.", predicate="location", value="Bangalore"
    )
    m_b2, f_b2 = _make_memory_and_fact(
        original_text="Still living in Bangalore.", predicate="location", value="Bangalore"
    )
    m_term_b, f_term_b = _make_memory_and_fact(
        original_text="I left Bangalore.",
        predicate="location",
        value="Bangalore",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    ambiguous = detector.detect_from_record(m_term_b, f_term_b, [m_b1, m_b2])
    assert len(ambiguous) == 2

    batch = resolver.resolve_batch(ambiguous, [m_b1, m_b2, m_term_b])
    assert batch.resolved == ()
    assert len(batch.unresolved_open) == 2
    assert all(out.conflict.status is ConflictStatus.OPEN for out in batch.unresolved_open)
    assert f_b1.status is FactStatus.ACTIVE
    assert f_b2.status is FactStatus.ACTIVE


def test_retraction_scope_certainty_and_ambiguity_and_terminate_intent_guard(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """RETRACTION auto-retracts unambiguous DEFINITE/UNSCOPED ASSERTs; leaves POSSIBLE/multi-target/TERMINATE OPEN."""
    # 1. Definite scoped RETRACT against single ASSERT -> RETRACT_EXISTING
    m_2019, f_2019 = _make_memory_and_fact(
        original_text="I started at Google in 2019.",
        value="Google",
        temporal_start=_year_bound(2019),
        is_ongoing=True,
    )
    m_ret_2020, f_ret_2020 = _make_memory_and_fact(
        original_text="I did not work at Google in 2020.",
        value="Google",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    c_def = detector.detect_from_record(m_ret_2020, f_ret_2020, [m_2019])[0]
    out_def = resolver.resolve_automatically(c_def, [m_2019, m_ret_2020])
    assert out_def.conflict.status is ConflictStatus.AUTO_RESOLVED
    assert out_def.conflict.decision is not None
    assert out_def.conflict.decision.action is ResolutionAction.RETRACT_EXISTING
    assert f_2019.status is FactStatus.RETRACTED
    assert f_2019.is_ongoing is False

    # 2. Scoped POSSIBLE (SAME_COARSE_BUCKET) RETRACT stays OPEN conservatively
    m_2020, f_2020 = _make_memory_and_fact(
        original_text="I worked at Google in 2020.",
        value="Google",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    c_poss = detector.detect_from_record(m_ret_2020, f_ret_2020, [m_2020])[0]
    out_poss = resolver.resolve_automatically(c_poss, [m_2020, m_ret_2020])
    assert out_poss.conflict.status is ConflictStatus.OPEN
    assert f_2020.status is FactStatus.EXPIRED

    # 3. Unscoped RETRACT hitting TERMINATE target keeps target unmutated (intent compatibility) and leaves OPEN
    m_term_ex, f_term_ex = _make_memory_and_fact(
        original_text="I quit Acme.",
        value="Acme",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    m_never_acme, f_never_acme = _make_memory_and_fact(
        original_text="I never worked at Acme.",
        value="Acme",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    c_term_ret = detector.detect_from_record(m_never_acme, f_never_acme, [m_term_ex])[0]
    out_term_ret = resolver.resolve_automatically(c_term_ret, [m_term_ex, m_never_acme])
    assert out_term_ret.conflict.status is ConflictStatus.OPEN
    assert out_term_ret.mutated_fact_ids == ()
    assert f_term_ex.status is FactStatus.EXPIRED
    assert f_term_ex.intent is ClaimIntent.TERMINATE


def test_live_conflicting_fact_protection_and_reassertion_of_retracted(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """CONFIRMED live CONFLICTING facts are protected from automatic retirement; RETRACTED stays RETRACTED."""
    # Escalate Fact A via an unresolved CONTRADICTION
    m_a, f_a = _make_memory_and_fact(
        original_text="I lived in Google campus housing in 2022.",
        predicate="location",
        value="Delhi",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2022),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
    )
    m_b, f_b = _make_memory_and_fact(
        original_text="I lived in Mumbai in 2022.",
        predicate="location",
        value="Mumbai",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2022),
        temporal_end=_year_bound(2022),
        is_ongoing=False,
    )
    c_contrad = detector.detect_from_record(m_b, f_b, [m_a])[0]
    # Also create later UPDATE, TERMINATION, RETRACTION referencing Fact A while its snapshot is ACTIVE
    m_upd, f_upd = _make_memory_and_fact(
        original_text="I moved to Pune in 2024.",
        predicate="location",
        value="Pune",
        status=FactStatus.ACTIVE,
        temporal_start=_year_bound(2024),
    )
    m_term_a, f_term_a = _make_memory_and_fact(
        original_text="I no longer live in Delhi.",
        predicate="location",
        value="Delhi",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    m_ret_a, f_ret_a = _make_memory_and_fact(
        original_text="I never lived in Delhi.",
        predicate="location",
        value="Delhi",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    c_upd = detector.detect_from_record(m_upd, f_upd, [m_a])[0]
    c_term = detector.detect_from_record(m_term_a, f_term_a, [m_a])[0]
    c_ret = detector.detect_from_record(m_ret_a, f_ret_a, [m_a])[0]

    # Mark f_a & f_b CONFLICTING via contradiction escalation (leaves c_contrad OPEN)
    esc = resolver.resolve_automatically(c_contrad, [m_a, m_b])
    assert esc.conflict.status is ConflictStatus.OPEN
    assert esc.applied_action is ResolutionAction.MARK_CONFLICTING
    assert f_a.status is FactStatus.CONFLICTING
    assert f_b.status is FactStatus.CONFLICTING

    # Now UPDATE, TERMINATION, and RETRACTION referencing Fact A MUST NOT auto-retire or mutate Fact A
    memories = [m_a, m_b, m_upd, m_term_a, m_ret_a]
    for protected_conflict in (c_upd, c_term, c_ret):
        res = resolver.resolve_automatically(protected_conflict, memories)
        assert res.conflict.status is ConflictStatus.OPEN
        assert res.mutated_fact_ids == ()
        assert f_a.status is FactStatus.CONFLICTING

    # Decision 5: Reasserting a RETRACTED fact marks ONLY the ACTIVE assertion CONFLICTING
    m_retracted, f_retracted = _make_memory_and_fact(
        original_text="I never worked at Nvidia.",
        predicate="employer",
        value="Nvidia",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    m_reassert, f_reassert = _make_memory_and_fact(
        original_text="I work at Nvidia.",
        predicate="employer",
        value="Nvidia",
        status=FactStatus.ACTIVE,
        is_ongoing=True,
    )
    c_reassert = detector.detect_from_record(m_reassert, f_reassert, [m_retracted])[0]
    reassert_esc = resolver.resolve_automatically(c_reassert, [m_retracted, m_reassert])
    assert reassert_esc.conflict.status is ConflictStatus.OPEN
    assert f_retracted.status is FactStatus.RETRACTED
    assert f_reassert.status is FactStatus.CONFLICTING


# --- Manual Resolution, Dismissal, Intent Guards & Audit Integrity ---


def test_manual_resolution_actions_restoration_and_lifecycle_locks(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """Manual resolution covers all user actions, peer-OPEN checks, and no-override locks."""
    m1, f1 = _make_memory_and_fact(
        original_text="I live in Mumbai.", predicate="location", value="Mumbai"
    )
    m2, f2 = _make_memory_and_fact(
        original_text="I live in Delhi.", predicate="location", value="Delhi"
    )
    m3, f3 = _make_memory_and_fact(
        original_text="I live in Goa.", predicate="location", value="Goa"
    )

    c12 = detector.detect_from_record(m2, f2, [m1])[0]
    c13 = detector.detect_from_record(m3, f3, [m1])[0]

    # Escalate c12 and c13 -> f1, f2, f3 become CONFLICTING
    resolver.resolve_automatically(c12, [m1, m2])
    resolver.resolve_automatically(c13, [m1, m3])
    assert f1.status is FactStatus.CONFLICTING

    # Dismissing c12 while c13 is STILL OPEN must restore f2 -> ACTIVE, keep f1 CONFLICTING!
    dismissed = resolver.dismiss_conflict(
        c12,
        [m1, m2],
        rationale="Mumbai and Delhi temporarily coexist.",
        other_open_conflicts=[c13],
    )
    assert dismissed.conflict.status is ConflictStatus.DISMISSED
    assert dismissed.conflict.decision is not None
    assert dismissed.conflict.decision.action is ResolutionAction.NO_ACTION
    assert f2.status is FactStatus.ACTIVE
    assert f1.status is FactStatus.CONFLICTING

    # Resolve c13 manually with RETRACT_INCOMING -> only remaining open conflict gone -> f1 restored ACTIVE!
    man_win = resolver.resolve_manually(
        c13,
        [m1, m3],
        action=ResolutionAction.RETRACT_INCOMING,
        rationale="Goa claim retracted by user.",
        other_open_conflicts=[],
    )
    assert man_win.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert man_win.conflict.decision is not None
    assert man_win.conflict.decision.winning_fact_id == f1.id
    assert f3.status is FactStatus.RETRACTED
    assert f1.status is FactStatus.ACTIVE

    # Already DISMISSED or MANUALLY_RESOLVED conflicts reject further resolution attempts
    with pytest.raises(InvalidResolutionError):
        resolver.resolve_manually(
            man_win.conflict,
            [m1, m3],
            action=ResolutionAction.KEEP_BOTH,
            rationale="Cannot overwrite.",
        )
    with pytest.raises(InvalidResolutionError):
        resolver.dismiss_conflict(
            dismissed.conflict, [m1, m2], rationale="Cannot re-dismiss."
        )
    with pytest.raises(InvalidResolutionError):
        resolver.resolve_automatically(man_win.conflict, [m1, m3])

    # Manual MARK_CONFLICTING transitions to MANUALLY_RESOLVED and flags both facts
    m_x, f_x = _make_memory_and_fact(original_text="Role A.", predicate="role", value="Dev")
    m_y, f_y = _make_memory_and_fact(original_text="Role B.", predicate="role", value="QA")
    c_xy = detector.detect_from_record(m_y, f_y, [m_x])[0]
    flagged = resolver.resolve_manually(
        c_xy,
        [m_x, m_y],
        action=ResolutionAction.MARK_CONFLICTING,
        rationale="Flagged for HR confirmation.",
    )
    assert flagged.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert f_x.status is FactStatus.CONFLICTING
    assert f_y.status is FactStatus.CONFLICTING

    # Manual SUPERSEDE_EXISTING on escalated CONTRADICTION restores winning fact -> ACTIVE
    m_s1, f_s1 = _make_memory_and_fact(original_text="Works at Red.", value="Red")
    m_s2, f_s2 = _make_memory_and_fact(original_text="Works at Blue.", value="Blue")
    c_s = detector.detect_from_record(m_s2, f_s2, [m_s1])[0]
    resolver.resolve_automatically(c_s, [m_s1, m_s2])
    sup_manual = resolver.resolve_manually(
        c_s,
        [m_s1, m_s2],
        action=ResolutionAction.SUPERSEDE_EXISTING,
        rationale="Switched from Red to Blue.",
    )
    assert sup_manual.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert f_s1.status is FactStatus.SUPERSEDED
    assert f_s2.status is FactStatus.ACTIVE

    # Manual KEEP_BOTH restores both CONFLICTING facts -> ACTIVE
    m_k1, f_k1 = _make_memory_and_fact(original_text="Loc A.", predicate="location", value="A")
    m_k2, f_k2 = _make_memory_and_fact(original_text="Loc B.", predicate="location", value="B")
    c_k = detector.detect_from_record(m_k2, f_k2, [m_k1])[0]
    resolver.resolve_automatically(c_k, [m_k1, m_k2])
    kept = resolver.resolve_manually(
        c_k, [m_k1, m_k2], action=ResolutionAction.KEEP_BOTH, rationale="Split week residences."
    )
    assert kept.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert f_k1.status is FactStatus.ACTIVE
    assert f_k2.status is FactStatus.ACTIVE

    # Manual EXPIRE_EXISTING and RETRACT_EXISTING directly
    m_e1, f_e1 = _make_memory_and_fact(original_text="Job 1.", value="Job1")
    m_e2, f_e2 = _make_memory_and_fact(
        original_text="Left Job 1.", value="Job1", status=FactStatus.EXPIRED, intent=ClaimIntent.TERMINATE
    )
    c_e = detector.detect_from_record(m_e2, f_e2, [m_e1])[0]
    exp_man = resolver.resolve_manually(
        c_e, [m_e1, m_e2], action=ResolutionAction.EXPIRE_EXISTING, rationale="User expired Job1."
    )
    assert exp_man.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert f_e1.status is FactStatus.EXPIRED

    # Manual SUPERSEDE_EXISTING / EXPIRE_EXISTING rejected when existing fact has RETRACT intent
    m_ret_ex, f_ret_ex = _make_memory_and_fact(
        original_text="Never Acme.",
        value="Acme",
        status=FactStatus.CONFLICTING,
        intent=ClaimIntent.RETRACT,
    )
    m_re_act, f_re_act = _make_memory_and_fact(original_text="At Acme.", value="Acme")
    c_re_bad = detector.detect_from_record(m_re_act, f_re_act, [m_ret_ex])[0]
    with pytest.raises(InvalidResolutionError, match="RETRACT"):
        resolver.resolve_manually(
            c_re_bad,
            [m_ret_ex, m_re_act],
            action=ResolutionAction.SUPERSEDE_EXISTING,
            rationale="Invalid supersede on RETRACT fact.",
        )

    # Manual RETRACT_EXISTING on CONTRADICTION against RETRACTED keeps existing RETRACTED and restores incoming ACTIVE
    m_r_only, f_r_only = _make_memory_and_fact(
        original_text="Never Beta.",
        value="Beta",
        status=FactStatus.RETRACTED,
        intent=ClaimIntent.RETRACT,
    )
    m_r_inc, f_r_inc = _make_memory_and_fact(original_text="At Beta.", value="Beta")
    c_r_reassert = detector.detect_from_record(m_r_inc, f_r_inc, [m_r_only])[0]
    resolver.resolve_automatically(c_r_reassert, [m_r_only, m_r_inc])
    assert f_r_inc.status is FactStatus.CONFLICTING
    ret_ex_man = resolver.resolve_manually(
        c_r_reassert,
        [m_r_only, m_r_inc],
        action=ResolutionAction.RETRACT_EXISTING,
        rationale="Confirm Beta retraction kept and restore active Beta.",
    )
    assert ret_ex_man.conflict.status is ConflictStatus.MANUALLY_RESOLVED
    assert f_r_only.status is FactStatus.RETRACTED
    assert f_r_inc.status is FactStatus.ACTIVE

    # Incompatible ClaimIntent manual actions raise InvalidResolutionError (no ValidationError leak)
    m_term, f_term = _make_memory_and_fact(
        original_text="I quit Beta.",
        value="Beta",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    m_beta, f_beta = _make_memory_and_fact(original_text="I work at Beta.", value="Beta")
    c_term = detector.detect_from_record(m_term, f_term, [m_beta])[0]
    with pytest.raises(InvalidResolutionError, match="TERMINATE"):
        resolver.resolve_manually(
            c_term,
            [m_beta, m_term],
            action=ResolutionAction.RETRACT_INCOMING,
            rationale="Invalid retract on TERMINATE.",
        )
    assert f_term.status is FactStatus.EXPIRED
    assert f_term.intent is ClaimIntent.TERMINATE


def test_auto_resolved_lock_and_user_protected_facts(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """AUTO_RESOLVED cannot be overridden manually; USER-resolved winners are protected from auto-resolution."""
    m1, f1 = _make_memory_and_fact(
        original_text="Worked at Alpha 2020-2021.",
        value="Alpha",
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2021),
        is_ongoing=False,
    )
    m2, f2 = _make_memory_and_fact(
        original_text="Joined Beta 2023.",
        value="Beta",
        temporal_start=_year_bound(2023),
        is_ongoing=True,
    )
    c_upd = detector.detect_from_record(m2, f2, [m1])[0]
    auto_done = resolver.resolve_automatically(c_upd, [m1, m2])
    assert auto_done.conflict.status is ConflictStatus.AUTO_RESOLVED

    with pytest.raises(InvalidResolutionError, match="overwritten"):
        resolver.resolve_manually(
            auto_done.conflict,
            [m1, m2],
            action=ResolutionAction.KEEP_BOTH,
            rationale="Attempted override of AUTO_RESOLVED.",
        )

    # USER-resolved winner f2 is protected from subsequent auto-termination
    m_term, f_term = _make_memory_and_fact(
        original_text="Left Beta.",
        value="Beta",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    m_gamma, f_gamma = _make_memory_and_fact(original_text="Alt.", value="Gamma")
    c_manual_ref = detector.detect_from_record(m_gamma, f_gamma, [m2])[0]
    user_confirmed = ConflictRecord(
        conflict_type=ConflictType.CONTRADICTION,
        status=ConflictStatus.MANUALLY_RESOLVED,
        subject="user",
        predicate="employer",
        existing_fact=FactReference.from_record(m2, f2),
        incoming_fact=FactReference.from_record(m_gamma, f_gamma),
        temporal_comparison=c_manual_ref.temporal_comparison,
        decision={
            "action": ResolutionAction.RETRACT_INCOMING,
            "decided_by": ResolutionActor.USER,
            "winning_fact_id": f2.id,
            "affected_fact_ids": (f_gamma.id,),
            "rationale": "User confirmed Beta is active.",
        },  # type: ignore[arg-type]
    )

    c_term_beta = detector.detect_from_record(m_term, f_term, [m2])[0]
    protected_out = resolver.resolve_automatically(
        c_term_beta, [m2, m_term], resolved_conflicts=[user_confirmed]
    )
    assert protected_out.conflict.status is ConflictStatus.OPEN
    assert f2.status is FactStatus.ACTIVE


# --- Batch Processing, Staleness Matrix, Generators, and Atomicity ---


def test_batch_resolution_deterministic_ordering_stale_skipping_and_errors(
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """Batch isolates stale and invalid conflicts while processing valid ones atomically via generators."""
    m_a, f_a = _make_memory_and_fact(original_text="I work at Google.", value="Google")
    m_b, f_b = _make_memory_and_fact(original_text="I work at Microsoft.", value="Microsoft")
    m_c, f_c = _make_memory_and_fact(
        original_text="I worked at Infosys in 2020.",
        value="Infosys",
        status=FactStatus.EXPIRED,
        temporal_start=_year_bound(2020),
        temporal_end=_year_bound(2020),
    )
    m_d, f_d = _make_memory_and_fact(
        original_text="I work at Meta since 2024.",
        value="Meta",
        temporal_start=_year_bound(2024),
    )
    m_term_a, f_term_a = _make_memory_and_fact(
        original_text="I quit Google.",
        value="Google",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )

    c_term = detector.detect_from_record(m_term_a, f_term_a, [m_a])[0]
    c_contrad = detector.detect_from_record(m_b, f_b, [m_a])[0]
    c_hc = detector.detect_from_record(m_c, f_c, [m_d])[0]
    # Also create an already-DISMISSED conflict to verify batch records it in errors
    m_apple, f_apple = _make_memory_and_fact(original_text="At Apple.", value="Apple")
    already_dismissed = resolver.dismiss_conflict(
        detector.detect_from_record(m_apple, f_apple, [m_b])[0],
        [m_b, m_apple],
        rationale="Dismissed earlier.",
    ).conflict

    # Materialize one-shot generators; duplicate c_term ID deduplicated safely
    mem_gen = (m for m in [m_a, m_b, m_c, m_d, m_term_a, m_apple])
    conflict_gen = (c for c in [c_contrad, c_term, c_hc, c_term, already_dismissed])

    batch = resolver.resolve_batch(conflict_gen, mem_gen)
    assert isinstance(batch, BatchResolutionOutcome)

    # c_term expires f_a first -> c_hc resolves KEEP_BOTH -> c_contrad skipped as stale -> already_dismissed in errors
    assert {r.conflict.id for r in batch.resolved} == {c_term.id, c_hc.id}
    assert batch.unresolved_open == ()
    assert [s.conflict.id for s in batch.skipped] == [c_contrad.id]
    assert "status changed" in batch.skipped[0].reason
    assert [e.conflict.id for e in batch.errors] == [already_dismissed.id]
    assert f_a.status is FactStatus.EXPIRED
    assert f_b.status is FactStatus.ACTIVE


@pytest.mark.parametrize(
    "mutate_field",
    [
        "subject",
        "predicate",
        "value",
        "confidence",
        "valid_from",
        "valid_until",
        "temporal_start",
        "temporal_end",
        "intent",
        "is_ongoing",
        "evidence",
        "status",
        "memory_created_at",
        "missing_fact",
    ],
)
def test_complete_freshness_snapshot_staleness_detection(
    mutate_field: str,
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """Any live divergence from FactReference snapshot fields raises StaleConflictError."""
    use_valid_dt = mutate_field in {"valid_from", "valid_until"}
    m1, f1 = _make_memory_and_fact(
        original_text="Original mem 1.",
        value="Google",
        confidence=0.8,
        valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc) if use_valid_dt else None,
        temporal_start=None if use_valid_dt else _year_bound(2024),
        is_ongoing=True,
        evidence="Exact evidence 1.",
    )
    m2, f2 = _make_memory_and_fact(original_text="Original mem 2.", value="Microsoft")
    conflict = detector.detect_from_record(m2, f2, [m1])[0]
    memories: list[MemoryRecord] = [m1, m2]

    # Mutate one field cleanly on live fact/memory
    if mutate_field == "subject":
        f1.subject = "alice"
    elif mutate_field == "predicate":
        f1.predicate = "role"
    elif mutate_field == "value":
        f1.value = "Apple"
    elif mutate_field == "confidence":
        f1.confidence = 0.5
    elif mutate_field == "valid_from":
        f1.valid_from = datetime(2024, 6, 1, tzinfo=timezone.utc)
    elif mutate_field == "valid_until":
        f1.is_ongoing = False
        f1.valid_until = datetime(2025, 1, 1, tzinfo=timezone.utc)
    elif mutate_field == "temporal_start":
        f1.temporal_start = _month_bound(2024, 1)
    elif mutate_field == "temporal_end":
        f1.is_ongoing = False
        f1.temporal_end = _year_bound(2025)
    elif mutate_field == "intent":
        f1.status = FactStatus.EXPIRED
        f1.intent = ClaimIntent.TERMINATE
    elif mutate_field == "is_ongoing":
        f1.is_ongoing = False
    elif mutate_field == "evidence":
        f1.evidence = "Tampered evidence."
    elif mutate_field == "status":
        f1.status = FactStatus.RETRACTED
    elif mutate_field == "memory_created_at":
        memories = [
            m1.model_copy(
                update={"created_at": datetime(2020, 1, 1, tzinfo=timezone.utc)}
            ),
            m2,
        ]
    elif mutate_field == "missing_fact":
        m1.extracted_facts.clear()

    with pytest.raises(StaleConflictError):
        resolver.resolve_automatically(conflict, memories)


def test_atomicity_rollback_on_second_fact_failure_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
    detector: ConflictDetectionService,
    resolver: ConflictResolutionService,
) -> None:
    """If second live fact assignment fails, first fact rolls back completely cleanly."""
    m1, f1 = _make_memory_and_fact(
        original_text="Live in Delhi.",
        predicate="location",
        value="Delhi",
        is_ongoing=True,
    )
    m2, f2 = _make_memory_and_fact(
        original_text="Live in Mumbai.",
        predicate="location",
        value="Mumbai",
        is_ongoing=True,
    )
    conflict = detector.detect_from_record(m2, f2, [m1])[0]

    original_setattr = ExtractedFact.__setattr__
    call_count = {"n": 0}

    def failing_on_second_status(self: ExtractedFact, name: str, value: object) -> None:
        if name == "status" and self.id == f2.id:
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("Simulated mid-transaction failure on second fact.")
        original_setattr(self, name, value)

    monkeypatch.setattr(ExtractedFact, "__setattr__", failing_on_second_status)
    with pytest.raises(ResolutionApplicationError, match="rolled back"):
        resolver.resolve_automatically(conflict, [m1, m2])

    # First fact was rolled back to original status & is_ongoing cleanly
    assert f1.status is FactStatus.ACTIVE
    assert f1.is_ongoing is True
    assert f2.status is FactStatus.ACTIVE
    assert f2.is_ongoing is True

    # Batch item failure isolates rollback to the failing conflict while keeping prior valid resolutions
    m_ok1, f_ok1 = _make_memory_and_fact(original_text="Worked at Zeta.", value="Zeta")
    m_ok_term, f_ok_term = _make_memory_and_fact(
        original_text="Quit Zeta.",
        value="Zeta",
        status=FactStatus.EXPIRED,
        intent=ClaimIntent.TERMINATE,
    )
    c_ok_term = detector.detect_from_record(m_ok_term, f_ok_term, [m_ok1])[0]

    m_f1, f_f1 = _make_memory_and_fact(
        original_text="Lived X.", predicate="location", value="X", is_ongoing=True
    )
    m_f2, f_f2 = _make_memory_and_fact(
        original_text="Lived Y.", predicate="location", value="Y", is_ongoing=True
    )
    c_fail_batch = detector.detect_from_record(m_f2, f_f2, [m_f1])[0]

    call_count_batch = {"n": 0}

    def fail_on_f_f2(self: ExtractedFact, name: str, value: object) -> None:
        if name == "status" and self.id == f_f2.id:
            call_count_batch["n"] += 1
            if call_count_batch["n"] == 1:
                raise RuntimeError("Batch item failure on second fact.")
        original_setattr(self, name, value)

    monkeypatch.setattr(ExtractedFact, "__setattr__", fail_on_f_f2)
    batch_res = resolver.resolve_batch(
        [c_ok_term, c_fail_batch], [m_ok1, m_ok_term, m_f1, m_f2]
    )
    assert [r.conflict.id for r in batch_res.resolved] == [c_ok_term.id]
    assert f_ok1.status is FactStatus.EXPIRED
    assert len(batch_res.errors) == 1
    assert batch_res.errors[0].conflict.id == c_fail_batch.id
    assert batch_res.errors[0].error_type == "ResolutionApplicationError"
    assert f_f1.status is FactStatus.ACTIVE
    assert f_f1.is_ongoing is True
    assert f_f2.status is FactStatus.ACTIVE

    # Input type guards reject str/bytes and invalid types
    with pytest.raises(TypeError):
        resolver.resolve_automatically("bad-conflict", [m1, m2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolver.resolve_automatically(conflict, "bad-memories")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolver.resolve_batch("bad-conflicts", [m1, m2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolver.resolve_batch([conflict], b"bad-bytes")  # type: ignore[arg-type]
