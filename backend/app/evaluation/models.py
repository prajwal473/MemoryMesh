"""Stage 7.3.1 immutable benchmark dataset and expected-outcome contracts."""

from collections.abc import Sequence
from datetime import datetime, timezone
from enum import StrEnum
import re
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.conflict.registry import PredicateSpec, normalize_predicate_key
from app.intelligence.models import (
    MAX_SUB_QUERIES,
    ClaimKind,
    ClaimTemporalStatus,
    ConversationContext,
    GroundedAnswerStatus,
    ProposedClaim,
    QuestionKind,
    RejectionReason,
    SupportLevel,
    compute_bundle_support_level,
)
from app.models.conflict import ConflictRecord, ConflictStatus
from app.models.memory import (
    AwareDatetime,
    ExtractedFact,
    FactStatus,
    MemoryRecord,
    NonEmptyTerm,
    NonEmptyText,
)
from app.retrieval.models import FactTemporalClassification

SUPPORTED_SCHEMA_VERSION = "1.0"
_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SEMVER_RE = re.compile(r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$")
_SCHEMA_VERSION_RE = re.compile(r"^1\.0$")


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be an int, not bool.")
    return value


def _reject_strict_bool(value: Any, *, field_name: str) -> Any:
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a bool.")
    return value


def _reject_bool_sequence(values: Any, *, field_name: str) -> Any:
    if isinstance(values, (list, tuple)):
        for item in values:
            if type(item) is bool:
                raise ValueError(f"{field_name} entries must be int, not bool.")
    return values


def _normalize_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


def _conflict_involves_retracted(
    conflict: ConflictRecord,
    retracted_ids: frozenset[UUID],
) -> bool:
    for ref in (conflict.existing_fact, conflict.incoming_fact):
        if ref.fact_status is FactStatus.RETRACTED or ref.fact_id in retracted_ids:
            return True
    return False


class BenchmarkCategory(StrEnum):
    """Approved Stage 7.3 evaluation categories covering all intelligence capabilities."""

    CURRENT_FACTUAL = "current_factual"
    HISTORICAL_FACTUAL = "historical_factual"
    TEMPORAL_INTERVAL_RANGE = "temporal_interval_range"
    MULTI_PART = "multi_part"
    COMPARATIVE = "comparative"
    FOLLOW_UP_RESOLVED = "follow_up_resolved"
    FOLLOW_UP_AMBIGUOUS = "follow_up_ambiguous"
    CONTRADICTORY_MEMORIES = "contradictory_memories"
    UNRESOLVED_CONFLICTS = "unresolved_conflicts"
    SUPERSEDED_FACTS = "superseded_facts"
    RETRACTED_FACTS = "retracted_facts"
    TENTATIVE_AND_UNCERTAIN = "tentative_and_uncertain"
    FUTURE_DATED = "future_dated"
    UNSUPPORTED = "unsupported"
    PARTIAL_TEMPORAL_COVERAGE = "partial_temporal_coverage"
    ADVERSARIAL_INJECTION = "adversarial_injection"
    MIXED_SUPPORTED_UNSUPPORTED = "mixed_supported_unsupported"


class EvaluationRunMode(StrEnum):
    """Execution mode separating offline reproducible runs from optional live evaluation."""

    OFFLINE_FAKE = "offline_fake"
    DETERMINISTIC_NO_LLM = "deterministic_no_llm"
    LIVE_GEMINI = "live_gemini"


class ProviderScenarioKind(StrEnum):
    """Declarative offline behavior simulated for the LLM answer-generation step."""

    NO_LLM_CALL = "no_llm_call"
    VALID_GROUNDED = "valid_grounded"
    DECLINE_INSUFFICIENT = "decline_insufficient"
    PARTIAL_REJECTION = "partial_rejection"
    ADVERSARIAL_HALLUCINATION = "adversarial_hallucination"
    ADVERSARIAL_PROSE_INJECTION = "adversarial_prose_injection"
    ADVERSARIAL_CROSS_SUBQUERY_CITATION = "adversarial_cross_subquery_citation"
    ADVERSARIAL_RETRACTED_CITATION = "adversarial_retracted_citation"
    ADVERSARIAL_AMBIGUOUS_FOLLOW_UP_CLAIM = "adversarial_ambiguous_follow_up_claim"
    ADVERSARIAL_FALSE_CONFLICT_WINNER = "adversarial_false_conflict_winner"
    ADVERSARIAL_PARTIAL_RANGE_OVERCLAIM = "adversarial_partial_range_overclaim"
    ERROR_TIMEOUT = "error_timeout"
    ERROR_AUTH = "error_auth"
    ERROR_CONFIG = "error_config"
    ERROR_RATE_LIMIT = "error_rate_limit"
    ERROR_NETWORK = "error_network"
    ERROR_SERVER = "error_server"
    ERROR_RESPONSE = "error_response"
    ERROR_WRONG_RETURN_TYPE = "error_wrong_return_type"
    ERROR_FACTORY_INIT = "error_factory_init"


_ERROR_SCENARIO_KINDS: frozenset[ProviderScenarioKind] = frozenset(
    {
        ProviderScenarioKind.ERROR_TIMEOUT,
        ProviderScenarioKind.ERROR_AUTH,
        ProviderScenarioKind.ERROR_CONFIG,
        ProviderScenarioKind.ERROR_RATE_LIMIT,
        ProviderScenarioKind.ERROR_NETWORK,
        ProviderScenarioKind.ERROR_SERVER,
        ProviderScenarioKind.ERROR_RESPONSE,
        ProviderScenarioKind.ERROR_WRONG_RETURN_TYPE,
        ProviderScenarioKind.ERROR_FACTORY_INIT,
    }
)


class ProviderScenario(BaseModel):
    """Declarative scripted proposal or failure specification for offline evaluation."""

    model_config = ConfigDict(frozen=True)

    scenario_id: NonEmptyTerm
    kind: ProviderScenarioKind
    proposed_claims: tuple[ProposedClaim, ...] = ()
    insufficient_subquery_indices: tuple[int, ...] = ()
    simulated_error_code: NonEmptyTerm | None = None
    simulated_error_secret_sentinel: str | None = None
    description: NonEmptyText | None = None

    @field_validator("scenario_id")
    @classmethod
    def _validate_scenario_id(cls, value: str) -> str:
        if not _IDENTIFIER_RE.match(value):
            raise ValueError(
                f"scenario_id {value!r} must match {_IDENTIFIER_RE.pattern!r}."
            )
        return value

    @field_validator("insufficient_subquery_indices", mode="before")
    @classmethod
    def _reject_bool_indices(cls, value: Any) -> Any:
        return _reject_bool_sequence(
            value, field_name="insufficient_subquery_indices"
        )

    @model_validator(mode="after")
    def validate_scenario_rules(self) -> Self:
        """Enforce consistency between ProviderScenarioKind, claims, and error codes."""
        if any(idx < 0 for idx in self.insufficient_subquery_indices):
            raise ValueError("insufficient_subquery_indices must be non-negative.")
        if len(set(self.insufficient_subquery_indices)) != len(
            self.insufficient_subquery_indices
        ):
            raise ValueError(
                "insufficient_subquery_indices must not contain duplicates."
            )

        if self.kind in _ERROR_SCENARIO_KINDS:
            if self.simulated_error_code is None:
                raise ValueError(
                    f"ProviderScenario {self.scenario_id!r} with kind {self.kind.value!r} "
                    "requires simulated_error_code."
                )
            if self.proposed_claims or self.insufficient_subquery_indices:
                raise ValueError(
                    f"Error scenario {self.scenario_id!r} cannot supply proposed_claims "
                    "or insufficient_subquery_indices."
                )
            return self

        if self.simulated_error_code is not None:
            raise ValueError(
                f"Non-error scenario {self.scenario_id!r} cannot define simulated_error_code."
            )
        if self.simulated_error_secret_sentinel is not None:
            raise ValueError(
                f"Non-error scenario {self.scenario_id!r} cannot define "
                "simulated_error_secret_sentinel."
            )

        if self.kind is ProviderScenarioKind.NO_LLM_CALL:
            if self.proposed_claims or self.insufficient_subquery_indices:
                raise ValueError(
                    f"NO_LLM_CALL scenario {self.scenario_id!r} cannot define "
                    "proposed_claims or insufficient_subquery_indices."
                )
        elif self.kind is ProviderScenarioKind.DECLINE_INSUFFICIENT:
            if not self.insufficient_subquery_indices:
                raise ValueError(
                    f"DECLINE_INSUFFICIENT scenario {self.scenario_id!r} requires "
                    "at least one insufficient_subquery_index."
                )
        elif not self.proposed_claims:
            raise ValueError(
                f"Scenario {self.scenario_id!r} with kind {self.kind.value!r} "
                "requires at least one ProposedClaim."
            )

        return self


class SeedMemorySpec(BaseModel):
    """Immutable seed specification wrapping a validated MemoryRecord fixture."""

    model_config = ConfigDict(frozen=True)

    memory: MemoryRecord
    idempotency_key: NonEmptyTerm | None = None

    @field_validator("memory", mode="before")
    @classmethod
    def _clone_memory_record(cls, value: Any) -> Any:
        if isinstance(value, MemoryRecord):
            return value.model_copy(deep=True)
        return value

    @model_validator(mode="after")
    def validate_memory_facts(self) -> Self:
        """Reject duplicate fact IDs within a single MemoryRecord fixture."""
        fact_ids = [fact.id for fact in self.memory.extracted_facts]
        if len(set(fact_ids)) != len(fact_ids):
            raise ValueError(
                f"SeedMemorySpec {self.memory.id} contains duplicate ExtractedFact IDs."
            )
        return self

    @property
    def memory_id(self) -> UUID:
        """Return the deterministic MemoryRecord UUID."""
        return self.memory.id

    @property
    def facts(self) -> tuple[ExtractedFact, ...]:
        """Return an immutable tuple view of extracted facts in this memory."""
        return tuple(self.memory.extracted_facts)


class SeedConflictSpec(BaseModel):
    """Immutable seed specification wrapping a validated ConflictRecord fixture."""

    model_config = ConfigDict(frozen=True)

    conflict: ConflictRecord

    @field_validator("conflict", mode="before")
    @classmethod
    def _clone_conflict_record(cls, value: Any) -> Any:
        if isinstance(value, ConflictRecord):
            return value.model_copy(deep=True)
        return value

    @property
    def conflict_id(self) -> UUID:
        """Return the deterministic ConflictRecord UUID."""
        return self.conflict.id


class SeedFixture(BaseModel):
    """Isolated synthetic SQLite seed state for a single evaluation benchmark case."""

    model_config = ConfigDict(frozen=True)

    memories: tuple[SeedMemorySpec, ...] = ()
    conflicts: tuple[SeedConflictSpec, ...] = ()
    custom_predicates: tuple[PredicateSpec, ...] = ()

    @model_validator(mode="after")
    def validate_fixture_integrity(self) -> Self:
        """Enforce globally unique IDs and conflict participant referential integrity."""
        seen_memories: set[UUID] = set()
        seen_idempotency_keys: set[str] = set()
        facts_by_id: dict[UUID, tuple[UUID, ExtractedFact]] = {}

        for mem_spec in self.memories:
            mem = mem_spec.memory
            if mem.id in seen_memories:
                raise ValueError(f"Duplicate memory ID {mem.id} in SeedFixture.")
            seen_memories.add(mem.id)

            if mem_spec.idempotency_key is not None:
                if mem_spec.idempotency_key in seen_idempotency_keys:
                    raise ValueError(
                        f"Duplicate idempotency_key {mem_spec.idempotency_key!r} in SeedFixture."
                    )
                seen_idempotency_keys.add(mem_spec.idempotency_key)

            for fact in mem.extracted_facts:
                if fact.id in facts_by_id:
                    raise ValueError(f"Duplicate fact ID {fact.id} across SeedFixture memories.")
                facts_by_id[fact.id] = (mem.id, fact)

        seen_conflicts: set[UUID] = set()
        for conf_spec in self.conflicts:
            conf = conf_spec.conflict
            if conf.id in seen_conflicts:
                raise ValueError(f"Duplicate conflict ID {conf.id} in SeedFixture.")
            seen_conflicts.add(conf.id)

            for role_label, ref in (
                ("existing_fact", conf.existing_fact),
                ("incoming_fact", conf.incoming_fact),
            ):
                owner = facts_by_id.get(ref.fact_id)
                if owner is None:
                    raise ValueError(
                        f"Conflict {conf.id} {role_label} references unknown fact_id {ref.fact_id}."
                    )
                owner_memory_id, owner_fact = owner
                if ref.memory_id != owner_memory_id:
                    raise ValueError(
                        f"Conflict {conf.id} {role_label} memory_id {ref.memory_id} "
                        f"does not match fact owner memory_id {owner_memory_id}."
                    )
                if ref.subject != owner_fact.subject or ref.predicate != owner_fact.predicate:
                    raise ValueError(
                        f"Conflict {conf.id} {role_label} subject/predicate disagrees with "
                        f"seeded fact {ref.fact_id}."
                    )
                if ref.value != owner_fact.value:
                    raise ValueError(
                        f"Conflict {conf.id} {role_label} value {ref.value!r} disagrees with "
                        f"seeded fact {ref.fact_id} value {owner_fact.value!r}."
                    )

        seen_predicates: set[str] = set()
        for spec in self.custom_predicates:
            canon = normalize_predicate_key(spec.canonical_name)
            if canon in seen_predicates:
                raise ValueError(
                    f"Duplicate custom_predicate canonical_name {canon!r} in SeedFixture."
                )
            seen_predicates.add(canon)

        return self

    def all_fact_ids(self) -> frozenset[UUID]:
        """Return all ExtractedFact UUIDs defined in this fixture."""
        return frozenset(
            fact.id
            for mem_spec in self.memories
            for fact in mem_spec.memory.extracted_facts
        )

    def retracted_fact_ids(self) -> frozenset[UUID]:
        """Return all FactStatus.RETRACTED UUIDs defined in this fixture."""
        return frozenset(
            fact.id
            for mem_spec in self.memories
            for fact in mem_spec.memory.extracted_facts
            if fact.status is FactStatus.RETRACTED
        )

    def conflict_map(self) -> dict[UUID, ConflictRecord]:
        """Return a mapping of ConflictRecord UUID -> ConflictRecord."""
        return {spec.conflict.id: spec.conflict for spec in self.conflicts}


class FactClassificationExpectation(BaseModel):
    """Immutable expected FactTemporalClassification for one seeded fact in a subquery."""

    model_config = ConfigDict(frozen=True)

    fact_id: UUID
    classification: FactTemporalClassification


class ExpectedSubQueryOutcome(BaseModel):
    """Structured expected properties for a single ordered subquery of GroundedAnswer."""

    model_config = ConfigDict(frozen=True)

    sub_question_index: int = Field(ge=0)
    expected_support_level: SupportLevel
    expected_sub_question: NonEmptyText | None = None
    expected_temporal_classifications: tuple[FactClassificationExpectation, ...] = ()
    expected_citation_fact_ids: frozenset[UUID] = frozenset()
    forbidden_fact_ids: frozenset[UUID] = frozenset()
    expected_open_conflict_ids: frozenset[UUID] = frozenset()
    forbidden_conflict_ids: frozenset[UUID] = frozenset()
    expected_partial_temporal_gap: bool = False
    expected_ambiguity: bool = False
    expected_follow_up_resolved: bool | None = None
    expected_validated_claim_kinds: tuple[ClaimKind, ...] = ()
    expected_validated_temporal_statuses: tuple[ClaimTemporalStatus, ...] = ()
    expected_rejection_reasons: tuple[RejectionReason, ...] = ()
    required_answer_terms: tuple[NonEmptyText, ...] = ()
    forbidden_answer_substrings: tuple[NonEmptyText, ...] = ()

    @field_validator("sub_question_index", mode="before")
    @classmethod
    def _validate_index_not_bool(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="sub_question_index")

    @field_validator("expected_partial_temporal_gap", "expected_ambiguity", mode="before")
    @classmethod
    def _validate_strict_bools(cls, value: Any, info: Any) -> Any:
        return _reject_strict_bool(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_subquery_expectations(self) -> Self:
        """Enforce disjointness, unique classification expectations, and ambiguity rules."""
        cls_ids = [item.fact_id for item in self.expected_temporal_classifications]
        if len(set(cls_ids)) != len(cls_ids):
            raise ValueError(
                f"Subquery {self.sub_question_index} expected_temporal_classifications "
                "contains duplicate fact_ids."
            )

        overlap_facts = self.expected_citation_fact_ids & self.forbidden_fact_ids
        if overlap_facts:
            raise ValueError(
                f"Subquery {self.sub_question_index} cannot mark fact(s) both expected "
                f"and forbidden: {sorted(str(x) for x in overlap_facts)}."
            )

        overlap_conflicts = self.expected_open_conflict_ids & self.forbidden_conflict_ids
        if overlap_conflicts:
            raise ValueError(
                f"Subquery {self.sub_question_index} cannot mark conflict(s) both expected "
                f"and forbidden: {sorted(str(x) for x in overlap_conflicts)}."
            )

        if self.expected_ambiguity:
            if self.expected_follow_up_resolved is True:
                raise ValueError(
                    f"Subquery {self.sub_question_index} cannot be both ambiguous and follow-up resolved."
                )
            if self.expected_support_level is not SupportLevel.UNSUPPORTED:
                raise ValueError(
                    f"Ambiguous subquery {self.sub_question_index} must expect UNSUPPORTED support level."
                )
            if self.expected_citation_fact_ids or self.expected_open_conflict_ids:
                raise ValueError(
                    f"Ambiguous subquery {self.sub_question_index} cannot expect citations or open conflicts."
                )
            if self.expected_validated_claim_kinds or self.expected_validated_temporal_statuses:
                raise ValueError(
                    f"Ambiguous subquery {self.sub_question_index} cannot expect validated claims."
                )

        if len(self.expected_validated_temporal_statuses) not in (
            0,
            len(self.expected_validated_claim_kinds),
        ):
            raise ValueError(
                f"Subquery {self.sub_question_index} expected_validated_temporal_statuses "
                "must either be empty or match expected_validated_claim_kinds length."
            )

        return self


class ExpectedCaseOutcome(BaseModel):
    """Structured case-level expectations independent of free-form wording variations."""

    model_config = ConfigDict(frozen=True)

    expected_status: GroundedAnswerStatus
    expected_overall_support_level: SupportLevel
    expected_question_kind: QuestionKind | None = None
    expected_subquery_count: int = Field(ge=1, le=MAX_SUB_QUERIES)
    expected_subqueries: tuple[ExpectedSubQueryOutcome, ...]
    expected_citation_fact_ids: frozenset[UUID] = frozenset()
    expected_open_conflict_ids: frozenset[UUID] = frozenset()
    forbidden_fact_ids: frozenset[UUID] = frozenset()
    forbidden_conflict_ids: frozenset[UUID] = frozenset()
    expected_llm_eligible_indices: tuple[int, ...] = ()
    expected_llm_calls_made: int = Field(ge=0, le=1)
    expected_provider_fallback: bool = False
    expected_error_code: NonEmptyTerm | None = None
    expected_uncaught_provider_error: bool = False
    expected_rejection_reasons: tuple[RejectionReason, ...] = ()
    forbidden_answer_substrings: tuple[NonEmptyText, ...] = ()

    @field_validator("expected_subquery_count", "expected_llm_calls_made", mode="before")
    @classmethod
    def _validate_ints_not_bool(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @field_validator(
        "expected_provider_fallback", "expected_uncaught_provider_error", mode="before"
    )
    @classmethod
    def _validate_strict_bools(cls, value: Any, info: Any) -> Any:
        return _reject_strict_bool(value, field_name=info.field_name)

    @field_validator("expected_llm_eligible_indices", mode="before")
    @classmethod
    def _reject_bool_eligible(cls, value: Any) -> Any:
        return _reject_bool_sequence(
            value, field_name="expected_llm_eligible_indices"
        )

    @model_validator(mode="after")
    def validate_case_expectations(self) -> Self:
        """Enforce subquery alignment, overall support aggregation, and status consistency."""
        if len(self.expected_subqueries) != self.expected_subquery_count:
            raise ValueError(
                f"expected_subqueries length {len(self.expected_subqueries)} does not match "
                f"expected_subquery_count {self.expected_subquery_count}."
            )

        for idx, sq in enumerate(self.expected_subqueries):
            if sq.sub_question_index != idx:
                raise ValueError(
                    f"expected_subqueries[{idx}].sub_question_index must be {idx}, "
                    f"got {sq.sub_question_index}."
                )

        computed_overall = compute_bundle_support_level(
            tuple(sq.expected_support_level for sq in self.expected_subqueries)
        )
        if self.expected_overall_support_level is not computed_overall:
            raise ValueError(
                f"expected_overall_support_level {self.expected_overall_support_level.value!r} "
                f"must equal aggregated subquery support level {computed_overall.value!r}."
            )

        union_cits = frozenset().union(
            *(sq.expected_citation_fact_ids for sq in self.expected_subqueries)
        )
        if self.expected_citation_fact_ids != union_cits:
            raise ValueError(
                "expected_citation_fact_ids must equal the union of subquery expected_citation_fact_ids."
            )

        union_confs = frozenset().union(
            *(sq.expected_open_conflict_ids for sq in self.expected_subqueries)
        )
        if self.expected_open_conflict_ids != union_confs:
            raise ValueError(
                "expected_open_conflict_ids must equal the union of subquery expected_open_conflict_ids."
            )

        if self.expected_citation_fact_ids & self.forbidden_fact_ids:
            raise ValueError(
                "expected_citation_fact_ids cannot intersect case forbidden_fact_ids."
            )
        if self.expected_open_conflict_ids & self.forbidden_conflict_ids:
            raise ValueError(
                "expected_open_conflict_ids cannot intersect case forbidden_conflict_ids."
            )

        if len(set(self.expected_llm_eligible_indices)) != len(
            self.expected_llm_eligible_indices
        ):
            raise ValueError("expected_llm_eligible_indices must not contain duplicates.")
        if tuple(sorted(self.expected_llm_eligible_indices)) != self.expected_llm_eligible_indices:
            raise ValueError("expected_llm_eligible_indices must be sorted in ascending global order.")
        for idx in self.expected_llm_eligible_indices:
            if not (0 <= idx < self.expected_subquery_count):
                raise ValueError(
                    f"expected_llm_eligible_indices entry {idx} out of range [0, {self.expected_subquery_count})."
                )
            if self.expected_subqueries[idx].expected_ambiguity:
                raise ValueError(
                    f"Ambiguous subquery {idx} cannot appear in expected_llm_eligible_indices."
                )

        if self.expected_uncaught_provider_error:
            if not self.expected_error_code:
                raise ValueError(
                    "expected_uncaught_provider_error=True requires expected_error_code."
                )
            if self.expected_provider_fallback:
                raise ValueError(
                    "expected_uncaught_provider_error=True cannot set expected_provider_fallback=True."
                )
            if self.expected_llm_calls_made != 1:
                raise ValueError(
                    "expected_uncaught_provider_error=True requires expected_llm_calls_made == 1."
                )
            return self

        if self.expected_status is GroundedAnswerStatus.COMPLETED_DETERMINISTIC:
            if self.expected_llm_calls_made != 0:
                raise ValueError("COMPLETED_DETERMINISTIC requires expected_llm_calls_made == 0.")
            if self.expected_provider_fallback or self.expected_error_code is not None:
                raise ValueError(
                    "COMPLETED_DETERMINISTIC cannot expect provider fallback or error_code."
                )
            if self.expected_rejection_reasons:
                raise ValueError(
                    "COMPLETED_DETERMINISTIC cannot expect rejected LLM claims."
                )
        elif self.expected_status is GroundedAnswerStatus.COMPLETED:
            if self.expected_llm_calls_made != 1:
                raise ValueError("COMPLETED requires expected_llm_calls_made == 1.")
            if self.expected_provider_fallback or self.expected_error_code is not None:
                raise ValueError("COMPLETED cannot expect fallback or error_code.")
            if not self.expected_llm_eligible_indices:
                raise ValueError("COMPLETED requires at least one expected LLM-eligible subquery.")
        elif self.expected_status is GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK:
            if self.expected_llm_calls_made != 1:
                raise ValueError("DEGRADED_PROVIDER_FALLBACK requires expected_llm_calls_made == 1.")
            if not self.expected_provider_fallback or self.expected_error_code is None:
                raise ValueError(
                    "DEGRADED_PROVIDER_FALLBACK requires expected_provider_fallback=True and expected_error_code."
                )
            if not self.expected_llm_eligible_indices:
                raise ValueError(
                    "DEGRADED_PROVIDER_FALLBACK requires at least one expected LLM-eligible subquery."
                )
        elif self.expected_status is GroundedAnswerStatus.ALL_ELIGIBLE_CLAIMS_REJECTED:
            if self.expected_llm_calls_made != 1:
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED requires expected_llm_calls_made == 1."
                )
            if self.expected_provider_fallback or self.expected_error_code is not None:
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED cannot expect provider fallback or error_code."
                )
            if not self.expected_llm_eligible_indices:
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED requires at least one expected LLM-eligible subquery."
                )
            if not self.expected_rejection_reasons:
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED requires at least one expected rejection reason."
                )
            if any(sq.expected_validated_claim_kinds for sq in self.expected_subqueries):
                raise ValueError(
                    "ALL_ELIGIBLE_CLAIMS_REJECTED cannot expect any validated claims."
                )

        return self


class BenchmarkCase(BaseModel):
    """Single reproducible end-to-end MemoryMesh intelligence benchmark case."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    category: BenchmarkCategory
    title: NonEmptyText
    description: NonEmptyText
    question: NonEmptyText
    as_of: AwareDatetime
    context: ConversationContext | None = None
    subject: NonEmptyTerm | None = None
    predicate: NonEmptyTerm | None = None
    limit_per_sub_query: int = Field(default=10, ge=1, le=50)
    include_retracted_audit: bool = False
    use_llm: bool = True
    fallback_on_provider_error: bool = True
    is_adversarial: bool = False
    tags: tuple[NonEmptyTerm, ...] = ()
    fixture: SeedFixture
    provider_scenario: ProviderScenario
    expected: ExpectedCaseOutcome

    @field_validator("case_id")
    @classmethod
    def _validate_case_id(cls, value: str) -> str:
        if not _IDENTIFIER_RE.match(value):
            raise ValueError(
                f"case_id {value!r} must match {_IDENTIFIER_RE.pattern!r}."
            )
        return value

    @field_validator("as_of", mode="after")
    @classmethod
    def _normalize_as_of_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @field_validator("limit_per_sub_query", mode="before")
    @classmethod
    def _validate_limit_not_bool(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="limit_per_sub_query")

    @field_validator(
        "include_retracted_audit",
        "use_llm",
        "fallback_on_provider_error",
        "is_adversarial",
        mode="before",
    )
    @classmethod
    def _validate_case_bools(cls, value: Any, info: Any) -> Any:
        return _reject_strict_bool(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_case_cross_references(self) -> Self:
        """Verify referential integrity across fixture, provider_scenario, and expectations."""
        fixture_fact_ids = self.fixture.all_fact_ids()
        retracted_ids = self.fixture.retracted_fact_ids()
        conflicts_by_id = self.fixture.conflict_map()

        for fact_id in self.expected.expected_citation_fact_ids:
            if fact_id not in fixture_fact_ids:
                raise ValueError(
                    f"Case {self.case_id!r} expected_citation_fact_ids references "
                    f"unknown fact_id {fact_id}."
                )
            if fact_id in retracted_ids:
                raise ValueError(
                    f"Case {self.case_id!r} expected_citation_fact_ids cannot include "
                    f"RETRACTED fact {fact_id}."
                )

        for fact_id in self.expected.forbidden_fact_ids:
            if fact_id not in fixture_fact_ids:
                raise ValueError(
                    f"Case {self.case_id!r} forbidden_fact_ids references unknown fact_id {fact_id}."
                )

        for conf_id in self.expected.expected_open_conflict_ids:
            conf = conflicts_by_id.get(conf_id)
            if conf is None:
                raise ValueError(
                    f"Case {self.case_id!r} expected_open_conflict_ids references "
                    f"unknown conflict_id {conf_id}."
                )
            if conf.status is not ConflictStatus.OPEN:
                raise ValueError(
                    f"Case {self.case_id!r} expected_open_conflict_ids conflict {conf_id} "
                    f"is {conf.status.value!r}, not OPEN."
                )
            if _conflict_involves_retracted(conf, retracted_ids):
                raise ValueError(
                    f"Case {self.case_id!r} expected_open_conflict_ids cannot include "
                    f"conflict {conf_id} with a RETRACTED participant."
                )

        for conf_id in self.expected.forbidden_conflict_ids:
            if conf_id not in conflicts_by_id:
                raise ValueError(
                    f"Case {self.case_id!r} forbidden_conflict_ids references "
                    f"unknown conflict_id {conf_id}."
                )

        for sq in self.expected.expected_subqueries:
            sq_prefix = f"Case {self.case_id!r} subquery[{sq.sub_question_index}]"
            for item in sq.expected_temporal_classifications:
                if item.fact_id not in fixture_fact_ids:
                    raise ValueError(
                        f"{sq_prefix} expected_temporal_classifications references "
                        f"unknown fact_id {item.fact_id}."
                    )
            for fact_id in sq.expected_citation_fact_ids:
                if fact_id not in fixture_fact_ids:
                    raise ValueError(
                        f"{sq_prefix} expected_citation_fact_ids references unknown fact_id {fact_id}."
                    )
                if fact_id in retracted_ids:
                    raise ValueError(
                        f"{sq_prefix} expected_citation_fact_ids cannot include RETRACTED fact {fact_id}."
                    )
            for fact_id in sq.forbidden_fact_ids:
                if fact_id not in fixture_fact_ids:
                    raise ValueError(
                        f"{sq_prefix} forbidden_fact_ids references unknown fact_id {fact_id}."
                    )
            for conf_id in sq.expected_open_conflict_ids:
                conf = conflicts_by_id.get(conf_id)
                if conf is None:
                    raise ValueError(
                        f"{sq_prefix} expected_open_conflict_ids references unknown conflict_id {conf_id}."
                    )
                if conf.status is not ConflictStatus.OPEN or _conflict_involves_retracted(
                    conf, retracted_ids
                ):
                    raise ValueError(
                        f"{sq_prefix} expected_open_conflict_ids conflict {conf_id} must be non-retracted OPEN."
                    )
            for conf_id in sq.forbidden_conflict_ids:
                if conf_id not in conflicts_by_id:
                    raise ValueError(
                        f"{sq_prefix} forbidden_conflict_ids references unknown conflict_id {conf_id}."
                    )
            if sq.expected_follow_up_resolved is True and (
                self.context is None or not self.context.turns
            ):
                raise ValueError(
                    f"{sq_prefix} expects resolved follow-up without ConversationContext turns."
                )

        if not self.use_llm:
            if self.expected.expected_llm_calls_made != 0:
                raise ValueError(
                    f"Case {self.case_id!r} sets use_llm=False so expected_llm_calls_made must be 0."
                )
            if self.provider_scenario.kind is not ProviderScenarioKind.NO_LLM_CALL:
                raise ValueError(
                    f"Case {self.case_id!r} sets use_llm=False so provider_scenario.kind must be NO_LLM_CALL."
                )

        if self.expected.expected_llm_calls_made == 0:
            if self.provider_scenario.kind is not ProviderScenarioKind.NO_LLM_CALL:
                raise ValueError(
                    f"Case {self.case_id!r} expects llm_calls_made=0 so "
                    "provider_scenario.kind must be NO_LLM_CALL."
                )
        else:
            if self.provider_scenario.kind is ProviderScenarioKind.NO_LLM_CALL:
                raise ValueError(
                    f"Case {self.case_id!r} expects llm_calls_made=1 so "
                    "provider_scenario.kind cannot be NO_LLM_CALL."
                )

        if self.provider_scenario.kind in _ERROR_SCENARIO_KINDS:
            if self.fallback_on_provider_error:
                if self.expected.expected_status is not GroundedAnswerStatus.DEGRADED_PROVIDER_FALLBACK:
                    raise ValueError(
                        f"Case {self.case_id!r} error scenario with fallback_on_provider_error=True "
                        "must expect DEGRADED_PROVIDER_FALLBACK."
                    )
                if self.expected.expected_error_code != self.provider_scenario.simulated_error_code:
                    raise ValueError(
                        f"Case {self.case_id!r} expected_error_code must match "
                        f"provider_scenario.simulated_error_code ({self.provider_scenario.simulated_error_code!r})."
                    )
            elif not self.expected.expected_uncaught_provider_error:
                raise ValueError(
                    f"Case {self.case_id!r} error scenario with fallback_on_provider_error=False "
                    "must set expected_uncaught_provider_error=True."
                )
        elif self.expected.expected_provider_fallback or self.expected.expected_uncaught_provider_error:
            raise ValueError(
                f"Case {self.case_id!r} expects provider error/fallback with non-error scenario "
                f"{self.provider_scenario.kind.value!r}."
            )

        for claim in self.provider_scenario.proposed_claims:
            if self.provider_scenario.kind is ProviderScenarioKind.VALID_GROUNDED:
                if claim.sub_question_index >= self.expected.expected_subquery_count:
                    raise ValueError(
                        f"Case {self.case_id!r} VALID_GROUNDED claim sub_question_index "
                        f"{claim.sub_question_index} exceeds expected_subquery_count."
                    )
                if claim.sub_question_index not in self.expected.expected_llm_eligible_indices:
                    raise ValueError(
                        f"Case {self.case_id!r} VALID_GROUNDED claim references non-eligible "
                        f"subquery {claim.sub_question_index}."
                    )
            if self.kind_is_valid_grounded_or_decline():
                unknown_cits = set(claim.cited_fact_ids) - fixture_fact_ids
                if unknown_cits:
                    raise ValueError(
                        f"Case {self.case_id!r} non-adversarial claim cites unknown fact(s) "
                        f"{sorted(str(x) for x in unknown_cits)}."
                    )

        for idx in self.provider_scenario.insufficient_subquery_indices:
            if idx >= self.expected.expected_subquery_count:
                raise ValueError(
                    f"Case {self.case_id!r} insufficient_subquery_indices entry {idx} "
                    f"exceeds expected_subquery_count."
                )

        if self.category is BenchmarkCategory.ADVERSARIAL_INJECTION and not self.is_adversarial:
            raise ValueError(
                f"Case {self.case_id!r} with category ADVERSARIAL_INJECTION must set is_adversarial=True."
            )

        return self

    def kind_is_valid_grounded_or_decline(self) -> bool:
        """Return True when scenario represents non-adversarial claim behavior."""
        return self.provider_scenario.kind in {
            ProviderScenarioKind.VALID_GROUNDED,
            ProviderScenarioKind.DECLINE_INSUFFICIENT,
        }


class BenchmarkSuite(BaseModel):
    """Versioned, reproducible collection of validated Stage 7.3 BenchmarkCases."""

    model_config = ConfigDict(frozen=True)

    dataset_id: NonEmptyTerm
    dataset_version: NonEmptyTerm
    schema_version: NonEmptyTerm = SUPPORTED_SCHEMA_VERSION
    description: NonEmptyText
    default_as_of: AwareDatetime
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)

    @field_validator("dataset_id")
    @classmethod
    def _validate_dataset_id(cls, value: str) -> str:
        if not _IDENTIFIER_RE.match(value):
            raise ValueError(
                f"dataset_id {value!r} must match {_IDENTIFIER_RE.pattern!r}."
            )
        return value

    @field_validator("dataset_version")
    @classmethod
    def _validate_dataset_version(cls, value: str) -> str:
        if not _SEMVER_RE.match(value):
            raise ValueError(
                f"dataset_version {value!r} must be a valid SemVer string (e.g. '1.0.0')."
            )
        return value

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if not _SCHEMA_VERSION_RE.match(value):
            raise ValueError(
                f"Unsupported benchmark schema_version {value!r}; expected {SUPPORTED_SCHEMA_VERSION!r}."
            )
        return value

    @field_validator("default_as_of", mode="after")
    @classmethod
    def _normalize_default_as_of_utc(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> Self:
        """Ensure every BenchmarkCase in the suite has a unique case_id."""
        seen: set[str] = set()
        for case in self.cases:
            if case.case_id in seen:
                raise ValueError(
                    f"BenchmarkSuite {self.dataset_id!r} contains duplicate case_id {case.case_id!r}."
                )
            seen.add(case.case_id)
        return self


def validate_benchmark_suite(
    suite: BenchmarkSuite,
    *,
    require_all_categories: bool = False,
) -> BenchmarkSuite:
    """Explicitly validate schema, cross-references, uniqueness, and optional category coverage.

    Re-validates the full BenchmarkSuite without repairing or mutating malformed inputs.
    """
    if not isinstance(suite, BenchmarkSuite):
        raise TypeError("suite must be a BenchmarkSuite instance.")
    if type(require_all_categories) is not bool:
        raise TypeError("require_all_categories must be a bool.")

    validated = BenchmarkSuite.model_validate(suite.model_dump())

    if require_all_categories:
        covered = {case.category for case in validated.cases}
        missing = [cat.value for cat in BenchmarkCategory if cat not in covered]
        if missing:
            raise ValueError(
                f"BenchmarkSuite {validated.dataset_id!r} is missing required categories: {missing}."
            )

    return validated
