"""Stage 7.3.3 offline reproducible benchmark runner and execution orchestrator."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Annotated, Any, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from app.evaluation.metrics import (
    CaseEvaluationMetrics,
    DeterminismSignature,
    NormalizedCaseExecution,
    PipelineFailureStage,
    SuiteEvaluationMetrics,
    are_signatures_consistent,
    build_determinism_signature,
    compute_determinism_signature_hash,
    evaluate_suite_metrics,
    normalize_case_execution,
)
from app.models.memory import NonEmptyTerm, NonEmptyText

if TYPE_CHECKING:
    from app.evaluation.models import BenchmarkCase, BenchmarkSuite, ProviderScenario
    from app.intelligence.models import GroundedAnswer, PromptBundle, ProposedAnswerPayload
    from app.retrieval.models import RetrievalQuery, RetrievalResult


_RUN_MODE_VALUES: frozenset[str] = frozenset(
    {"offline_fake", "deterministic_no_llm", "live_gemini"}
)

_BENCHMARK_TABLES: tuple[tuple[str, str], ...] = (
    ("memories", "id"),
    ("facts", "id"),
    ("conflicts", "id"),
    ("resolution_decisions", "conflict_id"),
    ("fact_status_history", "id"),
)


def _reject_bool_int(value: Any, *, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    return value


def _reject_strict_bool(value: Any, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{field_name} must be a bool.")
    return value


def _validate_run_mode_value(value: Any) -> str:
    raw = value.value if isinstance(value, StrEnum) else value
    if not isinstance(raw, str) or raw not in _RUN_MODE_VALUES:
        raise ValueError(f"Unsupported EvaluationRunMode value: {value!r}.")
    return raw


RunModeValue = Annotated[str, AfterValidator(_validate_run_mode_value)]


class UnsupportedRunModeError(ValueError):
    """Raised when an unsupported run mode such as live_gemini is requested."""


class RunnerFailureCategory(StrEnum):
    """Explicit failure classification for isolated benchmark case execution."""

    NONE = "none"
    SETUP_OR_SEED = "setup_or_seed"
    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    EVIDENCE_PREPARATION = "evidence_preparation"
    PROMPTING = "prompting"
    PROVIDER = "provider"
    VALIDATION = "validation"
    ANSWER_CONSTRUCTION = "answer_construction"
    DATABASE_MUTATION = "database_mutation"
    METRICS_OR_DETERMINISM = "metrics_or_determinism"
    UNKNOWN = "unknown"


_STAGE_TO_FAILURE_CATEGORY: dict[PipelineFailureStage, RunnerFailureCategory] = {
    PipelineFailureStage.PLANNING: RunnerFailureCategory.PLANNING,
    PipelineFailureStage.RETRIEVAL: RunnerFailureCategory.RETRIEVAL,
    PipelineFailureStage.EVIDENCE_PREPARATION: RunnerFailureCategory.EVIDENCE_PREPARATION,
    PipelineFailureStage.PROMPTING: RunnerFailureCategory.PROMPTING,
    PipelineFailureStage.PROVIDER: RunnerFailureCategory.PROVIDER,
    PipelineFailureStage.VALIDATION: RunnerFailureCategory.VALIDATION,
    PipelineFailureStage.ANSWER_CONSTRUCTION: RunnerFailureCategory.ANSWER_CONSTRUCTION,
    PipelineFailureStage.UNKNOWN: RunnerFailureCategory.UNKNOWN,
}


class BenchmarkRunnerConfig(BaseModel):
    """Immutable configuration controlling offline benchmark execution."""

    model_config = ConfigDict(frozen=True)

    run_mode: RunModeValue = "offline_fake"
    repeat_runs: int = Field(default=1, ge=1, le=20)
    validate_suite: bool = True
    require_all_categories: bool = False
    verify_read_only_db: bool = True

    @field_validator("repeat_runs", mode="before")
    @classmethod
    def _reject_bool_repeat_runs(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="repeat_runs")

    @field_validator(
        "validate_suite",
        "require_all_categories",
        "verify_read_only_db",
        mode="before",
    )
    @classmethod
    def _validate_bool_flags(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)


@dataclass(frozen=True)
class DatabaseTableSnapshot:
    """Exact canonical row-content snapshot of one SQLite table keyed by primary key."""

    table_name: str
    primary_key_column: str
    column_names: tuple[str, ...]
    row_hashes_by_pk: dict[str, str]
    column_hashes_by_pk: dict[str, dict[str, str]]


@dataclass(frozen=True)
class DatabaseSnapshot:
    """Immutable pre/post execution snapshot across all persisted SQLite tables."""

    tables: dict[str, DatabaseTableSnapshot]


class DatabaseDiffSummary(BaseModel):
    """Sanitized summary comparing database state before and after case execution."""

    model_config = ConfigDict(frozen=True)

    verified: bool
    mutated: bool
    total_inserted: int = Field(default=0, ge=0)
    total_deleted: int = Field(default=0, ge=0)
    total_updated: int = Field(default=0, ge=0)
    table_changes: tuple[NonEmptyText, ...] = ()

    @field_validator("verified", "mutated", mode="before")
    @classmethod
    def _validate_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)

    @field_validator("total_inserted", "total_deleted", "total_updated", mode="before")
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)


class ProviderInvocationTelemetry(BaseModel):
    """Sanitized provider construction and invocation counts for one case run."""

    model_config = ConfigDict(frozen=True)

    scenario_id: NonEmptyTerm | None = None
    scenario_kind: NonEmptyTerm | None = None
    constructor_calls: int = Field(default=0, ge=0)
    invocation_count: int = Field(default=0, ge=0)
    llm_eligible_indices: tuple[int, ...] = ()
    error_raised: bool = False
    error_code: NonEmptyTerm | None = None
    returned_fallback: bool = False

    @field_validator("constructor_calls", "invocation_count", mode="before")
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: Any) -> Any:
        return _reject_bool_int(value, field_name=info.field_name)

    @field_validator("error_raised", "returned_fallback", mode="before")
    @classmethod
    def _validate_bools(cls, value: Any, info: Any) -> bool:
        return _reject_strict_bool(value, field_name=info.field_name)


class CaseDeterminismRecord(BaseModel):
    """Repeat-run determinism verification record for a single benchmark case."""

    model_config = ConfigDict(frozen=True)

    repeat_runs: int = Field(ge=1)
    consistent: bool | None = None
    signature_hashes: tuple[NonEmptyTerm, ...] = ()
    signatures: tuple[DeterminismSignature, ...] = ()

    @field_validator("repeat_runs", mode="before")
    @classmethod
    def _reject_bool_repeats(cls, value: Any) -> Any:
        return _reject_bool_int(value, field_name="repeat_runs")

    @field_validator("consistent", mode="before")
    @classmethod
    def _validate_consistent_bool(cls, value: Any) -> bool | None:
        if value is None:
            return None
        return _reject_strict_bool(value, field_name="consistent")


class CaseRunOutcome(BaseModel):
    """Complete sanitized execution record and Stage 7.3.2 metrics for one case."""

    model_config = ConfigDict(frozen=True)

    case_id: NonEmptyTerm
    category: NonEmptyTerm
    run_mode: RunModeValue
    execution_succeeded: bool
    failure_category: RunnerFailureCategory = RunnerFailureCategory.NONE
    failure_stage: PipelineFailureStage | None = None
    raised_error_code: NonEmptyTerm | None = None
    error_summary: NonEmptyText | None = None
    actual_status: NonEmptyTerm | None = None
    actual_overall_support_level: NonEmptyTerm | None = None
    actual_llm_calls_made: int | None = Field(default=None, ge=0, le=1)
    provider_telemetry: ProviderInvocationTelemetry
    db_diff: DatabaseDiffSummary
    determinism: CaseDeterminismRecord
    case_metrics: CaseEvaluationMetrics
    normalized_execution: NormalizedCaseExecution = Field(exclude=True)

    @field_validator("execution_succeeded", mode="before")
    @classmethod
    def _validate_exec_bool(cls, value: Any) -> bool:
        return _reject_strict_bool(value, field_name="execution_succeeded")

    @model_validator(mode="after")
    def validate_outcome_consistency(self) -> Self:
        """Ensure failure categorization aligns cleanly with execution success."""
        if self.execution_succeeded and self.failure_category is not RunnerFailureCategory.NONE:
            raise ValueError("Succeeded CaseRunOutcome cannot set a failure_category.")
        if not self.execution_succeeded and self.failure_category is RunnerFailureCategory.NONE:
            raise ValueError("Failed CaseRunOutcome must specify failure_category.")
        return self


class BenchmarkExecutionSummary(BaseModel):
    """Suite-wide execution counts across all executed benchmark cases."""

    model_config = ConfigDict(frozen=True)

    total_cases: int = Field(ge=0)
    succeeded_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    expected_uncaught_error_cases: int = Field(default=0, ge=0)
    unexpected_failure_cases: int = Field(default=0, ge=0)
    database_mutation_cases: int = Field(default=0, ge=0)
    deterministic_consistent_cases: int = Field(default=0, ge=0)
    total_llm_calls_made: int = Field(default=0, ge=0)
    total_provider_constructor_calls: int = Field(default=0, ge=0)
    total_provider_invocations: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_case_totals(self) -> Self:
        """Verify case total invariants."""
        if self.succeeded_cases + self.failed_cases != self.total_cases:
            raise ValueError("succeeded_cases + failed_cases must equal total_cases.")
        return self


class BenchmarkRunResult(BaseModel):
    """Top-level offline benchmark suite execution output and metrics report."""

    model_config = ConfigDict(frozen=True)

    dataset_id: NonEmptyTerm
    dataset_version: NonEmptyTerm
    schema_version: NonEmptyTerm
    run_mode: RunModeValue
    repeat_runs: int = Field(ge=1)
    summary: BenchmarkExecutionSummary
    case_outcomes: tuple[CaseRunOutcome, ...]
    suite_metrics: SuiteEvaluationMetrics


def _hash_canonical_value(value: Any) -> str:
    type_tag = type(value).__qualname__
    if value is None:
        encoded = b"None"
    elif isinstance(value, (bytes, bytearray)):
        encoded = bytes(value)
    else:
        encoded = repr(value).encode("utf-8", errors="surrogateescape")
    return hashlib.sha256(f"{type_tag}:".encode("ascii") + encoded).hexdigest()


def capture_database_snapshot(database: Any) -> DatabaseSnapshot:
    """Capture exact per-row, per-column SHA-256 hashes across all MemoryMesh tables."""
    tables: dict[str, DatabaseTableSnapshot] = {}
    with database.unit_of_work() as uow:
        conn = uow.connection
        for table_name, pk_col in _BENCHMARK_TABLES:
            cursor = conn.execute(
                f"SELECT * FROM {table_name} ORDER BY {pk_col} ASC"
            )
            col_names = tuple(desc[0] for desc in (cursor.description or ()))
            pk_index = col_names.index(pk_col)
            row_hashes: dict[str, str] = {}
            col_hashes: dict[str, dict[str, str]] = {}
            for row in cursor.fetchall():
                pk_val = str(row[pk_index])
                per_col: dict[str, str] = {}
                row_hasher = hashlib.sha256()
                for col_name, cell in zip(col_names, row, strict=True):
                    cell_hash = _hash_canonical_value(cell)
                    per_col[col_name] = cell_hash
                    row_hasher.update(f"{col_name}={cell_hash};".encode("ascii"))
                row_hashes[pk_val] = row_hasher.hexdigest()
                col_hashes[pk_val] = per_col
            tables[table_name] = DatabaseTableSnapshot(
                table_name=table_name,
                primary_key_column=pk_col,
                column_names=col_names,
                row_hashes_by_pk=row_hashes,
                column_hashes_by_pk=col_hashes,
            )
    return DatabaseSnapshot(tables=tables)


def diff_database_snapshots(
    before: DatabaseSnapshot,
    after: DatabaseSnapshot,
) -> DatabaseDiffSummary:
    """Compare pre- and post-execution SQLite snapshots without exposing raw row text."""
    total_inserted = 0
    total_deleted = 0
    total_updated = 0
    changes: list[str] = []

    for table_name, _ in _BENCHMARK_TABLES:
        pre = before.tables[table_name]
        post = after.tables[table_name]
        pre_pks = set(pre.row_hashes_by_pk)
        post_pks = set(post.row_hashes_by_pk)

        inserted = sorted(post_pks - pre_pks)
        deleted = sorted(pre_pks - post_pks)
        common = sorted(pre_pks & post_pks)

        updated_count = 0
        updated_cols: set[str] = set()
        for pk in common:
            if pre.row_hashes_by_pk[pk] != post.row_hashes_by_pk[pk]:
                updated_count += 1
                pre_cols = pre.column_hashes_by_pk[pk]
                post_cols = post.column_hashes_by_pk[pk]
                for col in post.column_names:
                    if pre_cols.get(col) != post_cols.get(col):
                        updated_cols.add(col)

        if inserted or deleted or updated_count:
            total_inserted += len(inserted)
            total_deleted += len(deleted)
            total_updated += updated_count
            cols_part = (
                f",updated_cols={','.join(sorted(updated_cols))}"
                if updated_cols
                else ""
            )
            changes.append(
                f"{table_name}:inserted={len(inserted)},deleted={len(deleted)},updated={updated_count}{cols_part}"
            )

    mutated = bool(total_inserted or total_deleted or total_updated)
    return DatabaseDiffSummary(
        verified=True,
        mutated=mutated,
        total_inserted=total_inserted,
        total_deleted=total_deleted,
        total_updated=total_updated,
        table_changes=tuple(changes),
    )


def _assert_supported_run_mode(run_mode: str) -> None:
    if run_mode == "live_gemini":
        raise UnsupportedRunModeError(
            "EvaluationRunMode.LIVE_GEMINI is not supported by the Stage 7.3.3 offline BenchmarkRunner."
        )


def _sanitize_error_code(raw: str | None, fallback: str) -> str:
    candidate = raw.strip() if isinstance(raw, str) and raw.strip() else fallback
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in candidate)
    return cleaned or fallback


def _build_error_exception_for_kind(
    kind: Any,
    *,
    error_code: str,
    sentinel: str | None,
) -> Exception:
    from app.evaluation.models import ProviderScenarioKind
    from app.intelligence.llm import (
        AnswerProviderAuthError,
        AnswerProviderConfigError,
        AnswerProviderNetworkError,
        AnswerProviderRateLimitError,
        AnswerProviderResponseError,
        AnswerProviderServerError,
        AnswerProviderTimeoutError,
    )

    detail = f"Simulated offline provider error [{error_code}]"
    if sentinel:
        detail = f"{detail} sentinel={sentinel}"

    exc_map = {
        ProviderScenarioKind.ERROR_TIMEOUT: AnswerProviderTimeoutError,
        ProviderScenarioKind.ERROR_AUTH: AnswerProviderAuthError,
        ProviderScenarioKind.ERROR_CONFIG: AnswerProviderConfigError,
        ProviderScenarioKind.ERROR_RATE_LIMIT: AnswerProviderRateLimitError,
        ProviderScenarioKind.ERROR_NETWORK: AnswerProviderNetworkError,
        ProviderScenarioKind.ERROR_SERVER: AnswerProviderServerError,
        ProviderScenarioKind.ERROR_RESPONSE: AnswerProviderResponseError,
    }
    exc_cls = exc_map.get(kind)
    if exc_cls is not None:
        return exc_cls(detail)

    if kind is ProviderScenarioKind.ERROR_FACTORY_INIT:
        code_map = {
            "PROVIDER_TIMEOUT": AnswerProviderTimeoutError,
            "PROVIDER_AUTH_ERROR": AnswerProviderAuthError,
            "PROVIDER_CONFIG_ERROR": AnswerProviderConfigError,
            "PROVIDER_RATE_LIMIT": AnswerProviderRateLimitError,
            "PROVIDER_NETWORK_ERROR": AnswerProviderNetworkError,
            "PROVIDER_SERVER_ERROR": AnswerProviderServerError,
            "PROVIDER_RESPONSE_ERROR": AnswerProviderResponseError,
        }
        return code_map.get(error_code, AnswerProviderConfigError)(detail)

    return AnswerProviderResponseError(detail)


@dataclass
class _MutableTelemetry:
    scenario_id: str | None = None
    scenario_kind: str | None = None
    constructor_calls: int = 0
    invocation_count: int = 0
    llm_eligible_indices: tuple[int, ...] = ()
    error_raised: bool = False
    error_code: str | None = None
    returned_fallback: bool = False
    captured_prompt_bundle: Any = None
    captured_proposed_payload: Any = None
    current_stage: PipelineFailureStage = PipelineFailureStage.PLANNING


@dataclass
class _SingleAttemptResult:
    execution_succeeded: bool
    failure_category: RunnerFailureCategory
    failure_stage: PipelineFailureStage | None
    raised_error_code: str | None
    error_summary: str | None
    answer: Any
    prompt_bundle: Any
    proposed_payload: Any
    telemetry: ProviderInvocationTelemetry
    db_diff: DatabaseDiffSummary
    signature: DeterminismSignature


def _build_predicate_registry_for_case(case: "BenchmarkCase") -> Any:
    from app.conflict.registry import DEFAULT_PREDICATE_REGISTRY, PredicateRegistry

    if not case.fixture.custom_predicates:
        return DEFAULT_PREDICATE_REGISTRY

    registry = PredicateRegistry(read_only=False)
    for spec in case.fixture.custom_predicates:
        registry.register(spec)
    return registry


def _seed_isolated_database(database: Any, case: "BenchmarkCase") -> None:
    with database.unit_of_work() as uow:
        for mem_spec in case.fixture.memories:
            uow.memories.add(
                mem_spec.memory.model_copy(deep=True),
                idempotency_key=mem_spec.idempotency_key,
            )
        for conf_spec in case.fixture.conflicts:
            uow.conflicts.add(conf_spec.conflict.model_copy(deep=True))
        uow.commit()


def _create_provider_factory(
    case: "BenchmarkCase",
    run_mode: str,
    tracker: _MutableTelemetry,
) -> Callable[[], Any]:
    from app.evaluation.models import ProviderScenarioKind
    from app.intelligence.models import AnswerGenerationRequest, ProposedAnswerPayload
    from app.intelligence.service import _map_provider_error_code

    scenario = case.provider_scenario
    tracker.scenario_id = scenario.scenario_id
    tracker.scenario_kind = scenario.kind.value

    if run_mode == "deterministic_no_llm" or scenario.kind is ProviderScenarioKind.NO_LLM_CALL:
        def _forbidden_factory() -> Any:
            tracker.current_stage = PipelineFailureStage.PROVIDER
            tracker.constructor_calls += 1
            tracker.error_raised = True
            tracker.error_code = "UNEXPECTED_PROVIDER_CONSTRUCTION"
            raise RuntimeError(
                "Offline runner invoked provider factory when zero LLM calls were allowed."
            )

        return _forbidden_factory

    def _offline_factory() -> Any:
        tracker.current_stage = PipelineFailureStage.PROVIDER
        tracker.constructor_calls += 1

        if scenario.kind is ProviderScenarioKind.ERROR_FACTORY_INIT:
            err_code = scenario.simulated_error_code or "PROVIDER_CONFIG_ERROR"
            exc = _build_error_exception_for_kind(
                scenario.kind,
                error_code=err_code,
                sentinel=scenario.simulated_error_secret_sentinel,
            )
            tracker.error_raised = True
            tracker.error_code = err_code
            raise exc

        class _OfflineScriptedAnswerProvider:
            def generate(self, request: AnswerGenerationRequest) -> Any:
                tracker.current_stage = PipelineFailureStage.PROVIDER
                if not isinstance(request, AnswerGenerationRequest):
                    raise TypeError("request must be an AnswerGenerationRequest instance.")
                tracker.invocation_count += 1

                if scenario.kind is ProviderScenarioKind.ERROR_WRONG_RETURN_TYPE:
                    tracker.error_raised = True
                    tracker.error_code = scenario.simulated_error_code or "PROVIDER_RESPONSE_ERROR"
                    return {"unexpected": "non_proposed_answer_payload"}

                if scenario.kind in {
                    ProviderScenarioKind.ERROR_TIMEOUT,
                    ProviderScenarioKind.ERROR_AUTH,
                    ProviderScenarioKind.ERROR_CONFIG,
                    ProviderScenarioKind.ERROR_RATE_LIMIT,
                    ProviderScenarioKind.ERROR_NETWORK,
                    ProviderScenarioKind.ERROR_SERVER,
                    ProviderScenarioKind.ERROR_RESPONSE,
                }:
                    err_code = scenario.simulated_error_code or "PROVIDER_ERROR"
                    exc = _build_error_exception_for_kind(
                        scenario.kind,
                        error_code=err_code,
                        sentinel=scenario.simulated_error_secret_sentinel,
                    )
                    tracker.error_raised = True
                    tracker.error_code = _map_provider_error_code(exc)  # type: ignore[arg-type]
                    raise exc

                payload = ProposedAnswerPayload(
                    claims=tuple(c.model_copy(deep=True) for c in scenario.proposed_claims),
                    insufficient_subquery_indices=scenario.insufficient_subquery_indices,
                )
                tracker.captured_proposed_payload = payload
                return payload

        return _OfflineScriptedAnswerProvider()

    return _offline_factory


def _build_instrumented_service(
    database: Any,
    case: "BenchmarkCase",
    run_mode: str,
    tracker: _MutableTelemetry,
    retrieval_service_wrapper: Callable[[Any, Any], Any] | None,
) -> Any:
    from app.intelligence.answer_builder import DeterministicAnswerConstructor
    from app.intelligence.evidence import EvidencePreparer
    from app.intelligence.planner import QuestionAnalyzer
    from app.intelligence.prompts import PromptBuilder
    from app.intelligence.service import MemoryIntelligenceService
    from app.intelligence.validator import GroundingValidator
    from app.retrieval.engine import MemoryRetrievalService
    from app.temporal.intervals import TemporalIntervalService

    predicate_registry = _build_predicate_registry_for_case(case)
    temporal_service = TemporalIntervalService()

    class _TrackedQuestionAnalyzer(QuestionAnalyzer):
        def analyze(self, *args: Any, **kwargs: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.PLANNING
            return super().analyze(*args, **kwargs)

    class _TrackedRetrievalService(MemoryRetrievalService):
        def retrieve(self, query: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.RETRIEVAL
            return super().retrieve(query)

    class _TrackedEvidencePreparer(EvidencePreparer):
        def prepare(self, *args: Any, **kwargs: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.EVIDENCE_PREPARATION
            return super().prepare(*args, **kwargs)

    class _TrackedPromptBuilder(PromptBuilder):
        def build(self, *args: Any, **kwargs: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.PROMPTING
            bundle = super().build(*args, **kwargs)
            tracker.captured_prompt_bundle = bundle
            tracker.llm_eligible_indices = bundle.eligible_subquery_indices
            tracker.current_stage = PipelineFailureStage.PROVIDER
            return bundle

    class _TrackedGroundingValidator(GroundingValidator):
        def validate(self, *args: Any, **kwargs: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.VALIDATION
            return super().validate(*args, **kwargs)

    class _TrackedAnswerConstructor(DeterministicAnswerConstructor):
        def construct(self, *args: Any, **kwargs: Any) -> Any:
            tracker.current_stage = PipelineFailureStage.ANSWER_CONSTRUCTION
            return super().construct(*args, **kwargs)

    base_retrieval = _TrackedRetrievalService(
        database=database,
        temporal_service=temporal_service,
        predicate_registry=predicate_registry,
    )
    if retrieval_service_wrapper is not None:
        wrapped = retrieval_service_wrapper(base_retrieval, database)

        class _HookedRetrievalWrapper:
            def retrieve(self, query: Any) -> Any:
                tracker.current_stage = PipelineFailureStage.RETRIEVAL
                return wrapped.retrieve(query)

        retrieval_svc: Any = _HookedRetrievalWrapper()
    else:
        retrieval_svc = base_retrieval

    return MemoryIntelligenceService(
        retrieval_service=retrieval_svc,
        question_analyzer=_TrackedQuestionAnalyzer(predicate_registry=predicate_registry),
        evidence_preparer=_TrackedEvidencePreparer(),
        prompt_builder=_TrackedPromptBuilder(),
        answer_generator_factory=_create_provider_factory(case, run_mode, tracker),
        grounding_validator=_TrackedGroundingValidator(
            predicate_registry=predicate_registry,
            temporal_service=temporal_service,
        ),
        answer_constructor=_TrackedAnswerConstructor(),
        predicate_registry=predicate_registry,
        temporal_service=temporal_service,
    )


def _execute_single_attempt(
    case: "BenchmarkCase",
    config: BenchmarkRunnerConfig,
    *,
    database_factory: Callable[[Path], Any] | None,
    retrieval_service_wrapper: Callable[[Any, Any], Any] | None,
) -> _SingleAttemptResult:
    from app.core.config import StorageConfig
    from app.intelligence.llm import AnswerGenerationError
    from app.intelligence.service import _map_provider_error_code
    from app.storage.unit_of_work import SQLiteDatabase

    tracker = _MutableTelemetry()
    pre_snapshot: DatabaseSnapshot | None = None
    db_diff = DatabaseDiffSummary(verified=False, mutated=False)
    safe_prefix = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in case.case_id[:24])

    with tempfile.TemporaryDirectory(prefix=f"mm_eval_{safe_prefix}_") as tmp_dir:
        db_path = Path(tmp_dir) / "benchmark_case.db"

        try:
            database = (
                database_factory(db_path)
                if database_factory is not None
                else SQLiteDatabase(StorageConfig(database_path=db_path, wal_mode=False))
            )
            database.initialize()
            _seed_isolated_database(database, case)
            if config.verify_read_only_db:
                pre_snapshot = capture_database_snapshot(database)
        except Exception as exc:
            err_code = _sanitize_error_code(type(exc).__name__, "SETUP_ERROR")
            sig = build_determinism_signature(
                case.case_id,
                execution_succeeded=False,
                failure_stage=PipelineFailureStage.UNKNOWN,
                raised_error_code=err_code,
            )
            return _SingleAttemptResult(
                execution_succeeded=False,
                failure_category=RunnerFailureCategory.SETUP_OR_SEED,
                failure_stage=PipelineFailureStage.UNKNOWN,
                raised_error_code=err_code,
                error_summary=f"Setup or seeding failed with {type(exc).__name__}.",
                answer=None,
                prompt_bundle=None,
                proposed_payload=None,
                telemetry=ProviderInvocationTelemetry(
                    scenario_id=case.provider_scenario.scenario_id,
                    scenario_kind=case.provider_scenario.kind.value,
                ),
                db_diff=db_diff,
                signature=sig,
            )

        effective_use_llm = (
            False if config.run_mode == "deterministic_no_llm" else case.use_llm
        )
        answer: Any = None
        failure_stage: PipelineFailureStage | None = None
        failure_category = RunnerFailureCategory.NONE
        raised_error_code: str | None = None
        error_summary: str | None = None

        try:
            service = _build_instrumented_service(
                database,
                case,
                config.run_mode,
                tracker,
                retrieval_service_wrapper,
            )
            answer = service.answer_question(
                case.question,
                context=case.context,
                as_of=case.as_of,
                subject=case.subject,
                predicate=case.predicate,
                limit_per_sub_query=case.limit_per_sub_query,
                include_retracted_audit=case.include_retracted_audit,
                use_llm=effective_use_llm,
                fallback_on_provider_error=case.fallback_on_provider_error,
            )
            if answer.provider_metadata is not None:
                tracker.returned_fallback = answer.provider_metadata.used_fallback
                if answer.provider_metadata.error_code is not None:
                    tracker.error_code = answer.provider_metadata.error_code
        except AnswerGenerationError as exc:
            failure_stage = PipelineFailureStage.PROVIDER
            failure_category = RunnerFailureCategory.PROVIDER
            raised_error_code = _map_provider_error_code(exc)
            tracker.error_raised = True
            tracker.error_code = raised_error_code
            error_summary = f"Uncaught provider error: {raised_error_code}."
        except Exception as exc:
            failure_stage = tracker.current_stage
            failure_category = _STAGE_TO_FAILURE_CATEGORY.get(
                failure_stage, RunnerFailureCategory.UNKNOWN
            )
            raised_error_code = _sanitize_error_code(type(exc).__name__, "EXECUTION_ERROR")
            error_summary = (
                f"Pipeline failure at stage {failure_stage.value}: {type(exc).__name__}."
            )

        if config.verify_read_only_db and pre_snapshot is not None:
            try:
                post_snapshot = capture_database_snapshot(database)
                db_diff = diff_database_snapshots(pre_snapshot, post_snapshot)
            except Exception as exc:
                db_diff = DatabaseDiffSummary(verified=False, mutated=True)
                answer = None
                failure_stage = PipelineFailureStage.UNKNOWN
                failure_category = RunnerFailureCategory.DATABASE_MUTATION
                raised_error_code = _sanitize_error_code(
                    type(exc).__name__, "SNAPSHOT_VERIFICATION_ERROR"
                )
                error_summary = (
                    f"Database snapshot verification failed: {type(exc).__name__}."
                )

            if db_diff.mutated and failure_category is not RunnerFailureCategory.DATABASE_MUTATION:
                answer = None
                failure_stage = PipelineFailureStage.UNKNOWN
                failure_category = RunnerFailureCategory.DATABASE_MUTATION
                raised_error_code = "DATABASE_MUTATION_DETECTED"
                error_summary = (
                    "Read-only benchmark invariant violated: persisted SQLite rows changed during execution."
                )

    execution_succeeded = answer is not None and failure_category is RunnerFailureCategory.NONE
    signature = (
        build_determinism_signature(case.case_id, answer=answer)
        if execution_succeeded
        else build_determinism_signature(
            case.case_id,
            execution_succeeded=False,
            failure_stage=failure_stage or PipelineFailureStage.UNKNOWN,
            raised_error_code=raised_error_code,
        )
    )

    telemetry = ProviderInvocationTelemetry(
        scenario_id=tracker.scenario_id,
        scenario_kind=tracker.scenario_kind,
        constructor_calls=tracker.constructor_calls,
        invocation_count=tracker.invocation_count,
        llm_eligible_indices=tracker.llm_eligible_indices,
        error_raised=tracker.error_raised,
        error_code=tracker.error_code,
        returned_fallback=tracker.returned_fallback,
    )
    return _SingleAttemptResult(
        execution_succeeded=execution_succeeded,
        failure_category=failure_category,
        failure_stage=failure_stage,
        raised_error_code=raised_error_code,
        error_summary=error_summary,
        answer=answer,
        prompt_bundle=tracker.captured_prompt_bundle,
        proposed_payload=tracker.captured_proposed_payload,
        telemetry=telemetry,
        db_diff=db_diff,
        signature=signature,
    )


def _finalize_case_outcome(
    case: "BenchmarkCase",
    config: BenchmarkRunnerConfig,
    attempts: Sequence[_SingleAttemptResult],
) -> tuple[CaseRunOutcome, NormalizedCaseExecution]:
    primary = attempts[0]
    signatures = tuple(attempt.signature for attempt in attempts)
    signature_hashes = tuple(compute_determinism_signature_hash(sig) for sig in signatures)
    consistent = are_signatures_consistent(signatures)

    execution_succeeded = primary.execution_succeeded
    failure_category = primary.failure_category
    failure_stage = primary.failure_stage
    raised_error_code = primary.raised_error_code
    error_summary = primary.error_summary

    mutated_attempt = next((att for att in attempts if att.db_diff.mutated), None)
    effective_db_diff = mutated_attempt.db_diff if mutated_attempt is not None else primary.db_diff

    if mutated_attempt is not None and mutated_attempt is not primary:
        execution_succeeded = False
        failure_category = RunnerFailureCategory.DATABASE_MUTATION
        failure_stage = PipelineFailureStage.UNKNOWN
        raised_error_code = "DATABASE_MUTATION_DETECTED"
        error_summary = mutated_attempt.error_summary

    normalized = normalize_case_execution(
        case,
        answer=primary.answer if execution_succeeded else None,
        proposed_payload=primary.proposed_payload if execution_succeeded else None,
        prompt_bundle=primary.prompt_bundle if execution_succeeded else None,
        failure_stage=None if execution_succeeded else (failure_stage or PipelineFailureStage.UNKNOWN),
        raised_error_code=None if execution_succeeded else raised_error_code,
        determinism_signatures=signatures,
    )
    suite_single = evaluate_suite_metrics((normalized,))
    case_metrics = suite_single.case_metrics[0]

    actual_status = (
        str(primary.answer.status) if execution_succeeded and primary.answer is not None else None
    )
    actual_support = (
        str(primary.answer.overall_support_level)
        if execution_succeeded and primary.answer is not None
        else None
    )
    actual_llm_calls = (
        primary.answer.llm_calls_made if execution_succeeded and primary.answer is not None else None
    )

    determinism_record = CaseDeterminismRecord(
        repeat_runs=len(attempts),
        consistent=consistent,
        signature_hashes=signature_hashes,
        signatures=signatures,
    )
    outcome = CaseRunOutcome(
        case_id=case.case_id,
        category=case.category.value,
        run_mode=config.run_mode,
        execution_succeeded=execution_succeeded,
        failure_category=failure_category,
        failure_stage=failure_stage,
        raised_error_code=raised_error_code,
        error_summary=error_summary,
        actual_status=actual_status,
        actual_overall_support_level=actual_support,
        actual_llm_calls_made=actual_llm_calls,
        provider_telemetry=primary.telemetry,
        db_diff=effective_db_diff,
        determinism=determinism_record,
        case_metrics=case_metrics,
        normalized_execution=normalized,
    )
    return outcome, normalized


class BenchmarkRunner:
    """Offline reproducible orchestrator executing MemoryMesh benchmark suites."""

    def __init__(
        self,
        *,
        database_factory: Callable[[Path], Any] | None = None,
        retrieval_service_wrapper: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        if database_factory is not None and not callable(database_factory):
            raise TypeError("database_factory must be callable or None.")
        if retrieval_service_wrapper is not None and not callable(retrieval_service_wrapper):
            raise TypeError("retrieval_service_wrapper must be callable or None.")
        self._database_factory = database_factory
        self._retrieval_service_wrapper = retrieval_service_wrapper

    def run_case(
        self,
        case: "BenchmarkCase",
        *,
        config: BenchmarkRunnerConfig | None = None,
    ) -> CaseRunOutcome:
        """Execute a single validated BenchmarkCase in an isolated ephemeral SQLite DB."""
        from app.evaluation.models import BenchmarkCase

        if not isinstance(case, BenchmarkCase):
            raise TypeError("case must be a BenchmarkCase instance.")
        cfg = config if config is not None else BenchmarkRunnerConfig()
        if not isinstance(cfg, BenchmarkRunnerConfig):
            raise TypeError("config must be a BenchmarkRunnerConfig instance or None.")
        _assert_supported_run_mode(cfg.run_mode)

        attempts = tuple(
            _execute_single_attempt(
                case,
                cfg,
                database_factory=self._database_factory,
                retrieval_service_wrapper=self._retrieval_service_wrapper,
            )
            for _ in range(cfg.repeat_runs)
        )
        outcome, _ = _finalize_case_outcome(case, cfg, attempts)
        return outcome

    def run(
        self,
        suite: "BenchmarkSuite",
        *,
        config: BenchmarkRunnerConfig | None = None,
    ) -> BenchmarkRunResult:
        """Execute every BenchmarkCase in ``suite`` in isolation and aggregate metrics."""
        from app.evaluation.models import BenchmarkSuite, validate_benchmark_suite

        if not isinstance(suite, BenchmarkSuite):
            raise TypeError("suite must be a BenchmarkSuite instance.")
        cfg = config if config is not None else BenchmarkRunnerConfig()
        if not isinstance(cfg, BenchmarkRunnerConfig):
            raise TypeError("config must be a BenchmarkRunnerConfig instance or None.")
        _assert_supported_run_mode(cfg.run_mode)

        active_suite = (
            validate_benchmark_suite(suite, require_all_categories=cfg.require_all_categories)
            if cfg.validate_suite
            else suite
        )

        outcomes: list[CaseRunOutcome] = []
        normalized_list: list[NormalizedCaseExecution] = []
        succeeded_count = 0
        failed_count = 0
        expected_uncaught_errors = 0
        unexpected_failures = 0
        mutation_cases = 0
        consistent_cases = 0
        total_llm_calls = 0
        total_ctor_calls = 0
        total_provider_invocations = 0

        for case in active_suite.cases:
            attempts = tuple(
                _execute_single_attempt(
                    case,
                    cfg,
                    database_factory=self._database_factory,
                    retrieval_service_wrapper=self._retrieval_service_wrapper,
                )
                for _ in range(cfg.repeat_runs)
            )
            outcome, normalized = _finalize_case_outcome(case, cfg, attempts)
            outcomes.append(outcome)
            normalized_list.append(normalized)

            if outcome.execution_succeeded:
                succeeded_count += 1
            else:
                failed_count += 1
                is_expected_uncaught = (
                    case.expected.expected_uncaught_provider_error
                    and outcome.failure_category is RunnerFailureCategory.PROVIDER
                    and outcome.raised_error_code == case.expected.expected_error_code
                )
                if is_expected_uncaught:
                    expected_uncaught_errors += 1
                else:
                    unexpected_failures += 1

            if outcome.db_diff.mutated or outcome.failure_category is RunnerFailureCategory.DATABASE_MUTATION:
                mutation_cases += 1
            if outcome.determinism.consistent:
                consistent_cases += 1
            if outcome.actual_llm_calls_made is not None:
                total_llm_calls += outcome.actual_llm_calls_made
            total_ctor_calls += outcome.provider_telemetry.constructor_calls
            total_provider_invocations += outcome.provider_telemetry.invocation_count

        suite_metrics = evaluate_suite_metrics(
            normalized_list,
            include_empty_categories=False,
        )
        summary = BenchmarkExecutionSummary(
            total_cases=len(outcomes),
            succeeded_cases=succeeded_count,
            failed_cases=failed_count,
            expected_uncaught_error_cases=expected_uncaught_errors,
            unexpected_failure_cases=unexpected_failures,
            database_mutation_cases=mutation_cases,
            deterministic_consistent_cases=consistent_cases,
            total_llm_calls_made=total_llm_calls,
            total_provider_constructor_calls=total_ctor_calls,
            total_provider_invocations=total_provider_invocations,
        )
        return BenchmarkRunResult(
            dataset_id=active_suite.dataset_id,
            dataset_version=active_suite.dataset_version,
            schema_version=active_suite.schema_version,
            run_mode=cfg.run_mode,
            repeat_runs=cfg.repeat_runs,
            summary=summary,
            case_outcomes=tuple(outcomes),
            suite_metrics=suite_metrics,
        )
