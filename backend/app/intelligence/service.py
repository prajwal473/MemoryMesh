"""Stage 7.2.3 stateless MemoryIntelligenceService integrating planning, retrieval, LLM, validation, and construction."""

from collections.abc import Callable
from datetime import datetime
import os
from typing import TYPE_CHECKING, Protocol

from app.conflict.registry import DEFAULT_PREDICATE_REGISTRY, PredicateRegistry
from app.intelligence.answer_builder import DeterministicAnswerConstructor
from app.intelligence.evidence import EvidencePreparer
from app.intelligence.llm import (
    AnswerGenerationError,
    AnswerGeneratorProtocol,
    AnswerProviderAuthError,
    AnswerProviderConfigError,
    AnswerProviderNetworkError,
    AnswerProviderRateLimitError,
    AnswerProviderResponseError,
    AnswerProviderServerError,
    AnswerProviderTimeoutError,
    GeminiAnswerProvider,
)
from app.intelligence.models import (
    AnswerGenerationRequest,
    ConversationContext,
    GroundedAnswer,
    ProposedAnswerPayload,
    ProviderResponseMetadata,
)
from app.intelligence.planner import QuestionAnalyzer
from app.intelligence.prompts import (
    PromptBuilder,
    detect_bundle_partial_temporal_gaps,
    determine_llm_eligibility,
)
from app.intelligence.validator import GroundingValidator
from app.retrieval.models import RetrievalQuery, RetrievalResult
from app.temporal.intervals import TemporalIntervalService

if TYPE_CHECKING:
    from app.storage.repositories import UnitOfWork
    from app.storage.unit_of_work import SQLiteDatabase


class RetrievalServiceProtocol(Protocol):
    """Read-only retrieval contract satisfied by MemoryRetrievalService and offline test fakes."""

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve ranked, conflict-aware evidence for one parsed RetrievalQuery."""


_ERROR_CODE_MAP: tuple[tuple[type[AnswerGenerationError], str], ...] = (
    (AnswerProviderTimeoutError, "PROVIDER_TIMEOUT"),
    (AnswerProviderServerError, "PROVIDER_SERVER_ERROR"),
    (AnswerProviderAuthError, "PROVIDER_AUTH_ERROR"),
    (AnswerProviderConfigError, "PROVIDER_CONFIG_ERROR"),
    (AnswerProviderRateLimitError, "PROVIDER_RATE_LIMIT"),
    (AnswerProviderNetworkError, "PROVIDER_NETWORK_ERROR"),
    (AnswerProviderResponseError, "PROVIDER_RESPONSE_ERROR"),
    (AnswerGenerationError, "PROVIDER_ERROR"),
)


def _map_provider_error_code(exc: AnswerGenerationError) -> str:
    """Map typed AnswerGenerationError subclasses to safe categorical codes without details."""
    for exc_cls, code in _ERROR_CODE_MAP:
        if isinstance(exc, exc_cls):
            return code
    return "PROVIDER_ERROR"


def _clean_term(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _extract_provider_name(generator: AnswerGeneratorProtocol | None) -> str:
    if generator is None:
        return "gemini"
    if isinstance(generator, GeminiAnswerProvider):
        return "gemini"
    explicit = _clean_term(getattr(generator, "provider_name", None))
    return explicit if explicit is not None else "custom"


def _extract_model_name(
    generator: AnswerGeneratorProtocol | None,
    *,
    allow_env_lookup: bool,
) -> str | None:
    if generator is None:
        return None
    direct = _clean_term(getattr(generator, "model_name", None)) or _clean_term(
        getattr(generator, "_model", None)
    )
    if direct is not None:
        return direct
    if allow_env_lookup and isinstance(generator, GeminiAnswerProvider):
        return _clean_term(os.getenv("GEMINI_MODEL"))
    return None


def _build_success_metadata(generator: AnswerGeneratorProtocol) -> ProviderResponseMetadata:
    return ProviderResponseMetadata(
        provider_name=_extract_provider_name(generator),
        model_name=_extract_model_name(generator, allow_env_lookup=True),
        used_fallback=False,
    )


def _build_fallback_metadata(
    generator: AnswerGeneratorProtocol | None,
    exc: AnswerGenerationError,
) -> ProviderResponseMetadata:
    return ProviderResponseMetadata(
        provider_name=_extract_provider_name(generator),
        model_name=_extract_model_name(generator, allow_env_lookup=False),
        used_fallback=True,
        error_code=_map_provider_error_code(exc),
    )


class MemoryIntelligenceService:
    """Stateless public orchestrator coordinating retrieval, validation, and grounded answers."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalServiceProtocol | None = None,
        database: "SQLiteDatabase | None" = None,
        unit_of_work_factory: "Callable[[], UnitOfWork] | None" = None,
        question_analyzer: QuestionAnalyzer | None = None,
        evidence_preparer: EvidencePreparer | None = None,
        prompt_builder: PromptBuilder | None = None,
        answer_generator: AnswerGeneratorProtocol | None = None,
        answer_generator_factory: Callable[[], AnswerGeneratorProtocol] | None = None,
        grounding_validator: GroundingValidator | None = None,
        answer_constructor: DeterministicAnswerConstructor | None = None,
        predicate_registry: PredicateRegistry = DEFAULT_PREDICATE_REGISTRY,
        temporal_service: TemporalIntervalService | None = None,
    ) -> None:
        if retrieval_service is not None and (
            database is not None or unit_of_work_factory is not None
        ):
            raise ValueError(
                "Pass either retrieval_service or database/unit_of_work_factory, not both."
            )
        if answer_generator is not None and answer_generator_factory is not None:
            raise ValueError(
                "Pass either answer_generator or answer_generator_factory, not both."
            )
        if not isinstance(predicate_registry, PredicateRegistry):
            raise TypeError("predicate_registry must be a PredicateRegistry instance.")
        if temporal_service is not None and not isinstance(
            temporal_service, TemporalIntervalService
        ):
            raise TypeError("temporal_service must be a TemporalIntervalService instance.")
        if question_analyzer is not None and not isinstance(question_analyzer, QuestionAnalyzer):
            raise TypeError("question_analyzer must be a QuestionAnalyzer instance.")
        if evidence_preparer is not None and not isinstance(evidence_preparer, EvidencePreparer):
            raise TypeError("evidence_preparer must be an EvidencePreparer instance.")
        if prompt_builder is not None and not isinstance(prompt_builder, PromptBuilder):
            raise TypeError("prompt_builder must be a PromptBuilder instance.")
        if answer_generator_factory is not None and not callable(answer_generator_factory):
            raise TypeError("answer_generator_factory must be callable.")
        if grounding_validator is not None and not isinstance(
            grounding_validator, GroundingValidator
        ):
            raise TypeError("grounding_validator must be a GroundingValidator instance.")
        if answer_constructor is not None and not isinstance(
            answer_constructor, DeterministicAnswerConstructor
        ):
            raise TypeError(
                "answer_constructor must be a DeterministicAnswerConstructor instance."
            )

        self._predicate_registry = predicate_registry
        self._temporal_service = temporal_service or TemporalIntervalService()

        self._retrieval_service: RetrievalServiceProtocol | None = retrieval_service
        self._database = database
        self._unit_of_work_factory = unit_of_work_factory

        self._question_analyzer = question_analyzer or QuestionAnalyzer(
            predicate_registry=self._predicate_registry
        )
        self._evidence_preparer = evidence_preparer or EvidencePreparer()
        self._prompt_builder = prompt_builder or PromptBuilder()
        self._answer_generator: AnswerGeneratorProtocol | None = answer_generator
        self._answer_generator_factory = answer_generator_factory
        self._grounding_validator = grounding_validator or GroundingValidator(
            predicate_registry=self._predicate_registry,
            temporal_service=self._temporal_service,
        )
        self._answer_constructor = (
            answer_constructor or DeterministicAnswerConstructor()
        )

    def _get_retrieval_service(self) -> RetrievalServiceProtocol:
        if self._retrieval_service is None:
            from app.retrieval.engine import MemoryRetrievalService

            self._retrieval_service = MemoryRetrievalService(
                database=self._database,
                unit_of_work_factory=self._unit_of_work_factory,
                temporal_service=self._temporal_service,
                predicate_registry=self._predicate_registry,
            )
        return self._retrieval_service

    def _get_answer_generator(self) -> AnswerGeneratorProtocol:
        if self._answer_generator is None:
            factory = self._answer_generator_factory or GeminiAnswerProvider
            self._answer_generator = factory()
        return self._answer_generator

    def answer_question(
        self,
        question: str,
        *,
        context: ConversationContext | None = None,
        as_of: datetime | None = None,
        subject: str | None = None,
        predicate: str | None = None,
        limit_per_sub_query: int = 10,
        include_retracted_audit: bool = False,
        use_llm: bool = True,
        fallback_on_provider_error: bool = True,
    ) -> GroundedAnswer:
        """Analyze, retrieve, optionally propose/validate LLM claims, and construct GroundedAnswer."""
        if context is not None and not isinstance(context, ConversationContext):
            raise TypeError("context must be a ConversationContext instance or None.")
        if type(include_retracted_audit) is not bool:
            raise TypeError("include_retracted_audit must be a bool.")
        if type(use_llm) is not bool:
            raise TypeError("use_llm must be a bool.")
        if type(fallback_on_provider_error) is not bool:
            raise TypeError("fallback_on_provider_error must be a bool.")

        # 1-2. Plan question & resolve bounded conversation context cleanly at shared as_of
        plan = self._question_analyzer.analyze(
            question,
            as_of=as_of,
            context=context,
            subject=subject,
            predicate=predicate,
            limit_per_sub_query=limit_per_sub_query,
            include_retracted_audit=include_retracted_audit,
        )

        # 3. Sequential read-only retrieval per subquery preserving global order
        retrieval_service = self._get_retrieval_service()
        retrieval_results = tuple(
            retrieval_service.retrieve(spec.retrieval_query)
            for spec in plan.sub_queries
        )

        # 4. Prepare isolated EvidenceBundle
        evidence_bundle = self._evidence_preparer.prepare(plan, retrieval_results)

        # 5. Detect partial temporal gaps & eligible LLM subqueries
        partial_gaps = detect_bundle_partial_temporal_gaps(plan)
        eligible_indices = determine_llm_eligibility(plan, evidence_bundle)

        # 6. Deterministic early-exit without constructing or calling Gemini
        if not use_llm or not eligible_indices:
            return self._answer_constructor.construct(
                plan,
                evidence_bundle,
                validation_report=None,
                partial_temporal_gaps=partial_gaps,
                provider_metadata=None,
                llm_calls_made=0,
            )

        # 7. Construct isolated prompt bundle & generation request for eligible subqueries
        prompt_bundle = self._prompt_builder.build(
            plan,
            evidence_bundle,
            eligible_subquery_indices=eligible_indices,
            partial_temporal_gaps=partial_gaps,
        )
        request = AnswerGenerationRequest(
            plan=plan,
            evidence_bundle=evidence_bundle,
            prompt=prompt_bundle,
        )

        # 8-9. Provider invocation with narrow, explicit AnswerGenerationError boundary
        generator: AnswerGeneratorProtocol | None = None
        try:
            generator = self._get_answer_generator()
            proposed_payload = generator.generate(request)
            if not isinstance(proposed_payload, ProposedAnswerPayload):
                raise AnswerProviderResponseError(
                    "Answer generator returned a non-ProposedAnswerPayload result."
                )
        except AnswerGenerationError as exc:
            if not fallback_on_provider_error:
                raise
            fallback_metadata = _build_fallback_metadata(generator, exc)
            return self._answer_constructor.construct(
                plan,
                evidence_bundle,
                validation_report=None,
                partial_temporal_gaps=partial_gaps,
                provider_metadata=fallback_metadata,
                llm_calls_made=1,
            )

        # 10. Mandatory independent grounding validation (never bypassed)
        success_metadata = _build_success_metadata(generator)
        validation_report = self._grounding_validator.validate(
            plan,
            evidence_bundle,
            proposed_payload,
            prompt_bundle=prompt_bundle,
            eligible_subquery_indices=eligible_indices,
            partial_temporal_gaps=partial_gaps,
        )

        # 11. Deterministic answer construction from validated claims & trusted evidence
        return self._answer_constructor.construct(
            plan,
            evidence_bundle,
            validation_report=validation_report,
            partial_temporal_gaps=partial_gaps,
            provider_metadata=success_metadata,
            llm_calls_made=1,
        )
