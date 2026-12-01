"""AI-powered structured fact extraction service using the Google Gemini SDK."""

import calendar
import os
import re
from datetime import date, datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    TemporalBound,
    TemporalPrecision,
)

EXTRACTION_SYSTEM_PROMPT = """\
You are a precision fact-extraction engine for a long-term AI memory system.
Extract explicit, grounded facts from a single user memory statement as JSON.

Rules:
1. Grounding: Extract ONLY information directly stated in the text. Never invent
   dates, entities, relationships, or historical details.
2. Subject naming: Use "user" for first-person references ("I", "my", "me").
3. Predicates: Use concise, normalized snake_case predicate names representing
   the underlying positive attribute or relation (e.g., "location", "employer",
   "allergic_to", "prefers"). Always use canonical positive predicates such as
   "employer" and "location" (NOT "former_employer" or "no_longer_location")
   so conflict resolution can match facts using (subject, predicate, value).
4. Intent and Classification (distinguish termination vs retraction carefully):
   - Confirmed current fact:
     intent="assert", classification="active"
     (e.g., "I currently live in Bangalore.")
   - Replacement / transition:
     For the replaced fact (e.g., "Bangalore" in "I moved from Bangalore to Mumbai"):
     intent="terminate", classification="superseded"
     For the new fact ("Mumbai"):
     intent="assert", classification="active"
   - Real-world relationship termination (historical truth remains true!):
     intent="terminate", classification="expired"
     Use this when a previously valid relationship ended, such as:
     "I no longer work at Google", "I stopped working at Microsoft in 2025",
     "I don't live in Bangalore anymore", "I quit my job at Google".
     Never classify these as "retracted" because the past relationship really existed.
   - Naturally bounded historical fact (retrospective range, no explicit termination):
     intent="assert", classification="expired"
     (e.g., "I lived in Mumbai between 2023 and 2025.")
   - Retraction or denial (a previously asserted claim is withdrawn or denied as never true):
     intent="retract", classification="retracted"
     Use this ONLY when the user denies/withdraws a claim as false or never true,
     such as: "I never worked at Google", "I never lived in Bangalore",
     "What I said earlier about working at Google was incorrect",
     "I did not actually work there".
   - Uncertainty / hypothetical future plan:
     intent="assert", classification="tentative", is_uncertain=true
     (e.g., "I might work at Google next year", "I am considering moving to Delhi").
5. Temporal precision: Populate valid_from / valid_until ONLY when mentioned:
   - Exact date/time: "YYYY-MM-DD" or "YYYY-MM-DDTHH:MM:SSZ" (e.g. "2026-03-15")
   - Month only: "YYYY-MM" (e.g. "2026-03" for "March 2026")
   - Year only: "YYYY" (e.g. "2023" for "2023")
   - Unknown: null.
   NEVER invent a day for a month-only date, and NEVER invent a start date for
   "I currently live in Bangalore" or "I currently work at Google".
6. Confidence: Always supply a numeric confidence in [0.0, 1.0]. Use <= 0.5 for
   tentative/uncertain statements.
7. Multiple facts: Extract every distinct fact present in the statement.
8. Empty/non-factual input: If the statement contains no extractable factual or
   tentative claims, return {"facts": []}.
"""

_YEAR_RE = re.compile(r"^\d{4}$")
_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CLAUSE_SPLIT_RE = re.compile(r"[.;\n]+|,\s+(?:and|but|while|though|yet)\s+|\s+(?:and|but)\s+", re.IGNORECASE)

_UNCERTAINTY_MODALITY_RE = re.compile(
    r"\b(?:might|maybe|perhaps|possibly|probably|conceivably|potentially|unsure|"
    r"not\s+(?:sure|certain)|considering|thinking\s+(?:of|about)|planning\s+to|"
    r"hoping\s+to|hope\s+to|would\s+like\s+to)\b|"
    r"\b(?:could|may)\s+(?:move|live|work|switch|change|relocate|become|go|stay|start|quit)\b",
    re.IGNORECASE,
)

_TERMINATION_MODALITY_RE = re.compile(
    r"\b(?:no\s+longer|anymore|any\s+more|"
    r"stopped\s+(?:working|living|using|eating|attending|going|playing|being)|"
    r"quit(?:ting)?|resigned(?:\s+from)?|left\s+(?:my\s+job\s+at|working\s+at))\b",
    re.IGNORECASE,
)

_CORRECTION_CONTEXT_RE = re.compile(
    r"\b(?:never|incorrect|wrong|mistaken|false|untrue|not\s+true|inaccurate|"
    r"misspoke|correction)\b|"
    r"\b(?:what\s+i\s+said\s+(?:earlier|before)|"
    r"my\s+(?:earlier|previous)\s+(?:statement|claim|message)|"
    r"that\s+was\s+(?:incorrect|wrong|false|a\s+mistake))\b|"
    r"\b(?:did\s+not|didn't|do\s+not|don't|does\s+not|doesn't)\s+(?:actually|ever)\b",
    re.IGNORECASE,
)

_CLAUSE_DENIAL_RE = re.compile(
    r"\b(?:did\s+not|didn't)\s+(?:work|live|attend|go|have|own|use)\b",
    re.IGNORECASE,
)

_HEDGED_PREDICATE_PREFIXES = (
    "potential_",
    "possible_",
    "planned_",
    "tentative_",
    "hypothetical_",
    "future_",
)

_TERMINATION_PREDICATE_PREFIXES = (
    "no_longer_",
    "stopped_",
    "quit_",
)

_RETRACTION_PREDICATE_PREFIXES = (
    "never_",
    "not_",
)

_FORMER_PREDICATE_PREFIXES = (
    "former_",
    "previous_",
    "past_",
    "ex_",
    "old_",
)

_ENV_LOADED = False


class FactExtractionError(Exception):
    """Base exception raised when structured fact extraction fails."""


class FactExtractionConfigError(FactExtractionError):
    """Raised when required Gemini configuration, model, or credentials are invalid."""


class FactExtractionAuthError(FactExtractionError):
    """Raised when the Gemini API rejects authentication credentials."""


class FactExtractionRateLimitError(FactExtractionError):
    """Raised when the Gemini API rate limit or quota is exhausted."""


class FactExtractionNetworkError(FactExtractionError):
    """Raised when network communication or upstream server calls fail."""


class FactExtractionServerError(FactExtractionNetworkError):
    """Raised when the Gemini API returns an upstream 5xx server error."""


class FactExtractionResponseError(FactExtractionError):
    """Raised when the Gemini response is empty, blocked, malformed, or schema-invalid."""


class ExtractedFactClassification(StrEnum):
    """Semantic lifecycle classification produced by the extraction model."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    RETRACTED = "retracted"
    TENTATIVE = "tentative"


class ExtractedFactPayload(BaseModel):
    """Structured schema for a single fact produced by the Gemini model."""

    subject: str = Field(
        description="Entity the fact describes, typically 'user' for first-person statements."
    )
    predicate: str = Field(
        description="Canonical snake_case relationship or attribute name."
    )
    value: str = Field(description="Value or object of the fact.")
    valid_from: str | None = Field(
        default=None,
        description=(
            "Temporal start: 'YYYY-MM-DD' / ISO UTC datetime for exact dates, "
            "'YYYY-MM' for month-level, 'YYYY' for year-level, or null if unknown."
        ),
    )
    valid_until: str | None = Field(
        default=None,
        description=(
            "Temporal end: 'YYYY-MM-DD' / ISO UTC datetime for exact dates, "
            "'YYYY-MM' for month-level, 'YYYY' for year-level, or null if unknown."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Mandatory confidence score in [0.0, 1.0].",
    )
    classification: ExtractedFactClassification = Field(
        default=ExtractedFactClassification.ACTIVE,
        description=(
            "Fact lifecycle status: active, superseded, expired, retracted, or tentative."
        ),
    )
    intent: ClaimIntent = Field(
        default=ClaimIntent.ASSERT,
        description=(
            "Claim operation: 'assert' for factual/tentative assertions, "
            "'terminate' for ended relationships, 'retract' for denials/corrections."
        ),
    )
    is_uncertain: bool = Field(
        default=False,
        description="True when the statement expresses uncertainty or a hypothetical plan.",
    )


class FactExtractionPayload(BaseModel):
    """Top-level structured JSON response container expected from Gemini."""

    facts: list[ExtractedFactPayload]


def _discover_dotenv_path() -> Path | None:
    """Locate .env from the working directory or parent directories up to repo root."""
    cwd_match = find_dotenv(usecwd=True)
    if cwd_match:
        return Path(cwd_match)

    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".env"
        if candidate.is_file():
            return candidate
    return None


def _ensure_env_loaded() -> None:
    """Lazily load .env variables once without overriding existing environment vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return

    dotenv_path = _discover_dotenv_path()
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    _ENV_LOADED = True


def _is_network_exception(exc: BaseException) -> bool:
    """Detect HTTP/network transport errors without importing internal SDK libraries."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(
        getattr(cls, "__module__", "").startswith(
            ("httpx", "httpcore", "requests", "urllib", "socket", "ssl")
        )
        for cls in type(exc).__mro__
    )


def _is_auth_exception(exc: BaseException) -> bool:
    """Detect google-auth credential failures without tight module coupling."""
    return any(
        getattr(cls, "__module__", "").startswith("google.auth")
        for cls in type(exc).__mro__
    )


def _parse_temporal_expression(
    raw: str | None,
) -> tuple[datetime | None, TemporalBound]:
    """Parse an exact, month, year, or unknown temporal string without inventing days."""
    if raw is None:
        return None, TemporalBound(precision=TemporalPrecision.UNKNOWN)

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Temporal string must be non-empty when provided.")

    text = raw.strip()

    if _YEAR_RE.match(text):
        year = int(text)
        earliest = datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        latest = datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
        return None, TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.YEAR,
            asserted_date=None,
            earliest=earliest,
            latest=latest,
        )

    month_match = _MONTH_RE.match(text)
    if month_match:
        year = int(month_match.group(1))
        month = int(month_match.group(2))
        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month in temporal expression: {text!r}")
        last_day = calendar.monthrange(year, month)[1]
        earliest = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
        latest = datetime(year, month, last_day, 23, 59, 59, 999999, tzinfo=timezone.utc)
        return None, TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.MONTH,
            asserted_date=None,
            earliest=earliest,
            latest=latest,
        )

    if _DATE_RE.match(text):
        parsed_day = date.fromisoformat(text)
        start_dt = datetime(
            parsed_day.year, parsed_day.month, parsed_day.day, 0, 0, 0, tzinfo=timezone.utc
        )
        end_dt = datetime(
            parsed_day.year,
            parsed_day.month,
            parsed_day.day,
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        )
        return start_dt, TemporalBound(
            raw_expression=text,
            precision=TemporalPrecision.EXACT,
            asserted_date=start_dt,
            earliest=start_dt,
            latest=end_dt,
        )

    # Full ISO 8601 datetime must include an explicit timezone offset.
    normalized_iso = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    parsed_dt = datetime.fromisoformat(normalized_iso)
    if parsed_dt.tzinfo is None or parsed_dt.tzinfo.utcoffset(parsed_dt) is None:
        raise ValueError("Datetime must be timezone-aware.")

    return parsed_dt, TemporalBound(
        raw_expression=text,
        precision=TemporalPrecision.EXACT,
        asserted_date=parsed_dt,
        earliest=parsed_dt,
        latest=parsed_dt,
    )


def _find_relevant_clause(original_text: str, value: str) -> str:
    """Return the clause(s) referencing ``value``, falling back to full text."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(original_text) if c.strip()]
    if len(clauses) <= 1:
        return original_text

    needle = value.strip().lower()
    matching = [clause for clause in clauses if needle and needle in clause.lower()]
    return " ".join(matching) if matching else original_text


def _normalize_predicate(predicate: str) -> tuple[str, str | None]:
    """Strip termination/retraction/former prefixes when safe and report prefix kind."""
    trimmed = predicate.strip()
    lowered = trimmed.lower()

    for prefix in _TERMINATION_PREDICATE_PREFIXES:
        if lowered.startswith(prefix) and len(trimmed) > len(prefix):
            return trimmed[len(prefix) :], "termination"

    for prefix in _RETRACTION_PREDICATE_PREFIXES:
        if lowered.startswith(prefix) and len(trimmed) > len(prefix):
            return trimmed[len(prefix) :], "retraction"

    for prefix in _FORMER_PREDICATE_PREFIXES:
        if lowered.startswith(prefix) and len(trimmed) > len(prefix):
            return trimmed[len(prefix) :], "former"

    for prefix in _HEDGED_PREDICATE_PREFIXES:
        if lowered.startswith(prefix):
            return trimmed, "hedged"

    return trimmed, None


class FactExtractionService:
    """Service that extracts validated ExtractedFact objects from a MemoryRecord."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        """Initialize the extraction service with optional overrides.

        Args:
            api_key: Optional Gemini API key; defaults to ``GEMINI_API_KEY`` env var.
            model: Optional Gemini model name; defaults to ``GEMINI_MODEL`` env var.
            client: Optional pre-configured Gemini client (useful for testing).
        """
        self._api_key = api_key
        self._model = model
        self._client = client

    def extract_facts(self, memory_record: MemoryRecord) -> list[ExtractedFact]:
        """Extract and validate structured facts from ``memory_record.original_text``.

        Updates ``memory_record.extracted_facts`` and sets
        ``memory_record.extraction_status`` to ``COMPLETED`` on success. On any
        extraction failure, resets ``memory_record.extracted_facts`` to ``[]``,
        sets ``memory_record.extraction_status`` to ``FAILED``, and raises a
        documented ``FactExtractionError``.
        """
        if not isinstance(memory_record, MemoryRecord):
            raise TypeError("memory_record must be a MemoryRecord instance.")

        if not memory_record.original_text.strip():
            memory_record.extracted_facts = []
            memory_record.extraction_status = ExtractionStatus.FAILED
            raise FactExtractionError("Cannot extract facts from empty memory text.")

        try:
            model_name = self._resolve_model()
            client = self._get_client()
            response = self._call_model(
                client=client,
                model=model_name,
                text=memory_record.original_text,
            )
            payload = self._parse_response(response)
            facts = self._to_extracted_facts(
                payload=payload,
                original_text=memory_record.original_text,
            )
        except FactExtractionError:
            memory_record.extracted_facts = []
            memory_record.extraction_status = ExtractionStatus.FAILED
            raise
        except Exception:
            memory_record.extracted_facts = []
            memory_record.extraction_status = ExtractionStatus.FAILED
            raise

        memory_record.extracted_facts = facts
        memory_record.extraction_status = ExtractionStatus.COMPLETED
        return facts

    def _resolve_model(self) -> str:
        """Resolve the configured Gemini model identifier lazily without hardcoding."""
        if self._model is not None:
            model = self._model
        else:
            _ensure_env_loaded()
            model = os.getenv("GEMINI_MODEL")

        if not model or not model.strip():
            raise FactExtractionConfigError(
                "GEMINI_MODEL environment variable is not configured."
            )
        return model.strip()

    def _get_client(self) -> Any:
        """Return an injected or lazily constructed google-genai Client."""
        if self._client is not None:
            return self._client

        if self._api_key is not None:
            api_key = self._api_key
        else:
            _ensure_env_loaded()
            api_key = os.getenv("GEMINI_API_KEY")

        if not api_key or not api_key.strip():
            raise FactExtractionConfigError(
                "GEMINI_API_KEY environment variable is not configured."
            )

        self._client = genai.Client(api_key=api_key.strip())
        return self._client

    def _call_model(self, client: Any, model: str, text: str) -> Any:
        """Invoke Gemini structured content generation and map API/network errors."""
        config = types.GenerateContentConfig(
            system_instruction=EXTRACTION_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=FactExtractionPayload,
        )

        try:
            return client.models.generate_content(
                model=model,
                contents=text,
                config=config,
            )
        except errors.APIError as exc:
            raise self._map_api_error(exc) from exc
        except Exception as exc:
            if _is_auth_exception(exc):
                raise FactExtractionAuthError(
                    "Gemini API credential validation failed."
                ) from exc
            if _is_network_exception(exc):
                raise FactExtractionNetworkError(
                    "Network error while communicating with Gemini API."
                ) from exc
            raise

    def _map_api_error(self, exc: errors.APIError) -> FactExtractionError:
        """Map google-genai APIError codes and payloads to domain exceptions safely."""
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(getattr(exc, "message", "") or "")
        details_text = str(getattr(exc, "details", "") or "")
        combined_lower = f"{message} {details_text}".lower()
        combined_upper = f"{status} {message} {details_text}".upper()

        if code in (401, 403) or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
            return FactExtractionAuthError("Gemini API authentication failed.")

        if code == 400 and (
            "api key" in combined_lower
            or "api_key" in combined_lower
            or "API_KEY_INVALID" in combined_upper
        ):
            return FactExtractionAuthError("Gemini API key is invalid or rejected.")

        if code == 404 or status == "NOT_FOUND" or (code == 400 and "model" in combined_lower):
            return FactExtractionConfigError(
                f"Configured Gemini model is invalid or unavailable (HTTP {code})."
            )

        if code == 429 or status == "RESOURCE_EXHAUSTED":
            return FactExtractionRateLimitError(
                "Gemini API rate limit or quota exceeded."
            )

        if isinstance(exc, errors.ServerError) or (isinstance(code, int) and code >= 500):
            return FactExtractionServerError(
                f"Gemini API upstream server error (HTTP {code})."
            )

        return FactExtractionError(f"Gemini API request failed (HTTP {code}).")

    def _parse_response(self, response: Any) -> FactExtractionPayload:
        """Validate the raw Gemini response into a FactExtractionPayload."""
        if response is None:
            raise FactExtractionResponseError("Model returned no response.")

        block_reason = self._extract_block_reason(response)
        if block_reason is not None:
            raise FactExtractionResponseError(
                f"Model response blocked by safety/prompt filter ({block_reason})."
            )

        finish_reason = self._extract_non_stop_finish_reason(response)
        raw_text = getattr(response, "text", None)
        parsed = getattr(response, "parsed", None)

        try:
            if isinstance(raw_text, str) and raw_text.strip():
                return FactExtractionPayload.model_validate_json(raw_text)

            if isinstance(parsed, FactExtractionPayload):
                return FactExtractionPayload.model_validate(parsed.model_dump())

            if isinstance(parsed, dict):
                return FactExtractionPayload.model_validate(parsed)
        except ValidationError as exc:
            if finish_reason is not None:
                raise FactExtractionResponseError(
                    f"Model response incomplete or invalid (finish_reason={finish_reason})."
                ) from exc
            raise FactExtractionResponseError(
                "Model response failed structured schema validation."
            ) from exc

        if finish_reason is not None:
            raise FactExtractionResponseError(
                f"Model response blocked or incomplete (finish_reason={finish_reason})."
            )

        raise FactExtractionResponseError(
            "Model returned an empty or unreadable structured response."
        )

    def _extract_block_reason(self, response: Any) -> str | None:
        """Extract prompt-level block_reason if Gemini blocked the request."""
        prompt_feedback = getattr(response, "prompt_feedback", None)
        if prompt_feedback is None:
            return None
        reason = getattr(prompt_feedback, "block_reason", None)
        if reason is None:
            return None
        reason_str = str(getattr(reason, "value", reason))
        if not reason_str or reason_str.upper() == "BLOCK_REASON_UNSPECIFIED":
            return None
        return reason_str

    def _extract_non_stop_finish_reason(self, response: Any) -> str | None:
        """Return candidate finish_reason when generation did not finish cleanly."""
        candidates = getattr(response, "candidates", None)
        if not isinstance(candidates, (list, tuple)) or not candidates:
            return None
        reason = getattr(candidates[0], "finish_reason", None)
        if reason is None:
            return None
        reason_str = str(getattr(reason, "value", reason))
        if not reason_str or reason_str.upper() in {"STOP", "FINISH_REASON_UNSPECIFIED"}:
            return None
        return reason_str

    def _to_extracted_facts(
        self,
        payload: FactExtractionPayload,
        original_text: str,
    ) -> list[ExtractedFact]:
        """Convert candidate payloads into validated, safeguarded ExtractedFact objects."""
        normalized_items: list[tuple[ExtractedFactPayload, str, str | None]] = [
            (item, *_normalize_predicate(item.predicate))
            for item in payload.facts
        ]

        active_replacements: dict[tuple[str, str], list[int]] = {}
        for idx, (item, predicate, prefix_kind) in enumerate(normalized_items):
            clause = _find_relevant_clause(original_text, item.value)
            is_clean_active = (
                item.classification is ExtractedFactClassification.ACTIVE
                and item.intent is ClaimIntent.ASSERT
                and not item.is_uncertain
                and prefix_kind not in {"hedged", "termination", "retraction", "former"}
                and not _UNCERTAINTY_MODALITY_RE.search(clause)
                and not _TERMINATION_MODALITY_RE.search(clause)
                and not _CORRECTION_CONTEXT_RE.search(clause)
                and not _CLAUSE_DENIAL_RE.search(clause)
            )
            if is_clean_active:
                key = (item.subject.strip().lower(), predicate.lower())
                active_replacements.setdefault(key, []).append(idx)

        extracted: list[ExtractedFact] = []
        for idx, (item, normalized_predicate, prefix_kind) in enumerate(normalized_items):
            key = (item.subject.strip().lower(), normalized_predicate.lower())
            has_replacement = any(
                other_idx != idx for other_idx in active_replacements.get(key, [])
            )
            intent, status = self._resolve_intent_and_status(
                item=item,
                prefix_kind=prefix_kind,
                original_text=original_text,
                has_replacement=has_replacement,
            )

            try:
                valid_from, temporal_start = _parse_temporal_expression(item.valid_from)
                valid_until, temporal_end = _parse_temporal_expression(item.valid_until)
                fact = ExtractedFact(
                    subject=item.subject,
                    predicate=normalized_predicate,
                    value=item.value,
                    valid_from=valid_from,
                    valid_until=valid_until,
                    temporal_start=temporal_start,
                    temporal_end=temporal_end,
                    confidence=item.confidence,
                    status=status,
                    intent=intent,
                    evidence=original_text,
                )
            except (ValidationError, ValueError) as exc:
                raise FactExtractionResponseError(
                    "Model-extracted fact failed Pydantic or temporal validation."
                ) from exc

            extracted.append(fact)
        return extracted

    def _resolve_intent_and_status(
        self,
        *,
        item: ExtractedFactPayload,
        prefix_kind: str | None,
        original_text: str,
        has_replacement: bool,
    ) -> tuple[ClaimIntent, FactStatus]:
        """Enforce semantic invariants across model output and clause-level modality."""
        status_map = {
            ExtractedFactClassification.ACTIVE: FactStatus.ACTIVE,
            ExtractedFactClassification.SUPERSEDED: FactStatus.SUPERSEDED,
            ExtractedFactClassification.EXPIRED: FactStatus.EXPIRED,
            ExtractedFactClassification.RETRACTED: FactStatus.RETRACTED,
            ExtractedFactClassification.TENTATIVE: FactStatus.TENTATIVE,
        }
        status = status_map[item.classification]
        intent = item.intent

        clause = _find_relevant_clause(original_text, item.value)
        has_uncertainty_modality = bool(_UNCERTAINTY_MODALITY_RE.search(clause))
        has_correction_context = bool(_CORRECTION_CONTEXT_RE.search(clause))
        has_termination_modality = bool(_TERMINATION_MODALITY_RE.search(clause))
        has_clause_denial = bool(
            _CLAUSE_DENIAL_RE.search(clause) and not has_termination_modality
        )

        # 1. Uncertainty / hypothetical safeguards (never ACTIVE, never driven by confidence alone).
        if (
            item.is_uncertain
            or prefix_kind == "hedged"
            or status is FactStatus.TENTATIVE
            or has_uncertainty_modality
        ):
            return ClaimIntent.ASSERT, FactStatus.TENTATIVE

        # 2. Explicit correction / withdrawal takes precedence over embedded termination words.
        if has_correction_context or prefix_kind == "retraction" or has_clause_denial:
            return ClaimIntent.RETRACT, FactStatus.RETRACTED

        # 3. Termination safeguards ("no longer", "stopped", "anymore", "quit").
        is_termination = (
            intent is ClaimIntent.TERMINATE
            or prefix_kind == "termination"
            or has_termination_modality
        )
        if is_termination:
            resolved_status = (
                FactStatus.SUPERSEDED
                if status is FactStatus.SUPERSEDED and has_replacement
                else FactStatus.EXPIRED
            )
            return ClaimIntent.TERMINATE, resolved_status

        # 4. Model-asserted retraction when no termination cues exist.
        if intent is ClaimIntent.RETRACT or status is FactStatus.RETRACTED:
            return ClaimIntent.RETRACT, FactStatus.RETRACTED

        # 4. Historical / superseded normalization without fabricated replacements.
        if prefix_kind == "former" and status is FactStatus.ACTIVE:
            if has_replacement:
                return ClaimIntent.TERMINATE, FactStatus.SUPERSEDED
            return ClaimIntent.ASSERT, FactStatus.EXPIRED

        if status is FactStatus.SUPERSEDED and not has_replacement:
            return ClaimIntent.ASSERT, FactStatus.EXPIRED

        return intent, status
