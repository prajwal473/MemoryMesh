"""Explicit, lossless serialization between domain models and JSON/SQLite rows."""

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from enum import StrEnum
import json
import math
from typing import Any, TypeVar
import unicodedata
from uuid import UUID

from pydantic import BaseModel, ValidationError

from app.conflict.detector import normalize_subject_key
from app.conflict.registry import normalize_predicate_key
from app.models.conflict import (
    ConflictRecord,
    ConflictStatus,
    ConflictType,
    FactReference,
    FrozenTemporalBound,
    ResolutionAction,
    ResolutionActor,
    ResolutionDecision,
)
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    MemorySource,
    TemporalBound,
    TemporalPrecision,
)
from app.storage.exceptions import StorageError
from app.temporal.intervals import (
    OverlapCertainty,
    TemporalComparison,
    TemporalEnvelope,
    TemporalRelation,
)

_EnumT = TypeVar("_EnumT", bound=StrEnum)
_ModelT = TypeVar("_ModelT", bound=BaseModel)

_TEMPORAL_BOUND_KEYS = frozenset(TemporalBound.model_fields)
_TEMPORAL_ENVELOPE_KEYS = frozenset(TemporalEnvelope.model_fields)
_TEMPORAL_COMPARISON_KEYS = frozenset(TemporalComparison.model_fields)
_EXTRACTED_FACT_KEYS = frozenset(ExtractedFact.model_fields)
_MEMORY_RECORD_KEYS = frozenset(MemoryRecord.model_fields)
_FACT_REFERENCE_KEYS = frozenset(FactReference.model_fields)
_RESOLUTION_DECISION_KEYS = frozenset(ResolutionDecision.model_fields)
_CONFLICT_RECORD_KEYS = frozenset(ConflictRecord.model_fields)


class SerializationError(StorageError):
    """Raised when domain objects or persisted rows/JSON fail strict serialization."""


def _require_mapping(raw: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise SerializationError(f"{label} must be a mapping, got {type(raw).__name__}.")
    return raw


def _require_exact_keys(
    data: Mapping[str, Any],
    *,
    expected: frozenset[str],
    label: str,
) -> None:
    keys = set(data.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise SerializationError(
            f"{label} keys mismatch (missing={missing}, unexpected={extra})."
        )


def _require_model_instance(value: object, expected_type: type[_ModelT]) -> _ModelT:
    if not isinstance(value, expected_type):
        raise SerializationError(
            f"Expected {expected_type.__name__} instance, got {type(value).__name__}."
        )
    return value


def _require_strict_bool(value: object, *, label: str) -> bool:
    if type(value) is not bool:
        raise SerializationError(
            f"{label} must be an exact bool, got {type(value).__name__}."
        )
    return value


def _require_strict_optional_bool(value: object, *, label: str) -> bool | None:
    if value is None:
        return None
    return _require_strict_bool(value, label=label)


def _require_strict_float(value: object, *, label: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise SerializationError(
            f"{label} must be a numeric float (not bool), got {type(value).__name__}."
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise SerializationError(f"{label} must be finite.")
    return numeric


def _require_optional_str(value: object, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise SerializationError(
            f"{label} must be a str or None, got {type(value).__name__}."
        )
    return value


def _require_str(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise SerializationError(
            f"{label} must be a str, got {type(value).__name__}."
        )
    return value


def _parse_json_object(raw_json: object, *, label: str) -> dict[str, Any]:
    text = _require_str(raw_json, label=label)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SerializationError(f"Malformed JSON for {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SerializationError(f"{label} JSON must decode to an object.")
    return parsed


def _dump_json(payload: object, *, label: str) -> str:
    try:
        return json.dumps(payload, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"Failed to JSON-encode {label}: {exc}") from exc


def _normalize_predicate_for_index(predicate: str) -> str:
    """Compute indexed predicate_norm safely without crashing on punctuation-only terms."""
    try:
        return normalize_predicate_key(predicate)
    except ValueError:
        normalized = unicodedata.normalize("NFKC", predicate).strip().casefold()
        if not normalized:
            raise SerializationError("Predicate cannot be empty after normalization.")
        return normalized


# --- Primitive Helpers: UUID, Aware UTC Datetime, Enum, Ternary Bool ---


def serialize_uuid(value: UUID) -> str:
    """Serialize a UUID to its canonical lowercase hyphenated string."""
    if not isinstance(value, UUID):
        raise SerializationError(f"Expected UUID instance, got {type(value).__name__}.")
    return str(value)


def deserialize_uuid(raw: object) -> UUID:
    """Parse a canonical UUID string into a UUID object."""
    text = _require_str(raw, label="uuid")
    try:
        return UUID(text)
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"Malformed UUID {text!r}: {exc}") from exc


def serialize_datetime(value: datetime) -> str:
    """Serialize a timezone-aware datetime to UTC ISO-8601 with microsecond precision."""
    if not isinstance(value, datetime):
        raise SerializationError(
            f"Expected datetime instance, got {type(value).__name__}."
        )
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise SerializationError("Naive datetime cannot be serialized without timezone.")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def serialize_optional_datetime(value: datetime | None) -> str | None:
    """Serialize an optional timezone-aware datetime to UTC ISO-8601 or None."""
    return None if value is None else serialize_datetime(value)


def deserialize_datetime(raw: object) -> datetime:
    """Deserialize a timezone-aware ISO-8601 datetime string into UTC."""
    text = _require_str(raw, label="datetime")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SerializationError(f"Malformed ISO-8601 datetime {text!r}: {exc}") from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise SerializationError(
            f"Naive datetime string {text!r} is missing timezone information."
        )
    return parsed.astimezone(timezone.utc)


def deserialize_optional_datetime(raw: object) -> datetime | None:
    """Deserialize an optional timezone-aware ISO-8601 datetime string or None."""
    return None if raw is None else deserialize_datetime(raw)


def serialize_enum(value: StrEnum, expected_type: type[_EnumT]) -> str:
    """Serialize a StrEnum instance using its string value."""
    if not isinstance(value, expected_type):
        raise SerializationError(
            f"Expected {expected_type.__name__}, got {type(value).__name__}."
        )
    return value.value


def deserialize_enum(raw: object, enum_type: type[_EnumT]) -> _EnumT:
    """Deserialize an exact enum string value into its StrEnum member."""
    text = _require_str(raw, label=enum_type.__name__)
    try:
        return enum_type(text)
    except ValueError as exc:
        raise SerializationError(
            f"Invalid {enum_type.__name__} value {text!r}."
        ) from exc


def serialize_is_ongoing_db(value: bool | None) -> int | None:
    """Encode ternary bool (None / False / True) for SQLite INTEGER storage."""
    if value is None:
        return None
    if type(value) is not bool:
        raise SerializationError(
            f"is_ongoing must be bool or None, got {type(value).__name__}."
        )
    return 1 if value else 0


def deserialize_is_ongoing_db(raw: object) -> bool | None:
    """Decode SQLite INTEGER ternary column (NULL / 0 / 1) back to bool | None."""
    if raw is None:
        return None
    if type(raw) is bool:
        return raw
    if type(raw) is int and raw in (0, 1):
        return bool(raw)
    raise SerializationError(
        f"SQLite is_ongoing value must be None, 0, or 1; got {raw!r}."
    )


# --- Domain Model Dict & JSON Serializers ---


def serialize_temporal_bound(bound: TemporalBound) -> dict[str, Any]:
    """Serialize a TemporalBound (or FrozenTemporalBound) to a JSON-safe dict."""
    model = _require_model_instance(bound, TemporalBound)
    return {
        "raw_expression": model.raw_expression,
        "precision": serialize_enum(model.precision, TemporalPrecision),
        "asserted_date": serialize_optional_datetime(model.asserted_date),
        "earliest": serialize_optional_datetime(model.earliest),
        "latest": serialize_optional_datetime(model.latest),
        "covers_full_unit": _require_strict_bool(
            model.covers_full_unit, label="covers_full_unit"
        ),
    }


def deserialize_temporal_bound(
    raw: object,
    *,
    frozen: bool = False,
) -> TemporalBound:
    """Reconstruct and validate a TemporalBound (or FrozenTemporalBound) from a dict."""
    data = _require_mapping(raw, label="TemporalBound")
    _require_exact_keys(data, expected=_TEMPORAL_BOUND_KEYS, label="TemporalBound")

    payload = {
        "raw_expression": _require_optional_str(
            data["raw_expression"], label="raw_expression"
        ),
        "precision": deserialize_enum(data["precision"], TemporalPrecision),
        "asserted_date": deserialize_optional_datetime(data["asserted_date"]),
        "earliest": deserialize_optional_datetime(data["earliest"]),
        "latest": deserialize_optional_datetime(data["latest"]),
        "covers_full_unit": _require_strict_bool(
            data["covers_full_unit"], label="covers_full_unit"
        ),
    }
    target_cls = FrozenTemporalBound if frozen else TemporalBound
    try:
        return target_cls.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid TemporalBound payload: {exc}") from exc


def serialize_temporal_bound_json(bound: TemporalBound | None) -> str | None:
    """Serialize an optional TemporalBound to JSON string or None."""
    if bound is None:
        return None
    return _dump_json(serialize_temporal_bound(bound), label="TemporalBound")


def deserialize_temporal_bound_json(
    raw_json: object,
    *,
    frozen: bool = False,
) -> TemporalBound | None:
    """Deserialize an optional TemporalBound JSON string or None."""
    if raw_json is None:
        return None
    data = _parse_json_object(raw_json, label="TemporalBound")
    return deserialize_temporal_bound(data, frozen=frozen)


def serialize_temporal_envelope(envelope: TemporalEnvelope) -> dict[str, Any]:
    """Serialize a TemporalEnvelope to a JSON-compatible dictionary."""
    model = _require_model_instance(envelope, TemporalEnvelope)
    return {
        "start_earliest": serialize_optional_datetime(model.start_earliest),
        "start_latest": serialize_optional_datetime(model.start_latest),
        "end_earliest": serialize_optional_datetime(model.end_earliest),
        "end_latest": serialize_optional_datetime(model.end_latest),
        "start_precision": serialize_enum(model.start_precision, TemporalPrecision),
        "end_precision": serialize_enum(model.end_precision, TemporalPrecision),
        "start_raw": model.start_raw,
        "end_raw": model.end_raw,
        "start_covers_full_unit": _require_strict_bool(
            model.start_covers_full_unit, label="start_covers_full_unit"
        ),
        "end_covers_full_unit": _require_strict_bool(
            model.end_covers_full_unit, label="end_covers_full_unit"
        ),
        "is_open_ended": _require_strict_bool(
            model.is_open_ended, label="is_open_ended"
        ),
    }


def deserialize_temporal_envelope(raw: object) -> TemporalEnvelope:
    """Reconstruct and validate a TemporalEnvelope from a dictionary."""
    data = _require_mapping(raw, label="TemporalEnvelope")
    _require_exact_keys(
        data, expected=_TEMPORAL_ENVELOPE_KEYS, label="TemporalEnvelope"
    )

    payload = {
        "start_earliest": deserialize_optional_datetime(data["start_earliest"]),
        "start_latest": deserialize_optional_datetime(data["start_latest"]),
        "end_earliest": deserialize_optional_datetime(data["end_earliest"]),
        "end_latest": deserialize_optional_datetime(data["end_latest"]),
        "start_precision": deserialize_enum(data["start_precision"], TemporalPrecision),
        "end_precision": deserialize_enum(data["end_precision"], TemporalPrecision),
        "start_raw": _require_optional_str(data["start_raw"], label="start_raw"),
        "end_raw": _require_optional_str(data["end_raw"], label="end_raw"),
        "start_covers_full_unit": _require_strict_bool(
            data["start_covers_full_unit"], label="start_covers_full_unit"
        ),
        "end_covers_full_unit": _require_strict_bool(
            data["end_covers_full_unit"], label="end_covers_full_unit"
        ),
        "is_open_ended": _require_strict_bool(
            data["is_open_ended"], label="is_open_ended"
        ),
    }
    try:
        return TemporalEnvelope.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid TemporalEnvelope payload: {exc}") from exc


def serialize_temporal_comparison(comparison: TemporalComparison) -> dict[str, Any]:
    """Serialize a TemporalComparison and its envelopes to a JSON-safe dictionary."""
    model = _require_model_instance(comparison, TemporalComparison)
    return {
        "relation": serialize_enum(model.relation, TemporalRelation),
        "certainty": serialize_enum(model.certainty, OverlapCertainty),
        "reason": _require_str(model.reason, label="reason"),
        "left_envelope": serialize_temporal_envelope(model.left_envelope),
        "right_envelope": serialize_temporal_envelope(model.right_envelope),
    }


def deserialize_temporal_comparison(raw: object) -> TemporalComparison:
    """Reconstruct and validate a TemporalComparison from a dictionary."""
    data = _require_mapping(raw, label="TemporalComparison")
    _require_exact_keys(
        data, expected=_TEMPORAL_COMPARISON_KEYS, label="TemporalComparison"
    )

    payload = {
        "relation": deserialize_enum(data["relation"], TemporalRelation),
        "certainty": deserialize_enum(data["certainty"], OverlapCertainty),
        "reason": _require_str(data["reason"], label="reason"),
        "left_envelope": deserialize_temporal_envelope(data["left_envelope"]),
        "right_envelope": deserialize_temporal_envelope(data["right_envelope"]),
    }
    try:
        return TemporalComparison.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid TemporalComparison payload: {exc}") from exc


def serialize_extracted_fact(fact: ExtractedFact) -> dict[str, Any]:
    """Serialize an ExtractedFact to a JSON-compatible dictionary."""
    model = _require_model_instance(fact, ExtractedFact)
    return {
        "id": serialize_uuid(model.id),
        "subject": model.subject,
        "predicate": model.predicate,
        "value": model.value,
        "valid_from": serialize_optional_datetime(model.valid_from),
        "valid_until": serialize_optional_datetime(model.valid_until),
        "temporal_start": (
            None
            if model.temporal_start is None
            else serialize_temporal_bound(model.temporal_start)
        ),
        "temporal_end": (
            None
            if model.temporal_end is None
            else serialize_temporal_bound(model.temporal_end)
        ),
        "confidence": _require_strict_float(model.confidence, label="confidence"),
        "status": serialize_enum(model.status, FactStatus),
        "intent": serialize_enum(model.intent, ClaimIntent),
        "is_ongoing": _require_strict_optional_bool(
            model.is_ongoing, label="is_ongoing"
        ),
        "evidence": model.evidence,
    }


def deserialize_extracted_fact(raw: object) -> ExtractedFact:
    """Reconstruct and validate an ExtractedFact from a JSON-compatible dictionary."""
    data = _require_mapping(raw, label="ExtractedFact")
    _require_exact_keys(data, expected=_EXTRACTED_FACT_KEYS, label="ExtractedFact")

    payload = {
        "id": deserialize_uuid(data["id"]),
        "subject": _require_str(data["subject"], label="subject"),
        "predicate": _require_str(data["predicate"], label="predicate"),
        "value": _require_str(data["value"], label="value"),
        "valid_from": deserialize_optional_datetime(data["valid_from"]),
        "valid_until": deserialize_optional_datetime(data["valid_until"]),
        "temporal_start": (
            None
            if data["temporal_start"] is None
            else deserialize_temporal_bound(data["temporal_start"], frozen=False)
        ),
        "temporal_end": (
            None
            if data["temporal_end"] is None
            else deserialize_temporal_bound(data["temporal_end"], frozen=False)
        ),
        "confidence": _require_strict_float(data["confidence"], label="confidence"),
        "status": deserialize_enum(data["status"], FactStatus),
        "intent": deserialize_enum(data["intent"], ClaimIntent),
        "is_ongoing": _require_strict_optional_bool(
            data["is_ongoing"], label="is_ongoing"
        ),
        "evidence": _require_optional_str(data["evidence"], label="evidence"),
    }
    try:
        return ExtractedFact.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid ExtractedFact payload: {exc}") from exc


def serialize_memory_record(memory: MemoryRecord) -> dict[str, Any]:
    """Serialize a MemoryRecord and ordered ExtractedFacts to a JSON-safe dict."""
    model = _require_model_instance(memory, MemoryRecord)
    if model.metadata is not None:
        _dump_json(model.metadata, label="MemoryRecord.metadata")
    return {
        "id": serialize_uuid(model.id),
        "original_text": model.original_text,
        "created_at": serialize_datetime(model.created_at),
        "source": serialize_enum(model.source, MemorySource),
        "extracted_facts": [
            serialize_extracted_fact(fact) for fact in model.extracted_facts
        ],
        "extraction_status": serialize_enum(
            model.extraction_status, ExtractionStatus
        ),
        "metadata": None if model.metadata is None else dict(model.metadata),
    }


def deserialize_memory_record(raw: object) -> MemoryRecord:
    """Reconstruct and validate a MemoryRecord from a JSON-compatible dictionary."""
    data = _require_mapping(raw, label="MemoryRecord")
    _require_exact_keys(data, expected=_MEMORY_RECORD_KEYS, label="MemoryRecord")

    raw_facts = data["extracted_facts"]
    if not isinstance(raw_facts, (list, tuple)):
        raise SerializationError(
            f"MemoryRecord.extracted_facts must be a list or tuple, got {type(raw_facts).__name__}."
        )
    raw_metadata = data["metadata"]
    if raw_metadata is not None and not isinstance(raw_metadata, dict):
        raise SerializationError(
            f"MemoryRecord.metadata must be a dict or None, got {type(raw_metadata).__name__}."
        )
    if raw_metadata is not None:
        _dump_json(raw_metadata, label="MemoryRecord.metadata")

    payload = {
        "id": deserialize_uuid(data["id"]),
        "original_text": _require_str(data["original_text"], label="original_text"),
        "created_at": deserialize_datetime(data["created_at"]),
        "source": deserialize_enum(data["source"], MemorySource),
        "extracted_facts": [deserialize_extracted_fact(item) for item in raw_facts],
        "extraction_status": deserialize_enum(
            data["extraction_status"], ExtractionStatus
        ),
        "metadata": None if raw_metadata is None else dict(raw_metadata),
    }
    try:
        return MemoryRecord.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid MemoryRecord payload: {exc}") from exc


def serialize_fact_reference(reference: FactReference) -> dict[str, Any]:
    """Serialize a FactReference snapshot to a JSON-compatible dictionary."""
    model = _require_model_instance(reference, FactReference)
    return {
        "memory_id": serialize_uuid(model.memory_id),
        "fact_id": serialize_uuid(model.fact_id),
        "subject": model.subject,
        "predicate": model.predicate,
        "value": model.value,
        "evidence": model.evidence,
        "memory_created_at": serialize_datetime(model.memory_created_at),
        "confidence": _require_strict_float(model.confidence, label="confidence"),
        "fact_status": serialize_enum(model.fact_status, FactStatus),
        "fact_intent": serialize_enum(model.fact_intent, ClaimIntent),
        "valid_from": serialize_optional_datetime(model.valid_from),
        "valid_until": serialize_optional_datetime(model.valid_until),
        "temporal_start": (
            None
            if model.temporal_start is None
            else serialize_temporal_bound(model.temporal_start)
        ),
        "temporal_end": (
            None
            if model.temporal_end is None
            else serialize_temporal_bound(model.temporal_end)
        ),
        "is_ongoing": _require_strict_optional_bool(
            model.is_ongoing, label="is_ongoing"
        ),
    }


def deserialize_fact_reference(raw: object) -> FactReference:
    """Reconstruct and validate an immutable FactReference from a dictionary."""
    data = _require_mapping(raw, label="FactReference")
    _require_exact_keys(data, expected=_FACT_REFERENCE_KEYS, label="FactReference")

    payload = {
        "memory_id": deserialize_uuid(data["memory_id"]),
        "fact_id": deserialize_uuid(data["fact_id"]),
        "subject": _require_str(data["subject"], label="subject"),
        "predicate": _require_str(data["predicate"], label="predicate"),
        "value": _require_str(data["value"], label="value"),
        "evidence": _require_str(data["evidence"], label="evidence"),
        "memory_created_at": deserialize_datetime(data["memory_created_at"]),
        "confidence": _require_strict_float(data["confidence"], label="confidence"),
        "fact_status": deserialize_enum(data["fact_status"], FactStatus),
        "fact_intent": deserialize_enum(data["fact_intent"], ClaimIntent),
        "valid_from": deserialize_optional_datetime(data["valid_from"]),
        "valid_until": deserialize_optional_datetime(data["valid_until"]),
        "temporal_start": (
            None
            if data["temporal_start"] is None
            else deserialize_temporal_bound(data["temporal_start"], frozen=True)
        ),
        "temporal_end": (
            None
            if data["temporal_end"] is None
            else deserialize_temporal_bound(data["temporal_end"], frozen=True)
        ),
        "is_ongoing": _require_strict_optional_bool(
            data["is_ongoing"], label="is_ongoing"
        ),
    }
    try:
        return FactReference.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid FactReference payload: {exc}") from exc


def serialize_resolution_decision(decision: ResolutionDecision) -> dict[str, Any]:
    """Serialize a ResolutionDecision to a JSON-compatible dictionary."""
    model = _require_model_instance(decision, ResolutionDecision)
    return {
        "action": serialize_enum(model.action, ResolutionAction),
        "decided_by": serialize_enum(model.decided_by, ResolutionActor),
        "winning_fact_id": (
            None
            if model.winning_fact_id is None
            else serialize_uuid(model.winning_fact_id)
        ),
        "affected_fact_ids": [
            serialize_uuid(fid) for fid in model.affected_fact_ids
        ],
        "rationale": model.rationale,
        "decided_at": serialize_datetime(model.decided_at),
    }


def deserialize_resolution_decision(raw: object) -> ResolutionDecision:
    """Reconstruct and validate a ResolutionDecision from a dictionary."""
    data = _require_mapping(raw, label="ResolutionDecision")
    _require_exact_keys(
        data, expected=_RESOLUTION_DECISION_KEYS, label="ResolutionDecision"
    )

    raw_affected = data["affected_fact_ids"]
    if not isinstance(raw_affected, (list, tuple)):
        raise SerializationError(
            "ResolutionDecision.affected_fact_ids must be a list or tuple."
        )

    payload = {
        "action": deserialize_enum(data["action"], ResolutionAction),
        "decided_by": deserialize_enum(data["decided_by"], ResolutionActor),
        "winning_fact_id": (
            None
            if data["winning_fact_id"] is None
            else deserialize_uuid(data["winning_fact_id"])
        ),
        "affected_fact_ids": tuple(deserialize_uuid(item) for item in raw_affected),
        "rationale": _require_str(data["rationale"], label="rationale"),
        "decided_at": deserialize_datetime(data["decided_at"]),
    }
    try:
        return ResolutionDecision.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid ResolutionDecision payload: {exc}") from exc


def serialize_conflict_record(conflict: ConflictRecord) -> dict[str, Any]:
    """Serialize a ConflictRecord (with snapshots, comparison, and decision) to a dict."""
    model = _require_model_instance(conflict, ConflictRecord)
    return {
        "id": serialize_uuid(model.id),
        "conflict_type": serialize_enum(model.conflict_type, ConflictType),
        "status": serialize_enum(model.status, ConflictStatus),
        "subject": model.subject,
        "predicate": model.predicate,
        "existing_fact": serialize_fact_reference(model.existing_fact),
        "incoming_fact": serialize_fact_reference(model.incoming_fact),
        "temporal_comparison": serialize_temporal_comparison(model.temporal_comparison),
        "decision": (
            None
            if model.decision is None
            else serialize_resolution_decision(model.decision)
        ),
        "detected_at": serialize_datetime(model.detected_at),
    }


def deserialize_conflict_record(raw: object) -> ConflictRecord:
    """Reconstruct and validate a ConflictRecord from a dictionary."""
    data = _require_mapping(raw, label="ConflictRecord")
    _require_exact_keys(data, expected=_CONFLICT_RECORD_KEYS, label="ConflictRecord")

    payload = {
        "id": deserialize_uuid(data["id"]),
        "conflict_type": deserialize_enum(data["conflict_type"], ConflictType),
        "status": deserialize_enum(data["status"], ConflictStatus),
        "subject": _require_str(data["subject"], label="subject"),
        "predicate": _require_str(data["predicate"], label="predicate"),
        "existing_fact": deserialize_fact_reference(data["existing_fact"]),
        "incoming_fact": deserialize_fact_reference(data["incoming_fact"]),
        "temporal_comparison": deserialize_temporal_comparison(
            data["temporal_comparison"]
        ),
        "decision": (
            None
            if data["decision"] is None
            else deserialize_resolution_decision(data["decision"])
        ),
        "detected_at": deserialize_datetime(data["detected_at"]),
    }
    try:
        return ConflictRecord.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid ConflictRecord payload: {exc}") from exc


# --- SQLite Relational Row Mappers Compatible with 001_initial_schema.sql ---


def memory_record_to_row(
    memory: MemoryRecord,
    *,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Map a MemoryRecord into column values for the ``memories`` SQLite table."""
    model = _require_model_instance(memory, MemoryRecord)
    metadata_json = (
        None
        if model.metadata is None
        else _dump_json(model.metadata, label="memories.metadata_json")
    )
    return {
        "id": serialize_uuid(model.id),
        "original_text": model.original_text,
        "created_at": serialize_datetime(model.created_at),
        "source": serialize_enum(model.source, MemorySource),
        "extraction_status": serialize_enum(
            model.extraction_status, ExtractionStatus
        ),
        "metadata_json": metadata_json,
        "idempotency_key": idempotency_key,
    }


def extracted_fact_to_row(
    fact: ExtractedFact,
    *,
    memory_id: UUID,
    fact_index: int,
    version: int = 1,
    updated_at: datetime | None = None,
) -> dict[str, Any]:
    """Map an ExtractedFact into column values for the ``facts`` SQLite table."""
    model = _require_model_instance(fact, ExtractedFact)
    if type(fact_index) is not int or fact_index < 0:
        raise SerializationError(f"fact_index must be a non-negative int, got {fact_index!r}.")
    if type(version) is not int or version < 1:
        raise SerializationError(f"version must be a positive int, got {version!r}.")

    try:
        subject_norm = normalize_subject_key(model.subject)
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"Invalid fact subject for indexing: {exc}") from exc

    predicate_norm = _normalize_predicate_for_index(model.predicate)
    effective_updated_at = (
        datetime.now(timezone.utc) if updated_at is None else updated_at
    )

    return {
        "id": serialize_uuid(model.id),
        "memory_id": serialize_uuid(memory_id),
        "fact_index": fact_index,
        "subject": model.subject,
        "subject_norm": subject_norm,
        "predicate": model.predicate,
        "predicate_norm": predicate_norm,
        "value": model.value,
        "valid_from": serialize_optional_datetime(model.valid_from),
        "valid_until": serialize_optional_datetime(model.valid_until),
        "temporal_start_json": serialize_temporal_bound_json(model.temporal_start),
        "temporal_end_json": serialize_temporal_bound_json(model.temporal_end),
        "confidence": _require_strict_float(model.confidence, label="confidence"),
        "status": serialize_enum(model.status, FactStatus),
        "intent": serialize_enum(model.intent, ClaimIntent),
        "is_ongoing": serialize_is_ongoing_db(model.is_ongoing),
        "evidence": model.evidence,
        "version": version,
        "updated_at": serialize_datetime(effective_updated_at),
    }


def row_to_extracted_fact(row: Mapping[str, Any]) -> ExtractedFact:
    """Reconstruct and validate an ExtractedFact from a ``facts`` SQLite row."""
    data = _require_mapping(row, label="facts row")
    required = {
        "id",
        "subject",
        "predicate",
        "value",
        "valid_from",
        "valid_until",
        "temporal_start_json",
        "temporal_end_json",
        "confidence",
        "status",
        "intent",
        "is_ongoing",
        "evidence",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise SerializationError(f"facts row missing columns: {missing}")

    payload = {
        "id": deserialize_uuid(data["id"]),
        "subject": _require_str(data["subject"], label="facts.subject"),
        "predicate": _require_str(data["predicate"], label="facts.predicate"),
        "value": _require_str(data["value"], label="facts.value"),
        "valid_from": deserialize_optional_datetime(data["valid_from"]),
        "valid_until": deserialize_optional_datetime(data["valid_until"]),
        "temporal_start": deserialize_temporal_bound_json(
            data["temporal_start_json"], frozen=False
        ),
        "temporal_end": deserialize_temporal_bound_json(
            data["temporal_end_json"], frozen=False
        ),
        "confidence": _require_strict_float(
            data["confidence"], label="facts.confidence"
        ),
        "status": deserialize_enum(data["status"], FactStatus),
        "intent": deserialize_enum(data["intent"], ClaimIntent),
        "is_ongoing": deserialize_is_ongoing_db(data["is_ongoing"]),
        "evidence": _require_optional_str(data["evidence"], label="facts.evidence"),
    }
    try:
        return ExtractedFact.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid facts row data: {exc}") from exc


def row_to_memory_record(
    row: Mapping[str, Any],
    fact_rows: Iterable[Mapping[str, Any]] = (),
) -> MemoryRecord:
    """Reconstruct and validate a MemoryRecord and its ordered ExtractedFacts from SQLite rows."""
    data = _require_mapping(row, label="memories row")
    required = {"id", "original_text", "created_at", "source", "extraction_status", "metadata_json"}
    missing = sorted(required - set(data.keys()))
    if missing:
        raise SerializationError(f"memories row missing columns: {missing}")

    memory_id = deserialize_uuid(data["id"])
    raw_meta = data["metadata_json"]
    metadata = (
        None
        if raw_meta is None
        else _parse_json_object(raw_meta, label="memories.metadata_json")
    )

    indexed_facts: list[tuple[int, ExtractedFact]] = []
    seen_indices: set[int] = set()
    for fact_row in fact_rows:
        fact_map = _require_mapping(fact_row, label="facts row")
        if "memory_id" in fact_map and deserialize_uuid(fact_map["memory_id"]) != memory_id:
            raise SerializationError(
                f"Fact row memory_id {fact_map['memory_id']!r} does not match memory {memory_id}."
            )
        raw_index = fact_map.get("fact_index")
        if type(raw_index) is not int or raw_index < 0:
            raise SerializationError(
                f"facts.fact_index must be a non-negative int, got {raw_index!r}."
            )
        if raw_index in seen_indices:
            raise SerializationError(
                f"Duplicate facts.fact_index {raw_index} for memory {memory_id}."
            )
        seen_indices.add(raw_index)
        indexed_facts.append((raw_index, row_to_extracted_fact(fact_map)))

    indexed_facts.sort(key=lambda item: item[0])
    payload = {
        "id": memory_id,
        "original_text": _require_str(
            data["original_text"], label="memories.original_text"
        ),
        "created_at": deserialize_datetime(data["created_at"]),
        "source": deserialize_enum(data["source"], MemorySource),
        "extracted_facts": [fact for _, fact in indexed_facts],
        "extraction_status": deserialize_enum(
            data["extraction_status"], ExtractionStatus
        ),
        "metadata": metadata,
    }
    try:
        return MemoryRecord.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid memories row data: {exc}") from exc


def resolution_decision_to_row(
    decision: ResolutionDecision,
    *,
    conflict_id: UUID,
    target_status: ConflictStatus,
) -> dict[str, Any]:
    """Map a ResolutionDecision into column values for ``resolution_decisions``."""
    model = _require_model_instance(decision, ResolutionDecision)
    if not isinstance(target_status, ConflictStatus) or target_status is ConflictStatus.OPEN:
        raise SerializationError(
            "resolution_decisions row requires a non-OPEN terminal ConflictStatus."
        )
    return {
        "conflict_id": serialize_uuid(conflict_id),
        "target_status": serialize_enum(target_status, ConflictStatus),
        "action": serialize_enum(model.action, ResolutionAction),
        "decided_by": serialize_enum(model.decided_by, ResolutionActor),
        "winning_fact_id": (
            None
            if model.winning_fact_id is None
            else serialize_uuid(model.winning_fact_id)
        ),
        "affected_fact_ids_json": _dump_json(
            [serialize_uuid(fid) for fid in model.affected_fact_ids],
            label="resolution_decisions.affected_fact_ids_json",
        ),
        "rationale": model.rationale,
        "decided_at": serialize_datetime(model.decided_at),
    }


def row_to_resolution_decision(row: Mapping[str, Any]) -> ResolutionDecision:
    """Reconstruct and validate a ResolutionDecision from a ``resolution_decisions`` row."""
    data = _require_mapping(row, label="resolution_decisions row")
    required = {
        "action",
        "decided_by",
        "winning_fact_id",
        "affected_fact_ids_json",
        "rationale",
        "decided_at",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise SerializationError(f"resolution_decisions row missing columns: {missing}")

    raw_affected_text = _require_str(
        data["affected_fact_ids_json"], label="resolution_decisions.affected_fact_ids_json"
    )
    try:
        raw_affected = json.loads(raw_affected_text)
    except json.JSONDecodeError as exc:
        raise SerializationError(
            f"Malformed resolution_decisions.affected_fact_ids_json: {exc}"
        ) from exc
    if not isinstance(raw_affected, list):
        raise SerializationError("affected_fact_ids_json must decode to a JSON array.")

    payload = {
        "action": deserialize_enum(data["action"], ResolutionAction),
        "decided_by": deserialize_enum(data["decided_by"], ResolutionActor),
        "winning_fact_id": (
            None
            if data["winning_fact_id"] is None
            else deserialize_uuid(data["winning_fact_id"])
        ),
        "affected_fact_ids": tuple(deserialize_uuid(fid) for fid in raw_affected),
        "rationale": _require_str(data["rationale"], label="resolution_decisions.rationale"),
        "decided_at": deserialize_datetime(data["decided_at"]),
    }
    try:
        return ResolutionDecision.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid resolution_decisions row data: {exc}") from exc


def conflict_record_to_row(conflict: ConflictRecord) -> dict[str, Any]:
    """Map a ConflictRecord into column values for the ``conflicts`` SQLite table."""
    model = _require_model_instance(conflict, ConflictRecord)
    return {
        "id": serialize_uuid(model.id),
        "conflict_type": serialize_enum(model.conflict_type, ConflictType),
        "status": serialize_enum(model.status, ConflictStatus),
        "subject": model.subject,
        "predicate": model.predicate,
        "existing_memory_id": serialize_uuid(model.existing_fact.memory_id),
        "existing_fact_id": serialize_uuid(model.existing_fact.fact_id),
        "incoming_memory_id": serialize_uuid(model.incoming_fact.memory_id),
        "incoming_fact_id": serialize_uuid(model.incoming_fact.fact_id),
        "existing_fact_snapshot_json": _dump_json(
            serialize_fact_reference(model.existing_fact),
            label="conflicts.existing_fact_snapshot_json",
        ),
        "incoming_fact_snapshot_json": _dump_json(
            serialize_fact_reference(model.incoming_fact),
            label="conflicts.incoming_fact_snapshot_json",
        ),
        "temporal_comparison_json": _dump_json(
            serialize_temporal_comparison(model.temporal_comparison),
            label="conflicts.temporal_comparison_json",
        ),
        "detected_at": serialize_datetime(model.detected_at),
    }


def row_to_conflict_record(
    row: Mapping[str, Any],
    *,
    decision_row: Mapping[str, Any] | None = None,
) -> ConflictRecord:
    """Reconstruct and validate a ConflictRecord from ``conflicts`` and optional decision rows."""
    data = _require_mapping(row, label="conflicts row")
    required = {
        "id",
        "conflict_type",
        "status",
        "subject",
        "predicate",
        "existing_fact_snapshot_json",
        "incoming_fact_snapshot_json",
        "temporal_comparison_json",
        "detected_at",
    }
    missing = sorted(required - set(data.keys()))
    if missing:
        raise SerializationError(f"conflicts row missing columns: {missing}")

    conflict_id = deserialize_uuid(data["id"])
    status = deserialize_enum(data["status"], ConflictStatus)

    existing_ref = deserialize_fact_reference(
        _parse_json_object(
            data["existing_fact_snapshot_json"],
            label="conflicts.existing_fact_snapshot_json",
        )
    )
    incoming_ref = deserialize_fact_reference(
        _parse_json_object(
            data["incoming_fact_snapshot_json"],
            label="conflicts.incoming_fact_snapshot_json",
        )
    )

    # Verify indexed join columns agree with snapshot JSON if present in row.
    for col, snap_val in (
        ("existing_memory_id", existing_ref.memory_id),
        ("existing_fact_id", existing_ref.fact_id),
        ("incoming_memory_id", incoming_ref.memory_id),
        ("incoming_fact_id", incoming_ref.fact_id),
    ):
        if col in data and deserialize_uuid(data[col]) != snap_val:
            raise SerializationError(
                f"conflicts.{col} diverges from embedded FactReference snapshot."
            )

    decision: ResolutionDecision | None = None
    if decision_row is not None:
        dec_map = _require_mapping(decision_row, label="resolution_decisions row")
        if "conflict_id" in dec_map and deserialize_uuid(dec_map["conflict_id"]) != conflict_id:
            raise SerializationError(
                "resolution_decisions.conflict_id does not match conflicts.id."
            )
        if "target_status" in dec_map:
            dec_target = deserialize_enum(dec_map["target_status"], ConflictStatus)
            if dec_target is not status:
                raise SerializationError(
                    f"resolution_decisions.target_status ({dec_target.value!r}) "
                    f"disagrees with conflicts.status ({status.value!r})."
                )
        decision = row_to_resolution_decision(dec_map)

    comparison = deserialize_temporal_comparison(
        _parse_json_object(
            data["temporal_comparison_json"],
            label="conflicts.temporal_comparison_json",
        )
    )
    payload = {
        "id": conflict_id,
        "conflict_type": deserialize_enum(data["conflict_type"], ConflictType),
        "status": status,
        "subject": _require_str(data["subject"], label="conflicts.subject"),
        "predicate": _require_str(data["predicate"], label="conflicts.predicate"),
        "existing_fact": existing_ref,
        "incoming_fact": incoming_ref,
        "temporal_comparison": comparison,
        "decision": decision,
        "detected_at": deserialize_datetime(data["detected_at"]),
    }
    try:
        return ConflictRecord.model_validate(payload)
    except ValidationError as exc:
        raise SerializationError(f"Invalid conflicts row data: {exc}") from exc
