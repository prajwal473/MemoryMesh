"""Unit tests for the MemoryMesh FactExtractionService (offline, mocked Gemini API)."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from google.genai import errors, types

import app.memory.extraction as extraction_module
from app.memory.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    FactExtractionAuthError,
    FactExtractionConfigError,
    FactExtractionError,
    FactExtractionNetworkError,
    FactExtractionPayload,
    FactExtractionRateLimitError,
    FactExtractionResponseError,
    FactExtractionServerError,
    FactExtractionService,
)
from app.memory.ingestion import MemoryIngestionService
from app.models.memory import (
    ClaimIntent,
    ExtractedFact,
    ExtractionStatus,
    FactStatus,
    MemoryRecord,
    TemporalPrecision,
)


def _make_mock_client(
    *,
    response_text: str | None = None,
    parsed: object | None = None,
    side_effect: Exception | None = None,
    candidates: list[object] | None = None,
    prompt_feedback: object | None = None,
) -> MagicMock:
    """Build a mock google-genai client returning controlled generate_content output."""
    client = MagicMock()
    if side_effect is not None:
        client.models.generate_content.side_effect = side_effect
    else:
        response = SimpleNamespace(
            text=response_text,
            parsed=parsed,
            candidates=candidates,
            prompt_feedback=prompt_feedback,
        )
        client.models.generate_content.return_value = response
    return client


@pytest.fixture
def ingestion() -> MemoryIngestionService:
    """Provide a MemoryIngestionService to construct realistic input records."""
    return MemoryIngestionService()


def test_single_fact_extraction_and_config_usage(
    monkeypatch: pytest.MonkeyPatch,
    ingestion: MemoryIngestionService,
) -> None:
    """Extracts a single validated fact, updates record status, and uses env model."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "valid_from": None,
                "valid_until": None,
                "confidence": 0.98,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(client=mock_client)
    record = ingestion.ingest_memory("I currently live in Bangalore.")

    facts = service.extract_facts(record)

    assert len(facts) == 1
    fact = facts[0]
    assert isinstance(fact, ExtractedFact)
    assert isinstance(fact.id, UUID)
    assert fact.subject == "user"
    assert fact.predicate == "location"
    assert fact.value == "Bangalore"
    assert fact.valid_from is None
    assert fact.valid_until is None
    assert fact.temporal_start is not None
    assert fact.temporal_start.precision is TemporalPrecision.UNKNOWN
    assert fact.temporal_end is not None
    assert fact.temporal_end.precision is TemporalPrecision.UNKNOWN
    assert fact.confidence == 0.98
    assert fact.status is FactStatus.ACTIVE
    assert fact.evidence == "I currently live in Bangalore."

    assert record.extraction_status is ExtractionStatus.COMPLETED
    assert record.extracted_facts == facts

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-test-model"
    assert call_kwargs["contents"] == "I currently live in Bangalore."
    config = call_kwargs["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.system_instruction == EXTRACTION_SYSTEM_PROMPT
    assert config.response_mime_type == "application/json"
    assert config.response_schema is FactExtractionPayload
    assert config.temperature == 0.0


def test_multiple_fact_extraction(ingestion: MemoryIngestionService) -> None:
    """Extracts multiple distinct facts from a single multi-fact statement."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "name",
                "value": "Alex",
                "confidence": 0.99,
                "classification": "active",
            },
            {
                "subject": "user",
                "predicate": "location",
                "value": "Denver",
                "confidence": 0.95,
                "classification": "active",
            },
            {
                "subject": "user",
                "predicate": "allergic_to",
                "value": "peanuts",
                "confidence": 0.97,
                "classification": "active",
            },
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(
        "My name is Alex, I live in Denver, and I am allergic to peanuts."
    )

    facts = service.extract_facts(record)

    assert len(facts) == 3
    assert [(f.predicate, f.value, f.status) for f in facts] == [
        ("name", "Alex", FactStatus.ACTIVE),
        ("location", "Denver", FactStatus.ACTIVE),
        ("allergic_to", "peanuts", FactStatus.ACTIVE),
    ]
    assert len({f.id for f in facts}) == 3
    assert all(f.evidence == record.original_text for f in facts)
    assert record.extraction_status is ExtractionStatus.COMPLETED


def test_historical_transition_marks_superseded_and_preserves_month_precision(
    ingestion: MemoryIngestionService,
) -> None:
    """Move from Bangalore to Mumbai in March 2026 sets SUPERSEDED and MONTH bounds."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "valid_from": None,
                "valid_until": "2026-03",
                "confidence": 0.95,
                "classification": "superseded",
            },
            {
                "subject": "user",
                "predicate": "location",
                "value": "Mumbai",
                "valid_from": "2026-03",
                "valid_until": None,
                "confidence": 0.96,
                "classification": "active",
            },
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I moved from Bangalore to Mumbai in March 2026.")

    facts = service.extract_facts(record)

    assert len(facts) == 2
    previous_fact, current_fact = facts

    assert previous_fact.value == "Bangalore"
    assert previous_fact.status is FactStatus.SUPERSEDED
    assert previous_fact.valid_until is None
    assert previous_fact.temporal_end is not None
    assert previous_fact.temporal_end.precision is TemporalPrecision.MONTH
    assert previous_fact.temporal_end.raw_expression == "2026-03"
    assert previous_fact.temporal_end.asserted_date is None
    assert previous_fact.temporal_end.earliest == datetime(
        2026, 3, 1, 0, 0, tzinfo=timezone.utc
    )
    assert previous_fact.temporal_end.latest == datetime(
        2026, 3, 31, 23, 59, 59, 999999, tzinfo=timezone.utc
    )

    assert current_fact.value == "Mumbai"
    assert current_fact.status is FactStatus.ACTIVE
    assert current_fact.valid_from is None
    assert current_fact.temporal_start is not None
    assert current_fact.temporal_start.precision is TemporalPrecision.MONTH
    assert current_fact.temporal_start.asserted_date is None


def test_month_level_temporal_precision(ingestion: MemoryIngestionService) -> None:
    """Month-level dates preserve interval envelope without inventing an exact day."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "employer",
                "value": "OpenAI",
                "valid_from": "2026-03",
                "valid_until": None,
                "confidence": 0.94,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I joined OpenAI in March 2026.")

    facts = service.extract_facts(record)

    assert facts[0].valid_from is None
    assert facts[0].temporal_start is not None
    assert facts[0].temporal_start.precision is TemporalPrecision.MONTH
    assert facts[0].temporal_start.raw_expression == "2026-03"
    assert facts[0].temporal_start.asserted_date is None
    assert facts[0].temporal_start.earliest == datetime(
        2026, 3, 1, 0, 0, tzinfo=timezone.utc
    )
    assert facts[0].temporal_start.latest == datetime(
        2026, 3, 31, 23, 59, 59, 999999, tzinfo=timezone.utc
    )


def test_year_level_temporal_precision(ingestion: MemoryIngestionService) -> None:
    """Year-level dates preserve year envelope with asserted_date=None."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "graduated_from",
                "value": "IIT Bombay",
                "valid_from": "2023",
                "valid_until": None,
                "confidence": 0.95,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I graduated from IIT Bombay in 2023.")

    facts = service.extract_facts(record)

    assert facts[0].valid_from is None
    assert facts[0].temporal_start is not None
    assert facts[0].temporal_start.precision is TemporalPrecision.YEAR
    assert facts[0].temporal_start.raw_expression == "2023"
    assert facts[0].temporal_start.asserted_date is None
    assert facts[0].temporal_start.earliest == datetime(
        2023, 1, 1, 0, 0, tzinfo=timezone.utc
    )
    assert facts[0].temporal_start.latest == datetime(
        2023, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc
    )


def test_date_range_between_years_preserves_expired_and_bounds(
    ingestion: MemoryIngestionService,
) -> None:
    """Year range 'Between 2023 and 2025' produces EXPIRED fact with both year bounds."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Mumbai",
                "valid_from": "2023",
                "valid_until": "2025",
                "confidence": 0.96,
                "classification": "expired",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I lived in Mumbai between 2023 and 2025.")

    facts = service.extract_facts(record)

    assert len(facts) == 1
    fact = facts[0]
    assert fact.status is FactStatus.EXPIRED
    assert fact.valid_from is None
    assert fact.valid_until is None
    assert fact.temporal_start is not None
    assert fact.temporal_start.precision is TemporalPrecision.YEAR
    assert fact.temporal_start.raw_expression == "2023"
    assert fact.temporal_end is not None
    assert fact.temporal_end.precision is TemporalPrecision.YEAR
    assert fact.temporal_end.raw_expression == "2025"
    assert fact.temporal_end.latest == datetime(
        2025, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc
    )


def test_exact_date_sets_asserted_date_and_exact_precision(
    ingestion: MemoryIngestionService,
) -> None:
    """Exact calendar date 'On 15 March 2026' sets valid_from and EXACT asserted_date."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "joined_company",
                "value": "Acme Corp",
                "valid_from": "2026-03-15",
                "valid_until": None,
                "confidence": 0.99,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I joined Acme Corp on 15 March 2026.")

    facts = service.extract_facts(record)

    expected_dt = datetime(2026, 3, 15, 0, 0, tzinfo=timezone.utc)
    assert facts[0].valid_from == expected_dt
    assert facts[0].temporal_start is not None
    assert facts[0].temporal_start.precision is TemporalPrecision.EXACT
    assert facts[0].temporal_start.asserted_date == expected_dt
    assert facts[0].temporal_start.raw_expression == "2026-03-15"


def test_explicit_iso_dates_parsed_as_aware_datetimes(
    ingestion: MemoryIngestionService,
) -> None:
    """Explicit ISO 8601 UTC datetimes are parsed into timezone-aware bounds."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Acme Corp",
                "valid_from": "2024-01-15T00:00:00Z",
                "valid_until": "2025-12-20T00:00:00Z",
                "confidence": 0.99,
                "classification": "expired",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(
        "I worked at Acme Corp from January 15, 2024 to December 20, 2025."
    )

    facts = service.extract_facts(record)

    assert facts[0].valid_from == datetime(2024, 1, 15, 0, 0, tzinfo=timezone.utc)
    assert facts[0].valid_until == datetime(2025, 12, 20, 0, 0, tzinfo=timezone.utc)
    assert facts[0].status is FactStatus.EXPIRED


def test_missing_dates_preserve_unknown_precision(
    ingestion: MemoryIngestionService,
) -> None:
    """Current statements without stated dates preserve UNKNOWN temporal precision."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.97,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I currently work at Google.")

    facts = service.extract_facts(record)

    assert facts[0].valid_from is None
    assert facts[0].valid_until is None
    assert facts[0].temporal_start is not None
    assert facts[0].temporal_start.precision is TemporalPrecision.UNKNOWN
    assert facts[0].temporal_end is not None
    assert facts[0].temporal_end.precision is TemporalPrecision.UNKNOWN


def test_tentative_future_plan_never_becomes_active(
    ingestion: MemoryIngestionService,
) -> None:
    """Hypothetical future plans become TENTATIVE even if model returns ACTIVE."""
    # Case 1: Model explicitly marks tentative
    tentative_payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Delhi",
                "confidence": 0.35,
                "classification": "tentative",
                "is_uncertain": True,
            }
        ]
    }
    # Case 2: Model mistakenly ignores uncertainty and outputs ACTIVE + high confidence
    overconfident_payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Delhi",
                "confidence": 0.92,
                "classification": "active",
                "is_uncertain": False,
            }
        ]
    }

    for payload in (tentative_payload, overconfident_payload):
        mock_client = _make_mock_client(response_text=json.dumps(payload))
        service = FactExtractionService(model="gemini-test-model", client=mock_client)
        record = ingestion.ingest_memory("I might move to Delhi next year.")

        facts = service.extract_facts(record)

        assert len(facts) == 1
        assert facts[0].status is FactStatus.TENTATIVE
        assert facts[0].value == "Delhi"


def test_compound_sentence_keeps_confirmed_fact_active_and_uncertain_fact_tentative(
    ingestion: MemoryIngestionService,
) -> None:
    """Clause-level modality safeguard does not downgrade confirmed sibling clauses."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "confidence": 0.96,
                "classification": "active",
                "is_uncertain": False,
            },
            {
                "subject": "user",
                "predicate": "location",
                "value": "Delhi",
                "confidence": 0.85,
                "classification": "active",
                "is_uncertain": False,
            },
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(
        "I currently live in Bangalore, and I might move to Delhi next year."
    )

    facts = service.extract_facts(record)

    assert facts[0].value == "Bangalore"
    assert facts[0].status is FactStatus.ACTIVE
    assert facts[1].value == "Delhi"
    assert facts[1].status is FactStatus.TENTATIVE


def test_low_confidence_alone_does_not_force_tentative_status(
    ingestion: MemoryIngestionService,
) -> None:
    """Low confidence on a non-hypothetical historical fact preserves EXPIRED status."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Mumbai",
                "valid_from": "2023",
                "valid_until": "2025",
                "confidence": 0.4,
                "classification": "expired",
                "is_uncertain": False,
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I lived in Mumbai between 2023 and 2025.")

    facts = service.extract_facts(record)

    assert facts[0].confidence == 0.4
    assert facts[0].status is FactStatus.EXPIRED


@pytest.mark.parametrize(
    ("statement", "predicate", "value", "valid_until", "model_predicate", "model_cls", "model_intent"),
    [
        (
            "I no longer work at Google.",
            "employer",
            "Google",
            None,
            "employer",
            "expired",
            "terminate",
        ),
        (
            "I stopped working at Google in 2025.",
            "employer",
            "Google",
            "2025",
            "employer",
            "expired",
            "terminate",
        ),
        (
            "I don't live in Bangalore anymore.",
            "location",
            "Bangalore",
            None,
            "location",
            "expired",
            "terminate",
        ),
        (
            "I quit my job at Google.",
            "employer",
            "Google",
            None,
            "employer",
            "expired",
            "terminate",
        ),
    ],
)
def test_relationship_termination_produces_expired_and_terminate_intent(
    ingestion: MemoryIngestionService,
    statement: str,
    predicate: str,
    value: str,
    valid_until: str | None,
    model_predicate: str,
    model_cls: str,
    model_intent: str,
) -> None:
    """Terminated relationships remain historical (EXPIRED) with TERMINATE intent."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": model_predicate,
                "value": value,
                "valid_from": None,
                "valid_until": valid_until,
                "confidence": 0.95,
                "classification": model_cls,
                "intent": model_intent,
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(statement)

    facts = service.extract_facts(record)

    assert len(facts) == 1
    fact = facts[0]
    assert fact.subject == "user"
    assert fact.predicate == predicate
    assert fact.value == value
    assert fact.intent is ClaimIntent.TERMINATE
    assert fact.status is FactStatus.EXPIRED
    assert fact.evidence == statement
    if valid_until is not None:
        assert fact.temporal_end is not None
        assert fact.temporal_end.precision is TemporalPrecision.YEAR
        assert fact.temporal_end.raw_expression == valid_until


@pytest.mark.parametrize(
    ("statement", "predicate", "value"),
    [
        ("I never worked at Google.", "employer", "Google"),
        ("I never lived in Bangalore.", "location", "Bangalore"),
        ("What I said earlier about working at Google was incorrect.", "employer", "Google"),
        ("What I said earlier about quitting Google was incorrect.", "employer", "Google"),
        ("My previous statement that I worked at Google was wrong.", "employer", "Google"),
        ("I did not actually work there.", "employer", "Google"),
    ],
)
def test_retraction_and_denial_produces_retracted_and_retract_intent(
    ingestion: MemoryIngestionService,
    statement: str,
    predicate: str,
    value: str,
) -> None:
    """Explicit denials/retractions map to RETRACT intent and RETRACTED status."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": predicate,
                "value": value,
                "valid_from": None,
                "valid_until": None,
                "confidence": 0.95,
                "classification": "retracted",
                "intent": "retract",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(statement)

    facts = service.extract_facts(record)

    assert len(facts) == 1
    fact = facts[0]
    assert fact.intent is ClaimIntent.RETRACT
    assert fact.status is FactStatus.RETRACTED
    assert fact.predicate == predicate
    assert fact.value == value
    assert fact.evidence == statement


def test_moved_from_bangalore_to_mumbai_transition(
    ingestion: MemoryIngestionService,
) -> None:
    """Move from Bangalore to Mumbai marks Bangalore SUPERSEDED and Mumbai ACTIVE."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "confidence": 0.95,
                "classification": "superseded",
                "intent": "terminate",
            },
            {
                "subject": "user",
                "predicate": "location",
                "value": "Mumbai",
                "confidence": 0.96,
                "classification": "active",
                "intent": "assert",
            },
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I moved from Bangalore to Mumbai.")

    facts = service.extract_facts(record)

    assert len(facts) == 2
    assert facts[0].value == "Bangalore"
    assert facts[0].status is FactStatus.SUPERSEDED
    assert facts[0].intent is ClaimIntent.TERMINATE
    assert facts[1].value == "Mumbai"
    assert facts[1].status is FactStatus.ACTIVE
    assert facts[1].intent is ClaimIntent.ASSERT


def test_uncertain_employment_and_compound_confirmed_plus_speculative(
    ingestion: MemoryIngestionService,
) -> None:
    """Speculative plans become TENTATIVE/ASSERT without tainting confirmed clauses."""
    speculative_payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.9,
                "classification": "active",
                "intent": "assert",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(speculative_payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I might work at Google next year.")

    facts = service.extract_facts(record)

    assert len(facts) == 1
    assert facts[0].intent is ClaimIntent.ASSERT
    assert facts[0].status is FactStatus.TENTATIVE

    compound_payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "confidence": 0.96,
                "classification": "active",
                "intent": "assert",
            },
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.85,
                "classification": "active",
                "intent": "assert",
            },
        ]
    }
    compound_client = _make_mock_client(response_text=json.dumps(compound_payload))
    compound_service = FactExtractionService(model="gemini-test-model", client=compound_client)
    compound_record = ingestion.ingest_memory(
        "I currently live in Bangalore, and I might work at Google next year."
    )

    compound_facts = compound_service.extract_facts(compound_record)

    assert compound_facts[0].value == "Bangalore"
    assert compound_facts[0].status is FactStatus.ACTIVE
    assert compound_facts[0].intent is ClaimIntent.ASSERT
    assert compound_facts[1].value == "Google"
    assert compound_facts[1].status is FactStatus.TENTATIVE
    assert compound_facts[1].intent is ClaimIntent.ASSERT


@pytest.mark.parametrize(
    ("statement", "model_fact", "expected_intent", "expected_status"),
    [
        # Gemini returns RETRACTED for a termination statement -> corrected to TERMINATE + EXPIRED
        (
            "I no longer work at Google.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "retracted",
                "intent": "retract",
            },
            ClaimIntent.TERMINATE,
            FactStatus.EXPIRED,
        ),
        # Gemini returns ACTIVE + no_longer_ prefix -> corrected to TERMINATE + EXPIRED
        (
            "I don't live in Bangalore anymore.",
            {
                "subject": "user",
                "predicate": "no_longer_location",
                "value": "Bangalore",
                "confidence": 0.95,
                "classification": "active",
                "intent": "assert",
            },
            ClaimIntent.TERMINATE,
            FactStatus.EXPIRED,
        ),
        # Gemini returns TERMINATE + ACTIVE -> forbidden, coerced to TERMINATE + EXPIRED
        (
            "I quit my job at Google.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "active",
                "intent": "terminate",
            },
            ClaimIntent.TERMINATE,
            FactStatus.EXPIRED,
        ),
        # Gemini returns TERMINATE + SUPERSEDED without a replacement -> coerced to EXPIRED
        (
            "I stopped working at Google in 2025.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "valid_until": "2025",
                "confidence": 0.95,
                "classification": "superseded",
                "intent": "terminate",
            },
            ClaimIntent.TERMINATE,
            FactStatus.EXPIRED,
        ),
        # Gemini returns ACTIVE for a denial -> corrected to RETRACT + RETRACTED
        (
            "I never worked at Google.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "active",
                "intent": "assert",
            },
            ClaimIntent.RETRACT,
            FactStatus.RETRACTED,
        ),
        # Gemini returns RETRACT + EXPIRED -> forbidden, coerced to RETRACT + RETRACTED
        (
            "What I said earlier about working at Google was incorrect.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "expired",
                "intent": "retract",
            },
            ClaimIntent.RETRACT,
            FactStatus.RETRACTED,
        ),
        # Embedded termination ("quitting") inside a correction -> RETRACT + RETRACTED wins
        (
            "What I said earlier about quitting Google was incorrect.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "expired",
                "intent": "terminate",
            },
            ClaimIntent.RETRACT,
            FactStatus.RETRACTED,
        ),
        # Meta-claim correction ("previous statement ... was wrong") overrides ACTIVE
        (
            "My previous statement that I worked at Google was wrong.",
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "active",
                "intent": "assert",
            },
            ClaimIntent.RETRACT,
            FactStatus.RETRACTED,
        ),
        # Gemini returns ACTIVE for "considering" -> corrected to ASSERT + TENTATIVE
        (
            "I am considering moving to Delhi.",
            {
                "subject": "user",
                "predicate": "location",
                "value": "Delhi",
                "confidence": 0.88,
                "classification": "active",
                "intent": "assert",
            },
            ClaimIntent.ASSERT,
            FactStatus.TENTATIVE,
        ),
        # Low confidence alone does NOT force RETRACTED or TENTATIVE
        (
            "I lived in Mumbai between 2023 and 2025.",
            {
                "subject": "user",
                "predicate": "location",
                "value": "Mumbai",
                "valid_from": "2023",
                "valid_until": "2025",
                "confidence": 0.3,
                "classification": "expired",
                "intent": "assert",
            },
            ClaimIntent.ASSERT,
            FactStatus.EXPIRED,
        ),
    ],
)
def test_inconsistent_gemini_classification_overridden_by_safeguards(
    ingestion: MemoryIngestionService,
    statement: str,
    model_fact: dict[str, object],
    expected_intent: ClaimIntent,
    expected_status: FactStatus,
) -> None:
    """Python-side invariants override inconsistent Gemini classification and intent."""
    mock_client = _make_mock_client(response_text=json.dumps({"facts": [model_fact]}))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(statement)

    facts = service.extract_facts(record)

    assert len(facts) == 1
    assert facts[0].intent is expected_intent
    assert facts[0].status is expected_status


def test_correction_context_does_not_taint_confirmed_sibling_clause(
    ingestion: MemoryIngestionService,
) -> None:
    """Clause-level correction precedence only marks the corrected clause RETRACTED."""
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Bangalore",
                "confidence": 0.96,
                "classification": "active",
                "intent": "assert",
            },
            {
                "subject": "user",
                "predicate": "employer",
                "value": "Google",
                "confidence": 0.95,
                "classification": "expired",
                "intent": "terminate",
            },
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(
        "I currently live in Bangalore, and what I said earlier about quitting Google was incorrect."
    )

    facts = service.extract_facts(record)

    assert facts[0].value == "Bangalore"
    assert facts[0].intent is ClaimIntent.ASSERT
    assert facts[0].status is FactStatus.ACTIVE
    assert facts[1].value == "Google"
    assert facts[1].intent is ClaimIntent.RETRACT
    assert facts[1].status is FactStatus.RETRACTED


def test_backward_compatibility_when_intent_omitted(
    ingestion: MemoryIngestionService,
) -> None:
    """Omitting intent in ExtractedFact or model JSON defaults safely to ASSERT."""
    direct_fact = ExtractedFact(subject="user", predicate="location", value="Seattle")
    assert direct_fact.intent is ClaimIntent.ASSERT

    payload_without_intent = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Seattle",
                "confidence": 0.95,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload_without_intent))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I live in Seattle.")

    facts = service.extract_facts(record)

    assert len(facts) == 1
    assert facts[0].intent is ClaimIntent.ASSERT
    assert facts[0].status is FactStatus.ACTIVE



def test_ambiguous_non_factual_input_returns_empty_facts(
    ingestion: MemoryIngestionService,
) -> None:
    """Ambiguous statements yielding zero facts complete cleanly with an empty list."""
    mock_client = _make_mock_client(response_text='{"facts": []}')
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("Okay, sounds good.")

    facts = service.extract_facts(record)

    assert facts == []
    assert record.extracted_facts == []
    assert record.extraction_status is ExtractionStatus.COMPLETED


def test_empty_input_rejected_without_api_call() -> None:
    """Blank original_text bypassed via model_construct fails without calling Gemini."""
    mock_client = _make_mock_client(response_text='{"facts": []}')
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    empty_record = MemoryRecord.model_construct(
        original_text="   ",
        extraction_status=ExtractionStatus.PENDING,
        extracted_facts=[],
    )

    with pytest.raises(FactExtractionError, match="empty"):
        service.extract_facts(empty_record)

    mock_client.models.generate_content.assert_not_called()
    assert empty_record.extraction_status is ExtractionStatus.FAILED


def test_non_memory_record_raises_type_error() -> None:
    """Passing a non-MemoryRecord argument raises TypeError immediately."""
    service = FactExtractionService(model="gemini-test-model", client=_make_mock_client())

    with pytest.raises(TypeError):
        service.extract_facts("I live in Paris.")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_response_text",
    [
        "",
        "   ",
        "not valid json",
        "{}",
        '{"facts": "should-be-a-list"}',
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "employer",
                        "value": "Acme",
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "joined_on",
                        "value": "Acme",
                        "valid_from": "not-a-date",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "joined_on",
                        "value": "Acme",
                        "valid_from": "2026-03-10T00:00:00",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "location",
                        "value": "Mumbai",
                        "valid_from": "2025",
                        "valid_until": "2023",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "joined_on",
                        "value": "Acme",
                        "valid_from": "2026-05-01T00:00:00Z",
                        "valid_until": "2026-04-01T00:00:00Z",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "likes",
                        "value": "coffee",
                        "confidence": 1.5,
                    }
                ]
            }
        ),
        json.dumps(
            {
                "facts": [
                    {
                        "subject": "   ",
                        "predicate": "likes",
                        "value": "coffee",
                        "confidence": 0.9,
                    }
                ]
            }
        ),
    ],
)
def test_invalid_structured_output_and_missing_confidence_rejected(
    ingestion: MemoryIngestionService,
    bad_response_text: str,
) -> None:
    """Malformed JSON, missing confidence, invalid dates, and bad fields raise error."""
    mock_client = _make_mock_client(response_text=bad_response_text)
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I joined Acme.")

    with pytest.raises(FactExtractionResponseError):
        service.extract_facts(record)

    assert record.extraction_status is ExtractionStatus.FAILED
    assert record.extracted_facts == []


@pytest.mark.parametrize("bad_confidence", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_infinite_confidence_rejected(
    ingestion: MemoryIngestionService,
    bad_confidence: float,
) -> None:
    """NaN and infinite confidence values in parsed responses are rejected."""
    parsed_dict = {
        "facts": [
            {
                "subject": "user",
                "predicate": "likes",
                "value": "coffee",
                "confidence": bad_confidence,
            }
        ]
    }
    mock_client = _make_mock_client(response_text=None, parsed=parsed_dict)
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I like coffee.")

    with pytest.raises(FactExtractionResponseError):
        service.extract_facts(record)

    assert record.extraction_status is ExtractionStatus.FAILED


def test_empty_response_text_with_valid_parsed_response(
    ingestion: MemoryIngestionService,
) -> None:
    """response.parsed is used when response.text is None or whitespace-only."""
    parsed_payload = FactExtractionPayload.model_validate(
        {
            "facts": [
                {
                    "subject": "user",
                    "predicate": "favorite_language",
                    "value": "Python",
                    "confidence": 0.9,
                    "classification": "active",
                }
            ]
        }
    )
    for empty_text in (None, "", "   "):
        mock_client = _make_mock_client(response_text=empty_text, parsed=parsed_payload)
        service = FactExtractionService(model="gemini-test-model", client=mock_client)
        record = ingestion.ingest_memory("My favorite language is Python.")

        facts = service.extract_facts(record)

        assert len(facts) == 1
        assert facts[0].value == "Python"
        assert facts[0].evidence == "My favorite language is Python."
        assert record.extraction_status is ExtractionStatus.COMPLETED


def test_blocked_and_incomplete_model_responses(
    ingestion: MemoryIngestionService,
) -> None:
    """Blocked prompt feedback and truncated MAX_TOKENS responses surface clear errors."""
    blocked_client = _make_mock_client(
        response_text=None,
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
    )
    service = FactExtractionService(model="gemini-test-model", client=blocked_client)
    record = ingestion.ingest_memory("Some statement.")

    with pytest.raises(FactExtractionResponseError, match="SAFETY"):
        service.extract_facts(record)

    truncated_client = _make_mock_client(
        response_text='{"facts": [{"subject": "user"',
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
    )
    service = FactExtractionService(model="gemini-test-model", client=truncated_client)

    with pytest.raises(FactExtractionResponseError, match="MAX_TOKENS"):
        service.extract_facts(record)


def test_missing_api_credentials_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
    ingestion: MemoryIngestionService,
) -> None:
    """Missing GEMINI_API_KEY raises FactExtractionConfigError without fabricating data."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setattr(extraction_module, "_discover_dotenv_path", lambda: None)
    monkeypatch.setattr(extraction_module, "_ENV_LOADED", False)

    service = FactExtractionService()
    record = ingestion.ingest_memory("I live in Tokyo.")

    with pytest.raises(FactExtractionConfigError, match="GEMINI_API_KEY"):
        service.extract_facts(record)

    assert record.extraction_status is ExtractionStatus.FAILED


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (401, {"error": {"message": "Unauthenticated", "status": "UNAUTHENTICATED"}}),
        (403, {"error": {"message": "Permission denied", "status": "PERMISSION_DENIED"}}),
        (
            400,
            {
                "error": {
                    "message": "API key not valid. Please pass a valid API key.",
                    "status": "INVALID_ARGUMENT",
                }
            },
        ),
    ],
)
def test_invalid_api_keys_raise_auth_error_without_exposing_secret(
    ingestion: MemoryIngestionService,
    status_code: int,
    payload: dict[str, object],
) -> None:
    """HTTP 401, 403, and 400 invalid-key errors raise FactExtractionAuthError safely."""
    secret_key = "super-secret-api-key-value"
    api_error = errors.ClientError(status_code, payload)
    mock_client = _make_mock_client(side_effect=api_error)
    service = FactExtractionService(
        api_key=secret_key,
        model="gemini-test-model",
        client=mock_client,
    )
    record = ingestion.ingest_memory("I live in Berlin.")

    with pytest.raises(FactExtractionAuthError) as exc_info:
        service.extract_facts(record)

    assert secret_key not in str(exc_info.value)
    assert record.extraction_status is ExtractionStatus.FAILED


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (404, {"error": {"message": "models/bad-model is not found", "status": "NOT_FOUND"}}),
        (
            400,
            {
                "error": {
                    "message": "Invalid model name specified",
                    "status": "INVALID_ARGUMENT",
                }
            },
        ),
    ],
)
def test_invalid_model_names_and_missing_model_raise_config_error(
    monkeypatch: pytest.MonkeyPatch,
    ingestion: MemoryIngestionService,
    status_code: int,
    payload: dict[str, object],
) -> None:
    """Missing GEMINI_MODEL and HTTP 404/400 invalid-model errors raise ConfigError."""
    api_error = errors.ClientError(status_code, payload)
    mock_client = _make_mock_client(side_effect=api_error)
    service = FactExtractionService(model="nonexistent-model", client=mock_client)
    record = ingestion.ingest_memory("I live in Tokyo.")

    with pytest.raises(FactExtractionConfigError):
        service.extract_facts(record)

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(extraction_module, "_discover_dotenv_path", lambda: None)
    service_missing_model = FactExtractionService(client=mock_client)

    with pytest.raises(FactExtractionConfigError, match="GEMINI_MODEL"):
        service_missing_model.extract_facts(record)


def test_api_quota_exhaustion(ingestion: MemoryIngestionService) -> None:
    """HTTP 429 RESOURCE_EXHAUSTED raises FactExtractionRateLimitError."""
    quota_error = errors.ClientError(
        429,
        {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    mock_client = _make_mock_client(side_effect=quota_error)
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory("I live in Berlin.")

    with pytest.raises(FactExtractionRateLimitError):
        service.extract_facts(record)

    assert record.extraction_status is ExtractionStatus.FAILED


def test_network_and_server_errors(ingestion: MemoryIngestionService) -> None:
    """Connection errors, timeouts, and 5xx server errors map cleanly."""
    for exc in (ConnectionError("Connection reset"), TimeoutError("Timed out")):
        mock_client = _make_mock_client(side_effect=exc)
        service = FactExtractionService(model="gemini-test-model", client=mock_client)
        record = ingestion.ingest_memory("I live in Berlin.")

        with pytest.raises(FactExtractionNetworkError):
            service.extract_facts(record)

        assert record.extraction_status is ExtractionStatus.FAILED

    server_error = errors.ServerError(503, {"error": {"message": "Service unavailable"}})
    server_client = _make_mock_client(side_effect=server_error)
    service = FactExtractionService(model="gemini-test-model", client=server_client)
    record = ingestion.ingest_memory("I live in Berlin.")

    with pytest.raises(FactExtractionServerError):
        service.extract_facts(record)


def test_client_initialized_from_env_api_key(
    monkeypatch: pytest.MonkeyPatch,
    ingestion: MemoryIngestionService,
) -> None:
    """Constructs genai.Client lazily using GEMINI_API_KEY from environment."""
    monkeypatch.setenv("GEMINI_API_KEY", "secret-env-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    mock_client = _make_mock_client(
        response_text=json.dumps(
            {
                "facts": [
                    {
                        "subject": "user",
                        "predicate": "location",
                        "value": "Tokyo",
                        "confidence": 0.9,
                        "classification": "active",
                    }
                ]
            }
        )
    )
    client_ctor = MagicMock(return_value=mock_client)
    monkeypatch.setattr("app.memory.extraction.genai.Client", client_ctor)

    service = FactExtractionService()
    record = ingestion.ingest_memory("I live in Tokyo.")
    facts = service.extract_facts(record)

    client_ctor.assert_called_once_with(api_key="secret-env-key")
    assert len(facts) == 1
    assert facts[0].value == "Tokyo"


def test_re_extraction_failure_clears_stale_facts(
    ingestion: MemoryIngestionService,
) -> None:
    """Failed re-extraction clears previously extracted facts instead of leaving stale state."""
    success_payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "location",
                "value": "Seattle",
                "confidence": 0.95,
                "classification": "active",
            }
        ]
    }
    good_client = _make_mock_client(response_text=json.dumps(success_payload))
    record = ingestion.ingest_memory("I live in Seattle.")

    FactExtractionService(model="gemini-test-model", client=good_client).extract_facts(
        record
    )
    assert len(record.extracted_facts) == 1
    assert record.extraction_status is ExtractionStatus.COMPLETED

    bad_client = _make_mock_client(response_text="corrupted-json")
    with pytest.raises(FactExtractionResponseError):
        FactExtractionService(model="gemini-test-model", client=bad_client).extract_facts(
            record
        )

    assert record.extraction_status is ExtractionStatus.FAILED
    assert record.extracted_facts == []


def test_importing_ingestion_does_not_initialize_gemini() -> None:
    """Importing MemoryIngestionService does not load extraction, genai, or dotenv."""
    backend_dir = Path(__file__).resolve().parents[1]
    script = (
        "import sys; "
        "from app.memory import MemoryIngestionService; "
        "from app.memory.ingestion import MemoryIngestionService as MIS; "
        "assert MemoryIngestionService is MIS; "
        "assert 'app.memory.extraction' not in sys.modules; "
        "assert 'google.genai' not in sys.modules; "
        "assert 'dotenv' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(backend_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_root_dotenv_discovery_from_repo_root_and_backend_dir(tmp_path: Path) -> None:
    """Root .env is discovered lazily from both repo root and backend working dir."""
    fake_repo = tmp_path / "repo"
    fake_backend = fake_repo / "backend"
    fake_backend.mkdir(parents=True)
    (fake_repo / ".env").write_text(
        "GEMINI_API_KEY=from-root-env\nGEMINI_MODEL=gemini-root-model\n",
        encoding="utf-8",
    )

    backend_src = Path(__file__).resolve().parents[1]
    for workdir in (fake_repo, fake_backend):
        script = (
            "import os, sys; "
            f"sys.path.insert(0, {str(backend_src)!r}); "
            "from app.memory.extraction import FactExtractionService; "
            "assert 'GEMINI_API_KEY' not in os.environ; "
            "svc = FactExtractionService(); "
            "assert svc._resolve_model() == 'gemini-root-model'"
        )
        env = {k: v for k, v in os.environ.items() if k not in {"GEMINI_API_KEY", "GEMINI_MODEL"}}
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_evidence_preservation_verbatim(ingestion: MemoryIngestionService) -> None:
    """ExtractedFact.evidence always preserves MemoryRecord.original_text verbatim."""
    verbatim_text = "  I'm vegetarian NOW — stopped eating meat in 2024!\n"
    payload = {
        "facts": [
            {
                "subject": "user",
                "predicate": "diet",
                "value": "vegetarian",
                "confidence": 0.95,
                "classification": "active",
            }
        ]
    }
    mock_client = _make_mock_client(response_text=json.dumps(payload))
    service = FactExtractionService(model="gemini-test-model", client=mock_client)
    record = ingestion.ingest_memory(verbatim_text)

    facts = service.extract_facts(record)

    assert facts[0].evidence == verbatim_text
    assert record.original_text == verbatim_text
