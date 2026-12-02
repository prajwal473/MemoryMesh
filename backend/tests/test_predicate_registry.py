"""Unit tests for Stage 4.2 PredicateRegistry and predicate normalization."""

import pytest

from app.conflict import (
    DEFAULT_PREDICATE_REGISTRY,
    PredicateCardinality,
    PredicateRegistry,
    PredicateSpec,
    normalize_predicate_key,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("lives_in", "lives_in"),
        ("  Lives-In  ", "lives_in"),
        ("lives   in", "lives_in"),
        ("__lives__in__", "lives_in"),
        ("ＬＩＶＥＳ\u00a0ＩＮ", "lives_in"),
        ("Work/Home", "work/home"),
    ],
)
def test_normalize_predicate_key_handles_unicode_separators_and_punctuation(
    raw: str,
    expected: str,
) -> None:
    """NFKC, casefold, separator collapsing, and semantic punctuation preservation work."""
    assert normalize_predicate_key(raw) == expected


@pytest.mark.parametrize("invalid_predicate", ["", "   ", "---", "___", "???", "..."])
def test_normalize_predicate_key_rejects_empty_or_punctuation_only(
    invalid_predicate: str,
) -> None:
    """Blank, separator-only, and punctuation-only predicates raise ValueError."""
    with pytest.raises(ValueError):
        normalize_predicate_key(invalid_predicate)


def test_normalize_predicate_key_rejects_non_string() -> None:
    """Passing a non-string raises TypeError."""
    with pytest.raises(TypeError):
        normalize_predicate_key(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("predicate", "expected_canonical"),
    [
        ("location", "location"),
        ("lives_in", "location"),
        ("resides_in", "location"),
        ("current-location", "location"),
        ("based_in", "location"),
        ("employer", "employer"),
        ("works_at", "employer"),
        ("employed_at", "employer"),
        ("current_employer", "employer"),
        ("role", "role"),
        ("job_title", "role"),
        ("occupation", "role"),
        ("profession", "role"),
        ("marital_status", "marital_status"),
        ("relationship_status", "marital_status"),
        ("birth_date", "birth_date"),
        ("date_of_birth", "birth_date"),
        ("dob", "birth_date"),
        ("birthday", "birth_date"),
        ("name", "name"),
        ("full_name", "name"),
    ],
)
def test_single_valued_canonical_predicates_and_aliases(
    predicate: str,
    expected_canonical: str,
) -> None:
    """Single-valued predicates and unambiguous aliases normalize and report SINGLE_VALUED."""
    assert DEFAULT_PREDICATE_REGISTRY.canonicalize(predicate) == expected_canonical
    assert (
        DEFAULT_PREDICATE_REGISTRY.get_cardinality(predicate)
        is PredicateCardinality.SINGLE_VALUED
    )


@pytest.mark.parametrize(
    ("predicate", "expected_canonical"),
    [
        ("allergic_to", "allergic_to"),
        ("allergy", "allergic_to"),
        ("allergies", "allergic_to"),
        ("prefers", "prefers"),
        ("likes", "prefers"),
        ("preference", "prefers"),
        ("skill", "skill"),
        ("skills", "skill"),
        ("proficient_in", "skill"),
        ("hobby", "hobby"),
        ("hobbies", "hobby"),
        ("speaks_language", "speaks_language"),
        ("speaks", "speaks_language"),
        ("spoken_language", "speaks_language"),
    ],
)
def test_multi_valued_canonical_predicates_and_aliases(
    predicate: str,
    expected_canonical: str,
) -> None:
    """Multi-valued predicates and aliases normalize and report MULTI_VALUED."""
    assert DEFAULT_PREDICATE_REGISTRY.canonicalize(predicate) == expected_canonical
    assert (
        DEFAULT_PREDICATE_REGISTRY.get_cardinality(predicate)
        is PredicateCardinality.MULTI_VALUED
    )


@pytest.mark.parametrize(
    "excluded_or_unknown",
    [
        "organization",
        "company",
        "title",
        "position",
        "language",
        "languages",
        "home_city",
        "favorite",
        "owns",
        "favorite_book",
        "work/home",
    ],
)
def test_ambiguous_and_unknown_predicates_not_aliased_and_default_multi_valued(
    excluded_or_unknown: str,
) -> None:
    """Ambiguous terms stay distinct and unknown predicates default to MULTI_VALUED."""
    expected_key = normalize_predicate_key(excluded_or_unknown)
    assert DEFAULT_PREDICATE_REGISTRY.is_registered(excluded_or_unknown) is False
    assert DEFAULT_PREDICATE_REGISTRY.canonicalize(excluded_or_unknown) == expected_key
    assert (
        DEFAULT_PREDICATE_REGISTRY.get_cardinality(excluded_or_unknown)
        is PredicateCardinality.MULTI_VALUED
    )
    resolved = DEFAULT_PREDICATE_REGISTRY.resolve(excluded_or_unknown)
    assert resolved.canonical_name == expected_key
    assert resolved.cardinality is PredicateCardinality.MULTI_VALUED


def test_custom_registry_registration_and_collision_rejection() -> None:
    """Custom PredicateRegistry allows extensions while blocking conflicting aliases."""
    registry = PredicateRegistry()

    registry.register(
        PredicateSpec(
            canonical_name="citizenship",
            cardinality=PredicateCardinality.MULTI_VALUED,
            aliases=("nationality",),
        )
    )
    assert registry.canonicalize("Nationality") == "citizenship"
    assert registry.get_cardinality("citizenship") is PredicateCardinality.MULTI_VALUED

    # Extending aliases on existing canonical predicate with same cardinality succeeds
    registry.register(
        PredicateSpec(
            canonical_name="location",
            cardinality=PredicateCardinality.SINGLE_VALUED,
            aliases=("resides_at",),
        )
    )
    assert registry.canonicalize("resides_at") == "location"

    # Conflicting cardinality rejected
    with pytest.raises(ValueError, match="cardinality"):
        registry.register(
            PredicateSpec(
                canonical_name="location",
                cardinality=PredicateCardinality.MULTI_VALUED,
            )
        )

    # Alias already owned by another canonical predicate rejected
    with pytest.raises(ValueError, match="conflicts"):
        registry.register(
            PredicateSpec(
                canonical_name="workplace",
                cardinality=PredicateCardinality.SINGLE_VALUED,
                aliases=("works_at",),
            )
        )

    # Canonical name colliding with an existing alias rejected
    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            PredicateSpec(
                canonical_name="works_at",
                cardinality=PredicateCardinality.SINGLE_VALUED,
            )
        )


def test_default_predicate_registry_is_read_only_and_isolated() -> None:
    """DEFAULT_PREDICATE_REGISTRY rejects mutation and stays isolated from custom registries."""
    from app.conflict import DEFAULT_PREDICATE_REGISTRY

    assert DEFAULT_PREDICATE_REGISTRY.is_read_only is True
    with pytest.raises(RuntimeError, match="read-only"):
        DEFAULT_PREDICATE_REGISTRY.register(
            PredicateSpec(
                canonical_name="department",
                cardinality=PredicateCardinality.SINGLE_VALUED,
            )
        )

    custom_registry = PredicateRegistry()
    assert custom_registry.is_read_only is False
    custom_registry.register(
        PredicateSpec(
            canonical_name="department",
            cardinality=PredicateCardinality.SINGLE_VALUED,
            aliases=("dept",),
        )
    )
    assert custom_registry.canonicalize("dept") == "department"
    assert custom_registry.resolve("dept").canonical_name == "department"
    assert DEFAULT_PREDICATE_REGISTRY.is_registered("department") is False
    assert DEFAULT_PREDICATE_REGISTRY.canonicalize("dept") == "dept"


def test_register_preserves_existing_description_and_rejects_conflicting_description() -> None:
    """Re-registering a predicate keeps existing description and rejects conflicting ones."""
    registry = PredicateRegistry(
        specs=[
            PredicateSpec(
                canonical_name="department",
                cardinality=PredicateCardinality.SINGLE_VALUED,
                aliases=("dept",),
                description="Primary team or department.",
            )
        ]
    )

    # None description preserves the existing description while merging aliases
    registry.register(
        PredicateSpec(
            canonical_name="department",
            cardinality=PredicateCardinality.SINGLE_VALUED,
            aliases=("team_name",),
            description=None,
        )
    )
    spec = registry.resolve("department")
    assert spec.description == "Primary team or department."
    assert spec.aliases == ("dept", "team_name")

    # Conflicting non-None description is rejected
    with pytest.raises(ValueError, match="Conflicting description"):
        registry.register(
            PredicateSpec(
                canonical_name="department",
                cardinality=PredicateCardinality.SINGLE_VALUED,
                description="Different description.",
            )
        )


def test_empty_custom_registry_and_list_specs() -> None:
    """Empty custom registry defaults all predicates to MULTI_VALUED and list_specs exposes all specs."""
    from app.conflict import DEFAULT_PREDICATE_REGISTRY

    empty_registry = PredicateRegistry(specs=[])
    assert empty_registry.list_specs() == ()
    assert empty_registry.get_cardinality("role") is PredicateCardinality.MULTI_VALUED
    assert empty_registry.canonicalize("job_title") == "job_title"

    default_specs = DEFAULT_PREDICATE_REGISTRY.list_specs()
    assert len(default_specs) == 11
    assert {spec.canonical_name for spec in default_specs} >= {"role", "employer", "location"}
