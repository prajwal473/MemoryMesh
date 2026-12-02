"""Canonical predicate normalization and cardinality registry for conflict detection."""

import re
import unicodedata
from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from app.models.memory import NonEmptyTerm

_SEPARATOR_RE = re.compile(r"[\s_-]+")
_ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)


class PredicateCardinality(StrEnum):
    """Whether a predicate accepts one active value or multiple simultaneous values."""

    SINGLE_VALUED = "single_valued"
    MULTI_VALUED = "multi_valued"


def normalize_predicate_key(raw: str) -> str:
    """Normalize a predicate string deterministically without merging punctuation.

    Applies Unicode NFKC normalization, casefolding, and collapses word-boundary
    separators (whitespace, hyphens, underscores) into single underscores while
    preserving non-separator punctuation so distinct qualifiers are not merged.
    """
    if not isinstance(raw, str):
        raise TypeError("Predicate must be a string.")

    normalized = unicodedata.normalize("NFKC", raw).casefold()
    normalized = _SEPARATOR_RE.sub("_", normalized).strip("_")
    if not normalized or not _ALNUM_RE.search(normalized):
        raise ValueError(
            "Predicate cannot be empty or separator/punctuation-only after normalization."
        )
    return normalized


class PredicateSpec(BaseModel):
    """Metadata specification for a canonical predicate and its aliases."""

    model_config = ConfigDict(frozen=True)

    canonical_name: NonEmptyTerm
    cardinality: PredicateCardinality
    aliases: tuple[str, ...] = ()
    description: str | None = None


_DEFAULT_PREDICATE_SPECS: tuple[PredicateSpec, ...] = (
    PredicateSpec(
        canonical_name="location",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("lives_in", "resides_in", "current_location", "based_in"),
        description="Current primary city or place of residence.",
    ),
    PredicateSpec(
        canonical_name="employer",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("works_at", "employed_at", "current_employer"),
        description="Primary employer.",
    ),
    PredicateSpec(
        canonical_name="role",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("job_title", "occupation", "profession"),
        description="Primary professional role or job title.",
    ),
    PredicateSpec(
        canonical_name="marital_status",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("relationship_status",),
        description="Current marital or relationship status.",
    ),
    PredicateSpec(
        canonical_name="birth_date",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("date_of_birth", "dob", "birthday"),
        description="Date of birth.",
    ),
    PredicateSpec(
        canonical_name="name",
        cardinality=PredicateCardinality.SINGLE_VALUED,
        aliases=("full_name",),
        description="User's name.",
    ),
    PredicateSpec(
        canonical_name="allergic_to",
        cardinality=PredicateCardinality.MULTI_VALUED,
        aliases=("allergy", "allergies"),
        description="Known allergies.",
    ),
    PredicateSpec(
        canonical_name="prefers",
        cardinality=PredicateCardinality.MULTI_VALUED,
        aliases=("likes", "preference"),
        description="User preferences and likes.",
    ),
    PredicateSpec(
        canonical_name="skill",
        cardinality=PredicateCardinality.MULTI_VALUED,
        aliases=("skills", "proficient_in"),
        description="Technical or personal skills.",
    ),
    PredicateSpec(
        canonical_name="hobby",
        cardinality=PredicateCardinality.MULTI_VALUED,
        aliases=("hobbies",),
        description="Hobbies and recreational activities.",
    ),
    PredicateSpec(
        canonical_name="speaks_language",
        cardinality=PredicateCardinality.MULTI_VALUED,
        aliases=("speaks", "spoken_language"),
        description="Spoken or written natural languages.",
    ),
)


class PredicateRegistry:
    """Registry mapping predicate aliases to canonical names and cardinalities."""

    def __init__(
        self,
        specs: Iterable[PredicateSpec] | None = None,
        *,
        read_only: bool = False,
    ) -> None:
        """Initialize the registry with built-in specs or a custom iterable."""
        self._specs_by_canonical: dict[str, PredicateSpec] = {}
        self._alias_to_canonical: dict[str, str] = {}
        self._read_only = False

        initial_specs = _DEFAULT_PREDICATE_SPECS if specs is None else specs
        for spec in initial_specs:
            self._register_spec(spec)

        self._read_only = read_only

    @property
    def is_read_only(self) -> bool:
        """Return whether this registry rejects further mutations."""
        return self._read_only

    def register(self, spec: PredicateSpec) -> None:
        """Register a canonical PredicateSpec and its aliases, rejecting collisions."""
        if self._read_only:
            raise RuntimeError(
                "Cannot mutate a read-only PredicateRegistry; create a custom PredicateRegistry instead."
            )
        self._register_spec(spec)

    def _register_spec(self, spec: PredicateSpec) -> None:
        canonical_key = normalize_predicate_key(spec.canonical_name)
        alias_keys = [normalize_predicate_key(alias) for alias in spec.aliases]

        existing_spec = self._specs_by_canonical.get(canonical_key)
        if existing_spec is not None and existing_spec.cardinality is not spec.cardinality:
            raise ValueError(
                f"Conflicting cardinality for predicate {canonical_key!r}."
            )

        if (
            existing_spec is not None
            and existing_spec.description is not None
            and spec.description is not None
            and spec.description != existing_spec.description
        ):
            raise ValueError(
                f"Conflicting description for predicate {canonical_key!r}."
            )

        existing_owner = self._alias_to_canonical.get(canonical_key)
        if existing_owner is not None and existing_owner != canonical_key:
            raise ValueError(
                f"Canonical key {canonical_key!r} is already registered as an alias for {existing_owner!r}."
            )

        for alias_key in alias_keys:
            owner = self._alias_to_canonical.get(alias_key)
            if owner is not None and owner != canonical_key:
                raise ValueError(
                    f"Alias {alias_key!r} conflicts with existing canonical predicate {owner!r}."
                )

        merged_aliases = tuple(
            dict.fromkeys(
                [*(existing_spec.aliases if existing_spec else ()), *alias_keys]
            )
        )
        preserved_description = (
            existing_spec.description
            if existing_spec is not None and existing_spec.description is not None
            else spec.description
        )
        normalized_spec = PredicateSpec(
            canonical_name=canonical_key,
            cardinality=spec.cardinality,
            aliases=merged_aliases,
            description=preserved_description,
        )
        self._specs_by_canonical[canonical_key] = normalized_spec
        self._alias_to_canonical[canonical_key] = canonical_key
        for alias_key in merged_aliases:
            self._alias_to_canonical[alias_key] = canonical_key

    def canonicalize(self, predicate: str) -> str:
        """Return the canonical predicate key, or the normalized key if unknown."""
        key = normalize_predicate_key(predicate)
        return self._alias_to_canonical.get(key, key)

    def get_cardinality(self, predicate: str) -> PredicateCardinality:
        """Return registered cardinality, defaulting unknown predicates to MULTI_VALUED."""
        canonical_key = self.canonicalize(predicate)
        spec = self._specs_by_canonical.get(canonical_key)
        if spec is not None:
            return spec.cardinality
        return PredicateCardinality.MULTI_VALUED

    def resolve(self, predicate: str) -> PredicateSpec:
        """Resolve a predicate string into its canonical PredicateSpec."""
        canonical_key = self.canonicalize(predicate)
        spec = self._specs_by_canonical.get(canonical_key)
        if spec is not None:
            return spec
        return PredicateSpec(
            canonical_name=canonical_key,
            cardinality=PredicateCardinality.MULTI_VALUED,
        )

    def is_registered(self, predicate: str) -> bool:
        """Return True if the normalized predicate or alias is explicitly registered."""
        key = normalize_predicate_key(predicate)
        return key in self._alias_to_canonical

    def list_specs(self) -> tuple[PredicateSpec, ...]:
        """Return all registered PredicateSpec definitions."""
        return tuple(self._specs_by_canonical.values())


DEFAULT_PREDICATE_REGISTRY = PredicateRegistry(read_only=True)
