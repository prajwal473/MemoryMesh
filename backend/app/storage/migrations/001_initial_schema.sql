-- Stage 5.1 initial SQLite schema for MemoryMesh persistent storage.

CREATE TABLE memories (
    id                 TEXT PRIMARY KEY,
    original_text      TEXT NOT NULL CHECK (length(trim(original_text)) > 0),
    created_at         TEXT NOT NULL,
    source             TEXT NOT NULL CHECK (
        source IN ('user_input', 'conversation', 'document', 'system', 'import')
    ),
    extraction_status  TEXT NOT NULL CHECK (
        extraction_status IN ('pending', 'completed', 'failed', 'skipped')
    ),
    metadata_json      TEXT NULL,
    idempotency_key    TEXT NULL UNIQUE
);

CREATE INDEX idx_memories_created_at ON memories (created_at);
CREATE INDEX idx_memories_extraction_status ON memories (extraction_status);

CREATE TABLE facts (
    id                   TEXT PRIMARY KEY,
    memory_id            TEXT NOT NULL REFERENCES memories(id) ON DELETE RESTRICT,
    fact_index           INTEGER NOT NULL CHECK (fact_index >= 0),
    subject              TEXT NOT NULL CHECK (length(trim(subject)) > 0),
    subject_norm         TEXT NOT NULL CHECK (length(subject_norm) > 0),
    predicate            TEXT NOT NULL CHECK (length(trim(predicate)) > 0),
    predicate_norm       TEXT NOT NULL CHECK (length(predicate_norm) > 0),
    value                TEXT NOT NULL CHECK (length(trim(value)) > 0),
    valid_from           TEXT NULL,
    valid_until          TEXT NULL,
    temporal_start_json  TEXT NULL,
    temporal_end_json    TEXT NULL,
    confidence           REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    status               TEXT NOT NULL CHECK (
        status IN ('active', 'superseded', 'conflicting', 'expired', 'retracted', 'tentative')
    ),
    intent               TEXT NOT NULL CHECK (intent IN ('assert', 'terminate', 'retract')),
    is_ongoing           INTEGER NULL CHECK (is_ongoing IN (0, 1) OR is_ongoing IS NULL),
    evidence             TEXT NULL,
    version              INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    updated_at           TEXT NOT NULL,
    UNIQUE (memory_id, id),
    UNIQUE (memory_id, fact_index)
);

CREATE INDEX idx_facts_memory_id ON facts (memory_id);
CREATE INDEX idx_facts_subject_norm_status ON facts (subject_norm, status);
CREATE INDEX idx_facts_predicate_norm ON facts (predicate_norm);
CREATE INDEX idx_facts_status ON facts (status);

CREATE TABLE conflicts (
    id                           TEXT PRIMARY KEY,
    conflict_type                TEXT NOT NULL CHECK (conflict_type IN (
        'duplicate', 'update', 'contradiction', 'termination', 'retraction', 'historical_change'
    )),
    status                       TEXT NOT NULL CHECK (status IN (
        'open', 'auto_resolved', 'manually_resolved', 'dismissed'
    )),
    subject                      TEXT NOT NULL CHECK (length(trim(subject)) > 0),
    predicate                    TEXT NOT NULL CHECK (length(trim(predicate)) > 0),
    existing_memory_id           TEXT NOT NULL,
    existing_fact_id             TEXT NOT NULL,
    incoming_memory_id           TEXT NOT NULL,
    incoming_fact_id             TEXT NOT NULL,
    existing_fact_snapshot_json  TEXT NOT NULL,
    incoming_fact_snapshot_json  TEXT NOT NULL,
    temporal_comparison_json     TEXT NOT NULL,
    detected_at                  TEXT NOT NULL,
    CHECK (existing_fact_id <> incoming_fact_id),
    UNIQUE (id, status),
    FOREIGN KEY (existing_memory_id) REFERENCES memories(id) ON DELETE RESTRICT,
    FOREIGN KEY (incoming_memory_id) REFERENCES memories(id) ON DELETE RESTRICT,
    FOREIGN KEY (existing_memory_id, existing_fact_id)
        REFERENCES facts(memory_id, id) ON DELETE RESTRICT,
    FOREIGN KEY (incoming_memory_id, incoming_fact_id)
        REFERENCES facts(memory_id, id) ON DELETE RESTRICT
);

CREATE INDEX idx_conflicts_status ON conflicts (status);
CREATE INDEX idx_conflicts_existing_fact_id ON conflicts (existing_fact_id);
CREATE INDEX idx_conflicts_incoming_fact_id ON conflicts (incoming_fact_id);
CREATE INDEX idx_conflicts_pair_type ON conflicts (existing_fact_id, incoming_fact_id, conflict_type);

CREATE TABLE resolution_decisions (
    conflict_id            TEXT PRIMARY KEY,
    target_status          TEXT NOT NULL CHECK (
        target_status IN ('auto_resolved', 'manually_resolved', 'dismissed')
    ),
    action                 TEXT NOT NULL CHECK (action IN (
        'supersede_existing', 'expire_existing', 'retract_existing',
        'retract_incoming', 'keep_both', 'mark_conflicting', 'merge_duplicate', 'no_action'
    )),
    decided_by             TEXT NOT NULL CHECK (decided_by IN ('system', 'user')),
    winning_fact_id        TEXT NULL REFERENCES facts(id) ON DELETE RESTRICT,
    affected_fact_ids_json TEXT NOT NULL,
    rationale              TEXT NOT NULL CHECK (length(trim(rationale)) > 0),
    decided_at             TEXT NOT NULL,
    CHECK (
        (target_status = 'auto_resolved' AND decided_by = 'system')
        OR (target_status IN ('manually_resolved', 'dismissed') AND decided_by = 'user')
    ),
    FOREIGN KEY (conflict_id) REFERENCES conflicts(id) ON DELETE RESTRICT,
    FOREIGN KEY (conflict_id, target_status)
        REFERENCES conflicts(id, status) ON DELETE RESTRICT
        DEFERRABLE INITIALLY DEFERRED
);

CREATE TABLE fact_status_history (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id          TEXT NOT NULL,
    memory_id        TEXT NOT NULL,
    from_status      TEXT NULL CHECK (
        from_status IN ('active', 'superseded', 'conflicting', 'expired', 'retracted', 'tentative')
        OR from_status IS NULL
    ),
    to_status        TEXT NOT NULL CHECK (
        to_status IN ('active', 'superseded', 'conflicting', 'expired', 'retracted', 'tentative')
    ),
    from_is_ongoing  INTEGER NULL CHECK (from_is_ongoing IN (0, 1) OR from_is_ongoing IS NULL),
    to_is_ongoing    INTEGER NULL CHECK (to_is_ongoing IN (0, 1) OR to_is_ongoing IS NULL),
    conflict_id      TEXT NULL REFERENCES conflicts(id) ON DELETE RESTRICT,
    actor            TEXT NOT NULL CHECK (actor IN ('extraction', 'system', 'user')),
    rationale        TEXT NULL,
    changed_at       TEXT NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE RESTRICT,
    FOREIGN KEY (memory_id, fact_id) REFERENCES facts(memory_id, id) ON DELETE RESTRICT
);

CREATE INDEX idx_fact_status_history_fact_id ON fact_status_history (fact_id, id);

-- New conflicts must enter in OPEN state before a ResolutionDecision can attach.
CREATE TRIGGER trg_conflicts_insert_open_only
BEFORE INSERT ON conflicts
FOR EACH ROW
WHEN NEW.status <> 'open'
BEGIN
    SELECT RAISE(ABORT, 'Conflicts must be inserted in open status before applying a resolution.');
END;

-- Conflicts keep immutable identity/snapshots/temporal/detected_at and lock once terminal.
CREATE TRIGGER trg_conflicts_immutable_fields_and_terminal_lock
BEFORE UPDATE ON conflicts
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Terminal conflict records cannot be modified or reopened.')
    WHERE OLD.status <> 'open';

    SELECT RAISE(ABORT, 'Conflict identity, snapshots, temporal_comparison, and detected_at are immutable.')
    WHERE NEW.id <> OLD.id
       OR NEW.conflict_type <> OLD.conflict_type
       OR NEW.subject <> OLD.subject
       OR NEW.predicate <> OLD.predicate
       OR NEW.existing_memory_id <> OLD.existing_memory_id
       OR NEW.existing_fact_id <> OLD.existing_fact_id
       OR NEW.incoming_memory_id <> OLD.incoming_memory_id
       OR NEW.incoming_fact_id <> OLD.incoming_fact_id
       OR NEW.existing_fact_snapshot_json <> OLD.existing_fact_snapshot_json
       OR NEW.incoming_fact_snapshot_json <> OLD.incoming_fact_snapshot_json
       OR NEW.temporal_comparison_json <> OLD.temporal_comparison_json
       OR NEW.detected_at <> OLD.detected_at;

    SELECT RAISE(ABORT, 'Conflict status can only transition from open to a terminal state.')
    WHERE NEW.status NOT IN ('auto_resolved', 'manually_resolved', 'dismissed');

    SELECT RAISE(ABORT, 'Terminal conflict requires a matching resolution_decisions record.')
    WHERE NOT EXISTS (
        SELECT 1
        FROM resolution_decisions d
        WHERE d.conflict_id = NEW.id
          AND d.target_status = NEW.status
    );
END;

CREATE TRIGGER trg_conflicts_no_delete
BEFORE DELETE ON conflicts
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Conflict records are immutable audit history and cannot be deleted.');
END;

-- Decisions may attach only to OPEN conflicts and reference one of the two conflict facts.
CREATE TRIGGER trg_decisions_validate_insert
BEFORE INSERT ON resolution_decisions
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Resolution decision requires an existing OPEN conflict.')
    WHERE NOT EXISTS (
        SELECT 1 FROM conflicts c WHERE c.id = NEW.conflict_id AND c.status = 'open'
    );

    SELECT RAISE(ABORT, 'winning_fact_id must match existing_fact_id or incoming_fact_id.')
    WHERE NEW.winning_fact_id IS NOT NULL
      AND NEW.winning_fact_id NOT IN (
          SELECT existing_fact_id FROM conflicts WHERE id = NEW.conflict_id
          UNION
          SELECT incoming_fact_id FROM conflicts WHERE id = NEW.conflict_id
      );
END;

CREATE TRIGGER trg_decisions_no_update
BEFORE UPDATE ON resolution_decisions
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Resolution decisions are immutable and cannot be overwritten.');
END;

CREATE TRIGGER trg_decisions_no_delete
BEFORE DELETE ON resolution_decisions
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Resolution decisions are immutable and cannot be deleted.');
END;

-- Original memory provenance is write-once; facts allow only lifecycle and version transitions.
CREATE TRIGGER trg_memories_immutable_provenance
BEFORE UPDATE ON memories
FOR EACH ROW
WHEN NEW.id <> OLD.id
  OR NEW.original_text <> OLD.original_text
  OR NEW.created_at <> OLD.created_at
  OR NEW.source <> OLD.source
  OR (OLD.idempotency_key IS NOT NULL AND NEW.idempotency_key IS NOT OLD.idempotency_key)
BEGIN
    SELECT RAISE(ABORT, 'Memory provenance fields (id, original_text, created_at, source) are immutable.');
END;

CREATE TRIGGER trg_memories_no_delete
BEFORE DELETE ON memories
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Memory records cannot be deleted.');
END;

CREATE TRIGGER trg_facts_immutable_content
BEFORE UPDATE ON facts
FOR EACH ROW
WHEN NEW.id <> OLD.id
  OR NEW.memory_id <> OLD.memory_id
  OR NEW.fact_index <> OLD.fact_index
  OR NEW.subject <> OLD.subject
  OR NEW.subject_norm <> OLD.subject_norm
  OR NEW.predicate <> OLD.predicate
  OR NEW.predicate_norm <> OLD.predicate_norm
  OR NEW.value <> OLD.value
  OR NEW.valid_from IS NOT OLD.valid_from
  OR NEW.valid_until IS NOT OLD.valid_until
  OR NEW.temporal_start_json IS NOT OLD.temporal_start_json
  OR NEW.temporal_end_json IS NOT OLD.temporal_end_json
  OR NEW.confidence <> OLD.confidence
  OR NEW.intent <> OLD.intent
  OR NEW.evidence IS NOT OLD.evidence
  OR NEW.version <> OLD.version + 1
BEGIN
    SELECT RAISE(ABORT, 'Only status, is_ongoing, incremented version, and updated_at may mutate on facts.');
END;

CREATE TRIGGER trg_facts_no_delete
BEFORE DELETE ON facts
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'Extracted facts cannot be deleted.');
END;

CREATE TRIGGER trg_fact_status_history_no_update
BEFORE UPDATE ON fact_status_history
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'fact_status_history is append-only.');
END;

CREATE TRIGGER trg_fact_status_history_no_delete
BEFORE DELETE ON fact_status_history
FOR EACH ROW
BEGIN
    SELECT RAISE(ABORT, 'fact_status_history is append-only.');
END;
