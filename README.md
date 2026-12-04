# MemoryMesh

**Conflict-Aware Long-Term AI Memory**

MemoryMesh is a structured, temporal, and conflict-aware long-term memory backend and grounded question-answering system for AI applications.

---

## Project Overview

Conventional AI memory stores often append flat text snippets or embeddings without tracking validity periods, superseding updates, or contradictions. Over time, stale employers, expired locations, tentative ideas, and retracted statements pollute retrieval—causing assistants to hallucinate outdated facts or silently pick an arbitrary side of a contradiction.

MemoryMesh addresses this by treating every extracted claim as a structured, provenance-linked temporal record:

- **Preserves temporal context**: Represents exact timestamps, coarse month/year intervals, uncertainty, and ongoing state explicitly.
- **Detects and tracks conflicts**: Classifies updates, historical changes, duplicates, scoped/unscoped retractions, terminations, and open contradictions rather than silently overwriting history.
- **Generates strictly grounded answers**: Separates untrusted raw memory prose from authoritative structured fields, passes LLM-proposed claims through a deterministic `GroundingValidator`, and constructs final answers strictly from validated facts, explicit temporal caveats, and neutral open-conflict notices.

Intended users include AI assistant builders, enterprise workflow developers, and agent engineers who need auditable, inspectable memory rather than opaque vector-store recall.

---

## Architecture

MemoryMesh is structured across seven implemented backend stages:

1. **Memory Ingestion & Extraction (`app.memory`)**: Normalizes raw user memories via `MemoryIngestionService` and extracts typed `ExtractedFact` triples (`TemporalBound`, lifecycle `FactStatus`, `ClaimIntent`) via `FactExtractionService`.
2. **Temporal Reasoning (`app.temporal`)**: Compares intervals with explicit precision awareness (`TemporalPrecision.EXACT`, `MONTH`, `YEAR`, `UNKNOWN`) in `TemporalIntervalService`, distinguishing `DEFINITE` vs. `POSSIBLE` overlap without fabricating calendar precision.
3. **Conflict Detection & Resolution (`app.conflict`, `app.pipeline`)**: `ConflictDetectionService` detects chronological updates, historical transitions, duplicates, retractions, terminations, and contradictions using `PredicateRegistry`; `ConflictResolutionService` auto-resolves clear chronological/retraction transitions while keeping ambiguous contradictions `OPEN`; `ConflictPipelineService` orchestrates ingestion through resolution.
4. **Persistent Storage (`app.storage`, `app.services`)**: `SQLiteDatabase` and `SQLiteUnitOfWork` persist memories, facts, conflicts, resolution decisions, and append-only status history (`FactStatusEvent`) atomically with optimistic locking, coordinated by `PersistentMemoryService`.
5. **Conflict-Aware Retrieval (`app.retrieval`)**: `parse_retrieval_query` extracts subject, predicate, lexical, and temporal intent; `MemoryRetrievalService` queries SQLite read-only, expands connected conflict participants, and isolates `RETRACTED` facts into an audit-only pool.
6. **Ranking & Evidence Selection (`app.retrieval.ranking`, `app.intelligence.evidence`)**: Scores candidate temporality and relevance, classifies `RetrievalAnswerability` (`SUPPORTED_CURRENT`, `SUPPORTED_HISTORICAL`, `POSSIBLE_CURRENT`, `UNRESOLVED_CONTRADICTION`, insufficient support), and bridges results into `EvidenceBundle` via `EvidencePreparer`, quarantining raw text inside `UntrustedMemoryText`.
7. **Grounded Intelligence & Offline Evaluation (`app.intelligence`, `app.evaluation`)**:
   - `MemoryIntelligenceService` coordinates `QuestionAnalyzer`, `EvidencePreparer`, `PromptBuilder`, lazy `GeminiAnswerProvider`, mandatory deterministic `GroundingValidator`, and `DeterministicAnswerConstructor` to emit `GroundedAnswer`.
   - `BenchmarkRunner`, metrics (`51` structured metrics), sanitized JSON/Markdown reporters (`EvaluationReport`), regression comparison (`BaselineComparisonReport`), and an offline CLI (`python -m app.evaluation`) validate system behavior without calling live external APIs or mutating persistent user storage.

```mermaid
flowchart TD
    M["Raw Memory Input"] --> MI["1. MemoryIngestionService & FactExtractionService"]
    MI --> CP["2-3. TemporalIntervalService & ConflictPipelineService"]
    CP --> DB[("4. SQLiteDatabase / UnitOfWork")]

    Q["User Question & Bounded ConversationContext"] --> QA["QuestionAnalyzer"]
    QA --> RET["5-6. MemoryRetrievalService (Read-Only)"]
    DB -. read-only .-> RET
    RET --> EP["EvidencePreparer -> EvidenceBundle"]
    EP --> GATE{"use_llm and eligible subqueries?"}

    GATE -- "Yes" --> PB["PromptBuilder -> PromptBundle"]
    PB --> LLM["GeminiAnswerProvider / Offline Fake"]
    LLM --> GV["GroundingValidator"]
    GV --> DAC["DeterministicAnswerConstructor"]

    GATE -- "No / Provider Error Fallback" --> DAC
    DAC --> ANS["GroundedAnswer (Cited Claims, Temporal Caveats, Open Conflicts)"]

    EVAL["app.evaluation CLI (BenchmarkRunner + 51 Metrics + Reports + SHA-256 Manifest)"] -. exercises offline .-> QA
```

---

## Technology Stack

Only dependencies and components actually used in this repository are listed:

- **Language**: Python `>= 3.11` (verified on Python `3.12.13`; uses `typing.Self`, `enum.StrEnum`, and PEP 604 type unions)
- **Data Validation & Contracts**: Pydantic v2 (`pydantic>=2.0,<3.0`)
- **Database**: SQLite via Python standard-library `sqlite3`
- **LLM Integration**: Google GenAI SDK (`google-genai>=1.0`)
- **Environment Configuration**: `python-dotenv>=1.0`
- **Evaluation CLI**: Python standard-library `argparse`
- **Testing**: `pytest>=8.0`

---

## Installation (Windows)

From the repository root:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r backend\requirements.txt
```

Copy the safe environment template to `.env` if you plan to invoke live Gemini extraction or answer generation:

```cmd
copy .env.example .env
```

Edit `.env` and fill in your credentials (`.env` is gitignored and never read by offline evaluation commands):

- `GEMINI_API_KEY`: Your Google Gemini API key (leave blank if running offline tests/benchmarks only).
- `GEMINI_MODEL`: Target Gemini model name (defaults to `gemini-3.5-flash-lite` in `.env.example`).
- `MEMORYMESH_DB_PATH` *(optional)*: Override SQLite file location (defaults to `data/memorymesh.db`).

---

## Running Tests

Run the complete repository pytest suite from the repository root:

```cmd
.venv\Scripts\python.exe -m pytest -v
```

- **Current verified baseline**: **557 passed, 3 skipped** (560 collected).
- **Platform-specific skips**: On standard Windows accounts without symlink/Developer Mode or NTFS hard-link/junction privileges (`WinError 1314` / `WinError 5`), three alias-collision tests in [test_evaluation_cli.py](file:///E:/Projects/MemoryMesh/backend/tests/test_evaluation_cli.py) skip automatically (`test_symlink_collision_when_supported`, `test_real_os_hardlink_collision_when_supported`, and `test_windows_junction_collision_when_supported`). Hard-link detection (`os.samefile`) remains tested via monkeypatched fallback coverage in `test_fail_closed_input_collision_aliases_hardlink_junction_and_toctou`.
- **Intermittent timing note**: On fast Windows timer ticks, Stage 5 conflict ordering in `backend/tests/test_storage_repositories.py` (`ORDER BY c.detected_at ASC, c.id ASC`) can occasionally tie on wall-clock `detected_at`; rerunning `backend/tests/test_storage_repositories.py` passes cleanly.

---

## Evaluation CLI

The offline evaluation CLI lives under `app.evaluation` (run from repo root with `PYTHONPATH=backend`, or from inside `backend` without `PYTHONPATH`). All CLI benchmarks run offline using ephemeral SQLite databases and **never** call live Gemini (`--mode live_gemini` is explicitly rejected with exit code `2`) or touch `data/memorymesh.db`.

### Core CLI Commands (Windows CMD)

Set `PYTHONPATH=backend` once in your CMD session:

```cmd
set PYTHONPATH=backend
```

Display help and version:

```cmd
.venv\Scripts\python.exe -m app.evaluation --help
```

Validate the built-in 21-case suite across all 17 categories:

```cmd
.venv\Scripts\python.exe -m app.evaluation validate --suite builtin --require-all-categories
```

List all benchmark cases (supports `--category`, `--tag`, and `--format table|json`):

```cmd
.venv\Scripts\python.exe -m app.evaluation list-cases
```

Run a single passing benchmark case in offline fake mode:

```cmd
.venv\Scripts\python.exe -m app.evaluation run --case curr_01_single_employer --mode offline_fake
```

Run the complete 21-case offline benchmark with repeat-run determinism checks:

```cmd
.venv\Scripts\python.exe -m app.evaluation run --repeat 2
```

> Note: Running the full built-in suite in `offline_fake` mode returns exit code `1` (`REGRESSION_OR_QUALITY_FAILURE`) because of the documented `adv_02_cross_subquery_and_prose` expected-outcome mismatch (`20/21` exact match; see **Benchmark Transparency** below).

Save JSON/Markdown/manifest artifact bundles and compare against a baseline:

```cmd
.venv\Scripts\python.exe -m app.evaluation run --case curr_01_single_employer --mode offline_fake --format json --output-dir artifacts\baseline_curr01
.venv\Scripts\python.exe -m app.evaluation run --case curr_01_single_employer --mode offline_fake --baseline artifacts\baseline_curr01\report.json --output-dir artifacts\current_curr01
.venv\Scripts\python.exe -m app.evaluation compare --baseline artifacts\baseline_curr01\report.json --current artifacts\current_curr01\report.json
```

### Offline Modes & Exit Codes

- **`offline_fake` (default)**: Executes the real retrieval, evidence, prompt-building, validation, and answer-construction pipeline against a deterministic scripted provider simulating grounded claims, adversarial injection attempts, partial-coverage overclaims, and typed provider failures.
- **`deterministic_no_llm`**: Skips LLM proposal generation entirely (`use_llm=False` / forbidden provider factory) to verify pure deterministic retrieval, conflict preservation, and fallback answer rendering with zero provider calls (`7/21` exact match on the 21-case suite because 14 cases expect LLM calls).
- **Exit codes**:
  - `0`: Success (all quality, determinism, DB integrity, and compatibility checks passed).
  - `1`: Quality mismatch, determinism divergence, or compatible baseline regression.
  - `2`: Invalid CLI arguments or threshold flags.
  - `3`: Incompatible baseline (`dataset_id`, `dataset_version`, `run_mode`, case set, or schema mismatch).
  - `4`: Input, file collision, or I/O error.
  - `5`: Unexpected execution failure, database mutation, or unverified database snapshot (highest execution precedence).
  - `130`: Interrupted (`KeyboardInterrupt`).

---

## Benchmark Transparency

Metrics verified on the built-in suite (`memorymesh-stage7-core v1.0.0`) under `--mode offline_fake --repeat 2`:

| Check | Verified Result | Notes |
|---|---|---|
| Built-in benchmark cases | **21** cases across **17** categories | Covers factual, temporal, comparative, follow-up, conflicts, retractions, partial coverage, adversarial injection, and provider failures |
| Case execution succeeded | **21 / 21** (`0` unexpected failures) | Isolated temporary SQLite DB per case |
| Exact expected outcome matches | **20 / 21** (`95.24%`) | `adv_02_cross_subquery_and_prose` is the sole mismatch |
| Persistent database mutations | **0** cases (`all_cases_verified=true`) | `data/memorymesh.db` untouched (`0` inserted/deleted/updated rows) |
| Determinism consistency (`repeat=2`) | **21 / 21** (`100%`) | `determinism_consistency_rate = 1.0` |

**Known `adv_02_cross_subquery_and_prose` Mismatch**:
In `adv_02_cross_subquery_and_prose`, two facts (`works_at: NovaTech` and `lives_in: Seattle`) live inside the same `MemoryRecord`. During multi-part query retrieval for subquery `0` (`Where do I work?`), Stage 6 retrieval returns both co-located facts, so `GroundingValidator` rejects adversarial Claim `0` with `unsupported_subject_or_predicate` before the `cross_subquery_citation` check triggers. Both adversarial claims are still blocked cleanly (`ALL_ELIGIBLE_CLAIMS_REJECTED`, `0` citations, `0` leaked prose), while the case’s strict expected-reason assertion produces a mismatch (`20/21`) and CLI exit code `1`.

---

## Limitations

- **Controlled synthetic benchmarks**: Evaluation metrics measure deterministic regression and grounding properties on synthetic fixtures; they are not live-LLM accuracy scores on open-domain corpora.
- **Deterministic rule-based NLP in planning/parsing**: Query decomposition, pronoun follow-ups, temporal parsing, and validator statement checks use deterministic rules rather than statistical parsers; unconstrained conversational phrasings outside supported patterns conservative-fallback to insufficient support or caveats.
- **Offline CLI scope**: The CLI validates and benchmarks deterministic and scripted modes (`offline_fake`, `deterministic_no_llm`); live Gemini API calls occur only when calling `FactExtractionService` or `MemoryIntelligenceService` directly with valid `.env` credentials.
- **No REST server or web UI yet**: `backend/app/api/` and `frontend/` are currently empty scaffolding directories; interaction is via Python services and the evaluation CLI.

---

## Project Status

- **Implemented & tested**: Core memory/temporal/conflict engines (Stages 1–4), SQLite persistence & service layer (Stage 5), conflict-aware retrieval & ranking (Stage 6), grounded QA service (`MemoryIntelligenceService` + `GroundingValidator` + `DeterministicAnswerConstructor`, Stage 7.1–7.2), and offline benchmark runner, 51-metric engine, sanitized reporting, regression comparator, and CLI (Stage 7.3).
- **Not claimed**: Production web deployment, REST/GraphQL endpoints, frontend UI, or automated real-world LLM evaluation.
