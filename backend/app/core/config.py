"""Core storage configuration for MemoryMesh without dotenv or Gemini side effects."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = _REPO_ROOT / "data" / "memorymesh.db"


class StorageConfig(BaseModel):
    """Immutable configuration for local SQLite storage connections."""

    model_config = ConfigDict(frozen=True)

    database_path: Path | str = DEFAULT_DB_PATH
    wal_mode: bool = True
    synchronous: Literal["OFF", "NORMAL", "FULL", "EXTRA"] = "NORMAL"
    busy_timeout_ms: int = Field(default=5000, ge=0)

    @field_validator("database_path")
    @classmethod
    def _validate_database_path(cls, value: Path | str) -> Path | str:
        text = str(value).strip()
        if not text:
            raise ValueError("database_path cannot be empty or whitespace-only.")
        if text == ":memory:":
            return ":memory:"
        return Path(text)

    @property
    def is_in_memory(self) -> bool:
        """Return True when configured as an ephemeral in-memory SQLite database."""
        return self.database_path == ":memory:"

    def resolve_database_target(self) -> str:
        """Return the concrete path string or ':memory:' target for sqlite3.connect."""
        if self.is_in_memory:
            return ":memory:"
        return str(Path(self.database_path).expanduser().resolve())


def get_default_storage_config() -> StorageConfig:
    """Resolve storage configuration from environment or safe repo-local defaults."""
    env_path = os.getenv("MEMORYMESH_DB_PATH")
    if env_path is not None and env_path.strip():
        return StorageConfig(database_path=env_path.strip())
    return StorageConfig()
