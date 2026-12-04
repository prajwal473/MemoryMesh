"""Injectable answer-generation protocol and lazy Google Gemini provider."""

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Protocol

from pydantic import ValidationError

from app.intelligence.models import (
    AnswerGenerationRequest,
    ProposedAnswerPayload,
    ProviderResponseMetadata,
)

_ENV_LOADED = False
_GEMINI_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{8,}")


class AnswerGenerationError(Exception):
    """Base domain exception raised when structured answer generation fails."""


class AnswerProviderConfigError(AnswerGenerationError):
    """Raised when required provider model, key, or configuration is invalid."""


class AnswerProviderAuthError(AnswerGenerationError):
    """Raised when the provider rejects authentication credentials."""


class AnswerProviderRateLimitError(AnswerGenerationError):
    """Raised when the provider rate limit or quota is exhausted."""


class AnswerProviderNetworkError(AnswerGenerationError):
    """Raised when network communication with the provider fails."""


class AnswerProviderTimeoutError(AnswerProviderNetworkError):
    """Raised when the provider request exceeds its configured timeout."""


class AnswerProviderServerError(AnswerProviderNetworkError):
    """Raised when the upstream provider returns a 5xx server error."""


class AnswerProviderResponseError(AnswerGenerationError):
    """Raised when provider output is empty, safety-blocked, truncated, or schema-invalid."""


class AnswerGeneratorProtocol(Protocol):
    """Injectable structural contract implemented by GeminiAnswerProvider and test fakes."""

    def generate(self, request: AnswerGenerationRequest) -> ProposedAnswerPayload:
        """Propose structured claims from a grounded AnswerGenerationRequest."""


def _sanitize_secret(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove any API key tokens from diagnostic error text."""
    sanitized = _GEMINI_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    for secret in secrets:
        cleaned = secret.strip()
        if cleaned:
            sanitized = sanitized.replace(cleaned, "[REDACTED_API_KEY]")
    return sanitized


def _contains_secret(text: str, secrets: Sequence[str] = ()) -> bool:
    """Return True when ``text`` contains a Gemini key pattern or any known secret."""
    if _GEMINI_KEY_PATTERN.search(text):
        return True
    return any(bool(s.strip()) and s.strip() in text for s in secrets)


def _discover_dotenv_path(find_dotenv_fn: Any) -> Path | None:
    cwd_match = find_dotenv_fn(usecwd=True)
    if cwd_match:
        return Path(cwd_match)
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".env"
        if candidate.is_file():
            return candidate
    return None


def _ensure_env_loaded() -> None:
    """Lazily import python-dotenv and load .env once without overriding env vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    from dotenv import find_dotenv, load_dotenv

    dotenv_path = _discover_dotenv_path(find_dotenv)
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    _ENV_LOADED = True


def _is_auth_exception(exc: BaseException) -> bool:
    return any(
        getattr(cls, "__module__", "").startswith("google.auth")
        for cls in type(exc).__mro__
    )


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    for cls in type(exc).__mro__:
        cls_name = cls.__name__.lower()
        cls_mod = getattr(cls, "__module__", "")
        if "timeout" in cls_name and (
            cls_mod.startswith(("httpx", "httpcore", "urllib", "socket", "asyncio"))
            or cls_mod == "builtins"
        ):
            return True
    msg = str(exc).lower()
    return "timed out" in msg or "deadline exceeded" in msg


def _is_network_exception(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(
        getattr(cls, "__module__", "").startswith(
            ("httpx", "httpcore", "requests", "urllib", "socket", "ssl")
        )
        for cls in type(exc).__mro__
    )


def _extract_block_reason(response: Any) -> str | None:
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is None:
        return None
    reason = getattr(prompt_feedback, "block_reason", None)
    if reason is None:
        return None
    reason_str = str(getattr(reason, "value", reason)).strip()
    if not reason_str or reason_str.upper() == "BLOCK_REASON_UNSPECIFIED":
        return None
    return reason_str


def _extract_non_stop_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return None
    reason_str = str(getattr(reason, "value", reason)).strip()
    if not reason_str or reason_str.upper() in {"STOP", "FINISH_REASON_UNSPECIFIED"}:
        return None
    return reason_str


class GeminiAnswerProvider:
    """Lazy Google Gemini structured answer-proposal provider implementing AnswerGeneratorProtocol."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        if type(timeout_seconds) is bool or not isinstance(timeout_seconds, (int, float)):
            raise TypeError("timeout_seconds must be a finite positive number.")
        if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
            raise ValueError("timeout_seconds must be a finite positive number.")
        self._api_key = api_key
        self._model = model
        self._client = client
        self._timeout_seconds = float(timeout_seconds)

    @property
    def timeout_milliseconds(self) -> int:
        """Return configured request timeout in integer milliseconds for Gemini HttpOptions."""
        return max(1, int(round(self._timeout_seconds * 1000.0)))

    def _resolve_model(self) -> str:
        if self._model is not None:
            model = self._model
        else:
            _ensure_env_loaded()
            model = os.getenv("GEMINI_MODEL")

        if not model or not model.strip():
            raise AnswerProviderConfigError(
                "GEMINI_MODEL environment variable is not configured."
            )
        return model.strip()

    def _resolve_api_key(self) -> str | None:
        if self._api_key is not None:
            return self._api_key
        _ensure_env_loaded()
        return os.getenv("GEMINI_API_KEY")

    def _active_secrets(self) -> tuple[str, ...]:
        """Collect resolved explicit and environment API keys solely for redaction."""
        candidates: list[str] = []
        if self._api_key is not None and self._api_key.strip():
            candidates.append(self._api_key.strip())
        env_key = os.getenv("GEMINI_API_KEY")
        if env_key and env_key.strip():
            candidates.append(env_key.strip())
        return tuple(dict.fromkeys(candidates))

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._resolve_api_key()
        if not api_key or not api_key.strip():
            raise AnswerProviderConfigError(
                "GEMINI_API_KEY environment variable is not configured."
            )

        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(timeout=self.timeout_milliseconds),
        )
        return self._client

    def generate(self, request: AnswerGenerationRequest) -> ProposedAnswerPayload:
        """Execute one structured Gemini generation call and validate ProposedAnswerPayload."""
        if not isinstance(request, AnswerGenerationRequest):
            raise TypeError("request must be an AnswerGenerationRequest instance.")

        model_name = self._resolve_model()
        client = self._get_client()
        secrets = self._active_secrets()

        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=request.prompt.system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ProposedAnswerPayload,
            http_options=types.HttpOptions(timeout=self.timeout_milliseconds),
        )

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=request.prompt.user_payload_json,
                config=config,
            )
        except errors.APIError as exc:
            mapped = self._map_api_error(exc, errors_mod=errors, secrets=secrets)
            if _contains_secret(str(exc), secrets):
                raise mapped from None
            raise mapped from exc
        except Exception as exc:
            exc_has_secret = _contains_secret(str(exc), secrets)
            cause = None if exc_has_secret else exc
            if _is_auth_exception(exc):
                raise AnswerProviderAuthError(
                    _sanitize_secret(
                        "Gemini API credential validation failed.",
                        secrets,
                    )
                ) from cause
            if _is_timeout_exception(exc):
                raise AnswerProviderTimeoutError(
                    f"Gemini API request timed out after {self._timeout_seconds}s."
                ) from cause
            if _is_network_exception(exc):
                raise AnswerProviderNetworkError(
                    _sanitize_secret(
                        f"Network error while communicating with Gemini API: {exc}",
                        secrets,
                    )
                ) from cause
            raise AnswerGenerationError(
                _sanitize_secret(
                    f"Unexpected Gemini provider error: {exc}",
                    secrets,
                )
            ) from cause

        return self._parse_response(response)

    def _map_api_error(
        self,
        exc: Any,
        *,
        errors_mod: Any,
        secrets: Sequence[str] = (),
    ) -> AnswerGenerationError:
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(getattr(exc, "message", "") or "")
        details_text = str(getattr(exc, "details", "") or "")
        combined_lower = _sanitize_secret(
            f"{message} {details_text}".lower(), secrets
        )
        combined_upper = _sanitize_secret(
            f"{status} {message} {details_text}".upper(), secrets
        )

        if code in (401, 403) or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
            return AnswerProviderAuthError("Gemini API authentication failed.")

        if code == 400 and (
            "api key" in combined_lower
            or "api_key" in combined_lower
            or "API_KEY_INVALID" in combined_upper
        ):
            return AnswerProviderAuthError("Gemini API key is invalid or rejected.")

        if code == 404 or status == "NOT_FOUND" or (code == 400 and "model" in combined_lower):
            return AnswerProviderConfigError(
                f"Configured Gemini model is invalid or unavailable (HTTP {code})."
            )

        if code == 429 or status == "RESOURCE_EXHAUSTED":
            return AnswerProviderRateLimitError(
                "Gemini API rate limit or quota exceeded."
            )

        if code in (408, 504) or status == "DEADLINE_EXCEEDED" or "timeout" in combined_lower:
            return AnswerProviderTimeoutError(
                f"Gemini API request timed out (HTTP {code})."
            )

        server_err_cls = getattr(errors_mod, "ServerError", None)
        if (
            server_err_cls is not None and isinstance(exc, server_err_cls)
        ) or (isinstance(code, int) and code >= 500):
            return AnswerProviderServerError(
                f"Gemini API upstream server error (HTTP {code})."
            )

        return AnswerGenerationError(
            _sanitize_secret(
                f"Gemini API request failed (HTTP {code}).",
                secrets,
            )
        )

    def _parse_response(self, response: Any) -> ProposedAnswerPayload:
        if response is None:
            raise AnswerProviderResponseError("Gemini returned no response.")

        block_reason = _extract_block_reason(response)
        if block_reason is not None:
            raise AnswerProviderResponseError(
                f"Gemini response blocked by safety/prompt filter ({block_reason})."
            )

        finish_reason = _extract_non_stop_finish_reason(response)
        if finish_reason is not None:
            upper_reason = finish_reason.upper()
            if upper_reason in {"MAX_TOKENS", "LENGTH"}:
                raise AnswerProviderResponseError(
                    f"Gemini response truncated before completion (finish_reason={finish_reason})."
                )
            if upper_reason in {
                "SAFETY",
                "RECITATION",
                "BLOCKLIST",
                "PROHIBITED_CONTENT",
                "SPII",
                "IMAGE_SAFETY",
            }:
                raise AnswerProviderResponseError(
                    f"Gemini candidate blocked (finish_reason={finish_reason})."
                )
            raise AnswerProviderResponseError(
                f"Gemini response did not finish cleanly (finish_reason={finish_reason})."
            )

        raw_text = getattr(response, "text", None)
        parsed = getattr(response, "parsed", None)

        try:
            if isinstance(raw_text, str) and raw_text.strip():
                return ProposedAnswerPayload.model_validate_json(raw_text)

            if isinstance(parsed, ProposedAnswerPayload):
                return ProposedAnswerPayload.model_validate(parsed.model_dump())

            if isinstance(parsed, dict):
                return ProposedAnswerPayload.model_validate(parsed)

            if isinstance(parsed, str) and parsed.strip():
                return ProposedAnswerPayload.model_validate_json(parsed)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            if finish_reason is not None:
                raise AnswerProviderResponseError(
                    f"Gemini response incomplete or schema-invalid (finish_reason={finish_reason})."
                ) from exc
            raise AnswerProviderResponseError(
                "Gemini response was malformed JSON or failed ProposedAnswerPayload validation."
            ) from exc

        if finish_reason is not None:
            raise AnswerProviderResponseError(
                f"Gemini response incomplete or empty (finish_reason={finish_reason})."
            )

        raise AnswerProviderResponseError(
            "Gemini returned an empty or unreadable structured response."
        )

    @staticmethod
    def build_success_metadata(model_name: str | None) -> ProviderResponseMetadata:
        """Create sanitized metadata for a completed GeminiAnswerProvider call."""
        return ProviderResponseMetadata(
            provider_name="gemini",
            model_name=model_name,
            used_fallback=False,
        )
