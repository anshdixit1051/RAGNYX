"""Centralized configuration for the LangGraph + Streamlit chatbot."""

from dataclasses import dataclass, field
import logging
import os
import re
import secrets
from dotenv import load_dotenv

load_dotenv()

_LOGGER = logging.getLogger(__name__)
_DEV_FALLBACK_SIGNING_KEY = secrets.token_hex(32)
_MIN_PROD_SECRET_LENGTH = 32
_PLACEHOLDER_SECRETS = frozenset(
    {
        "changeme",
        "change_me",
        "replace_me",
        "secret",
        "test",
        "your_session_signing_secret_here",
        "your-session-signing-secret-here",
        "session_signing_secret",
    }
)
_VALID_COOKIE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_DEV_WARNING_EMITTED = False


class ConfigurationError(ValueError):
    """Raised when required application security configuration is missing or invalid."""


def _resolve_app_env() -> str:
    raw = os.getenv("APP_ENV", "").strip().lower()
    if raw in ("prod", "production"):
        return "production"
    if raw in ("dev", "development"):
        return "development"
    if raw in ("test", "testing"):
        return "test"
    if raw:
        return raw
    if os.getenv("PYTEST_CURRENT_TEST"):
        return "test"
    return "development"

_SECRET_VALUE_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{16,}"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-_.~+/=]{12,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s,;\"']{6,}"),
]


def _parse_csv(raw: str, default: list[str]) -> list[str]:
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items if items else default


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact API keys, tokens, and configured secret strings from logs or error messages."""
    redacted = str(text or "")
    candidates: list[str] = []
    for env_var in ("GOOGLE_API_KEY", "LANGCHAIN_API_KEY", "SESSION_SIGNING_SECRET"):
        val = os.getenv(env_var, "")
        if val and len(val) >= 6:
            candidates.append(val)
    if _DEV_FALLBACK_SIGNING_KEY:
        candidates.append(_DEV_FALLBACK_SIGNING_KEY)
    for item in extra_secrets or []:
        if item and len(item) >= 6:
            candidates.append(item)

    for secret in sorted(set(candidates), key=len, reverse=True):
        redacted = redacted.replace(secret, "[REDACTED_SECRET]")

    for pattern in _SECRET_VALUE_PATTERNS:
        if pattern.groups:
            redacted = pattern.sub(r"\1[REDACTED_SECRET]", redacted)
        else:
            redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_env: str = field(default_factory=_resolve_app_env)
    google_api_key: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""),
        repr=False,
    )
    session_signing_secret: str = field(
        default_factory=lambda: os.getenv("SESSION_SIGNING_SECRET", "").strip(),
        repr=False,
    )
    session_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("SESSION_TTL_SECONDS", "86400"))
    )
    session_rotation_interval_seconds: int = field(
        default_factory=lambda: int(os.getenv("SESSION_ROTATION_INTERVAL_SECONDS", "43200"))
    )
    session_cookie_name: str = field(
        default_factory=lambda: os.getenv("SESSION_COOKIE_NAME", "ragnyx_session").strip()
    )
    session_cookie_secure: str = field(
        default_factory=lambda: os.getenv("SESSION_COOKIE_SECURE", "auto").strip().lower()
    )
    trust_proxy_headers: bool = field(
        default_factory=lambda: os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true"
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")
    )
    fallback_models: list[str] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("FALLBACK_MODELS", "gemini-3.1-flash-lite"),
            ["gemini-3.1-flash-lite"],
        )
    )
    llm_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT", "25")))
    llm_max_retries: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "1"))
    )
    llm_max_output_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096"))
    )
    max_tool_iterations: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_ITERATIONS", "5"))
    )
    max_parallel_tool_calls: int = field(
        default_factory=lambda: int(os.getenv("MAX_PARALLEL_TOOL_CALLS", "5"))
    )
    tool_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("TOOL_TIMEOUT_SECONDS", "15"))
    )

    # RAG settings
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    )
    chroma_collection_name: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "chatbot_documents")
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "150"))
    )
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))
    rag_min_relevance: float = field(
        default_factory=lambda: float(os.getenv("RAG_MIN_RELEVANCE", "0.25"))
    )
    rag_rerank_enabled: bool = field(
        default_factory=lambda: os.getenv("RAG_RERANK_ENABLED", "true").lower() == "true"
    )
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    )
    max_chunks_per_document: int = field(
        default_factory=lambda: int(os.getenv("MAX_CHUNKS_PER_DOCUMENT", "500"))
    )

    # Persistence
    sqlite_db_path: str = field(
        default_factory=lambda: os.getenv("SQLITE_DB_PATH", "chatbot.db")
    )

    # MCP (Model Context Protocol) integration — optional, disabled by default
    mcp_enabled: bool = field(
        default_factory=lambda: os.getenv("MCP_ENABLED", "false").lower() == "true"
    )
    mcp_config_path: str = field(
        default_factory=lambda: os.getenv("MCP_CONFIG_PATH", "mcp_servers.json")
    )
    mcp_servers_json: str = field(
        default_factory=lambda: os.getenv("MCP_SERVERS_JSON", ""),
        repr=False,
    )
    mcp_connect_timeout: float = field(
        default_factory=lambda: float(os.getenv("MCP_CONNECT_TIMEOUT", "10"))
    )
    mcp_call_timeout: float = field(
        default_factory=lambda: float(os.getenv("MCP_CALL_TIMEOUT", "15"))
    )
    mcp_allowed_servers: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("MCP_ALLOWED_SERVERS", ""), [])
    )
    mcp_allowed_commands: list[str] = field(
        default_factory=lambda: _parse_csv(
            os.getenv(
                "MCP_ALLOWED_COMMANDS",
                "python,python3,python.exe,npx,npx.cmd,node,node.exe,uvx,uvx.exe,uv,uv.exe",
            ),
            ["python", "python3", "python.exe", "npx", "npx.cmd", "node", "node.exe", "uvx", "uvx.exe", "uv", "uv.exe"],
        )
    )
    mcp_allow_localhost_http: bool = field(
        default_factory=lambda: os.getenv("MCP_ALLOW_LOCALHOST_HTTP", "true").lower() == "true"
    )


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()


def _is_placeholder_secret(secret: str) -> bool:
    lowered = secret.strip().lower()
    return (
        lowered in _PLACEHOLDER_SECRETS
        or lowered.startswith("your_")
        or lowered.startswith("your-")
    )


def validate_signing_secret(settings: Settings | None = None) -> str:
    """Validate and return the effective session signing secret.

    In production (`APP_ENV=production`), `SESSION_SIGNING_SECRET` is strictly required,
    must not be a placeholder, and must be at least 32 characters.
    In development/test modes, explicit secrets are preferred; an ephemeral process-local
    key is used only when `app_env` is explicitly non-production.
    """
    global _DEV_WARNING_EMITTED
    cfg = settings or get_settings()
    env_mode = (cfg.app_env or "").strip().lower()
    if env_mode not in ("production", "development", "test"):
        raise ConfigurationError(
            f"Unsupported APP_ENV {cfg.app_env!r}. Use 'production', 'development', or 'test'."
        )

    secret = (cfg.session_signing_secret or "").strip()
    if env_mode == "production":
        if not secret:
            raise ConfigurationError(
                "SESSION_SIGNING_SECRET is required when APP_ENV=production. "
                "Generate a strong secret with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(32))\" "
                "and set SESSION_SIGNING_SECRET in your .env or environment."
            )
        if _is_placeholder_secret(secret):
            raise ConfigurationError(
                "SESSION_SIGNING_SECRET cannot use a placeholder value in production. "
                "Generate a unique secret with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(32))\"."
            )
        if len(secret) < _MIN_PROD_SECRET_LENGTH:
            raise ConfigurationError(
                f"SESSION_SIGNING_SECRET must be at least {_MIN_PROD_SECRET_LENGTH} characters "
                "when APP_ENV=production."
            )
        return secret

    if secret:
        if env_mode == "development" and (_is_placeholder_secret(secret) or len(secret) < _MIN_PROD_SECRET_LENGTH):
            _LOGGER.warning(
                "APP_ENV=development: SESSION_SIGNING_SECRET is shorter than %d chars or uses a placeholder; "
                "use a 32+ char random secret before switching to production.",
                _MIN_PROD_SECRET_LENGTH,
            )
        return secret

    if env_mode == "development" and not _DEV_WARNING_EMITTED:
        _LOGGER.warning(
            "APP_ENV=development: SESSION_SIGNING_SECRET is not set; using an ephemeral "
            "process-local key (sessions will invalidate on server restart)."
        )
        _DEV_WARNING_EMITTED = True
    return _DEV_FALLBACK_SIGNING_KEY


def validate_startup_config(settings: Settings | None = None) -> Settings:
    """Validate critical security & session settings at application startup."""
    cfg = settings or get_settings()
    validate_signing_secret(cfg)

    if cfg.session_ttl_seconds < 60:
        raise ConfigurationError("SESSION_TTL_SECONDS must be at least 60 seconds.")
    if cfg.session_rotation_interval_seconds < 0:
        raise ConfigurationError("SESSION_ROTATION_INTERVAL_SECONDS cannot be negative.")
    if not _VALID_COOKIE_NAME_RE.match(cfg.session_cookie_name or ""):
        raise ConfigurationError(
            "SESSION_COOKIE_NAME must be 1-64 characters of [A-Za-z0-9_.-]."
        )
    if cfg.session_cookie_secure not in ("auto", "true", "false"):
        raise ConfigurationError(
            "SESSION_COOKIE_SECURE must be 'auto', 'true', or 'false'."
        )
    if cfg.app_env == "production" and cfg.session_cookie_secure == "false":
        _LOGGER.warning(
            "APP_ENV=production with SESSION_COOKIE_SECURE=false disables the Secure cookie flag; "
            "serve behind HTTPS with SESSION_COOKIE_SECURE=auto or true."
        )
    return cfg
