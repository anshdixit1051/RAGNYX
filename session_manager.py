"""Persistent SQLite-backed session store and versioned HMAC-SHA256 session tokens."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any

from config import Settings, get_settings, validate_signing_secret
from rag_pipeline import is_valid_owner_id

_TOKEN_VERSION = 1
_MAX_CLOCK_SKEW_SECONDS = 30


@dataclass(frozen=True)
class SessionTokenClaims:
    """Verified claims decoded from a versioned HMAC-SHA256 session token."""

    version: int
    session_id: str
    owner_id: str
    token_id: str
    issued_at: int
    expires_at: int


@dataclass(frozen=True)
class SessionRecord:
    """Server-side persistent session metadata stored in SQLite."""

    session_id: str
    owner_id: str
    token_id: str
    created_at: int
    last_seen_at: int
    expires_at: int
    rotated_from: str | None = None
    revoked_at: int | None = None


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def issue_session_token(
    owner_id: str,
    *,
    session_id: str = "",
    token_id: str = "",
    ttl_seconds: int | None = None,
    now: float | None = None,
    settings: Settings | None = None,
) -> str:
    """Mint a versioned, expirable HMAC-SHA256 session token."""
    cleaned_owner = (owner_id or "").strip()
    if not cleaned_owner:
        raise ValueError("owner_id cannot be empty when issuing a session token.")

    cfg = settings or get_settings()
    secret = validate_signing_secret(cfg)
    iat = int(time.time() if now is None else now)
    ttl = int(cfg.session_ttl_seconds if ttl_seconds is None else ttl_seconds)
    exp = iat + max(1, ttl)
    jti = (token_id or "").strip() or secrets.token_hex(16)

    payload: dict[str, Any] = {
        "v": _TOKEN_VERSION,
        "sid": cleaned_owner,
        "jti": jti,
        "iat": iat,
        "exp": exp,
    }
    if session_id:
        payload["s"] = str(session_id)

    encoded_payload = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    )
    signing_input = f"v{_TOKEN_VERSION}.{encoded_payload}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()
    return f"v{_TOKEN_VERSION}.{encoded_payload}.{sig}"


def parse_and_verify_session_token(
    token: str,
    *,
    now: float | None = None,
    settings: Settings | None = None,
) -> SessionTokenClaims | None:
    """Verify signature, structure, and expiration of a versioned session token."""
    if not isinstance(token, str):
        return None
    raw = token.strip()
    parts = raw.split(".")
    if len(parts) != 3:
        return None
    version_tag, encoded_payload, provided_sig = parts
    if version_tag != f"v{_TOKEN_VERSION}" or not encoded_payload or not provided_sig:
        return None

    cfg = settings or get_settings()
    secret = validate_signing_secret(cfg)
    signing_input = f"{version_tag}.{encoded_payload}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, provided_sig):
        return None

    try:
        decoded = _b64url_decode(encoded_payload)
        payload = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None
    if payload.get("v") != _TOKEN_VERSION:
        return None

    owner_id = payload.get("sid")
    token_id = payload.get("jti")
    session_id = payload.get("s", "")
    iat = payload.get("iat")
    exp = payload.get("exp")

    if not isinstance(owner_id, str) or not owner_id.strip():
        return None
    if not isinstance(token_id, str) or not token_id.strip():
        return None
    if not isinstance(session_id, str):
        return None
    if isinstance(iat, bool) or not isinstance(iat, int):
        return None
    if isinstance(exp, bool) or not isinstance(exp, int):
        return None

    current_ts = int(time.time() if now is None else now)
    if iat > current_ts + _MAX_CLOCK_SKEW_SECONDS:
        return None
    if exp <= current_ts:
        return None

    return SessionTokenClaims(
        version=_TOKEN_VERSION,
        session_id=session_id,
        owner_id=owner_id,
        token_id=token_id,
        issued_at=iat,
        expires_at=exp,
    )


class SessionStore:
    """Thread-safe SQLite store managing server-side session records and revocation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self.ensure_schema()

    def _get_conn(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                db_path = Path(self.settings.sqlite_db_path)
                if db_path.parent and str(db_path.parent) not in ("", "."):
                    db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    database=str(db_path),
                    check_same_thread=False,
                    timeout=30.0,
                    isolation_level=None,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout = 30000")
                self._conn = conn
            return self._conn

    def ensure_schema(self) -> None:
        """Idempotently create the additive ragnyx_sessions table without altering LangGraph tables."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ragnyx_sessions (
                    session_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    token_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    last_seen_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    rotated_from TEXT,
                    revoked_at INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ragnyx_sessions_owner_id ON ragnyx_sessions(owner_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ragnyx_sessions_expires_at ON ragnyx_sessions(expires_at)"
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    @staticmethod
    def _row_to_record(row: sqlite3.Row | None) -> SessionRecord | None:
        if row is None:
            return None
        return SessionRecord(
            session_id=str(row["session_id"]),
            owner_id=str(row["owner_id"]),
            token_id=str(row["token_id"]),
            created_at=int(row["created_at"]),
            last_seen_at=int(row["last_seen_at"]),
            expires_at=int(row["expires_at"]),
            rotated_from=row["rotated_from"],
            revoked_at=row["revoked_at"],
        )

    def create_session(
        self,
        *,
        now: float | None = None,
        ttl_seconds: int | None = None,
    ) -> tuple[SessionRecord, str]:
        """Generate a new cryptographic session & owner identity and persist it in SQLite."""
        current_ts = int(time.time() if now is None else now)
        ttl = int(self.settings.session_ttl_seconds if ttl_seconds is None else ttl_seconds)
        expires_at = current_ts + max(1, ttl)
        session_id = f"sid_{secrets.token_urlsafe(24)}"
        owner_id = f"sess_{secrets.token_urlsafe(16)}"
        token_id = secrets.token_hex(16)

        token = issue_session_token(
            owner_id,
            session_id=session_id,
            token_id=token_id,
            ttl_seconds=ttl,
            now=current_ts,
            settings=self.settings,
        )

        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO ragnyx_sessions (
                        session_id, owner_id, token_id, created_at,
                        last_seen_at, expires_at, rotated_from, revoked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (session_id, owner_id, token_id, current_ts, current_ts, expires_at),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        record = SessionRecord(
            session_id=session_id,
            owner_id=owner_id,
            token_id=token_id,
            created_at=current_ts,
            last_seen_at=current_ts,
            expires_at=expires_at,
        )
        return record, token

    def get_session(self, session_id: str) -> SessionRecord | None:
        if not session_id:
            return None
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM ragnyx_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_record(row)

    def validate_token(
        self,
        token: str,
        *,
        now: float | None = None,
        touch: bool = True,
    ) -> SessionRecord | None:
        """Verify HMAC token and active SQLite session record; fail closed on mismatch/revocation/expiry."""
        current_ts = int(time.time() if now is None else now)
        claims = parse_and_verify_session_token(token, now=current_ts, settings=self.settings)
        if claims is None:
            return None
        if not claims.session_id or not is_valid_owner_id(claims.owner_id):
            return None

        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM ragnyx_sessions WHERE session_id = ?",
                (claims.session_id,),
            ).fetchone()
            record = self._row_to_record(row)
            if record is None:
                return None
            if record.revoked_at is not None:
                return None
            if record.expires_at <= current_ts:
                return None
            if not hmac.compare_digest(record.owner_id, claims.owner_id):
                return None
            if not hmac.compare_digest(record.token_id, claims.token_id):
                return None

            if touch and current_ts > record.last_seen_at:
                conn.execute(
                    "UPDATE ragnyx_sessions SET last_seen_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                    (current_ts, record.session_id),
                )
                record = SessionRecord(
                    session_id=record.session_id,
                    owner_id=record.owner_id,
                    token_id=record.token_id,
                    created_at=record.created_at,
                    last_seen_at=current_ts,
                    expires_at=record.expires_at,
                    rotated_from=record.rotated_from,
                    revoked_at=record.revoked_at,
                )
            return record

    def should_rotate(self, record: SessionRecord, *, now: float | None = None) -> bool:
        interval = int(self.settings.session_rotation_interval_seconds)
        if interval <= 0:
            return False
        current_ts = int(time.time() if now is None else now)
        return (current_ts - record.created_at) >= interval

    def rotate_session(
        self,
        old_token: str,
        *,
        now: float | None = None,
        ttl_seconds: int | None = None,
    ) -> tuple[SessionRecord, str] | None:
        """Atomically rotate session_id & token_id while preserving owner_id and revoking old session."""
        current_ts = int(time.time() if now is None else now)
        claims = parse_and_verify_session_token(old_token, now=current_ts, settings=self.settings)
        if claims is None or not claims.session_id or not is_valid_owner_id(claims.owner_id):
            return None

        ttl = int(self.settings.session_ttl_seconds if ttl_seconds is None else ttl_seconds)
        new_expires_at = current_ts + max(1, ttl)
        new_session_id = f"sid_{secrets.token_urlsafe(24)}"
        new_token_id = secrets.token_hex(16)
        new_token = issue_session_token(
            claims.owner_id,
            session_id=new_session_id,
            token_id=new_token_id,
            ttl_seconds=ttl,
            now=current_ts,
            settings=self.settings,
        )

        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM ragnyx_sessions WHERE session_id = ?",
                    (claims.session_id,),
                ).fetchone()
                old_rec = self._row_to_record(row)
                if (
                    old_rec is None
                    or old_rec.revoked_at is not None
                    or old_rec.expires_at <= current_ts
                    or not hmac.compare_digest(old_rec.owner_id, claims.owner_id)
                    or not hmac.compare_digest(old_rec.token_id, claims.token_id)
                ):
                    conn.execute("ROLLBACK")
                    return None

                conn.execute(
                    "UPDATE ragnyx_sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                    (current_ts, old_rec.session_id),
                )
                conn.execute(
                    """
                    INSERT INTO ragnyx_sessions (
                        session_id, owner_id, token_id, created_at,
                        last_seen_at, expires_at, rotated_from, revoked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        new_session_id,
                        old_rec.owner_id,
                        new_token_id,
                        current_ts,
                        current_ts,
                        new_expires_at,
                        old_rec.session_id,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return (
            SessionRecord(
                session_id=new_session_id,
                owner_id=old_rec.owner_id,
                token_id=new_token_id,
                created_at=current_ts,
                last_seen_at=current_ts,
                expires_at=new_expires_at,
                rotated_from=old_rec.session_id,
            ),
            new_token,
        )

    def revoke_session(self, session_id: str, *, now: float | None = None) -> bool:
        """Invalidate a server-side session record immediately."""
        if not session_id:
            return False
        current_ts = int(time.time() if now is None else now)
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE ragnyx_sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                    (current_ts, session_id),
                )
                conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def revoke_token(self, token: str, *, now: float | None = None) -> bool:
        """Verify token signature and revoke its server-side session record."""
        current_ts = int(time.time() if now is None else now)
        claims = parse_and_verify_session_token(token, now=current_ts, settings=self.settings)
        if claims is None or not claims.session_id:
            return False
        return self.revoke_session(claims.session_id, now=current_ts)

    def cleanup_expired_sessions(
        self,
        *,
        now: float | None = None,
        retention_seconds: int = 7 * 86400,
    ) -> int:
        """Remove long-expired or long-revoked session rows without affecting active sessions."""
        current_ts = int(time.time() if now is None else now)
        cutoff = current_ts - max(0, int(retention_seconds))
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    DELETE FROM ragnyx_sessions
                    WHERE expires_at < ? OR (revoked_at IS NOT NULL AND revoked_at < ?)
                    """,
                    (cutoff, cutoff),
                )
                conn.execute("COMMIT")
                return cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise
