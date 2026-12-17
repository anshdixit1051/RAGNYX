"""Comprehensive tests for persistent SQLite sessions, HMAC tokens, signing secrets, and ASGI cookies."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import time
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from config import (
    ConfigurationError,
    Settings,
    redact_secrets,
    validate_signing_secret,
    validate_startup_config,
)
import langgraph_database_backend as backend
from rag_pipeline import RAGManager
from run_app import SessionCookieMiddleware, create_asgi_app, main as run_app_main
from session_manager import (
    SessionStore,
    issue_session_token,
    parse_and_verify_session_token,
)
from tests.test_integration import ScriptedToolLLM
import ui_helpers


_STRONG_PROD_SECRET = "prod-signing-secret-with-at-least-32-random-chars-9876543210"
_ALT_STRONG_SECRET = "different-signing-secret-at-least-32-random-chars-0123456789"


class _SimpleTestEmbeddings(Embeddings):
    _VOCAB = ["alpha", "beta", "confidential", "policy", "project"]

    def _vec(self, text: str) -> list[float]:
        low = (text or "").lower()
        v = [1.0 if tok in low else 0.0 for tok in self._VOCAB]
        if sum(v) == 0.0:
            v[0] = 0.2
        return v

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _make_prod_settings(tmp_path: Path, **overrides) -> Settings:
    kwargs = {
        "app_env": "production",
        "google_api_key": "AIzaFakeKey1234567890abcd",
        "session_signing_secret": _STRONG_PROD_SECRET,
        "sqlite_db_path": str(tmp_path / "sessions.db"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "session_ttl_seconds": 3600,
        "session_rotation_interval_seconds": 1800,
        "session_cookie_name": "ragnyx_session",
        "session_cookie_secure": "auto",
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


def _patch_apptest_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: Settings):
    rag = RAGManager(settings=settings, embeddings=_SimpleTestEmbeddings())
    llm = ScriptedToolLLM([AIMessage(content="Authenticated reply.")])
    cp = SqliteSaver.from_conn_string(settings.sqlite_db_path)
    cp_conn = cp.__enter__()
    graph = backend.build_graph(
        rag_manager=rag,
        llm=llm,
        llm_with_tools=llm,
        checkpointer=cp_conn,
        settings=settings,
    )
    return rag, graph, cp


# ---------------------------------------------------------------------------
# 1. Signing secret startup validation (Problem B)
# ---------------------------------------------------------------------------
def test_missing_and_weak_signing_secret_fails_safely_in_production(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for bad_secret in ("", "   ", "short_secret", "your_session_signing_secret_here", "changeme"):
        cfg = _make_prod_settings(tmp_path, session_signing_secret=bad_secret)
        with pytest.raises(ConfigurationError) as exc_info:
            validate_startup_config(cfg)
        msg = str(exc_info.value)
        assert "SESSION_SIGNING_SECRET" in msg
        if bad_secret.strip():
            assert bad_secret.strip() not in msg

    # CLI launcher fails cleanly when APP_ENV=production and SESSION_SIGNING_SECRET is missing
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("SESSION_SIGNING_SECRET", raising=False)
    with pytest.raises(SystemExit):
        run_app_main([])


def test_development_and_test_configurations_behave_explicitly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Explicit development without secret uses explicit dev fallback key and does not crash
    dev_cfg = Settings(
        app_env="development",
        session_signing_secret="",
        sqlite_db_path=str(tmp_path / "dev.db"),
    )
    dev_key = validate_signing_secret(dev_cfg)
    assert len(dev_key) >= 32
    assert dev_key not in redact_secrets(f"leaked={dev_key}")

    # Explicit test mode works cleanly
    test_cfg = Settings(
        app_env="test",
        session_signing_secret="",
        sqlite_db_path=str(tmp_path / "test.db"),
    )
    assert len(validate_signing_secret(test_cfg)) >= 32

    # Invalid APP_ENV fails cleanly
    bad_env = Settings(app_env="staging", session_signing_secret=_STRONG_PROD_SECRET)
    with pytest.raises(ConfigurationError):
        validate_startup_config(bad_env)

    # Streamlit frontend in APP_ENV=production without SESSION_SIGNING_SECRET fails closed on startup
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("SESSION_SIGNING_SECRET", raising=False)
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "prod_fail.db"))
    app_path = str(Path(__file__).resolve().parent.parent / "streamlit_frontend_database.py")
    at = AppTest.from_file(app_path)
    at.run(timeout=20)
    assert any("SESSION_SIGNING_SECRET" in e.value for e in at.error)
    assert len(at.chat_input) == 0


# ---------------------------------------------------------------------------
# 2. Versioned token validation, expiration, tampering, and SQLite session store
# ---------------------------------------------------------------------------
def test_token_validation_expiration_tampering_and_wrong_secret(tmp_path: Path):
    cfg = _make_prod_settings(tmp_path, session_ttl_seconds=120)
    store = SessionStore(cfg)
    try:
        base_ts = 1_700_000_000
        rec, token = store.create_session(now=base_ts)
        assert token.startswith("v1.")
        assert rec.owner_id.startswith("sess_")

        # Valid token accepted
        validated = store.validate_token(token, now=base_ts + 30)
        assert validated is not None
        assert validated.owner_id == rec.owner_id
        assert validated.session_id == rec.session_id
        assert validated.last_seen_at == base_ts + 30

        # Tampered signature or payload rejected
        assert store.validate_token(token + "x", now=base_ts + 30) is None
        parts = token.split(".")
        tampered_payload = parts[1][:-2] + ("AA" if not parts[1].endswith("AA") else "BB")
        assert store.validate_token(f"{parts[0]}.{tampered_payload}.{parts[2]}", now=base_ts + 30) is None

        # Wrong signing secret rejected
        other_cfg = _make_prod_settings(tmp_path, session_signing_secret=_ALT_STRONG_SECRET)
        other_store = SessionStore(other_cfg)
        try:
            assert other_store.validate_token(token, now=base_ts + 30) is None
        finally:
            other_store.close()

        # Unknown/forged token not in SQLite rejected even if validly signed with same secret
        unregistered = issue_session_token(
            "sess_attacker1234",
            session_id="sid_not_in_db",
            now=base_ts,
            settings=cfg,
        )
        assert store.validate_token(unregistered, now=base_ts + 5) is None

        # Expired token rejected
        assert store.validate_token(token, now=base_ts + 121) is None
        assert parse_and_verify_session_token(token, now=base_ts + 121, settings=cfg) is None
    finally:
        store.close()


def test_session_rotation_and_fixation_prevention(tmp_path: Path):
    cfg = _make_prod_settings(
        tmp_path,
        session_ttl_seconds=3600,
        session_rotation_interval_seconds=600,
    )
    store = SessionStore(cfg)
    try:
        t0 = 1_700_000_000
        rec1, tok1 = store.create_session(now=t0)
        assert store.should_rotate(rec1, now=t0 + 100) is False
        assert store.should_rotate(rec1, now=t0 + 601) is True

        rotated = store.rotate_session(tok1, now=t0 + 601)
        assert rotated is not None
        rec2, tok2 = rotated

        # Rotation preserves owner_id (keeps threads/docs) while issuing new session_id & token_id
        assert rec2.owner_id == rec1.owner_id
        assert rec2.session_id != rec1.session_id
        assert rec2.token_id != rec1.token_id
        assert rec2.rotated_from == rec1.session_id
        assert tok2 != tok1

        # Old token is immediately invalidated after rotation (cannot be replayed)
        assert store.validate_token(tok1, now=t0 + 602) is None
        assert store.validate_token(tok2, now=t0 + 602) is not None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Refresh persistence, logout, and cross-user isolation via Streamlit UI
# ---------------------------------------------------------------------------
def test_session_survives_page_refresh_and_logout_invalidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from streamlit.testing.v1 import AppTest

    cfg = _make_prod_settings(tmp_path)
    store = SessionStore(cfg)
    rec, cookie_token = store.create_session()
    store.close()

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SESSION_SIGNING_SECRET", _STRONG_PROD_SECRET)
    monkeypatch.setenv("SQLITE_DB_PATH", cfg.sqlite_db_path)
    monkeypatch.setenv("CHROMA_PERSIST_DIR", cfg.chroma_persist_dir)

    rag, graph, cp = _patch_apptest_backend(monkeypatch, tmp_path, cfg)
    app_path = str(Path(__file__).resolve().parent.parent / "streamlit_frontend_database.py")
    main_mod = sys.modules.get("__main__")
    had_main_file = bool(main_mod is not None and hasattr(main_mod, "__file__"))
    prev_main_file = getattr(main_mod, "__file__", None) if had_main_file else None
    try:
        # Seed a thread and document owned by this persistent session
        rag.ingest_bytes(b"Alpha confidential budget 42000.", "budget.txt", owner_id=rec.owner_id)
        graph.invoke(
            {"messages": [HumanMessage(content="Remember alpha budget")], "owner_id": rec.owner_id},
            config={"configurable": {"thread_id": "persisted-thread-1"}},
        )

        # First page load with valid HttpOnly cookie
        with (
            patch("langgraph_database_backend.get_chatbot", return_value=graph),
            patch("langgraph_database_backend.get_rag_manager", return_value=rag),
            patch("streamlit.context") as mock_ctx,
        ):
            mock_ctx.cookies = {cfg.session_cookie_name: cookie_token}
            at1 = AppTest.from_file(app_path)
            at1.run(timeout=20)
            assert at1.session_state["session_owner_id"] == rec.owner_id
            assert "persisted-thread-1" in at1.session_state["chat_threads"]
            assert any("budget.txt" in md.value for md in at1.sidebar.markdown)

        # Simulate browser refresh (brand-new AppTest / wiped st.session_state, same cookie)
        with (
            patch("langgraph_database_backend.get_chatbot", return_value=graph),
            patch("langgraph_database_backend.get_rag_manager", return_value=rag),
            patch("streamlit.context") as mock_ctx,
        ):
            mock_ctx.cookies = {cfg.session_cookie_name: cookie_token}
            at2 = AppTest.from_file(app_path)
            at2.run(timeout=20)
            assert at2.session_state["session_owner_id"] == rec.owner_id
            assert "persisted-thread-1" in at2.session_state["chat_threads"]
            assert any("budget.txt" in md.value for md in at2.sidebar.markdown)

            # Click Log Out -> revokes server-side SQLite session and clears session state
            logout_btns = [b for b in at2.sidebar.button if b.key == "logout_session_btn"]
            assert len(logout_btns) == 1
            logout_btns[0].click().run(timeout=20)
            assert at2.session_state["_logged_out"] is True
            assert "session_owner_id" not in at2.session_state
            assert any("ended" in info.value.lower() for info in at2.info)

        # Replaying the revoked cookie on a new page load fails closed
        with (
            patch("langgraph_database_backend.get_chatbot", return_value=graph),
            patch("langgraph_database_backend.get_rag_manager", return_value=rag),
            patch("streamlit.context") as mock_ctx,
        ):
            mock_ctx.cookies = {cfg.session_cookie_name: cookie_token}
            at3 = AppTest.from_file(app_path)
            at3.run(timeout=20)
            assert "session_owner_id" not in at3.session_state
            assert any("invalid, expired, or has been logged out" in err.value.lower() for err in at3.error)
            assert len(at3.chat_input) == 0
    finally:
        if main_mod is not None:
            sys.modules["__main__"] = main_mod
            if had_main_file:
                main_mod.__file__ = prev_main_file
            elif hasattr(main_mod, "__file__"):
                delattr(main_mod, "__file__")
        cp.__exit__(None, None, None)


def test_cross_user_thread_and_document_isolation_with_persistent_sessions(tmp_path: Path):
    cfg = _make_prod_settings(tmp_path)
    store = SessionStore(cfg)
    rag = RAGManager(settings=cfg, embeddings=_SimpleTestEmbeddings())
    llm = ScriptedToolLLM([AIMessage(content="User A secret note saved.")])
    cp = SqliteSaver.from_conn_string(cfg.sqlite_db_path)
    cp_conn = cp.__enter__()
    try:
        user_a, tok_a = store.create_session()
        user_b, tok_b = store.create_session()
        assert user_a.owner_id != user_b.owner_id

        # Validate ui_helpers resolution for two separate users
        state_a: dict = {}
        state_b: dict = {}
        res_a = ui_helpers.resolve_streamlit_session(state_a, {cfg.session_cookie_name: tok_a}, store, cfg)
        res_b = ui_helpers.resolve_streamlit_session(state_b, {cfg.session_cookie_name: tok_b}, store, cfg)
        assert res_a.authenticated and res_b.authenticated
        assert res_a.owner_id == user_a.owner_id
        assert res_b.owner_id == user_b.owner_id

        # User A uploads a confidential document and runs a thread
        doc_a = rag.ingest_bytes(b"Confidential project alpha milestone.", "alpha.txt", owner_id=res_a.owner_id)
        assert doc_a.status == "ingested"

        graph = backend.build_graph(
            rag_manager=rag,
            llm=llm,
            llm_with_tools=llm,
            checkpointer=cp_conn,
            settings=cfg,
        )
        graph.invoke(
            {"messages": [HumanMessage(content="Save alpha note")], "owner_id": res_a.owner_id},
            config={"configurable": {"thread_id": "user-a-thread"}},
        )

        # User B cannot see, retrieve, or delete User A's document
        assert rag.list_documents(owner_id=res_b.owner_id) == []
        assert rag.retrieve("Confidential project alpha", owner_id=res_b.owner_id).status == "empty_store"
        assert rag.delete_document(doc_a.doc_id, owner_id=res_b.owner_id) is False

        # User B cannot list, read, or write User A's thread
        assert "user-a-thread" not in backend.retrieve_all_threads(cp=cp_conn, owner_id=res_b.owner_id)
        assert backend.can_access_thread(graph, "user-a-thread", owner_id=res_b.owner_id) is False
        with pytest.raises(PermissionError):
            ui_helpers.load_conversation("user-a-thread", graph=graph, owner_id=res_b.owner_id)
        with pytest.raises(PermissionError):
            graph.invoke(
                {"messages": [HumanMessage(content="Hijack")], "owner_id": res_b.owner_id},
                config={"configurable": {"thread_id": "user-a-thread"}},
            )
    finally:
        cp.__exit__(None, None, None)
        store.close()


# ---------------------------------------------------------------------------
# 4. ASGI Launcher: Cookie issuance, HTTPS Secure flag, WebSocket, Logout, Lifespan
# ---------------------------------------------------------------------------
def test_asgi_launcher_cookies_websocket_logout_and_lifespan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _make_prod_settings(tmp_path)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SESSION_SIGNING_SECRET", _STRONG_PROD_SECRET)
    monkeypatch.setenv("SQLITE_DB_PATH", cfg.sqlite_db_path)
    monkeypatch.setenv("CHROMA_PERSIST_DIR", cfg.chroma_persist_dir)

    store = SessionStore(cfg)
    app = create_asgi_app(settings=cfg, session_store=store)

    from streamlit.runtime import Runtime

    prev_runtime = getattr(Runtime, "_instance", None)
    try:
        with TestClient(app) as client:
            # 1. Initial GET / issues HttpOnly, SameSite=Lax cookie (no token in URL/query params)
            resp = client.get("/")
            assert resp.status_code == 200
            assert "ragnyx_session" not in str(resp.url)
            set_cookies = resp.headers.get_list("set-cookie")
            session_headers = [h for h in set_cookies if h.startswith(f"{cfg.session_cookie_name}=")]
            assert len(session_headers) == 1
            cookie_hdr = session_headers[0]
            assert "HttpOnly" in cookie_hdr
            assert "SameSite=Lax" in cookie_hdr
            assert "Path=/" in cookie_hdr
            assert "; Secure" not in cookie_hdr  # HTTP scheme -> Secure omitted under auto

            issued_token = client.cookies.get(cfg.session_cookie_name)
            assert issued_token is not None and issued_token.startswith("v1.")
            rec1 = store.validate_token(issued_token)
            assert rec1 is not None

            # 2. Refresh GET / preserves owner_id without minting a second identity
            resp2 = client.get("/")
            assert resp2.status_code == 200
            assert client.cookies.get(cfg.session_cookie_name) == issued_token

            # 3. Healthcheck does not mint extra sessions
            health = client.get("/_stcore/health")
            assert health.status_code == 200
            assert not any(h.startswith(f"{cfg.session_cookie_name}=") for h in health.headers.get_list("set-cookie"))

            # 4. WebSocket handshake with valid cookie succeeds
            with client.websocket_connect("/_stcore/stream"):
                pass

            # 5. WebSocket handshake without cookie or with tampered cookie is rejected in production
            client.cookies.clear()
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/_stcore/stream"):
                    pass
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(
                    "/_stcore/stream",
                    headers={"Cookie": f"{cfg.session_cookie_name}={issued_token}tampered"},
                ):
                    pass

            # Tampered cookie on GET / is rejected and replaced with a new server-generated session
            fixation_resp = client.get(
                "/",
                headers={"Cookie": f"{cfg.session_cookie_name}={issued_token}tampered"},
            )
            assert fixation_resp.status_code == 200
            new_token = client.cookies.get(cfg.session_cookie_name)
            assert new_token is not None and new_token != issued_token + "tampered"
            rec_new = store.validate_token(new_token)
            assert rec_new is not None and rec_new.owner_id != rec1.owner_id

            # 6. Restore original cookie & test Logout via POST /auth/logout
            client.cookies.clear()
            logout_resp = client.post(
                "/auth/logout",
                headers={"Cookie": f"{cfg.session_cookie_name}={issued_token}"},
            )
            assert logout_resp.status_code == 200
            assert logout_resp.json()["status"] == "logged_out"
            assert "Max-Age=0" in logout_resp.headers.get("set-cookie", "")
            assert store.validate_token(issued_token) is None

            # Replaying old logged-out cookie on WebSocket is rejected
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(
                    "/_stcore/stream",
                    headers={"Cookie": f"{cfg.session_cookie_name}={issued_token}"},
                ):
                    pass
    finally:
        Runtime._instance = prev_runtime
        store.close()


def test_asgi_middleware_https_secure_flag_and_rotation(tmp_path: Path):
    https_cfg = _make_prod_settings(
        tmp_path,
        session_cookie_secure="auto",
        trust_proxy_headers=True,
        session_rotation_interval_seconds=1,
    )
    https_store = SessionStore(https_cfg)
    try:
        stub_app = Starlette(
            routes=[Route("/", lambda request: PlainTextResponse("ok"))],
            middleware=[
                Middleware(
                    SessionCookieMiddleware,
                    session_store=https_store,
                    settings=https_cfg,
                )
            ],
        )

        # Direct HTTPS scheme sets Secure flag and rotates after rotation interval while preserving owner_id
        with TestClient(stub_app, base_url="https://testserver") as https_client:
            r_https = https_client.get("/")
            assert r_https.status_code == 200
            hdrs = [
                h
                for h in r_https.headers.get_list("set-cookie")
                if h.startswith(f"{https_cfg.session_cookie_name}=")
            ]
            assert hdrs and "; Secure" in hdrs[0] and "HttpOnly" in hdrs[0] and "SameSite=Lax" in hdrs[0]

            tok1 = https_client.cookies.get(https_cfg.session_cookie_name)
            assert tok1 is not None
            rec1 = https_store.validate_token(tok1)
            assert rec1 is not None

            time.sleep(1.1)
            r_rot = https_client.get("/")
            assert r_rot.status_code == 200
            tok2 = https_client.cookies.get(https_cfg.session_cookie_name)
            assert tok2 is not None and tok2 != tok1
            rec2 = https_store.validate_token(tok2)
            assert rec2 is not None and rec2.owner_id == rec1.owner_id
            assert rec2.rotated_from == rec1.session_id
            assert https_store.validate_token(tok1) is None

        # X-Forwarded-Proto: https sets Secure when trust_proxy_headers=True
        with TestClient(stub_app) as proxied_client:
            r_proxy = proxied_client.get("/", headers={"X-Forwarded-Proto": "https"})
            assert r_proxy.status_code == 200
            hdrs = [
                h
                for h in r_proxy.headers.get_list("set-cookie")
                if h.startswith(f"{https_cfg.session_cookie_name}=")
            ]
            assert hdrs and "; Secure" in hdrs[0]
    finally:
        https_store.close()


# ---------------------------------------------------------------------------
# 5. Backward compatibility with existing SQLite checkpoints & legacy API
# ---------------------------------------------------------------------------
def test_backward_compatibility_preserves_existing_sqlite_checkpoints(tmp_path: Path):
    db_path = tmp_path / "legacy_chatbot.db"

    # Seed an existing LangGraph conversation BEFORE SessionStore schema runs
    cp = SqliteSaver.from_conn_string(str(db_path))
    cp_conn = cp.__enter__()
    cfg = _make_prod_settings(tmp_path, sqlite_db_path=str(db_path))
    rag = RAGManager(settings=cfg, embeddings=_SimpleTestEmbeddings())
    llm = ScriptedToolLLM([AIMessage(content="Pre-existing checkpoint reply.")])
    try:
        graph = backend.build_graph(
            rag_manager=rag,
            llm=llm,
            llm_with_tools=llm,
            checkpointer=cp_conn,
            settings=cfg,
        )
        graph.invoke(
            {"messages": [HumanMessage(content="Legacy turn")], "owner_id": "legacy_owner_123"},
            config={"configurable": {"thread_id": "legacy-thread-1"}},
        )
    finally:
        cp.__exit__(None, None, None)

    # Initializing SessionStore multiple times is idempotent and preserves checkpoints & writes
    store = SessionStore(cfg)
    store.ensure_schema()
    store.ensure_schema()
    try:
        rec, tok = store.create_session()
        assert store.validate_token(tok) is not None

        # Existing LangGraph tables & threads remain intact
        cp2 = SqliteSaver.from_conn_string(str(db_path))
        cp2_conn = cp2.__enter__()
        try:
            threads = backend.retrieve_all_threads(cp=cp2_conn, owner_id="legacy_owner_123")
            assert "legacy-thread-1" in threads
            # New sessions cannot access legacy threads
            assert "legacy-thread-1" not in backend.retrieve_all_threads(cp=cp2_conn, owner_id=rec.owner_id)
        finally:
            cp2.__exit__(None, None, None)

        # sign_session_id / verify_session_token API stays compatible and enforces expiration
        signed = backend.sign_session_id("legacy_owner_123", settings=cfg, ttl_seconds=60, now=1_700_000_000)
        assert backend.verify_session_token("legacy_owner_123", signed, settings=cfg, now=1_700_000_010) is True
        assert backend.verify_session_token("legacy_owner_123", signed, settings=cfg, now=1_700_000_061) is False
        assert backend.verify_session_token("other_owner_456", signed, settings=cfg, now=1_700_000_010) is False
    finally:
        store.close()
