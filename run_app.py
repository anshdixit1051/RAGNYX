"""Production ASGI launcher for RAGNYX wrapping Streamlit 1.67 st.App with HttpOnly session cookies."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
import logging
import os
from pathlib import Path
from typing import Any

import streamlit as st
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from config import ConfigurationError, Settings, get_settings, validate_startup_config
from langgraph_database_backend import reset_runtime_cache
from session_manager import SessionStore

_LOGGER = logging.getLogger(__name__)

_SKIP_COOKIE_PREFIXES = (
    "/_stcore",
    "/static",
    "/assets",
    "/component",
    "/media",
    "/app/static",
    "/favicon",
    "/auth/",
)


def _parse_cookie_header(headers: list[tuple[bytes, bytes]]) -> dict[str, str]:
    raw_pairs: list[str] = []
    for k, v in headers:
        if k.lower() == b"cookie":
            raw_pairs.append(v.decode("latin-1"))
    if not raw_pairs:
        return {}
    cookie = SimpleCookie()
    try:
        cookie.load("; ".join(raw_pairs))
    except Exception:
        parsed: dict[str, str] = {}
        for chunk in "; ".join(raw_pairs).split(";"):
            if "=" in chunk:
                name, val = chunk.split("=", 1)
                parsed[name.strip()] = val.strip()
        return parsed
    return {name: morsel.value for name, morsel in cookie.items()}


def _get_header(headers: list[tuple[bytes, bytes]], target: bytes) -> str:
    lowered = target.lower()
    for k, v in headers:
        if k.lower() == lowered:
            return v.decode("latin-1")
    return ""


def _is_https_scope(scope: Scope, settings: Settings) -> bool:
    mode = (settings.session_cookie_secure or "auto").strip().lower()
    if mode == "true":
        return True
    if mode == "false":
        return False
    if str(scope.get("scheme", "")).lower() in ("https", "wss"):
        return True
    if settings.trust_proxy_headers:
        proto = _get_header(list(scope.get("headers") or []), b"x-forwarded-proto")
        if proto.split(",")[0].strip().lower() == "https":
            return True
    return False


def _format_set_cookie(
    name: str,
    value: str,
    *,
    max_age: int,
    secure: bool,
) -> bytes:
    parts = [
        f"{name}={value}",
        "Path=/",
        "HttpOnly",
        "SameSite=Lax",
        f"Max-Age={max_age}",
    ]
    if secure:
        parts.append("Secure")
    return "; ".join(parts).encode("latin-1")


def _format_delete_cookie(name: str, *, secure: bool) -> bytes:
    parts = [
        f"{name}=",
        "Path=/",
        "HttpOnly",
        "SameSite=Lax",
        "Max-Age=0",
        "Expires=Thu, 01 Jan 1970 00:00:00 GMT",
    ]
    if secure:
        parts.append("Secure")
    return "; ".join(parts).encode("latin-1")


class SessionCookieMiddleware:
    """ASGI middleware issuing and validating HttpOnly HMAC-signed session cookies."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        session_store: SessionStore,
        settings: Settings,
    ) -> None:
        self.app = app
        self.store = session_store
        self.settings = settings

    def _should_manage_http_cookie(self, scope: Scope) -> bool:
        method = str(scope.get("method", "GET")).upper()
        if method not in ("GET", "HEAD"):
            return False
        path = str(scope.get("path", "/"))
        if any(path.startswith(prefix) for prefix in _SKIP_COOKIE_PREFIXES):
            return False
        # Skip obvious static file extensions while managing '/' and SPA routes
        last_seg = path.rsplit("/", 1)[-1]
        if "." in last_seg and not path.endswith(".html"):
            return False
        return True

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        headers = list(scope.get("headers") or [])
        cookies = _parse_cookie_header(headers)
        cookie_name = self.settings.session_cookie_name

        if scope_type == "websocket":
            raw_cookie = cookies.get(cookie_name, "")
            if raw_cookie:
                record = self.store.validate_token(raw_cookie)
                if record is None:
                    await send({"type": "websocket.close", "code": 4401})
                    return
            elif self.settings.app_env == "production":
                await send({"type": "websocket.close", "code": 4401})
                return
            await self.app(scope, receive, send)
            return

        if scope_type != "http" or not self._should_manage_http_cookie(scope):
            await self.app(scope, receive, send)
            return

        raw_cookie = cookies.get(cookie_name, "")
        token_to_set: str | None = None

        if raw_cookie:
            record = self.store.validate_token(raw_cookie)
            if record is None:
                _, token_to_set = self.store.create_session()
            elif self.store.should_rotate(record):
                rotated = self.store.rotate_session(raw_cookie)
                if rotated is not None:
                    _, token_to_set = rotated
                else:
                    _, token_to_set = self.store.create_session()
        else:
            _, token_to_set = self.store.create_session()

        if token_to_set is None:
            await self.app(scope, receive, send)
            return

        is_secure = _is_https_scope(scope, self.settings)
        cookie_header = _format_set_cookie(
            cookie_name,
            token_to_set,
            max_age=int(self.settings.session_ttl_seconds),
            secure=is_secure,
        )

        async def send_with_cookie(message: Message) -> None:
            if message["type"] == "http.response.start":
                resp_headers = list(message.get("headers") or [])
                resp_headers.append((b"set-cookie", cookie_header))
                resp_headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": resp_headers}
            await send(message)

        await self.app(scope, receive, send_with_cookie)


def create_asgi_app(
    settings: Settings | None = None,
    script_path: str | Path | None = None,
    session_store: SessionStore | None = None,
) -> Any:
    """Validate startup config and build the ASGI Streamlit app with HttpOnly session cookies."""
    cfg = validate_startup_config(settings or get_settings())
    store = session_store or SessionStore(settings=cfg)
    store.ensure_schema()

    resolved_script = Path(
        script_path or (Path(__file__).resolve().parent / "streamlit_frontend_database.py")
    )

    async def logout_endpoint(request: Request) -> JSONResponse:
        raw_cookie = request.cookies.get(cfg.session_cookie_name, "")
        if raw_cookie:
            store.revoke_token(raw_cookie)
        is_secure = _is_https_scope(request.scope, cfg)
        resp = JSONResponse({"status": "logged_out"}, headers={"Cache-Control": "no-store"})
        resp.raw_headers.append(
            (b"set-cookie", _format_delete_cookie(cfg.session_cookie_name, secure=is_secure))
        )
        return resp

    @asynccontextmanager
    async def _lifespan(_app: Any):
        store.ensure_schema()
        store.cleanup_expired_sessions()
        try:
            yield {"session_store": store, "settings": cfg}
        finally:
            store.close()
            reset_runtime_cache()

    return st.App(
        str(resolved_script),
        routes=[Route("/auth/logout", logout_endpoint, methods=["POST"])],
        middleware=[
            Middleware(
                SessionCookieMiddleware,
                session_store=store,
                settings=cfg,
            )
        ],
        lifespan=_lifespan,
    )


def __getattr__(name: str) -> Any:
    if name == "app":
        return create_asgi_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run RAGNYX via Starlette/Uvicorn ASGI launcher.")
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8501")))
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Explicitly run with APP_ENV=development (allows dev fallback signing key).",
    )
    parser.add_argument("--ssl-keyfile", default=os.getenv("SSL_KEYFILE") or None)
    parser.add_argument("--ssl-certfile", default=os.getenv("SSL_CERTFILE") or None)
    args = parser.parse_args(argv)

    if args.dev:
        os.environ["APP_ENV"] = "development"
    elif not os.getenv("APP_ENV"):
        # Production launcher defaults to production fail-closed behavior unless explicitly overridden
        os.environ["APP_ENV"] = "production"

    try:
        cfg = validate_startup_config(get_settings())
    except ConfigurationError as exc:
        _LOGGER.error("Startup configuration error: %s", exc)
        raise SystemExit(f"Configuration error: {exc}") from exc

    import uvicorn

    asgi_app = create_asgi_app(settings=cfg)
    uvicorn_kwargs: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "ws_ping_interval": 30.0,
        "ws_ping_timeout": 30.0,
    }
    if args.ssl_keyfile and args.ssl_certfile:
        uvicorn_kwargs["ssl_keyfile"] = args.ssl_keyfile
        uvicorn_kwargs["ssl_certfile"] = args.ssl_certfile

    uvicorn.run(asgi_app, **uvicorn_kwargs)


if __name__ == "__main__":
    main()
