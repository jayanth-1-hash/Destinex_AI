"""Database-backed Flask session interface and persistent chatbot history helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import secrets
from typing import Any

from flask.sessions import SessionInterface, SessionMixin
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner
from werkzeug.datastructures import CallbackDict

from database.db_connection import get_db_session
from database.models import AppSession


def _utcnow_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DatabaseSession(CallbackDict, SessionMixin):
    """Server-side persisted Flask session dictionary."""

    def __init__(
        self,
        initial: dict[str, Any] | None = None,
        sid: str | None = None,
        new: bool = False,
    ) -> None:
        def _on_update(_self: DatabaseSession) -> None:
            _self.modified = True

        super().__init__(initial or {}, _on_update)
        self.sid = sid
        self.new = new
        self.modified = False


class DatabaseSessionInterface(SessionInterface):
    """Persist Flask sessions in the AppSession database table with a signed SID cookie."""

    def __init__(self, session_factory: Any, ttl_days: int = 7) -> None:
        self.session_factory = session_factory
        self.ttl_days = max(1, ttl_days)

    @staticmethod
    def _signer(app: Any) -> TimestampSigner:
        secret = app.secret_key or "dev-travel-companion-secret-change-in-prod"
        return TimestampSigner(secret, salt="destinex-session-sid")

    def _sign_sid(self, app: Any, sid: str) -> str:
        signed = self._signer(app).sign(sid)
        return signed.decode("utf-8") if isinstance(signed, bytes) else str(signed)

    def _unsign_sid(self, app: Any, raw_cookie: str) -> str | None:
        if not raw_cookie:
            return None
        try:
            unsigned = self._signer(app).unsign(
                raw_cookie,
                max_age=self.ttl_days * 86400,
            )
            return unsigned.decode("utf-8") if isinstance(unsigned, bytes) else str(unsigned)
        except (BadSignature, SignatureExpired):
            return None

    def open_session(self, app: Any, request: Any) -> DatabaseSession:
        cookie_name = app.config.get("SESSION_COOKIE_NAME", "session")
        raw_cookie = request.cookies.get(cookie_name, "")
        sid = self._unsign_sid(app, raw_cookie)
        if not sid:
            return DatabaseSession(sid=secrets.token_urlsafe(24), new=True)

        now = _utcnow_naive()
        try:
            with get_db_session(self.session_factory) as db:
                row = db.get(AppSession, sid)
                if row is None:
                    return DatabaseSession(sid=sid, new=True)
                if row.expires_at <= now:
                    db.delete(row)
                    return DatabaseSession(sid=secrets.token_urlsafe(24), new=True)
                payload = json.loads(row.data or "{}")
                if not isinstance(payload, dict):
                    payload = {}
                return DatabaseSession(initial=payload, sid=sid, new=False)
        except Exception:
            return DatabaseSession(sid=secrets.token_urlsafe(24), new=True)

    def save_session(self, app: Any, session: DatabaseSession, response: Any) -> None:
        domain = self.get_cookie_domain(app)
        path = self.get_cookie_path(app)
        cookie_name = app.config.get("SESSION_COOKIE_NAME", "session")
        httponly = self.get_cookie_httponly(app)
        secure = self.get_cookie_secure(app)
        samesite = self.get_cookie_samesite(app) or "Lax"

        if not session:
            if session.modified and getattr(session, "sid", None):
                try:
                    with get_db_session(self.session_factory) as db:
                        row = db.get(AppSession, session.sid)
                        if row is not None:
                            db.delete(row)
                except Exception:
                    pass
                response.delete_cookie(
                    cookie_name,
                    domain=domain,
                    path=path,
                    samesite=samesite,
                    secure=secure,
                    httponly=httponly,
                )
            return

        if not session.modified:
            return

        sid = getattr(session, "sid", None) or secrets.token_urlsafe(24)
        expires_dt = _utcnow_naive() + timedelta(days=self.ttl_days)
        serialized = json.dumps(dict(session), ensure_ascii=False, separators=(",", ":"))
        try:
            with get_db_session(self.session_factory) as db:
                row = db.get(AppSession, sid)
                if row is None:
                    db.add(
                        AppSession(
                            sid=sid,
                            data=serialized,
                            expires_at=expires_dt,
                            updated_at=_utcnow_naive(),
                        )
                    )
                else:
                    row.data = serialized
                    row.expires_at = expires_dt
                    row.updated_at = _utcnow_naive()
        except Exception:
            return

        signed_sid = self._sign_sid(app, sid)
        cookie_exp = datetime.now(timezone.utc) + timedelta(days=self.ttl_days)
        response.set_cookie(
            cookie_name,
            signed_sid,
            expires=cookie_exp,
            httponly=httponly,
            domain=domain,
            path=path,
            secure=secure,
            samesite=samesite,
        )


def db_get_chatbot_history(session_factory: Any, sid: str) -> list[dict[str, str]] | None:
    """Load chatbot conversation turns from AppSession when DB persistence is active."""
    if not sid or session_factory is None:
        return None
    key = f"chatbot:{sid}"
    now = _utcnow_naive()
    try:
        with get_db_session(session_factory) as db:
            row = db.get(AppSession, key)
            if row is None:
                return []
            if row.expires_at <= now:
                db.delete(row)
                return []
            payload = json.loads(row.data or "{}")
            msgs = payload.get("messages", []) if isinstance(payload, dict) else []
            return [dict(m) for m in msgs if isinstance(m, dict)]
    except Exception:
        return None


def db_save_chatbot_history(
    session_factory: Any,
    sid: str,
    messages: list[dict[str, str]],
    ttl_seconds: int = 3600,
) -> None:
    """Persist chatbot conversation turns into AppSession."""
    if not sid or session_factory is None:
        return
    key = f"chatbot:{sid}"
    now = _utcnow_naive()
    expires_dt = now + timedelta(seconds=max(60, ttl_seconds))
    serialized = json.dumps({"messages": messages}, ensure_ascii=False, separators=(",", ":"))
    try:
        with get_db_session(session_factory) as db:
            row = db.get(AppSession, key)
            if row is None:
                db.add(AppSession(sid=key, data=serialized, expires_at=expires_dt, updated_at=now))
            else:
                row.data = serialized
                row.expires_at = expires_dt
                row.updated_at = now
    except Exception:
        pass


def db_clear_chatbot_history(session_factory: Any, sid: str) -> None:
    """Delete persisted chatbot conversation turns from AppSession."""
    if not sid or session_factory is None:
        return
    key = f"chatbot:{sid}"
    try:
        with get_db_session(session_factory) as db:
            row = db.get(AppSession, key)
            if row is not None:
                db.delete(row)
    except Exception:
        pass


class PersistentChatbotSessionStore:
    """Drop-in replacement for ChatbotSessionStore backed by AppSession in DB + memory fallback."""

    def __init__(self, session_factory: Any, fallback_store: Any, ttl_seconds: int = 3600) -> None:
        self._session_factory = session_factory
        self._fallback = fallback_store
        self._ttl_seconds = ttl_seconds

    def get_history(self, sid: str) -> list[dict[str, str]]:
        db_msgs = db_get_chatbot_history(self._session_factory, sid)
        if db_msgs is not None:
            return db_msgs
        return self._fallback.get_history(sid)

    def append_turn(
        self,
        sid: str,
        user_msg: dict[str, str],
        assistant_msg: dict[str, str],
        max_turns: int = 6,
    ) -> list[dict[str, str]]:
        max_messages = max(2, max_turns * 2)
        existing = db_get_chatbot_history(self._session_factory, sid)
        if existing is not None:
            updated = [*existing, dict(user_msg), dict(assistant_msg)]
            if len(updated) > max_messages:
                updated = updated[-max_messages:]
            db_save_chatbot_history(self._session_factory, sid, updated, ttl_seconds=self._ttl_seconds)
            return updated
        return self._fallback.append_turn(sid, user_msg, assistant_msg, max_turns=max_turns)

    def clear(self, sid: str) -> None:
        db_clear_chatbot_history(self._session_factory, sid)
        self._fallback.clear(sid)
