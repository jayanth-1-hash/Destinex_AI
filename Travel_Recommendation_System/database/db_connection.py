"""Database engine and session management supporting SQLite and MySQL 8.0."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, scoped_session, sessionmaker
from sqlalchemy.pool import NullPool

from config import Config, IS_VERCEL
from database.models import Base


def _normalize_database_url(raw_url: str) -> tuple[str, dict]:
    """Normalize Postgres/Supabase/SQLite URLs for SQLAlchemy + pg8000 and return connect_args."""
    import ssl
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    url = (raw_url or "").strip()
    if url.startswith("sqlite"):
        return url, {"check_same_thread": False}

    if url.startswith("postgres://"):
        url = "postgresql+pg8000://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+pg8000://" + url[len("postgresql://"):]
    elif url.startswith("postgresql+psycopg2://") or url.startswith("postgresql+psycopg://"):
        url = "postgresql+pg8000://" + url.split("://", 1)[1]

    if url.startswith("postgresql+pg8000://"):
        parsed = urlparse(url)
        query_items = dict(parse_qsl(parsed.query, keep_blank_values=True))
        sslmode = query_items.pop("sslmode", "").lower()
        for unsupported in ("pgbouncer", "supa", "channel_binding", "options"):
            query_items.pop(unsupported, None)
        clean_url = urlunparse(parsed._replace(query=urlencode(query_items)))
        host = (parsed.hostname or "").lower()
        connect_args: dict = {}
        is_local = host in {"localhost", "127.0.0.1", "::1"}
        if sslmode != "disable" and (not is_local or sslmode in {"require", "verify-ca", "verify-full"}):
            connect_args["ssl_context"] = ssl.create_default_context()
        return clean_url, connect_args

    return url, {}


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite, Postgres/Supabase, or MySQL."""
    raw_url = database_url or Config.DATABASE_URL
    url, connect_args = _normalize_database_url(raw_url)
    engine_kwargs: dict = {
        "connect_args": connect_args,
        "pool_pre_ping": True,
        "future": True,
    }
    if url.startswith("postgresql+pg8000://") and (IS_VERCEL or ":6543/" in url):
        engine_kwargs["poolclass"] = NullPool
    engine = create_engine(url, **engine_kwargs)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


engine = build_engine()
SessionFactory = scoped_session(sessionmaker(bind=engine, autoflush=False, expire_on_commit=False))


def _apply_schema_migrations(eng: Engine) -> None:
    """Idempotently add newly introduced columns when upgrading an existing SQLite or Postgres DB."""
    if eng.dialect.name == "sqlite":
        with eng.begin() as conn:
            dest_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(destinations)"))}
            if dest_cols and "region" not in dest_cols:
                conn.execute(text("ALTER TABLE destinations ADD COLUMN region VARCHAR(40) NOT NULL DEFAULT 'South'"))

            amenity_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(local_amenities)"))}
            if amenity_cols and "diet_type" not in amenity_cols:
                conn.execute(text("ALTER TABLE local_amenities ADD COLUMN diet_type VARCHAR(32) NOT NULL DEFAULT 'Stay'"))

            spot_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(nearby_spots)"))}
            if spot_cols and "image_url" not in spot_cols:
                conn.execute(text("ALTER TABLE nearby_spots ADD COLUMN image_url VARCHAR(500) NOT NULL DEFAULT ''"))

            upload_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(uploaded_images)"))}
            if upload_cols and "thumbnail_data" not in upload_cols:
                conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN thumbnail_data TEXT"))
        return

    if eng.dialect.name == "postgresql":
        with eng.begin() as conn:
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS thumbnail_data TEXT"))


def init_db(target_engine: Engine | None = None) -> None:
    """Create all tables defined in ORM metadata and apply lightweight column migrations."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    _apply_schema_migrations(eng)


@contextmanager
def get_db_session(target_factory: scoped_session | sessionmaker | None = None) -> Iterator[Session]:
    """Provide a transactional database session scope."""
    factory = target_factory or SessionFactory
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
