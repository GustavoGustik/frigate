"""
Database backend factory.

Frigate has historically assumed SQLite. This module abstracts the
database creation so the rest of the codebase can work against either
SQLite (existing default) or PostgreSQL (experimental — see
docs/PostgreSQL.md).

The factory parses a `DatabaseConfig` (with optional `url` field) and
returns a peewee Database subclass with the right pragmas / connection
parameters.
"""
from __future__ import annotations

import logging
from typing import Tuple
from urllib.parse import urlparse

from playhouse.db_url import connect as peewee_connect

from frigate.config.database import DatabaseConfig
from frigate.db.sqlitevecq import SqliteVecQueueDatabase

logger = logging.getLogger(__name__)


SQLITE_SCHEMES = {"sqlite", "sqliteext", "sqliteqext"}
POSTGRES_SCHEMES = {"postgres", "postgresql", "psql"}


def is_postgres(cfg: DatabaseConfig) -> bool:
    """True when the configured database URL points at PostgreSQL."""
    if not cfg.url:
        return False
    return urlparse(cfg.url).scheme in POSTGRES_SCHEMES


def make_db(
    cfg: DatabaseConfig,
    *,
    timeout: int = 60,
    load_vec_extension: bool = False,
) -> Tuple[object, str]:
    """
    Return a (database, backend) tuple. `backend` is "sqlite" or "postgres".

    For SQLite, returns a SqliteVecQueueDatabase (the existing class).
    For PostgreSQL, returns a PooledPostgresqlExtDatabase via peewee's
    db_url helper.

    The caller is responsible for setting model `Meta.database` (peewee
    `bind` or `database_proxy.initialize()`).
    """
    if is_postgres(cfg):
        # PostgreSQL path — community / experimental.
        # Map a few SQLite pragmas to PG equivalents where reasonable;
        # ignore the rest.
        try:
            from playhouse.pool import PooledPostgresqlExtDatabase  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "PostgreSQL support requires `psycopg2-binary` and "
                "`playhouse.pool`. Add them to requirements before enabling."
            ) from e
        # playhouse.db_url forwards unknown kwargs (max_connections, etc.)
        # to ``psycopg2.connect()``, which rejects them. To get pooled+ext
        # behaviour we must promote the URL scheme. We rewrite
        #   postgres://     -> postgresqlext+pool://
        #   postgresql://   -> postgresqlext+pool://
        #   psql://         -> postgresqlext+pool://
        # so peewee selects ``PooledPostgresqlExtDatabase`` and routes the
        # pool-only kwargs to its constructor instead of libpq.
        parsed = urlparse(cfg.url)
        pooled_url = parsed._replace(scheme="postgresqlext+pool").geturl()
        db = peewee_connect(
            pooled_url,
            max_connections=16,
            stale_timeout=300,
            register_hstore=False,
        )
        # Vector storage on PostgreSQL is pgvector. The actual schema (and
        # the ``CREATE EXTENSION IF NOT EXISTS vector`` call) happens
        # inside ``frigate.db.embeddings_store.create_tables`` when the
        # embeddings subsystem starts. We just log a hint here so a
        # missing pgvector install surfaces clearly.
        if load_vec_extension:
            logger.warning(
                "semantic_search.enabled=True on PostgreSQL: ensure the "
                "pgvector extension is installed on the target database. "
                "See https://github.com/pgvector/pgvector#installation. "
                "The frigate.db.embeddings_store module will issue "
                "`CREATE EXTENSION IF NOT EXISTS vector;` on first use."
            )
            try:
                from pgvector.psycopg2 import register_vector  # type: ignore[import-not-found]  # noqa: F401
            except Exception:
                logger.warning(
                    "Optional dependency `pgvector` (Python adapter) is not "
                    "installed. Falling back to string vector literals — "
                    "install with `pip install pgvector` for best perf."
                )
        return db, "postgres"

    # Default: SQLite via the existing wrapper
    db = SqliteVecQueueDatabase(
        cfg.path,
        pragmas={
            "auto_vacuum": "FULL",
            "cache_size": -512 * 1000,
            "synchronous": "NORMAL",
        },
        timeout=timeout,
        load_vec_extension=load_vec_extension,
    )
    return db, "sqlite"


def make_migration_db(cfg: DatabaseConfig):
    """A throwaway connection used just to run peewee_migrate."""
    if is_postgres(cfg):
        from playhouse.postgres_ext import PostgresqlExtDatabase  # noqa: F401

        parsed = urlparse(cfg.url)
        db = PostgresqlExtDatabase(
            parsed.path.lstrip("/"),
            user=parsed.username,
            password=parsed.password,
            host=parsed.hostname,
            port=parsed.port or 5432,
            autorollback=True,
        )
        prepare_postgres_for_migrations(db)
        return db
    # SQLite path: existing behaviour.
    from playhouse.sqlite_ext import SqliteExtDatabase

    return SqliteExtDatabase(cfg.path)


def prepare_postgres_for_migrations(db) -> None:
    """
    Frigate's migration files use SQLite-flavoured DDL — types like
    ``DATETIME``, ``JSON``, ``REAL`` and ``BLOB`` are SQLite-specific
    spellings. PostgreSQL doesn't know ``DATETIME``/``BLOB``; the others
    happen to match real PG types (``json``, ``real``) but are inconsistent.

    Rather than fork every migration to branch on backend, register PG
    ``DOMAIN`` types that alias the SQLite spellings to PG equivalents.
    This makes every existing ``CREATE TABLE ... "ts" DATETIME ...``
    statement work unchanged.

    Note on ``datetime`` -> ``double precision``: Frigate's application
    code stores Unix-epoch *floats* (``time.time()``) in ``DateTimeField``
    columns. SQLite accepted that silently (no type coercion). If the
    domain aliased to ``timestamp`` the app would crash in `events.maintainer`
    with ``operator does not exist: datetime + integer`` and
    ``UPDATE reviewsegment SET end_time = 1778…  -- numeric vs datetime``.
    Aliasing to ``double precision`` preserves SQLite's semantics — Frigate
    can keep doing arithmetic on the values without per-column casts.
    This was confirmed end-to-end on a Mac mini live-camera soak
    (see ``docs/LIVE-E2E.md`` in the consumer repo).

    ``CREATE DOMAIN IF NOT EXISTS`` was added in PG 17, so we issue a
    DO block instead for compatibility back to PG 10.
    """
    db.connect(reuse_if_open=True)
    db.execute_sql(
        """
        DO $$ BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'datetime') THEN
                CREATE DOMAIN datetime AS double precision;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'blob') THEN
                CREATE DOMAIN blob AS bytea;
            END IF;
        END $$;
        """
    )
    db.commit()
