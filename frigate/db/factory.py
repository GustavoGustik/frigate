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

from typing import Optional, Tuple
from urllib.parse import urlparse

from playhouse.db_url import connect as peewee_connect

from frigate.config.database import DatabaseConfig
from frigate.db.sqlitevecq import SqliteVecQueueDatabase


SQLITE_SCHEMES = {"sqlite", "sqliteext", "sqliteqext"}
POSTGRES_SCHEMES = {"postgres", "postgresql", "psql"}


def _is_postgres(cfg: DatabaseConfig) -> bool:
    if not cfg.url:
        return False
    return urlparse(cfg.url).scheme in POSTGRES_SCHEMES


def is_postgres(cfg: DatabaseConfig) -> bool:
    return _is_postgres(cfg)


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
    if _is_postgres(cfg):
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
        db = peewee_connect(
            cfg.url,
            max_connections=16,
            stale_timeout=300,
            register_hstore=False,
        )
        # Vec extension is SQLite-only (sqlite-vec). For PostgreSQL the
        # equivalent would be `pgvector` — separate port, deferred.
        if load_vec_extension:
            raise RuntimeError(
                "semantic_search.enabled=True is not yet supported on PostgreSQL. "
                "Set semantic_search.enabled=False or use the SQLite backend. "
                "Tracked work: port sqlite-vec virtual tables to pgvector."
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
    if _is_postgres(cfg):
        from playhouse.postgres_ext import PostgresqlExtDatabase  # noqa: F401

        parsed = urlparse(cfg.url)
        return PostgresqlExtDatabase(
            parsed.path.lstrip("/"),
            user=parsed.username,
            password=parsed.password,
            host=parsed.hostname,
            port=parsed.port or 5432,
            autorollback=True,
        )
    # SQLite path: existing behaviour.
    from playhouse.sqlite_ext import SqliteExtDatabase

    return SqliteExtDatabase(cfg.path)
