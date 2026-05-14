"""
Backend-agnostic embeddings vector store.

Frigate's semantic search has historically lived in two ``sqlite-vec``
``vec0`` virtual tables (``vec_thumbnails`` / ``vec_descriptions``). This
module centralises every read/write/maintenance operation so callers can
target either backend without knowing the wire details:

- SQLite: virtual tables + ``MATCH ? AND k = N`` KNN, unchanged from the
  pre-PG era. Embeddings travel as packed ``float32`` bytes.
- PostgreSQL: regular tables with a ``vector(768)`` column and an HNSW
  index per ``vector_cosine_ops``. KNN uses the ``<=>`` cosine-distance
  operator. Requires the `pgvector` extension installed in the database.

The functions below dispatch on the configured backend via
``frigate.db.factory.is_postgres``. The SQLite path is a near-verbatim
extraction of the existing call sites so there is **zero behavioural
change** for SQLite users.

Schema on the PG side::

    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE vec_thumbnails (
        id TEXT PRIMARY KEY,
        thumbnail_embedding vector(768) NOT NULL
    );
    CREATE INDEX vec_thumbnails_emb_hnsw
        ON vec_thumbnails USING hnsw (thumbnail_embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 200);

    -- same shape for vec_descriptions / description_embedding

Embedding wire format
---------------------

- SQLite: packed ``float32`` bytes (``frigate.util.builtin.serialize``).
- PostgreSQL: either a numpy array adapted by ``pgvector.psycopg2``
  (preferred — registered on every new connection via a peewee connect
  hook) or, as a fallback when the adapter is missing, a string literal
  of the form ``'[0.1, 0.2, ...]'::vector`` built in Python.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Sequence, Tuple

import numpy as np

from frigate.util.builtin import deserialize, serialize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


def _is_pg(db: Any) -> bool:
    """True when ``db`` is a peewee PostgreSQL database instance.

    Avoids importing playhouse modules eagerly so the SQLite-only install
    path (no psycopg2) keeps working.
    """
    cls_name = type(db).__name__
    # PostgresqlDatabase, PooledPostgresqlDatabase, PostgresqlExtDatabase,
    # PooledPostgresqlExtDatabase all share the "Postgresql" prefix.
    return "Postgresql" in cls_name


# ---------------------------------------------------------------------------
# pgvector adapter registration
# ---------------------------------------------------------------------------

_PGVECTOR_REGISTERED: set[int] = set()


def _register_pgvector(db: Any) -> bool:
    """Try to wire ``pgvector.psycopg2.register_vector`` into ``db``.

    Returns True on success, False when the adapter is unavailable (in
    which case callers fall back to building ``'[...]'::vector`` literals
    in SQL). The adapter is registered lazily on the current connection;
    if peewee opens a fresh connection later we re-register on demand.
    """
    if id(db) in _PGVECTOR_REGISTERED:
        return True
    try:
        from pgvector.psycopg2 import register_vector  # type: ignore[import-not-found]
    except Exception:
        logger.debug(
            "pgvector.psycopg2 not installed; using string vector literals."
        )
        return False
    try:
        conn = db.connection()
        register_vector(conn)
        _PGVECTOR_REGISTERED.add(id(db))
        return True
    except Exception as e:
        logger.debug("pgvector register_vector failed: %s", e)
        return False


def _vector_literal(embedding: Any) -> str:
    """Render a vector as the string form pgvector accepts in SQL.

    Accepts numpy arrays, lists/tuples of floats, or the legacy packed
    float32 bytes (SQLite serialisation path) and unpacks them.
    """
    if isinstance(embedding, (bytes, bytearray)):
        vec = deserialize(bytes(embedding))
    elif isinstance(embedding, np.ndarray):
        vec = embedding.flatten().tolist()
    elif isinstance(embedding, (list, tuple)):
        vec = list(embedding)
    else:
        raise TypeError(
            f"Unsupported embedding type for pgvector: {type(embedding)!r}"
        )
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _to_numpy(embedding: Any) -> np.ndarray:
    """Coerce any accepted embedding shape into a float32 numpy array."""
    if isinstance(embedding, np.ndarray):
        return embedding.astype(np.float32, copy=False)
    if isinstance(embedding, (bytes, bytearray)):
        return np.asarray(deserialize(bytes(embedding)), dtype=np.float32)
    if isinstance(embedding, (list, tuple)):
        return np.asarray(embedding, dtype=np.float32)
    raise TypeError(f"Unsupported embedding type: {type(embedding)!r}")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


_PG_DDL_THUMB = """
CREATE TABLE IF NOT EXISTS vec_thumbnails (
    id TEXT PRIMARY KEY,
    thumbnail_embedding vector(768) NOT NULL
);
"""

_PG_DDL_DESC = """
CREATE TABLE IF NOT EXISTS vec_descriptions (
    id TEXT PRIMARY KEY,
    description_embedding vector(768) NOT NULL
);
"""

_PG_DDL_THUMB_INDEX = """
CREATE INDEX IF NOT EXISTS vec_thumbnails_emb_hnsw
ON vec_thumbnails USING hnsw (thumbnail_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 200);
"""

_PG_DDL_DESC_INDEX = """
CREATE INDEX IF NOT EXISTS vec_descriptions_emb_hnsw
ON vec_descriptions USING hnsw (description_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 200);
"""


def create_tables(db: Any) -> None:
    """Create the two embedding tables/indexes on whichever backend ``db`` is."""
    if _is_pg(db):
        try:
            db.execute_sql("CREATE EXTENSION IF NOT EXISTS vector;")
        except Exception as e:
            logger.error(
                "Failed to enable the pgvector extension. "
                "Install it on your PostgreSQL server first: "
                "https://github.com/pgvector/pgvector#installation -- error: %s",
                e,
            )
            raise
        db.execute_sql(_PG_DDL_THUMB)
        db.execute_sql(_PG_DDL_DESC)
        db.execute_sql(_PG_DDL_THUMB_INDEX)
        db.execute_sql(_PG_DDL_DESC_INDEX)
        _register_pgvector(db)
        return

    # SQLite: keep the legacy vec0 virtual tables exactly as before.
    db.execute_sql(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_thumbnails USING vec0(
            id TEXT PRIMARY KEY,
            thumbnail_embedding FLOAT[768] distance_metric=cosine
        );
        """
    )
    db.execute_sql(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_descriptions USING vec0(
            id TEXT PRIMARY KEY,
            description_embedding FLOAT[768] distance_metric=cosine
        );
        """
    )


def drop_tables(db: Any) -> None:
    """Drop both embedding tables. Used by the reindex path."""
    if _is_pg(db):
        db.execute_sql("DROP TABLE IF EXISTS vec_thumbnails;")
        db.execute_sql("DROP TABLE IF EXISTS vec_descriptions;")
        return
    db.execute_sql("DROP TABLE IF EXISTS vec_descriptions;")
    db.execute_sql("DROP TABLE IF EXISTS vec_thumbnails;")


# ---------------------------------------------------------------------------
# Upsert (single + batch) for thumbnails and descriptions
# ---------------------------------------------------------------------------


def _pg_upsert_one(
    db: Any, table: str, column: str, event_id: str, embedding: Any
) -> None:
    if _register_pgvector(db):
        sql = (
            f"INSERT INTO {table} (id, {column}) VALUES (%s, %s) "
            f"ON CONFLICT (id) DO UPDATE SET {column} = EXCLUDED.{column}"
        )
        db.execute_sql(sql, (event_id, _to_numpy(embedding)))
    else:
        # Fallback: build the vector literal in Python, cast in SQL.
        sql = (
            f"INSERT INTO {table} (id, {column}) VALUES (%s, %s::vector) "
            f"ON CONFLICT (id) DO UPDATE SET {column} = EXCLUDED.{column}"
        )
        db.execute_sql(sql, (event_id, _vector_literal(embedding)))


def _pg_upsert_batch(
    db: Any,
    table: str,
    column: str,
    items: Sequence[Tuple[str, Any]],
) -> None:
    if not items:
        return
    if _register_pgvector(db):
        placeholders = ", ".join(["(%s, %s)"] * len(items))
        sql = (
            f"INSERT INTO {table} (id, {column}) VALUES {placeholders} "
            f"ON CONFLICT (id) DO UPDATE SET {column} = EXCLUDED.{column}"
        )
        params: list[Any] = []
        for event_id, emb in items:
            params.append(event_id)
            params.append(_to_numpy(emb))
        db.execute_sql(sql, params)
    else:
        placeholders = ", ".join(["(%s, %s::vector)"] * len(items))
        sql = (
            f"INSERT INTO {table} (id, {column}) VALUES {placeholders} "
            f"ON CONFLICT (id) DO UPDATE SET {column} = EXCLUDED.{column}"
        )
        params = []
        for event_id, emb in items:
            params.append(event_id)
            params.append(_vector_literal(emb))
        db.execute_sql(sql, params)


def upsert_thumbnail(db: Any, event_id: str, embedding: Any) -> None:
    if _is_pg(db):
        _pg_upsert_one(db, "vec_thumbnails", "thumbnail_embedding", event_id, embedding)
        return
    # SQLite legacy path: embedding is packed float32 bytes.
    if not isinstance(embedding, (bytes, bytearray)):
        embedding = serialize(embedding)
    db.execute_sql(
        """
        INSERT OR REPLACE INTO vec_thumbnails(id, thumbnail_embedding)
        VALUES(?, ?)
        """,
        (event_id, embedding),
    )


def upsert_thumbnails_batch(
    db: Any, items: Sequence[Tuple[str, Any]]
) -> None:
    if not items:
        return
    if _is_pg(db):
        _pg_upsert_batch(db, "vec_thumbnails", "thumbnail_embedding", items)
        return
    flat: list[Any] = []
    for event_id, emb in items:
        flat.append(event_id)
        flat.append(
            emb if isinstance(emb, (bytes, bytearray)) else serialize(emb)
        )
    db.execute_sql(
        """
        INSERT OR REPLACE INTO vec_thumbnails(id, thumbnail_embedding)
        VALUES {}
        """.format(", ".join(["(?, ?)"] * len(items))),
        flat,
    )


def upsert_description(db: Any, event_id: str, embedding: Any) -> None:
    if _is_pg(db):
        _pg_upsert_one(
            db, "vec_descriptions", "description_embedding", event_id, embedding
        )
        return
    if not isinstance(embedding, (bytes, bytearray)):
        embedding = serialize(embedding)
    db.execute_sql(
        """
        INSERT OR REPLACE INTO vec_descriptions(id, description_embedding)
        VALUES(?, ?)
        """,
        (event_id, embedding),
    )


def upsert_descriptions_batch(
    db: Any, items: Sequence[Tuple[str, Any]]
) -> None:
    if not items:
        return
    if _is_pg(db):
        _pg_upsert_batch(db, "vec_descriptions", "description_embedding", items)
        return
    flat: list[Any] = []
    for event_id, emb in items:
        flat.append(event_id)
        flat.append(
            emb if isinstance(emb, (bytes, bytearray)) else serialize(emb)
        )
    db.execute_sql(
        """
        INSERT OR REPLACE INTO vec_descriptions(id, description_embedding)
        VALUES {}
        """.format(", ".join(["(?, ?)"] * len(items))),
        flat,
    )


# ---------------------------------------------------------------------------
# KNN search
# ---------------------------------------------------------------------------


def _pg_knn(
    db: Any,
    table: str,
    column: str,
    query_embedding: Any,
    k: int,
    event_ids: list[str] | None,
) -> list[tuple[str, float]]:
    where = ""
    extra_params: list[Any] = []
    if event_ids:
        placeholders = ", ".join(["%s"] * len(event_ids))
        where = f" WHERE id IN ({placeholders})"
        extra_params = list(event_ids)

    if _register_pgvector(db):
        q_param = _to_numpy(query_embedding)
        sql = (
            f"SELECT id, {column} <=> %s AS distance FROM {table}"
            f"{where} ORDER BY {column} <=> %s LIMIT %s"
        )
        params: list[Any] = [q_param, *extra_params, q_param, k]
    else:
        lit = _vector_literal(query_embedding)
        sql = (
            f"SELECT id, {column} <=> %s::vector AS distance FROM {table}"
            f"{where} ORDER BY {column} <=> %s::vector LIMIT %s"
        )
        params = [lit, *extra_params, lit, k]
    cursor = db.execute_sql(sql, params)
    return list(cursor.fetchall())


def search_thumbnail(
    db: Any,
    query_embedding: Any,
    k: int = 100,
    event_ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    if _is_pg(db):
        return _pg_knn(
            db,
            "vec_thumbnails",
            "thumbnail_embedding",
            query_embedding,
            k,
            event_ids,
        )

    if not isinstance(query_embedding, (bytes, bytearray)):
        query_embedding = serialize(query_embedding)
    sql_query = (
        "SELECT id, distance FROM vec_thumbnails "
        "WHERE thumbnail_embedding MATCH ? AND k = ?"
    )
    params: list[Any] = [query_embedding, k]
    if event_ids:
        sql_query += " AND id IN ({})".format(",".join("?" * len(event_ids)))
        params.extend(event_ids)
    sql_query += " ORDER BY distance"
    return list(db.execute_sql(sql_query, params).fetchall())


def search_description(
    db: Any,
    query_embedding: Any,
    k: int = 100,
    event_ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    if _is_pg(db):
        return _pg_knn(
            db,
            "vec_descriptions",
            "description_embedding",
            query_embedding,
            k,
            event_ids,
        )

    if not isinstance(query_embedding, (bytes, bytearray)):
        query_embedding = serialize(query_embedding)
    sql_query = (
        "SELECT id, distance FROM vec_descriptions "
        "WHERE description_embedding MATCH ? AND k = ?"
    )
    params: list[Any] = [query_embedding, k]
    if event_ids:
        sql_query += " AND id IN ({})".format(",".join("?" * len(event_ids)))
        params.extend(event_ids)
    sql_query += " ORDER BY distance"
    return list(db.execute_sql(sql_query, params).fetchall())


# ---------------------------------------------------------------------------
# Point lookups (used by semantic-triggers and the API)
# ---------------------------------------------------------------------------


def fetch_thumbnail_embedding(db: Any, event_id: str) -> bytes | None:
    """Return the raw float32 bytes for a single thumbnail embedding, or None."""
    if _is_pg(db):
        cursor = db.execute_sql(
            "SELECT thumbnail_embedding::text FROM vec_thumbnails WHERE id = %s",
            [event_id],
        )
        row = cursor.fetchone() if cursor else None
        if not row:
            return None
        return _vector_text_to_bytes(row[0])

    cursor = db.execute_sql(
        "SELECT thumbnail_embedding FROM vec_thumbnails WHERE id = ?",
        [event_id],
    )
    row = cursor.fetchone() if cursor else None
    return row[0] if row else None


def fetch_description_embedding(db: Any, event_id: str) -> bytes | None:
    if _is_pg(db):
        cursor = db.execute_sql(
            "SELECT description_embedding::text FROM vec_descriptions WHERE id = %s",
            [event_id],
        )
        row = cursor.fetchone() if cursor else None
        if not row:
            return None
        return _vector_text_to_bytes(row[0])

    cursor = db.execute_sql(
        "SELECT description_embedding FROM vec_descriptions WHERE id = ?",
        [event_id],
    )
    row = cursor.fetchone() if cursor else None
    return row[0] if row else None


def _vector_text_to_bytes(text: str) -> bytes:
    """Convert pgvector's '[1,2,3]' text form into packed float32 bytes.

    Used so semantic-triggers code (which calls ``np.frombuffer(..., float32)``
    on the returned value) keeps working identically on PG.
    """
    if text is None:
        return b""
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if not s:
        return b""
    vec = [float(x) for x in s.split(",")]
    return np.asarray(vec, dtype=np.float32).tobytes()


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


def delete(
    db: Any,
    event_ids: Iterable[str],
    kind: Literal["thumb", "desc"],
) -> None:
    ids = list(event_ids)
    if not ids:
        return
    table = "vec_thumbnails" if kind == "thumb" else "vec_descriptions"
    if _is_pg(db):
        placeholders = ",".join(["%s"] * len(ids))
        db.execute_sql(f"DELETE FROM {table} WHERE id IN ({placeholders})", ids)
        return
    placeholders = ",".join(["?"] * len(ids))
    db.execute_sql(f"DELETE FROM {table} WHERE id IN ({placeholders})", ids)
