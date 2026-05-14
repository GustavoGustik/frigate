"""Peewee migrations -- 036_pgvector_embeddings.py.

Create the pgvector-backed embedding tables when running on PostgreSQL.
On SQLite this migration is a no-op: the ``sqlite-vec`` virtual tables
(``vec_thumbnails`` / ``vec_descriptions``) are created at runtime by
``frigate.db.embeddings_store.create_tables`` when the embeddings
subsystem starts up, not via peewee migrations.

The PG path issues:

  CREATE EXTENSION IF NOT EXISTS vector;
  CREATE TABLE  vec_thumbnails   (id TEXT PK, thumbnail_embedding vector(768));
  CREATE TABLE  vec_descriptions (id TEXT PK, description_embedding vector(768));
  CREATE INDEX  ... USING hnsw (... vector_cosine_ops) WITH (m=16, ef_construction=200);

If the extension is not available the migration raises with an
actionable error pointing at the pgvector install docs.

Some examples (model - class or model_name)::

    > Model = migrator.orm['model_name']            # Return model in current state by name
    > migrator.sql(sql)                             # Run custom SQL

"""

import peewee as pw

SQL = pw.SQL


def _is_pg(database) -> bool:
    return "Postgresql" in type(database).__name__


def migrate(migrator, database, fake=False, **kwargs):
    if not _is_pg(database):
        # SQLite: virtual tables are runtime-managed. Nothing to do here.
        return

    try:
        migrator.sql("CREATE EXTENSION IF NOT EXISTS vector;")
    except Exception as e:  # pragma: no cover — surfaces at deploy time
        raise RuntimeError(
            "pgvector extension is not available on this PostgreSQL server. "
            "Install it first: https://github.com/pgvector/pgvector#installation "
            f"(original error: {e!r})"
        ) from e

    migrator.sql(
        """
        CREATE TABLE IF NOT EXISTS vec_thumbnails (
            id TEXT PRIMARY KEY,
            thumbnail_embedding vector(768) NOT NULL
        )
        """
    )
    migrator.sql(
        """
        CREATE TABLE IF NOT EXISTS vec_descriptions (
            id TEXT PRIMARY KEY,
            description_embedding vector(768) NOT NULL
        )
        """
    )
    migrator.sql(
        """
        CREATE INDEX IF NOT EXISTS vec_thumbnails_emb_hnsw
        ON vec_thumbnails USING hnsw (thumbnail_embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 200)
        """
    )
    migrator.sql(
        """
        CREATE INDEX IF NOT EXISTS vec_descriptions_emb_hnsw
        ON vec_descriptions USING hnsw (description_embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 200)
        """
    )


def rollback(migrator, database, fake=False, **kwargs):
    if not _is_pg(database):
        return
    migrator.sql("DROP INDEX IF EXISTS vec_descriptions_emb_hnsw")
    migrator.sql("DROP INDEX IF EXISTS vec_thumbnails_emb_hnsw")
    migrator.sql("DROP TABLE IF EXISTS vec_descriptions")
    migrator.sql("DROP TABLE IF EXISTS vec_thumbnails")
