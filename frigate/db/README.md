# `frigate.db` — database backend abstraction

Frigate historically opened SQLite inline at every call site. This
package centralizes that so the same code targets SQLite (default) or
PostgreSQL (experimental, community feature).

## Modules

- `factory.py` — `make_db(cfg, *, timeout, load_vec_extension)` returns
  `(database, backend)`, `backend ∈ {"sqlite","postgres"}`.
  `make_migration_db(cfg)` returns a throwaway connection for
  `peewee_migrate`. `is_postgres(cfg)` guards SQLite-only paths
  (`PRAGMA wal_checkpoint`, manual `VACUUM`, file-copy backups).
- `sqlitevecq.py` — existing `SqliteVecQueueDatabase` wrapper that
  loads the `sqlite-vec` extension. Embeddings methods now delegate to
  `embeddings_store`.
- `embeddings_store.py` — backend-agnostic vector-store seam. Routes
  upserts / KNN / point lookups / deletes to `sqlite-vec` virtual
  tables on SQLite or to `pgvector`-backed tables on PostgreSQL. See
  `pgvector_README.md` for the module surface and schema.

## Routing

`DatabaseConfig.url` (optional). Unset → SQLite via `cfg.path`. Set to
`postgres://` / `postgresql://` → pooled PG via `playhouse.db_url`.

## Semantic search on PostgreSQL

Supported via `pgvector`. The factory warns (rather than aborts) when
`load_vec_extension=True` is requested on a PG URL, and
`embeddings_store.create_tables` issues `CREATE EXTENSION IF NOT EXISTS
vector` on first use. Migration `036_pgvector_embeddings.py` creates
the tables and HNSW indexes idempotently.

## Adding a new call site

Don't construct `SqliteQueueDatabase` directly — call `make_db(...)`.
Don't write raw SQL against `vec_thumbnails` / `vec_descriptions` —
call into `embeddings_store`. Guard SQLite-only maintenance with
`if not is_postgres(cfg): ...`.
