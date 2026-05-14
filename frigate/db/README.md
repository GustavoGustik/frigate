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
  loads the `sqlite-vec` extension.

## Routing

`DatabaseConfig.url` (optional). Unset → SQLite via `cfg.path`. Set to
`postgres://` / `postgresql://` → pooled PG via `playhouse.db_url`.

## Not yet on PostgreSQL

`semantic_search.enabled=true` uses `sqlite-vec` virtual tables and
`INSERT OR REPLACE`. The factory raises `RuntimeError` if
`load_vec_extension=True` is requested on PG. Pending: pgvector port.

## Adding a new call site

Don't construct `SqliteQueueDatabase` directly — call `make_db(...)`.
Guard SQLite-only maintenance with `if not is_postgres(cfg): ...`.
