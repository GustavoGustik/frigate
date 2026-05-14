# `frigate.db.embeddings_store` — pgvector port

Frigate's semantic-search vector store has historically lived in two
`sqlite-vec` `vec0` virtual tables (`vec_thumbnails`, `vec_descriptions`,
both 768-dim, cosine). This module is the backend-agnostic seam that
lets the same call sites target either SQLite or PostgreSQL
(`pgvector`) without touching application code.

## Module surface

| Function | What it does |
|---|---|
| `create_tables(db)` | Create both tables (and HNSW indexes on PG). Called once at boot from `Embeddings.__init__`. |
| `drop_tables(db)` | Drop both tables. Reindex path only. |
| `upsert_thumbnail(db, event_id, embedding)` | Single-row INSERT … ON CONFLICT / INSERT OR REPLACE. |
| `upsert_thumbnails_batch(db, items)` | Multi-row form of the same. |
| `upsert_description(...)` / `upsert_descriptions_batch(...)` | Same for the description table. |
| `search_thumbnail(db, q, k=100, event_ids=None)` | KNN. Returns `[(id, distance), ...]`. |
| `search_description(...)` | Same. |
| `fetch_thumbnail_embedding(db, event_id) -> bytes \| None` | Point lookup. Returns raw `float32` bytes regardless of backend (callers use `np.frombuffer`). |
| `fetch_description_embedding(...)` | Same. |
| `delete(db, event_ids, kind="thumb" \| "desc")` | Bulk delete. |

The peewee `Database` is passed positionally; backend detection is a
class-name check on the database object. No `cfg` plumbing required.

## Schema on PostgreSQL

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE vec_thumbnails (
    id TEXT PRIMARY KEY,
    thumbnail_embedding vector(768) NOT NULL
);
CREATE INDEX vec_thumbnails_emb_hnsw
    ON vec_thumbnails USING hnsw (thumbnail_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);

-- identical shape for vec_descriptions / description_embedding
```

HNSW is preferred over IVFFlat for Frigate's workload because the table
grows incrementally; IVFFlat would need periodic `REINDEX` as the
centroid distribution drifts. See `docs/RESEARCH-CLUSTER-AND-PGVECTOR.md`
for the full rationale.

The tables are also created via `migrations/036_pgvector_embeddings.py`,
which is idempotent (`CREATE … IF NOT EXISTS`). Boot-time `create_tables`
is therefore a safe no-op on a freshly-migrated database.

## Embedding wire format

- SQLite: packed `float32` bytes (`frigate.util.builtin.serialize`),
  exactly as before.
- PostgreSQL with `pgvector.psycopg2` installed (the optional `pgvector`
  pip package): numpy arrays travel directly via the adapter. The store
  registers the adapter on the database's current connection the first
  time it touches it.
- PostgreSQL without the adapter: the store builds `'[0.1,0.2,...]'`
  literals and casts with `::vector`. Functionally equivalent, marginally
  slower.

`fetch_*_embedding` always returns packed `float32` bytes so callers
that do `np.frombuffer(row[0], dtype=np.float32)` keep working.

## KNN query

```sql
SELECT id, thumbnail_embedding <=> %s AS distance
FROM vec_thumbnails
ORDER BY thumbnail_embedding <=> %s
LIMIT 100;
```

`<=>` is cosine distance (matches `vector_cosine_ops`). The vector
parameter is repeated; pgvector's planner deduplicates so the index is
used once.

## Tuning knobs

Set on the PG server, not in Frigate:

- `hnsw.ef_search = 100` — query-time candidate-list size. Higher = better
  recall, slower queries. 100 matches Frigate's `k = 100`.
- `maintenance_work_mem = '1GB'` — needed only for bulk index builds.
- `max_parallel_maintenance_workers = 4` — same.

## Adding a new caller

Don't write raw SQL against `vec_thumbnails` / `vec_descriptions`. Call
into this module. Both backends are tested through the same surface, so
adding a feature that works on one and not the other is by construction
caught at review time.
