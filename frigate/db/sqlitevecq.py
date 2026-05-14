import re
import sqlite3
from typing import Any

from playhouse.sqliteq import SqliteQueueDatabase

from frigate.db import embeddings_store


class SqliteVecQueueDatabase(SqliteQueueDatabase):
    def __init__(
        self, *args: Any, load_vec_extension: bool = False, **kwargs: Any
    ) -> None:
        self.load_vec_extension: bool = load_vec_extension
        # no extension necessary, sqlite will load correctly for each platform
        self.sqlite_vec_path = "/usr/local/lib/vec0"
        super().__init__(*args, **kwargs)

    def _connect(self, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn: sqlite3.Connection = super()._connect(*args, **kwargs)  # type: ignore[misc]
        if self.load_vec_extension:
            self._load_vec_extension(conn)

        # register REGEXP support
        self._register_regexp(conn)

        return conn

    def _load_vec_extension(self, conn: sqlite3.Connection) -> None:
        conn.enable_load_extension(True)
        conn.load_extension(self.sqlite_vec_path)
        conn.enable_load_extension(False)

    def _register_regexp(self, conn: sqlite3.Connection) -> None:
        def regexp(expr: str, item: str | None) -> bool:
            if item is None:
                return False
            try:
                return re.search(expr, item) is not None
            except re.error:
                return False

        conn.create_function("REGEXP", 2, regexp)

    # ---- Embeddings hooks -------------------------------------------------
    # Thin wrappers that delegate to ``frigate.db.embeddings_store`` so the
    # exact same call sites work against either SQLite (sqlite-vec virtual
    # tables) or PostgreSQL (pgvector). On a SQLite database (this class)
    # the store dispatches to the legacy ``vec0`` path, preserving byte-for
    # -byte behaviour with the pre-refactor implementation.

    def delete_embeddings_thumbnail(self, event_ids: list[str]) -> None:
        embeddings_store.delete(self, event_ids, kind="thumb")

    def delete_embeddings_description(self, event_ids: list[str]) -> None:
        embeddings_store.delete(self, event_ids, kind="desc")

    def drop_embeddings_tables(self) -> None:
        embeddings_store.drop_tables(self)

    def create_embeddings_tables(self) -> None:
        """Create the embedding tables/indexes (vec0 virtual tables on SQLite)."""
        embeddings_store.create_tables(self)
