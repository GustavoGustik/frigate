"""Peewee migrations -- 037_pg_boolean_columns.py.

PostgreSQL-only schema fixup: convert columns that store boolean values
to a real PG ``boolean`` type.

History: Frigate's SQLite schema uses ``INTEGER`` columns to store boolean
flags (``false_positive``, ``has_clip``, ``has_snapshot``,
``retain_indefinitely``, ``in_progress``, ``has_been_reviewed``). On
SQLite that is fine because the type system is loose. On PostgreSQL,
``peewee.BooleanField`` always renders boolean literals (``true``/
``false``) in INSERT/UPDATE, which mismatches an ``integer`` column and
raises ``DatatypeMismatch``. This migration brings the PG schema into
agreement with the ORM type declarations.

SQLite is a no-op.
"""

import peewee as pw  # noqa: F401


def _is_postgres(database) -> bool:
    return "postgres" in type(database).__name__.lower()


BOOL_COLUMNS = [
    # (table, column)
    ("event", "false_positive"),
    ("event", "has_clip"),
    ("event", "has_snapshot"),
    ("event", "retain_indefinitely"),
    ("export", "in_progress"),
    ("userreviewstatus", "has_been_reviewed"),
]


def migrate(migrator, database, fake=False, **kwargs):
    if not _is_postgres(database):
        return

    for table, col in BOOL_COLUMNS:
        # USING clause coerces existing 0/1 values to false/true; without
        # it PG refuses the type change.
        migrator.sql(
            f'ALTER TABLE "{table}" '
            f'ALTER COLUMN "{col}" DROP DEFAULT, '
            f'ALTER COLUMN "{col}" TYPE boolean '
            f'USING ("{col}"::int <> 0)'
        )

    # Restore sensible defaults to match peewee model declarations.
    defaults = {
        ("event", "false_positive"): False,
        ("event", "has_clip"): True,
        ("event", "has_snapshot"): True,
        ("event", "retain_indefinitely"): False,
        ("userreviewstatus", "has_been_reviewed"): False,
    }
    for (table, col), default in defaults.items():
        migrator.sql(
            f'ALTER TABLE "{table}" ALTER COLUMN "{col}" SET DEFAULT {str(default).lower()}'
        )


def rollback(migrator, database, fake=False, **kwargs):
    if not _is_postgres(database):
        return
    for table, col in BOOL_COLUMNS:
        migrator.sql(
            f'ALTER TABLE "{table}" '
            f'ALTER COLUMN "{col}" DROP DEFAULT, '
            f'ALTER COLUMN "{col}" TYPE integer '
            f'USING (CASE WHEN "{col}" THEN 1 ELSE 0 END)'
        )
