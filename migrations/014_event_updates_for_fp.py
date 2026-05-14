"""Peewee migrations

Some examples (model - class or model name)::

    > Model = migrator.orm['model_name']            # Return model in current state by name

    > migrator.sql(sql)                             # Run custom SQL
    > migrator.run(func, *args, **kwargs)           # Run python code
    > migrator.create_model(Model)                  # Create a model (could be used as decorator)
    > migrator.remove_model(model, cascade=True)    # Remove a model
    > migrator.add_fields(model, **fields)          # Add fields to a model
    > migrator.change_fields(model, **fields)       # Change fields
    > migrator.remove_fields(model, *field_names, cascade=True)
    > migrator.rename_field(model, old_field_name, new_field_name)
    > migrator.rename_table(model, new_table_name)
    > migrator.add_index(model, *col_names, unique=False)
    > migrator.drop_index(model, *col_names)
    > migrator.add_not_null(model, *field_names)
    > migrator.drop_not_null(model, *field_names)
    > migrator.add_default(model, field_name, default)

"""

import peewee as pw

from frigate.models import Event

SQL = pw.SQL


def _is_postgres(database) -> bool:
    """Detect a PostgreSQL-backed peewee database without importing the
    optional driver."""
    return "postgres" in type(database).__name__.lower()


def migrate(migrator, database, fake=False, **kwargs):
    migrator.add_fields(
        Event,
        score=pw.FloatField(null=True),
        model_hash=pw.CharField(max_length=32, null=True),
        detector_type=pw.CharField(max_length=32, null=True),
        model_type=pw.CharField(max_length=32, null=True),
    )

    migrator.drop_not_null(Event, "area", "false_positive")

    # PostgreSQL spike: peewee's `migrator.add_default(Event,
    # "false_positive", 0)` resolves the default via the ORM, and because
    # `Event.false_positive` is declared as `BooleanField`, peewee renders
    # the default as a boolean literal (`UPDATE event SET false_positive
    # = false`). The actual column is INTEGER (created that way back in
    # migration 001 for SQLite compatibility), so PG rejects the type
    # mismatch. Use raw SQL to set both the default and backfill values
    # as integers on PG; keep the ORM helper on SQLite for parity with
    # existing installs.
    if _is_postgres(database):
        migrator.sql('ALTER TABLE "event" ALTER COLUMN "false_positive" SET DEFAULT 0')
        migrator.sql(
            'UPDATE "event" SET "false_positive" = 0 WHERE "false_positive" IS NULL'
        )
    else:
        migrator.add_default(Event, "false_positive", 0)


def rollback(migrator, database, fake=False, **kwargs):
    pass
