"""Peewee migrations -- 023_add_regions.py.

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

from frigate.models import Recordings

SQL = pw.SQL


def _is_postgres(database) -> bool:
    """Detect a PostgreSQL-backed peewee database without importing the
    optional driver."""
    return "postgres" in type(database).__name__.lower()


def migrate(migrator, database, fake=False, **kwargs):
    migrator.add_fields(
        Recordings,
        regions=pw.IntegerField(null=True),
    )
    # PostgreSQL spike: matching counterpart to 006_add_motion_active_objects.
    # The "recordings_activity" index references the "regions" column we
    # just added; on PG it could not be created in 006 (column did not
    # exist yet), so create it here instead. SQLite already has the index.
    if _is_postgres(database):
        migrator.sql(
            'CREATE INDEX IF NOT EXISTS "recordings_activity" ON "recordings" ("camera", "start_time" DESC, "regions")'
        )


def rollback(migrator, database, fake=False, **kwargs):
    migrator.remove_fields(Recordings, ["regions"])
