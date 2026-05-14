from typing import Optional

from pydantic import Field

from frigate.const import DEFAULT_DB_PATH

from .base import FrigateBaseModel

__all__ = ["DatabaseConfig"]


class DatabaseConfig(FrigateBaseModel):
    path: str = Field(
        default=DEFAULT_DB_PATH,
        title="Database path",
        description="Filesystem path where the Frigate SQLite database file will be stored.",
    )  # noqa: F821
    url: Optional[str] = Field(
        default=None,
        title="Database URL",
        description=(
            "Optional explicit database connection URL. When set, overrides `path`. "
            "Supported schemes: sqlite:///abs/path/to.db, "
            "postgres://user:pass@host:5432/dbname, postgresql://… "
            "(experimental — PostgreSQL support is a community feature, "
            "see docs/PostgreSQL.md)."
        ),
    )
