"""Small helpers around the DuckDB warehouse file."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from src.config import get_settings


@contextmanager
def connect(
    path: Path | None = None, *, read_only: bool = True
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open the warehouse; read-only by default so readers never block or mutate it."""
    db_path = path or get_settings().duckdb_path
    if not db_path.exists():
        raise FileNotFoundError(
            f"warehouse not found at {db_path}; run `make seed transform` first"
        )
    con = duckdb.connect(str(db_path), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def query_df(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pd.DataFrame:
    return con.execute(sql, params or []).df()


class StaleArtifactError(RuntimeError):
    """A report on disk was computed from a different landed batch than the marts now hold."""


def warehouse_run_id(con: duckdb.DuckDBPyConnection) -> str:
    """The landed batch the marts were built from (`marts.mart_pipeline_run`, one row)."""
    return str(con.execute("select run_id from marts.mart_pipeline_run").fetchone()[0])


def require_same_run(con: duckdb.DuckDBPyConnection, artifact: str, run_id: str) -> None:
    """Refuse to combine an artifact with a warehouse that was rebuilt since it was written."""
    current = warehouse_run_id(con)
    if run_id != current:
        raise StaleArtifactError(
            f"{artifact} was computed from batch {run_id}, but the warehouse holds batch "
            f"{current}: re-run `make analyze`"
        )


def write_table(con: duckdb.DuckDBPyConnection, schema: str, table: str, df: pd.DataFrame) -> None:
    """Create or replace `schema.table` from a DataFrame (used for the `analysis` schema)."""
    con.execute(f"create schema if not exists {schema}")
    con.register("_frame", df)
    try:
        con.execute(f"create or replace table {schema}.{table} as select * from _frame")
    finally:
        con.unregister("_frame")
