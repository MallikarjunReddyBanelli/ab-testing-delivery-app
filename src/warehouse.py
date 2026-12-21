"""Small helpers around the DuckDB warehouse file."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import UnionType
from typing import Literal, Union, get_args, get_origin

import duckdb
import pandas as pd
from pydantic import BaseModel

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


_PANDAS_DTYPE = {str: "string", int: "Int64", float: "float64", bool: "boolean"}


def _column_dtype(annotation: object) -> str:
    """pandas dtype for a Pydantic field annotation, `X | None` and `Literal[...]` included."""
    if get_origin(annotation) is Literal:
        return "string"
    members = [arg for arg in get_args(annotation) if arg is not type(None)]
    if get_origin(annotation) in (Union, UnionType) and len(members) == 1:
        return _column_dtype(members[0])
    return _PANDAS_DTYPE.get(annotation, "string")


def rows_frame(rows: Sequence[BaseModel], model: type[BaseModel]) -> pd.DataFrame:
    """Rows of `model` as a frame whose column types come from the model, not from the data.

    DuckDB types a table from the frame it is created from, and a frame with no rows has
    nothing to infer from: its columns arrive as type "NULL". Typing from the model keeps a
    table's schema the same whether a run produced a thousand rows for it or none.
    """
    dtypes = {name: _column_dtype(field.annotation) for name, field in model.model_fields.items()}
    frame = pd.DataFrame([row.model_dump() for row in rows], columns=list(dtypes))
    return frame.astype(dtypes)


def write_table(con: duckdb.DuckDBPyConnection, schema: str, table: str, df: pd.DataFrame) -> None:
    """Create or replace `schema.table` from a DataFrame (used for the `analysis` schema)."""
    con.execute(f"create schema if not exists {schema}")
    con.register("_frame", df)
    try:
        con.execute(f"create or replace table {schema}.{table} as select * from _frame")
    finally:
        con.unregister("_frame")
