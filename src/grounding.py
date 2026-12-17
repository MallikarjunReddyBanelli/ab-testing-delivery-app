"""Grounding checks shared by the decision memo and the investigation report.

Whatever a model writes is checked here, independently of which model wrote it:

* every number in the prose must equal a SQL-backed fact at the precision it is written;
* every citation must quote a fact's SQL verbatim, and that SQL is re-executed on a read-only
  connection with external file access disabled, where it must reproduce the cited value.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from src import formatting as fmt
from src.memo_schema import Fact

MAX_CLAIM_CHARS = 300
PERCENT_UNITS = {"rate", "pp", "pct", "share"}
SAFE_LITERAL = re.compile(r"^[A-Za-z0-9_:\-. ]+$")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def normalize_sql(sql: str) -> str:
    return " ".join(sql.split())


def sql_literal(value: str) -> str:
    if not SAFE_LITERAL.match(value):
        raise ValueError(f"refusing to embed {value!r} in SQL")
    return f"'{value}'"


@contextmanager
def citation_connection(db_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Read-only connection that cannot touch files outside the warehouse."""
    con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False})
    try:
        yield con
    finally:
        con.close()


def make_fact(
    con: duckdb.DuckDBPyConnection, fact_id: str, label: str, unit: str, sql: str
) -> Fact:
    """Run `sql` (which must return exactly one value) and wrap the value as a fact."""
    sql = normalize_sql(sql)
    rows = con.execute(sql).fetchall()
    if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
        raise ValueError(f"fact {fact_id} did not return exactly one value: {sql}")
    value = float(rows[0][0])
    return Fact(
        fact_id=fact_id,
        label=label,
        value=value,
        unit=unit,
        display=fmt.by_unit(unit, value),
        sql=sql,
    )


class Grounding:
    """Is every number in a text one of the facts, at the precision it is written?

    Segment names that contain digits (an app version such as 8.12.0) are allowed literals and
    are removed before numbers are extracted, like the experiment's own start and end dates.
    """

    def __init__(
        self,
        facts: list[Fact],
        allowed_dates: set[str],
        allowed_literals: set[str] | frozenset[str] = frozenset(),
    ):
        self.allowed_dates = set(allowed_dates)
        # longest first, so "web-2026.11" is removed before any shorter literal inside it
        self.allowed_literals = sorted(allowed_literals, key=len, reverse=True)
        self._decimal_reps: list[float] = []
        self._integer_reps: set[int] = set()
        for fact in facts:
            if math.isnan(fact.value):
                continue
            reps = [abs(fact.value)]
            if fact.unit in PERCENT_UNITS:
                reps.append(abs(fact.value) * 100)
            reps += [float(tok.replace(",", "")) for tok in NUMBER.findall(fact.display)]
            for rep in reps:
                self._decimal_reps.append(rep)
                if math.isclose(rep, round(rep), abs_tol=1e-9):
                    self._integer_reps.add(round(rep))

    def number_is_grounded(self, token: str) -> bool:
        """A written number is grounded if it equals a fact at the precision it is written."""
        value = float(token.replace(",", ""))
        if "." not in token:
            return round(value) in self._integer_reps
        decimals = len(token.split(".", 1)[1])
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        return any(abs(rep - value) <= tolerance for rep in self._decimal_reps)

    def ungrounded_numbers(self, text: str) -> list[str]:
        for literal in self.allowed_literals:
            text = text.replace(literal, " ")
        bad = [d for d in ISO_DATE.findall(text) if d not in self.allowed_dates]
        text = ISO_DATE.sub(" ", text)
        return bad + [tok for tok in NUMBER.findall(text) if not self.number_is_grounded(tok)]


def execute_fact_sql(con: duckdb.DuckDBPyConnection, sql: str) -> float | None:
    """Run a cited SQL statement only if it is a single SELECT returning exactly one value."""
    statements = con.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        return None
    rows = con.execute(sql).fetchall()
    if len(rows) != 1 or len(rows[0]) != 1 or rows[0][0] is None:
        return None
    return float(rows[0][0])


def citation_issues(
    citations: list, facts: dict[str, Fact], con: duckdb.DuckDBPyConnection
) -> list[tuple[str, str]]:
    """(check, detail) for every citation that is unknown, forged, misquoted or irreproducible."""
    issues: list[tuple[str, str]] = []
    for c in citations:
        fact = facts.get(c.fact_id)
        if fact is None:
            issues.append(("citation", f"unknown fact_id '{c.fact_id}'"))
            continue
        if normalize_sql(c.sql) != fact.sql:
            issues.append(("citation", f"SQL for '{c.fact_id}' does not match the evidence pack"))
            continue
        if not math.isclose(c.value, fact.value, rel_tol=5e-3, abs_tol=1e-12):
            issues.append(
                ("citation", f"value for '{c.fact_id}' is {c.value}, evidence says {fact.value}")
            )
        reproduced = execute_fact_sql(con, fact.sql)
        if reproduced is None or not math.isclose(
            reproduced, fact.value, rel_tol=1e-9, abs_tol=1e-12
        ):
            issues.append(
                (
                    "citation",
                    f"re-running the SQL for '{c.fact_id}' gave {reproduced}, not {fact.value}",
                )
            )
        if len(c.claim) > MAX_CLAIM_CHARS:
            issues.append(
                ("schema", f"claim for '{c.fact_id}' is longer than {MAX_CLAIM_CHARS} characters")
            )
    return issues
