"""Paths and settings, resolved from environment variables with repo-relative defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var, "").strip()
    return Path(value).expanduser().resolve() if value else default


@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path
    duckdb_path: Path
    reports_dir: Path
    dbt_project_dir: Path
    policy_path: Path


def get_settings() -> Settings:
    """Read settings at call time (not import time) so tests can point at temp warehouses."""
    return Settings(
        raw_data_dir=_path_from_env("RAW_DATA_DIR", REPO_ROOT / "data" / "raw"),
        duckdb_path=_path_from_env(
            "DUCKDB_PATH", REPO_ROOT / "data" / "warehouse" / "delivery.duckdb"
        ),
        reports_dir=_path_from_env("REPORTS_DIR", REPO_ROOT / "reports"),
        dbt_project_dir=REPO_ROOT / "dbt",
        policy_path=_path_from_env(
            "DECISION_POLICY_PATH", REPO_ROOT / "config" / "decision_policy.yml"
        ),
    )
