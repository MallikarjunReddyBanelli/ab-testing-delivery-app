"""Shared fixtures: hermetic scenario warehouses built from scratch in temp directories.

Each scenario runs the real pipeline (generator -> dbt build) into its own folder, so tests
never touch `data/` and never depend on what `make` produced before.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pytest

from pipelines.generate_events import ScenarioConfig, generate

REPO_ROOT = Path(__file__).resolve().parents[1]
DBT_BIN = Path(sys.executable).with_name("dbt")

SCENARIOS: dict[str, ScenarioConfig] = {
    "healthy": ScenarioConfig(),
    "srm": ScenarioConfig(srm=True),
    "cancel_spike": ScenarioConfig(cancel_spike=True),
    "flat": ScenarioConfig(conversion_lift_pp=0.0),
}


@dataclass
class Scenario:
    name: str
    root: Path
    config: ScenarioConfig
    manifest: dict = field(default_factory=dict)

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def duckdb_path(self) -> Path:
        return self.root / "warehouse" / "delivery.duckdb"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def truth(self) -> dict[str, int]:
        return self.manifest["ground_truth"]

    def env(self) -> dict[str, str]:
        return {
            **os.environ,
            "RAW_DATA_DIR": str(self.raw_dir),
            "DUCKDB_PATH": str(self.duckdb_path),
            "REPORTS_DIR": str(self.reports_dir),
            "DO_NOT_TRACK": "1",
            "LLM_PROVIDER": "offline",
        }

    def connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.duckdb_path), read_only=True)

    def scalar(self, sql: str):
        with self.connect() as con:
            return con.execute(sql).fetchone()[0]

    def stats(self) -> dict:
        return json.loads((self.reports_dir / "stats_results.json").read_text())

    def readout(self) -> dict:
        return json.loads((self.reports_dir / "decision_memo.json").read_text())

    def investigation(self) -> dict:
        return json.loads((self.reports_dir / "investigation.json").read_text())

    def metric(self, name: str, estimator: str = "raw") -> dict:
        for m in self.stats()["metrics"]:
            if m["metric"] == name and m["estimator"] == estimator:
                return m
        raise KeyError(f"{name}/{estimator}")


def run_dbt(scenario: Scenario, *args: str) -> subprocess.CompletedProcess:
    cmd = [
        str(DBT_BIN),
        *args,
        "--project-dir",
        str(REPO_ROOT / "dbt"),
        "--profiles-dir",
        str(REPO_ROOT / "dbt"),
        "--target-path",
        str(scenario.root / "dbt_target"),
        "--log-path",
        str(scenario.root / "dbt_logs"),
    ]
    result = subprocess.run(cmd, env=scenario.env(), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise AssertionError(f"dbt {' '.join(args)} failed:\n{result.stdout[-4000:]}")
    return result


def run_module(scenario: Scenario, module: str, *args: str) -> subprocess.CompletedProcess:
    """Run a project CLI (e.g. `src.stats_engine`) against the scenario's warehouse."""
    result = subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=REPO_ROOT,
        env=scenario.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"{module} failed:\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}")
    return result


def build_scenario(name: str, root: Path) -> Scenario:
    scenario = Scenario(name=name, root=root, config=SCENARIOS[name])
    scenario.manifest = generate(scenario.config, scenario.raw_dir)
    scenario.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    run_dbt(scenario, "build")
    run_module(scenario, "src.stats_engine")
    run_module(scenario, "src.investigator")
    run_module(scenario, "src.ai_readout")
    return scenario


class ScenarioCache:
    """Builds each named scenario at most once per test session."""

    def __init__(self, factory: pytest.TempPathFactory) -> None:
        self._factory = factory
        self._built: dict[str, Scenario] = {}

    def get(self, name: str) -> Scenario:
        if name not in self._built:
            self._built[name] = build_scenario(name, self._factory.mktemp(f"scenario_{name}"))
        return self._built[name]


@pytest.fixture(scope="session")
def scenarios(tmp_path_factory: pytest.TempPathFactory) -> ScenarioCache:
    return ScenarioCache(tmp_path_factory)


@pytest.fixture(scope="session")
def healthy(scenarios: ScenarioCache) -> Scenario:
    return scenarios.get("healthy")


def read_manifest(raw_dir: Path) -> dict:
    return json.loads((raw_dir / "_manifest.json").read_text())


# --------------------------------------------------------------------------- AI eval summary

_EVAL_RESULTS: list[tuple[str, str]] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when == "call" and (
        "test_ai_evals.py" in report.nodeid or "test_investigation_evals.py" in report.nodeid
    ):
        module = report.nodeid.split("::", 1)[0].rsplit("/", 1)[-1].removesuffix(".py")
        _EVAL_RESULTS.append((f"{module}::{report.nodeid.split('::', 1)[1]}", report.outcome))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write a markdown table of AI eval outcomes to reports/ (gitignored) for the README."""
    if not _EVAL_RESULTS:
        return
    out = REPO_ROOT / "reports" / "ai_eval_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for _, outcome in _EVAL_RESULTS if outcome == "passed")
    lines = [
        f"# AI eval summary: {passed}/{len(_EVAL_RESULTS)} passed",
        "",
        "| Eval | Outcome |",
        "|---|---|",
        *[f"| `{name}` | {outcome} |" for name, outcome in _EVAL_RESULTS],
        "",
    ]
    out.write_text("\n".join(lines))
