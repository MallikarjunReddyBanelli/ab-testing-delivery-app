"""One batch, end to end: the marts, analysis.*, the JSON reports and the dashboard must agree
on which landed batch they describe, and refuse to be mixed when they do not."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ai_readout import generate_readout
from src.decision_policy import load_policy
from src.investigator import InvestigationRun, run_investigation
from src.llm_providers import OfflineProvider
from src.stats_engine import AnalysisResult
from src.warehouse import StaleArtifactError

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def test_run_id_is_the_same_in_every_store(healthy):
    run_id = healthy.manifest["run_id"]
    assert healthy.scalar("select run_id from marts.mart_pipeline_run") == run_id
    assert healthy.scalar("select run_id from analysis.run_config") == run_id
    assert healthy.stats()["run_id"] == run_id
    assert healthy.investigation()["run_id"] == run_id
    assert healthy.readout()["run_id"] == run_id


def test_scenarios_get_different_run_ids(scenarios):
    ids = {name: scenarios.get(name).manifest["run_id"] for name in ("healthy", "srm")}
    assert ids["healthy"] != ids["srm"]


def test_investigation_and_memo_refuse_statistics_from_another_batch(scenarios):
    healthy, srm = scenarios.get("healthy"), scenarios.get("srm")
    stale_stats = AnalysisResult.model_validate(healthy.stats())
    policy = load_policy()
    with pytest.raises(StaleArtifactError, match=r"stats_results\.json"):
        run_investigation(stale_stats, policy, OfflineProvider(), srm.duckdb_path)
    with pytest.raises(StaleArtifactError, match=r"stats_results\.json"):
        generate_readout(stale_stats, policy, OfflineProvider(), srm.duckdb_path)

    fresh_stats = AnalysisResult.model_validate(srm.stats())
    stale_investigation = InvestigationRun.model_validate(healthy.investigation())
    with pytest.raises(StaleArtifactError, match=r"investigation\.json"):
        generate_readout(
            fresh_stats,
            policy,
            OfflineProvider(),
            srm.duckdb_path,
            investigation=stale_investigation,
        )


def test_dashboard_refuses_reports_from_another_batch(monkeypatch, scenarios):
    # The state `make seed SRM=1 && make transform && make dashboard` leaves behind.
    healthy, srm = scenarios.get("healthy"), scenarios.get("srm")
    monkeypatch.setenv("DUCKDB_PATH", str(srm.duckdb_path))
    monkeypatch.setenv("REPORTS_DIR", str(healthy.reports_dir))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert "different data batch" in app.error[0].value
    assert "stats_results.json" in app.error[0].value
    assert len(app.metric) == 0
    assert len(app.tabs) == 0
