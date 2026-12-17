"""Smoke tests: the Streamlit app renders every tab without errors on real scenario outputs."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def _run(monkeypatch, scenario) -> AppTest:
    monkeypatch.setenv("DUCKDB_PATH", str(scenario.duckdb_path))
    monkeypatch.setenv("REPORTS_DIR", str(scenario.reports_dir))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    return app


def test_dashboard_renders_the_healthy_readout(monkeypatch, healthy):
    app = _run(monkeypatch, healthy)
    assert not app.exception
    assert app.title[0].value.startswith("🚚 ETA promise")
    assert app.success[0].value.startswith("Ship:")
    assert [t.label for t in app.tabs] == [
        "Decision memo",
        "Funnel",
        "Lift: raw vs CUPED",
        "Guardrails",
        "Reliability",
        "Investigation",
        "Experiment health",
        "Data quality",
    ]
    labels = [m.label for m in app.metric]
    assert "Sample ratio check" in labels
    assert "CUPED variance reduction" in labels
    # Reliability tab: the peeking simulation and the earliest always-valid call.
    assert {"Naive daily peeking", "Always-valid (mSPRT)", "Earliest safe call"} <= set(labels)


@pytest.mark.parametrize(("name", "banner"), [("srm", "warning"), ("cancel_spike", "error")])
def test_dashboard_surfaces_blocked_decisions(monkeypatch, scenarios, name, banner):
    app = _run(monkeypatch, scenarios.get(name))
    assert not app.exception
    headline = {"srm": "Do not decide yet", "cancel_spike": "Roll back"}[name]
    assert headline in getattr(app, banner)[0].value
    # Investigation tab: the root cause is called out.
    cause = {"srm": "app version 8.12.0", "cancel_spike": "dinner peak"}[name]
    assert any(cause in w.value for w in app.warning)


def test_dashboard_says_when_symptoms_are_broad_based(monkeypatch, healthy):
    app = _run(monkeypatch, healthy)
    assert any("broad-based" in i.value for i in app.info)


def test_dashboard_explains_how_to_get_data(monkeypatch, tmp_path):
    monkeypatch.setenv("DUCKDB_PATH", str(tmp_path / "missing.duckdb"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert "make seed transform analyze" in app.info[0].value
