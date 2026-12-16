"""The warehouse must remove exactly the edge cases the generator injected: no more, no fewer."""

from __future__ import annotations

import pytest

# Audit check names that map to a differently named ground-truth counter.
AUDIT_TO_TRUTH = {"order_status_updates_collapsed": "canceled_orders"}


def test_staging_removes_exactly_the_replayed_events(healthy):
    t, rows = healthy.truth, healthy.manifest["row_counts"]
    assert (
        healthy.scalar("select count(*) from staging.stg_user_exposures")
        == rows["user_exposures"] - t["duplicate_exposure_events"]
    )
    assert (
        healthy.scalar("select count(*) from staging.stg_courier_deliveries")
        == t["courier_events_unique"]
    )
    assert (
        healthy.scalar("select count(*) from staging.stg_user_pre_experiment_history")
        == t["pre_history_rows_unique"]
    )


def test_cdc_history_collapses_to_one_row_per_order(healthy):
    t = healthy.truth
    assert healthy.scalar("select count(*) from staging.stg_checkout_orders") == t["orders_total"]
    assert (
        healthy.scalar("select count(*) from staging.stg_checkout_orders where is_canceled")
        == t["canceled_orders"]
    )


def test_epoch_and_iso_timestamps_parse_to_the_same_clock(healthy):
    # Both formats must land inside the experiment's operating window (start .. end + 4 days).
    out_of_bounds = healthy.scalar(
        """
        select count(*) from staging.stg_courier_deliveries
        where event_at < timestamp '2026-11-02' or event_at > timestamp '2026-11-20'
        """
    )
    assert out_of_bounds == 0


@pytest.mark.parametrize("name", ["healthy", "srm", "cancel_spike", "flat"])
def test_audit_mart_finds_exactly_the_injected_edge_cases(scenarios, name):
    scenario = scenarios.get(name)
    with scenario.connect() as con:
        audit = dict(
            con.execute(
                "select check_name, affected_rows from marts.mart_data_quality_audit"
            ).fetchall()
        )
    assert len(audit) == 14
    for check, rows in audit.items():
        assert rows == scenario.truth[AUDIT_TO_TRUTH.get(check, check)], check


def test_attribution_keeps_exactly_the_eligible_orders_and_users(healthy):
    t = healthy.truth
    assert healthy.scalar("select count(*) from marts.fct_orders") == t["attributed_orders"]
    assert (
        healthy.scalar("select count(*) from marts.fct_experiment_user_metrics")
        == t["users_exposed_logged"] - t["crossover_users"]
    )


def test_srm_drop_shows_up_as_missing_treatment_users(scenarios):
    healthy, srm = scenarios.get("healthy"), scenarios.get("srm")
    query = "select count(*) from marts.fct_experiment_user_metrics where variant = '{}'"
    assert healthy.scalar(query.format("control")) == srm.scalar(query.format("control"))
    # Dropped users who would have been crossovers were already excluded in the healthy run.
    already_excluded = healthy.truth["crossover_users"] - srm.truth["crossover_users"]
    missing = healthy.scalar(query.format("treatment")) - srm.scalar(query.format("treatment"))
    assert missing == srm.truth["srm_dropped_users"] - already_excluded
