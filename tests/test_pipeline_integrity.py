"""The warehouse must remove exactly the edge cases the generator injected: no more, no fewer."""

from __future__ import annotations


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


def test_courier_quirks_are_detected(healthy):
    t = healthy.truth
    assert (
        healthy.scalar("select count(*) from staging.stg_courier_deliveries where is_late_arriving")
        == t["late_arriving_courier_events"]
    )
    assert (
        healthy.scalar(
            "select count(*) from staging.stg_courier_deliveries where had_epoch_timestamp"
        )
        == t["epoch_ms_courier_events"]
    )


def test_epoch_and_iso_timestamps_parse_to_the_same_clock(healthy):
    # Both formats must land inside the experiment's operating window (start .. end + 4 days).
    bounds = healthy.scalar(
        """
        select count(*) from staging.stg_courier_deliveries
        where event_at < timestamp '2026-11-02' or event_at > timestamp '2026-11-20'
        """
    )
    assert bounds == 0


def test_variant_labels_are_normalised(healthy):
    assert (
        healthy.scalar(
            "select count(*) from staging.stg_user_exposures where variant not in ('control', 'treatment')"
        )
        == 0
    )
