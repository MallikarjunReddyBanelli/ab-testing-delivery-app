-- Grain: one row, the landed batch this warehouse was built from.
--
-- Staging and intermediate models are views over the files in data/raw, so they change the
-- moment `make seed` rewrites those files. The marts are tables and do not. This row is the
-- marts' record of which batch they hold: src/stats_engine.py copies `run_id` into
-- analysis.run_config and reports/stats_results.json, the investigation and the memo carry it
-- forward, and every reader (src/warehouse.py:require_same_run, app/dashboard.py) refuses to
-- combine artifacts whose `run_id` differs from this one.
select
    run_id,
    scenario,
    generator_version,
    landed_user_exposures,
    landed_checkout_orders,
    landed_courier_deliveries,
    landed_user_pre_experiment_history
from {{ ref('stg_landing_manifest') }}
