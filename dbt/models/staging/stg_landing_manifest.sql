-- Grain: one row per landed batch (the generator writes one manifest per run).
select
    cast(run_id as varchar)                                 as run_id,
    cast(scenario as varchar)                               as scenario,
    cast(generator_version as varchar)                      as generator_version,
    row_counts.user_exposures                               as landed_user_exposures,
    row_counts.checkout_orders                              as landed_checkout_orders,
    row_counts.courier_deliveries                           as landed_courier_deliveries,
    row_counts.user_pre_experiment_history                  as landed_user_pre_experiment_history
from {{ source('raw', 'landing_manifest') }}
