-- Grain: one row per data-quality check: what the pipeline removed, excluded or repaired.
-- This mart deliberately reads the raw sources next to the cleaned models so every count is
-- traceable. tests/test_pipeline_integrity.py asserts each `affected_rows` equals the
-- generator's ground truth for the edge case it injected.
with experiments as (

    select * from {{ ref('experiments') }}

),

raw_exposures as (select * from {{ source('raw', 'user_exposures') }}),
raw_orders    as (select * from {{ source('raw', 'checkout_orders') }}),
raw_courier   as (select * from {{ source('raw', 'courier_deliveries') }}),
raw_history   as (select * from {{ source('raw', 'user_pre_experiment_history') }}),

assignments as (

    select * from {{ ref('int_experiment_assignments') }}

),

order_scope as (

    select
        o.order_id,
        o.placed_at,
        a.user_id is null                   as is_unexposed,
        coalesce(a.is_crossover, false)     as is_crossover,
        a.first_exposed_at,
        x.end_at
    from {{ ref('stg_checkout_orders') }} as o
    left join assignments as a
        on o.user_id = a.user_id
    left join experiments as x
        on a.experiment_id = x.experiment_id

),

courier as (

    select * from {{ ref('stg_courier_deliveries') }}

),

checks as (

    select 1 as check_order, 'user_exposures' as source_table,
        'duplicate_exposure_events' as check_name, 'removed' as action,
        'Replayed client events (same event_id) dropped in staging' as description,
        (select count(*) from raw_exposures)
            - (select count(distinct event_id) from raw_exposures) as affected_rows

    union all
    select 2, 'user_exposures', 'variant_label_noise_rows', 'repaired',
        'Variant labels normalised with lower(trim())',
        (select count(*) from raw_exposures where variant <> lower(trim(variant)))

    union all
    select 3, 'user_exposures', 'crossover_users', 'excluded',
        'Users logged in both variants; excluded from every metric',
        (select count(*) from assignments where is_crossover)

    union all
    select 4, 'checkout_orders', 'duplicate_order_events', 'removed',
        'Replayed CDC events dropped in staging',
        (select count(*) from raw_orders)
            - (select count(distinct order_event_id) from raw_orders)

    union all
    select 5, 'checkout_orders', 'order_status_updates_collapsed', 'repaired',
        'placed -> canceled CDC history collapsed to the latest order state',
        (select count(distinct order_event_id) from raw_orders)
            - (select count(distinct order_id) from raw_orders)

    union all
    select 6, 'checkout_orders', 'pre_exposure_orders', 'excluded',
        'Orders placed before the user''s first exposure; not attributed',
        (select count(*) from order_scope
         where not is_unexposed and not is_crossover and placed_at < first_exposed_at)

    union all
    select 7, 'checkout_orders', 'post_window_orders', 'excluded',
        'Orders placed after the experiment window closed; not attributed',
        (select count(*) from order_scope
         where not is_unexposed and not is_crossover and placed_at >= end_at)

    union all
    select 8, 'checkout_orders', 'unexposed_user_orders', 'excluded',
        'Orders from users with no exposure in the window',
        (select count(*) from order_scope where is_unexposed)

    union all
    select 9, 'checkout_orders', 'crossover_user_orders', 'excluded',
        'Orders from crossover users',
        (select count(*) from order_scope where is_crossover)

    union all
    select 10, 'courier_deliveries', 'duplicate_courier_events', 'removed',
        'Retried courier uploads dropped in staging (first ingestion kept)',
        (select count(*) from raw_courier)
            - (select count(distinct courier_event_id) from raw_courier)

    union all
    select 11, 'courier_deliveries', 'late_arriving_courier_events', 'repaired',
        'Events ingested after the late-arrival threshold; placed by event time',
        (select count(*) from courier where is_late_arriving)

    union all
    select 12, 'courier_deliveries', 'epoch_ms_courier_events', 'repaired',
        'Legacy epoch-millisecond timestamps parsed to UTC timestamps',
        (select count(*) from courier where had_epoch_timestamp)

    union all
    select 13, 'user_pre_experiment_history', 'duplicate_pre_history_rows', 'removed',
        'Duplicate extract rows dropped in staging',
        (select count(*) from raw_history)
            - (select count(distinct order_id) from raw_history)

    union all
    select 14, 'user_pre_experiment_history', 'pre_history_leakage_rows', 'excluded',
        'Experiment-period orders in the pre-period extract; kept out of CUPED covariates',
        (select count(*)
         from {{ ref('stg_user_pre_experiment_history') }} as h
         inner join experiments as x on h.order_placed_at >= x.start_at)

)

select
    check_order,
    source_table,
    check_name,
    action,
    description,
    cast(affected_rows as bigint) as affected_rows
from checks
