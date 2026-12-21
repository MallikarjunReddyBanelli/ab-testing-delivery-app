-- Every landed CDC row and every staged order must be accounted for:
--
--   landed CDC rows = replays removed + status updates collapsed + staged orders
--   staged orders   = attributed orders (fct_orders) + the four exclusion buckets of the audit
--
-- tests/test_pipeline_integrity.py checks each bucket against the generator's ground truth.
-- This test needs no ground truth: it only requires the buckets to add up, so it keeps
-- working on data nobody injected the errors into.
with audit as (

    select check_name, affected_rows from {{ ref('mart_data_quality_audit') }}

),

totals as (

    select
        (select landed_checkout_orders from {{ ref('stg_landing_manifest') }})  as landed_rows,
        (select count(*) from {{ ref('stg_checkout_orders') }})                 as staged_orders,
        (select count(*) from {{ ref('fct_orders') }})                          as attributed_orders,
        (
            select sum(affected_rows) from audit
            where check_name in ('duplicate_order_events', 'order_status_updates_collapsed')
        )                                                                       as removed_in_staging,
        (
            select sum(affected_rows) from audit
            where check_name in (
                'pre_exposure_orders', 'post_window_orders',
                'unexposed_user_orders', 'crossover_user_orders'
            )
        )                                                                       as excluded_orders

)

select *
from totals
where landed_rows <> removed_in_staging + staged_orders
   or staged_orders <> attributed_orders + excluded_orders
