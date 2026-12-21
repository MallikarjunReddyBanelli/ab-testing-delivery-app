-- Grain: one row per (data-quality check, variant). Where mart_data_quality_audit counts what
-- the pipeline removed or excluded in total, this mart asks whether it hit one arm harder than
-- the other: a variant-dependent data-quality problem can fake a treatment effect or a sample
-- ratio mismatch. The investigation's `data_quality_by_variant` tool tests these rates.
with variants as (

    select experiment_id, variant, variant_key from {{ ref('dim_experiment_variants') }}

),

raw_exposures as (

    select lower(trim(variant)) as variant, count(*) as raw_rows, count(distinct event_id) as events
    from {{ source('raw', 'user_exposures') }}
    group by lower(trim(variant))

),

assignments as (

    select variant, count(*) as users, count(*) filter (where is_crossover) as crossovers
    from {{ ref('int_experiment_assignments') }}
    group by variant

),

clean_user_orders as (

    -- Every order of a clean experiment user, attributed or not.
    select
        assigned.variant,
        count(*)                                                        as orders,
        count(*) filter (where staged.placed_at < assigned.first_exposed_at) as pre_exposure_orders
    from {{ ref('stg_checkout_orders') }} as staged
    inner join {{ ref('int_experiment_assignments') }} as assigned
        on staged.user_id = assigned.user_id
    where not assigned.is_crossover
    group by assigned.variant

),

attributed_orders as (

    select
        variant,
        sum(late_arriving_courier_events)                           as late_events,
        count(*) filter (where not is_canceled)                     as open_orders,
        count(*) filter (
            where not is_canceled and delivery_status not in ('delivered', 'failed')
        )                                                           as orders_without_outcome
    from {{ ref('fct_orders') }}
    group by variant

),

courier_events as (

    select orders.variant, sum(outcomes.courier_events) as courier_events
    from {{ ref('fct_orders') }} as orders
    inner join {{ ref('int_order_delivery_outcomes') }} as outcomes
        on orders.order_id = outcomes.order_id
    group by orders.variant

),

checks as (

    select 'duplicate_exposure_events' as check_name, variant,
        raw_rows - events as affected_rows, events as rows_at_risk
    from raw_exposures
    union all
    select 'crossover_users', variant, crossovers, users from assignments
    union all
    select 'pre_exposure_orders', variant, pre_exposure_orders, orders from clean_user_orders
    union all
    select
        'late_arriving_courier_events', attributed_orders.variant,
        attributed_orders.late_events, courier_events.courier_events
    from attributed_orders
    inner join courier_events
        on attributed_orders.variant = courier_events.variant
    union all
    select 'orders_without_delivery_outcome', variant, orders_without_outcome, open_orders
    from attributed_orders

)

select
    variants.experiment_id,
    variants.variant_key,
    variants.variant,
    checks.check_name,
    cast(checks.affected_rows as bigint)                            as affected_rows,
    cast(checks.rows_at_risk as bigint)                             as rows_at_risk,
    checks.affected_rows / nullif(checks.rows_at_risk, 0)           as rate
from checks
inner join variants
    on checks.variant = variants.variant
