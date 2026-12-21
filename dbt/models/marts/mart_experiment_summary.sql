-- Grain: one row per experiment variant. BI-ready rollup; every rate is a ratio of sums over
-- the user-level fact, so it reconciles exactly with fct_experiment_user_metrics.
with user_rollup as (

    select
        experiment_id,
        variant_key,
        count(*)                                as users,
        sum(conversion_flag)                    as converted_users,
        sum(completed_flag)                     as users_with_completed_order,
        count(*) filter (where orders_delivered > orders_late) as users_with_on_time_delivery,
        sum(orders_placed)                      as orders_placed,
        sum(orders_completed)                   as orders_completed,
        sum(orders_canceled)                    as orders_canceled,
        sum(orders_delivered)                   as orders_delivered,
        sum(orders_late)                        as orders_late,
        sum(net_order_value)                    as net_order_value,
        sum(total_delivery_mins)                as total_delivery_mins,
        avg(pre_experiment_orders_30d)          as avg_pre_experiment_orders_30d
    from {{ ref('fct_experiment_user_metrics') }}
    group by experiment_id, variant_key

),

delivery_percentiles as (

    select
        experiment_id,
        variant_key,
        quantile_cont(delivery_duration_mins, 0.5)  as p50_delivery_duration_mins,
        quantile_cont(delivery_duration_mins, 0.9)  as p90_delivery_duration_mins
    from {{ ref('fct_orders') }}
    where delivery_duration_mins is not null
    group by experiment_id, variant_key

)

select
    v.experiment_id,
    v.variant_key,
    v.variant,
    v.is_control,
    v.expected_allocation,
    cast(r.users as bigint)                                                 as users,
    r.users / sum(r.users) over (partition by v.experiment_id)              as observed_allocation,
    cast(r.converted_users as bigint)                                       as converted_users,
    r.converted_users / r.users                                             as conversion_rate,
    cast(r.users_with_completed_order as bigint)                            as users_with_completed_order,
    r.users_with_completed_order / r.users                                  as completed_conversion_rate,
    cast(r.users_with_on_time_delivery as bigint)                           as users_with_on_time_delivery,
    cast(r.orders_placed as bigint)                                         as orders_placed,
    cast(r.orders_completed as bigint)                                      as orders_completed,
    cast(r.orders_canceled as bigint)                                       as orders_canceled,
    cast(r.orders_delivered as bigint)                                      as orders_delivered,
    cast(r.orders_late as bigint)                                           as orders_late,
    r.orders_canceled / nullif(r.orders_placed, 0)                          as order_cancel_rate,
    r.net_order_value,
    r.net_order_value / r.users                                             as net_order_value_per_user,
    r.orders_completed / r.users                                            as orders_per_user,
    r.net_order_value / nullif(r.orders_completed, 0)                       as avg_order_value,
    r.total_delivery_mins / nullif(r.orders_delivered, 0)                   as avg_delivery_duration_mins,
    p.p50_delivery_duration_mins,
    p.p90_delivery_duration_mins,
    r.orders_late / nullif(r.orders_delivered, 0)                           as late_delivery_rate,
    r.avg_pre_experiment_orders_30d
from {{ ref('dim_experiment_variants') }} as v
inner join user_rollup as r
    on  v.experiment_id = r.experiment_id
    and v.variant_key = r.variant_key
left join delivery_percentiles as p
    on  v.experiment_id = p.experiment_id
    and v.variant_key = p.variant_key
