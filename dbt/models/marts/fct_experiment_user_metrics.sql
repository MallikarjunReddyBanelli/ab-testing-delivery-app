-- Grain: one row per clean experiment user (crossovers excluded). The user is the
-- randomisation unit, so every statistical test in src/stats_engine.py runs on this table.
-- Users who never ordered are kept with zeros: dropping them would bias every rate.
with users as (

    select * from {{ ref('int_experiment_assignments') }}
    where not is_crossover

),

order_rollup as (

    select
        experiment_id,
        user_id,
        count(*)                                                        as orders_placed,
        count(*) filter (where not is_canceled)                         as orders_completed,
        count(*) filter (where is_canceled)                             as orders_canceled,
        coalesce(sum(net_order_value) filter (where not is_canceled), 0) as net_order_value,
        count(delivery_duration_mins)                                   as orders_delivered,
        coalesce(sum(delivery_duration_mins), 0)                        as total_delivery_mins,
        count(*) filter (where is_late_delivery)                        as orders_late
    from {{ ref('fct_orders') }}
    group by experiment_id, user_id

)

select
    u.experiment_id,
    u.user_id,
    u.experiment_id || ':' || u.variant                         as variant_key,
    u.variant,
    u.first_exposed_at,
    u.platform,
    u.city,
    coalesce(r.orders_placed, 0)                                as orders_placed,
    coalesce(r.orders_completed, 0)                             as orders_completed,
    coalesce(r.orders_canceled, 0)                              as orders_canceled,
    coalesce(r.orders_delivered, 0)                             as orders_delivered,
    coalesce(r.orders_late, 0)                                  as orders_late,
    case when coalesce(r.orders_placed, 0) > 0 then 1 else 0 end as conversion_flag,
    cast(coalesce(r.net_order_value, 0) as double)              as net_order_value,
    cast(coalesce(r.total_delivery_mins, 0) as double)          as total_delivery_mins,
    case
        when r.orders_delivered > 0 then r.total_delivery_mins / r.orders_delivered
    end                                                         as delivery_duration_mins,
    coalesce(r.orders_canceled, 0) > 0                          as is_canceled,
    p.pre_experiment_orders_30d,
    p.pre_experiment_net_value_30d
from users as u
left join order_rollup as r
    on  u.experiment_id = r.experiment_id
    and u.user_id = r.user_id
left join {{ ref('int_user_pre_experiment_features') }} as p
    on  u.experiment_id = p.experiment_id
    and u.user_id = p.user_id
