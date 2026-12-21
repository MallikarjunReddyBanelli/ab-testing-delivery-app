-- Grain: one row per (experiment, clean user); crossovers are excluded. The user is the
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
        count(*)                                                as orders_placed,
        count(*) filter (where not is_canceled)                 as orders_completed,
        count(*) filter (where is_canceled)                     as orders_canceled,
        sum(net_order_value) filter (where not is_canceled)     as net_order_value,
        count(delivery_duration_mins)                           as orders_delivered,
        sum(delivery_duration_mins)                             as total_delivery_mins,
        count(*) filter (where is_late_delivery)                as orders_late
    from {{ ref('fct_orders') }}
    group by experiment_id, user_id

),

pre_period as (

    select * from {{ ref('int_user_pre_experiment_features') }}

)

select
    users.experiment_id,
    users.user_id,
    {{ variant_key('users.experiment_id', 'users.variant') }}       as variant_key,
    users.variant,
    users.first_exposed_at,
    users.platform,
    users.city,
    -- A user without an attributed order has no row in order_rollup. The zeros are made here,
    -- once, where the left join can come back empty.
    coalesce(order_rollup.orders_placed, 0)                         as orders_placed,
    coalesce(order_rollup.orders_completed, 0)                      as orders_completed,
    coalesce(order_rollup.orders_canceled, 0)                       as orders_canceled,
    coalesce(order_rollup.orders_delivered, 0)                      as orders_delivered,
    coalesce(order_rollup.orders_late, 0)                           as orders_late,
    case when order_rollup.orders_placed > 0 then 1 else 0 end      as conversion_flag,
    case when order_rollup.orders_completed > 0 then 1 else 0 end   as completed_flag,
    cast(coalesce(order_rollup.net_order_value, 0) as double)       as net_order_value,
    cast(coalesce(order_rollup.total_delivery_mins, 0) as double)   as total_delivery_mins,
    pre_period.pre_experiment_orders_30d,
    pre_period.pre_experiment_net_value_30d
from users
left join order_rollup
    on  users.experiment_id = order_rollup.experiment_id
    and users.user_id = order_rollup.user_id
left join pre_period
    on  users.experiment_id = pre_period.experiment_id
    and users.user_id = pre_period.user_id
