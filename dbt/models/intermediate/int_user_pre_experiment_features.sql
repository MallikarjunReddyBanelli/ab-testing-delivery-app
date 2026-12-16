-- Grain: one row per (experiment, user). CUPED covariates must be untouched by the treatment,
-- so only orders strictly before the experiment start count. The raw extract ran a day late
-- and contains experiment-period orders; the `< start_at` filter is the leakage guard.
with users as (

    select experiment_id, user_id
    from {{ ref('int_experiment_assignments') }}

),

pre_period_orders as (

    select
        u.experiment_id,
        h.user_id,
        h.order_id,
        h.order_placed_at,
        h.net_order_value,
        h.was_canceled
    from {{ ref('stg_user_pre_experiment_history') }} as h
    inner join users as u
        on h.user_id = u.user_id
    inner join {{ ref('experiments') }} as x
        on u.experiment_id = x.experiment_id
    where h.order_placed_at >= x.start_at - to_days(x.pre_period_days)
      and h.order_placed_at <  x.start_at

),

rollup as (

    select
        experiment_id,
        user_id,
        count(*) filter (where not was_canceled)                    as pre_experiment_orders_30d,
        sum(net_order_value) filter (where not was_canceled)        as pre_experiment_net_value_30d,
        max(order_placed_at)                                        as last_pre_experiment_order_at
    from pre_period_orders
    group by experiment_id, user_id

)

select
    u.experiment_id,
    u.user_id,
    coalesce(r.pre_experiment_orders_30d, 0)                            as pre_experiment_orders_30d,
    cast(coalesce(r.pre_experiment_net_value_30d, 0) as double)         as pre_experiment_net_value_30d,
    r.last_pre_experiment_order_at
from users as u
left join rollup as r
    on  u.experiment_id = r.experiment_id
    and u.user_id = r.user_id
