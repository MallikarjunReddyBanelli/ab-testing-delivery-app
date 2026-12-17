-- Grain: one row per (experiment, variant, day of the experiment). Every value is cumulative as
-- of the end of that day: the users exposed so far and the orders they placed so far. This is
-- what a team sees if it checks the experiment every morning, and it is what the sequential
-- tests in src/sequential.py read.
--
-- Besides readable rates, each row carries user-level sufficient statistics (sums, sums of
-- squares, cross-products), so Python can rebuild any day's z-test, CUPED or delta-method
-- variance without re-reading user rows. On the last day they reproduce the fixed-horizon
-- analysis exactly (tests/test_sequential.py).
with experiments as (

    select * from {{ ref('experiments') }}

),

days as (

    select
        experiment_id,
        unnest(generate_series(1, date_diff('day', start_at, end_at))) as day_index
    from experiments

),

users as (

    select
        f.experiment_id,
        f.user_id,
        f.variant_key,
        f.variant,
        cast(f.pre_experiment_orders_30d as double)                     as x,
        date_diff('day', x.start_at, f.first_exposed_at) + 1            as exposure_day
    from {{ ref('fct_experiment_user_metrics') }} as f
    inner join experiments as x
        on f.experiment_id = x.experiment_id

),

user_order_days as (

    select
        o.experiment_id,
        o.user_id,
        date_diff('day', x.start_at, o.placed_at) + 1                   as order_day,
        count(*)                                                        as placed,
        count(*) filter (where o.is_canceled)                           as canceled,
        count(o.delivery_duration_mins)                                 as delivered,
        coalesce(sum(o.delivery_duration_mins), 0)                      as delivery_mins,
        count(*) filter (where o.is_late_delivery)                      as late
    from {{ ref('fct_orders') }} as o
    inner join experiments as x
        on o.experiment_id = x.experiment_id
    group by o.experiment_id, o.user_id, order_day

),

user_days as (

    -- One row per user per day since their first exposure, with cumulative outcomes.
    select
        u.experiment_id,
        u.variant_key,
        u.variant,
        d.day_index,
        u.x,
        sum(coalesce(od.placed, 0)) over w                              as placed,
        sum(coalesce(od.canceled, 0)) over w                            as canceled,
        sum(coalesce(od.delivered, 0)) over w                           as delivered,
        cast(sum(coalesce(od.delivery_mins, 0)) over w as double)       as delivery_mins,
        sum(coalesce(od.late, 0)) over w                                as late
    from users as u
    inner join days as d
        on  u.experiment_id = d.experiment_id
        and d.day_index >= u.exposure_day
    left join user_order_days as od
        on  u.experiment_id = od.experiment_id
        and u.user_id = od.user_id
        and d.day_index = od.order_day
    window w as (
        partition by u.experiment_id, u.user_id
        order by d.day_index
        rows between unbounded preceding and current row
    )

),

daily as (

    select
        experiment_id,
        variant_key,
        variant,
        day_index,
        count(*)                                                        as users,
        count(*) filter (where placed > 0)                              as converted_users,
        sum(x)                                                          as sum_x,
        sum(x * x)                                                      as sum_x_sq,
        sum(x) filter (where placed > 0)                                as sum_converted_x,
        sum(placed)                                                     as orders_placed,
        sum(placed * placed)                                            as sum_placed_sq,
        sum(canceled)                                                   as orders_canceled,
        sum(canceled * canceled)                                        as sum_canceled_sq,
        sum(placed * canceled)                                          as sum_placed_canceled,
        sum(delivered)                                                  as orders_delivered,
        sum(delivered * delivered)                                      as sum_delivered_sq,
        sum(delivery_mins)                                              as total_delivery_mins,
        sum(delivery_mins * delivery_mins)                              as sum_delivery_mins_sq,
        sum(delivered * delivery_mins)                                  as sum_delivered_delivery_mins,
        sum(late)                                                       as orders_late,
        sum(late * late)                                                as sum_late_sq,
        sum(delivered * late)                                           as sum_delivered_late
    from user_days
    group by experiment_id, variant_key, variant, day_index

)

select
    d.experiment_id,
    d.variant_key,
    d.variant,
    d.day_index,
    x.start_at + to_days(cast(d.day_index as integer))                  as as_of,
    cast(d.users as bigint)                                             as users,
    cast(d.converted_users as bigint)                                   as converted_users,
    d.converted_users / d.users                                         as conversion_rate,
    cast(d.orders_placed as bigint)                                     as orders_placed,
    cast(d.orders_canceled as bigint)                                   as orders_canceled,
    cast(d.orders_delivered as bigint)                                  as orders_delivered,
    cast(d.orders_late as bigint)                                       as orders_late,
    d.orders_canceled / nullif(d.orders_placed, 0)                      as order_cancel_rate,
    d.total_delivery_mins / nullif(d.orders_delivered, 0)               as avg_delivery_duration_mins,
    d.orders_late / nullif(d.orders_delivered, 0)                       as late_delivery_rate,
    d.sum_x,
    d.sum_x_sq,
    coalesce(d.sum_converted_x, 0)                                      as sum_converted_x,
    cast(d.sum_placed_sq as double)                                     as sum_placed_sq,
    cast(d.sum_canceled_sq as double)                                   as sum_canceled_sq,
    cast(d.sum_placed_canceled as double)                               as sum_placed_canceled,
    cast(d.sum_delivered_sq as double)                                  as sum_delivered_sq,
    d.total_delivery_mins,
    d.sum_delivery_mins_sq,
    d.sum_delivered_delivery_mins,
    cast(d.sum_late_sq as double)                                       as sum_late_sq,
    cast(d.sum_delivered_late as double)                                as sum_delivered_late
from daily as d
inner join experiments as x
    on d.experiment_id = x.experiment_id
