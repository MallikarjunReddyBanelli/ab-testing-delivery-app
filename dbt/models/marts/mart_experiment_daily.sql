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

    -- `covariate` is the CUPED covariate X; the sum_x* columns below are its sufficient statistics.
    select
        user_metrics.experiment_id,
        user_metrics.user_id,
        user_metrics.variant_key,
        user_metrics.variant,
        cast(user_metrics.pre_experiment_orders_30d as double)                      as covariate,
        date_diff('day', experiments.start_at, user_metrics.first_exposed_at) + 1   as exposure_day
    from {{ ref('fct_experiment_user_metrics') }} as user_metrics
    inner join experiments
        on user_metrics.experiment_id = experiments.experiment_id

),

user_order_days as (

    select
        orders.experiment_id,
        orders.user_id,
        date_diff('day', experiments.start_at, orders.placed_at) + 1    as order_day,
        count(*)                                                        as placed,
        count(*) filter (where orders.is_canceled)                      as canceled,
        count(orders.delivery_duration_mins)                            as delivered,
        sum(orders.delivery_duration_mins)                              as delivery_mins,
        count(*) filter (where orders.is_late_delivery)                 as late
    from {{ ref('fct_orders') }} as orders
    inner join experiments
        on orders.experiment_id = experiments.experiment_id
    group by orders.experiment_id, orders.user_id, order_day

),

user_days as (

    -- One row per user per day since their first exposure, with cumulative outcomes. A day
    -- without orders has no row in user_order_days, hence the coalesce inside each running sum.
    select
        users.experiment_id,
        users.variant_key,
        users.variant,
        days.day_index,
        users.covariate,
        sum(coalesce(user_order_days.placed, 0)) over w                         as placed,
        sum(coalesce(user_order_days.canceled, 0)) over w                       as canceled,
        sum(coalesce(user_order_days.delivered, 0)) over w                      as delivered,
        cast(sum(coalesce(user_order_days.delivery_mins, 0)) over w as double)  as delivery_mins,
        sum(coalesce(user_order_days.late, 0)) over w                           as late
    from users
    inner join days
        on  users.experiment_id = days.experiment_id
        and days.day_index >= users.exposure_day
    left join user_order_days
        on  users.experiment_id = user_order_days.experiment_id
        and users.user_id = user_order_days.user_id
        and days.day_index = user_order_days.order_day
    window w as (
        partition by users.experiment_id, users.user_id
        order by days.day_index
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
        sum(covariate)                                                  as sum_x,
        sum(covariate * covariate)                                      as sum_x_sq,
        sum(covariate) filter (where placed > 0)                        as sum_converted_x,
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
    daily.experiment_id,
    daily.variant_key,
    daily.variant,
    daily.day_index,
    experiments.start_at + to_days(cast(daily.day_index as integer))    as as_of,
    cast(daily.users as bigint)                                         as users,
    cast(daily.converted_users as bigint)                               as converted_users,
    daily.converted_users / daily.users                                 as conversion_rate,
    cast(daily.orders_placed as bigint)                                 as orders_placed,
    cast(daily.orders_canceled as bigint)                               as orders_canceled,
    cast(daily.orders_delivered as bigint)                              as orders_delivered,
    cast(daily.orders_late as bigint)                                   as orders_late,
    daily.orders_canceled / nullif(daily.orders_placed, 0)              as order_cancel_rate,
    daily.total_delivery_mins / nullif(daily.orders_delivered, 0)       as avg_delivery_duration_mins,
    daily.orders_late / nullif(daily.orders_delivered, 0)               as late_delivery_rate,
    daily.sum_x,
    daily.sum_x_sq,
    coalesce(daily.sum_converted_x, 0)                                  as sum_converted_x,
    cast(daily.sum_placed_sq as double)                                 as sum_placed_sq,
    cast(daily.sum_canceled_sq as double)                               as sum_canceled_sq,
    cast(daily.sum_placed_canceled as double)                           as sum_placed_canceled,
    cast(daily.sum_delivered_sq as double)                              as sum_delivered_sq,
    daily.total_delivery_mins,
    daily.sum_delivery_mins_sq,
    daily.sum_delivered_delivery_mins,
    cast(daily.sum_late_sq as double)                                   as sum_late_sq,
    cast(daily.sum_delivered_late as double)                            as sum_delivered_late
from daily
inner join experiments
    on daily.experiment_id = experiments.experiment_id
