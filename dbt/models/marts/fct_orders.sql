-- Grain: one row per (experiment, attributed order), joined to its delivery outcome.
with orders as (

    select * from {{ ref('int_orders_attributed') }}

),

deliveries as (

    select * from {{ ref('int_order_delivery_outcomes') }}

),

joined as (

    select
        orders.*,
        deliveries.courier_id,
        deliveries.courier_assigned_at,
        deliveries.picked_up_at,
        deliveries.delivered_at,
        deliveries.courier_status,
        deliveries.late_arriving_events,
        -- Seconds from checkout to the doorstep; null if canceled or not delivered.
        case
            when not orders.is_canceled
                then date_diff('second', orders.placed_at, deliveries.delivered_at)
        end                                                     as delivery_secs
    from orders
    left join deliveries
        on orders.order_id = deliveries.order_id

)

select
    order_id,
    user_id,
    experiment_id,
    {{ variant_key('experiment_id', 'variant') }}               as variant_key,
    variant,
    placed_at,
    cast(placed_at as date)                                     as order_date,
    hour(placed_at)                                             as order_hour,
    -- Every timestamp in this project is on one clock (UTC, no zone). The generator does not
    -- give the six cities their own time zones, so a daypart is a band of hours on that clock,
    -- not local time. See "Known limits" in the README.
    case
        when order_hour between 6 and 10  then 'breakfast'
        when order_hour between 11 and 13 then 'lunch'
        when order_hour between 14 and 16 then 'afternoon'
        when order_hour between 17 and 20 then 'dinner_peak'
        else 'late_night'
    end                                                         as daypart,
    mins_since_first_exposure,
    order_type,
    order_status,
    is_canceled,
    canceled_at,
    -- Money stays DECIMAL here. Sums of DECIMAL are exact whatever order DuckDB's threads add
    -- them in; fct_experiment_user_metrics casts to DOUBLE once, after aggregating, because
    -- that is the type the statistics need.
    gross_order_value,
    discount_amount,
    net_order_value,
    delivery_fee,
    promised_eta_mins,
    courier_id,
    courier_assigned_at,
    picked_up_at,
    delivered_at,
    case
        when is_canceled then 'canceled'
        else coalesce(courier_status, 'unassigned')
    end                                                         as delivery_status,
    delivery_secs / 60.0                                        as delivery_duration_mins,
    delivery_secs > promised_eta_mins * 60                      as is_late_delivery,
    coalesce(late_arriving_events, 0)                           as late_arriving_courier_events
from joined
