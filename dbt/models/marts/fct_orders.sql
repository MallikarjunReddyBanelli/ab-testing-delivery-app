-- Grain: one row per attributed order, joined to its delivery outcome.
select
    o.order_id,
    o.user_id,
    o.experiment_id,
    o.experiment_id || ':' || o.variant                         as variant_key,
    o.variant,
    o.placed_at,
    cast(o.placed_at as date)                                   as order_date,
    hour(o.placed_at)                                           as order_hour,
    -- Dayparts in market-local time (event timestamps are recorded in local time).
    case
        when hour(o.placed_at) between 6 and 10  then 'breakfast'
        when hour(o.placed_at) between 11 and 13 then 'lunch'
        when hour(o.placed_at) between 14 and 16 then 'afternoon'
        when hour(o.placed_at) between 17 and 20 then 'dinner_peak'
        else 'late_night'
    end                                                         as daypart,
    o.mins_since_first_exposure,
    o.order_type,
    o.order_status,
    o.is_canceled,
    o.canceled_at,
    cast(o.gross_order_value as double)                         as gross_order_value,
    cast(o.discount_amount as double)                           as discount_amount,
    cast(o.net_order_value as double)                           as net_order_value,
    cast(o.delivery_fee as double)                              as delivery_fee,
    o.promised_eta_mins,
    d.courier_id,
    d.courier_assigned_at,
    d.picked_up_at,
    d.delivered_at,
    case
        when o.is_canceled then 'canceled'
        else coalesce(d.courier_status, 'unassigned')
    end                                                         as delivery_status,
    case
        when not o.is_canceled and d.delivered_at is not null
            then date_diff('second', o.placed_at, d.delivered_at) / 60.0
    end                                                         as delivery_duration_mins,
    case
        when not o.is_canceled and d.delivered_at is not null
            then date_diff('second', o.placed_at, d.delivered_at) > o.promised_eta_mins * 60
    end                                                         as is_late_delivery,
    coalesce(d.late_arriving_events, 0)                         as late_arriving_courier_events
from {{ ref('int_orders_attributed') }} as o
left join {{ ref('int_order_delivery_outcomes') }} as d
    on o.order_id = d.order_id
