-- Grain: one row per order with courier activity. Milestones are taken by *event* time, so an
-- event that arrived days late still lands on the right order and the right timeline.
with events as (

    select * from {{ ref('stg_courier_deliveries') }}

),

milestones as (

    select
        order_id,
        min(event_at) filter (where event_type = 'courier_assigned')   as courier_assigned_at,
        min(event_at) filter (where event_type = 'picked_up')          as picked_up_at,
        min(event_at) filter (where event_type = 'delivered')          as delivered_at,
        min(event_at) filter (where event_type = 'delivery_failed')    as delivery_failed_at,
        arg_max(courier_id, event_at)                                   as courier_id,
        count(*)                                                        as courier_events,
        count(*) filter (where is_late_arriving)                        as late_arriving_events,
        max(ingestion_lag_mins)                                         as max_ingestion_lag_mins
    from events
    group by order_id

)

select
    *,
    case
        when delivered_at is not null then 'delivered'
        when delivery_failed_at is not null then 'failed'
        when picked_up_at is not null then 'in_transit'
        else 'assigned'
    end as courier_status
from milestones
