-- A delivered order must follow placed <= assigned <= picked up <= delivered, by event time.
-- Late-arriving or epoch-formatted courier events that were mis-parsed would break this.
select order_id
from {{ ref('fct_orders') }}
where delivered_at is not null
  and (
        delivered_at < placed_at
     or (courier_assigned_at is not null and courier_assigned_at < placed_at)
     or (picked_up_at is not null and delivered_at < picked_up_at)
  )
