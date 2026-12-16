-- Grain: one row per order credited to the experiment. An order counts only if its user is a
-- clean (non-crossover) experiment user and it was placed at or after that user's first
-- exposure and before the window closed. Everything else is reported in the audit mart.
with assignments as (

    select * from {{ ref('int_experiment_assignments') }}
    where not is_crossover

)

select
    o.order_id,
    o.user_id,
    a.experiment_id,
    a.variant,
    a.first_exposed_at,
    o.placed_at,
    date_diff('second', a.first_exposed_at, o.placed_at) / 60.0    as mins_since_first_exposure,
    o.order_status,
    o.is_canceled,
    o.canceled_at,
    o.order_type,
    o.gross_order_value,
    o.discount_amount,
    o.net_order_value,
    o.delivery_fee,
    o.promised_eta_mins
from {{ ref('stg_checkout_orders') }} as o
inner join assignments as a
    on o.user_id = a.user_id
inner join {{ ref('experiments') }} as x
    on a.experiment_id = x.experiment_id
where o.placed_at >= a.first_exposed_at
  and o.placed_at <  x.end_at
