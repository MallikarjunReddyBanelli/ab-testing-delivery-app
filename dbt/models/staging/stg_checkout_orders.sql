-- Grain: one row per order, in its latest known state.
with source as (

    select * from {{ source('raw', 'checkout_orders') }}

),

typed as (

    select
        cast(order_event_id as varchar)              as order_event_id,
        cast(order_id as varchar)                    as order_id,
        cast(user_id as varchar)                     as user_id,
        lower(trim(status))                          as order_status,
        cast(placed_at as timestamp)                 as placed_at,
        cast(updated_at as timestamp)                as updated_at,
        lower(trim(order_type))                      as order_type,
        cast(gross_order_value as decimal(12, 2))    as gross_order_value,
        cast(discount_amount as decimal(12, 2))      as discount_amount,
        cast(delivery_fee as decimal(12, 2))         as delivery_fee,
        cast(promised_eta_mins as integer)           as promised_eta_mins,
        upper(trim(currency))                        as currency
    from source

),

deduplicated_events as (

    -- CDC connectors redeliver events after restarts: one row per CDC event id.
    select *
    from typed
    qualify row_number() over (partition by order_event_id order by updated_at) = 1

),

latest_state as (

    -- Collapse the placed -> canceled history to the latest state of each order.
    select *
    from deduplicated_events
    qualify row_number() over (
        partition by order_id
        order by updated_at desc, order_event_id desc
    ) = 1

)

select
    order_id,
    user_id,
    order_status,
    order_status = 'canceled'                                   as is_canceled,
    placed_at,
    case when order_status = 'canceled' then updated_at end     as canceled_at,
    order_type,
    gross_order_value,
    discount_amount,
    gross_order_value - discount_amount                         as net_order_value,
    delivery_fee,
    promised_eta_mins,
    currency
from latest_state
