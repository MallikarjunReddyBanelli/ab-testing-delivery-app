-- Grain: one row per historical order in the pre-period extract (duplicates removed).
-- The extract can overlap the experiment window; the leakage guard lives downstream in
-- int_user_pre_experiment_features, where the experiment start date is known.
with source as (

    select * from {{ source('raw', 'user_pre_experiment_history') }}

)

select
    cast(order_id as varchar)                   as order_id,
    cast(user_id as varchar)                    as user_id,
    cast(order_placed_at as timestamp)          as order_placed_at,
    lower(trim(order_type))                     as order_type,
    cast(net_order_value as decimal(12, 2))     as net_order_value,
    cast(was_canceled as boolean)               as was_canceled,
    cast(extracted_at as timestamp)             as extracted_at
from source
qualify row_number() over (partition by order_id order by extracted_at) = 1
