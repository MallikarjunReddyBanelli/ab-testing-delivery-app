-- Grain: one row per exposure event (replayed events removed).
with source as (

    select * from {{ source('raw', 'user_exposures') }}

),

typed as (

    select
        cast(event_id as varchar)          as exposure_event_id,
        cast(user_id as varchar)           as user_id,
        cast(experiment_id as varchar)     as experiment_id,
        lower(trim(variant))               as variant,
        cast(variant as varchar)           as variant_raw,
        cast(exposed_at as timestamp)      as exposed_at,
        cast(received_at as timestamp)     as received_at,
        lower(trim(platform))              as platform,
        trim(city)                         as city,
        cast(app_version as varchar)       as app_version
    from source

)

select *
from typed
-- Client SDKs retry on flaky networks: keep the first receipt of every event id.
qualify row_number() over (partition by exposure_event_id order by received_at) = 1
