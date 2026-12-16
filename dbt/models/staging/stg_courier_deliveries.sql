-- Grain: one row per courier event (retries removed), ordered by event time, not arrival time.
with source as (

    select * from {{ source('raw', 'courier_deliveries') }}

),

parsed as (

    select
        cast(courier_event_id as varchar)                       as courier_event_id,
        cast(order_id as varchar)                               as order_id,
        cast(courier_id as varchar)                             as courier_id,
        lower(trim(event_type))                                 as event_type,
        -- Legacy courier app builds send epoch milliseconds instead of ISO-8601 strings.
        regexp_full_match(trim(event_at), '[0-9]{12,14}')       as had_epoch_timestamp,
        case
            when regexp_full_match(trim(event_at), '[0-9]{12,14}')
                then epoch_ms(cast(trim(event_at) as bigint))
            else cast(trim(event_at) as timestamp)
        end                                                     as event_at,
        cast(ingested_at as timestamp)                          as ingested_at,
        regexp_extract(filename, '[^/\\]+$')                    as source_file
    from source

),

deduplicated as (

    -- The courier app retries uploads; keep the first ingested copy of each event.
    select *
    from parsed
    qualify row_number() over (
        partition by courier_event_id
        order by ingested_at, source_file
    ) = 1

)

select
    courier_event_id,
    order_id,
    courier_id,
    event_type,
    event_at,
    ingested_at,
    date_diff('second', event_at, ingested_at) / 60.0           as ingestion_lag_mins,
    date_diff('second', event_at, ingested_at)
        > {{ var('late_arrival_threshold_mins') }} * 60         as is_late_arriving,
    had_epoch_timestamp,
    source_file
from deduplicated
