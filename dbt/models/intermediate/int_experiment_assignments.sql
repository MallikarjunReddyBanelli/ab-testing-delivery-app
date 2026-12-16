-- Grain: one row per (experiment, user) with at least one exposure inside the window.
-- A user's variant is the one they saw first; users seen in both variants are flagged as
-- crossovers and excluded downstream (their treatment status is ambiguous).
with experiments as (

    select * from {{ ref('experiments') }}

),

in_window_exposures as (

    select e.*
    from {{ ref('stg_user_exposures') }} as e
    inner join experiments as x
        on  e.experiment_id = x.experiment_id
        and e.exposed_at >= x.start_at
        and e.exposed_at <  x.end_at

),

per_user as (

    select
        experiment_id,
        user_id,
        min(exposed_at)                     as first_exposed_at,
        arg_min(variant, exposed_at)        as variant,
        arg_min(platform, exposed_at)       as platform,
        arg_min(city, exposed_at)           as city,
        arg_min(app_version, exposed_at)    as app_version,
        count(*)                            as exposure_events,
        count(distinct variant)             as distinct_variants_seen
    from in_window_exposures
    group by experiment_id, user_id

)

select
    *,
    distinct_variants_seen > 1 as is_crossover
from per_user
