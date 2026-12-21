-- The daily mart must have one row per variant for every day of the window in the experiments
-- seed: none missing, none past the end. The window length comes from the seed, so changing
-- the experiment's dates there does not require editing a test.
with expected as (

    select
        variant_key,
        date_diff('day', start_at, end_at) as experiment_days
    from {{ ref('dim_experiment_variants') }}

),

observed as (

    select
        variant_key,
        count(*)        as days_present,
        min(day_index)  as first_day,
        max(day_index)  as last_day
    from {{ ref('mart_experiment_daily') }}
    group by variant_key

)

select
    expected.variant_key,
    expected.experiment_days,
    observed.days_present,
    observed.first_day,
    observed.last_day
from expected
left join observed
    on expected.variant_key = observed.variant_key
where observed.days_present is distinct from expected.experiment_days
   or observed.first_day is distinct from 1
   or observed.last_day is distinct from expected.experiment_days
