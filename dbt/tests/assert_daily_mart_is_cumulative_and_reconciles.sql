-- The daily mart must be cumulative (never decreasing from one day to the next), have exactly
-- one row per variant per day, and end on the same totals as the variant summary.
with daily as (

    select * from {{ ref('mart_experiment_daily') }}

),

steps as (

    select
        variant_key,
        day_index,
        users - lag(users) over w                       as new_users,
        converted_users - lag(converted_users) over w   as new_converted,
        orders_placed - lag(orders_placed) over w       as new_orders,
        orders_canceled - lag(orders_canceled) over w   as new_canceled,
        orders_late - lag(orders_late) over w           as new_late
    from daily
    window w as (partition by variant_key order by day_index)

),

decreasing as (

    select variant_key, 'decreasing on day ' || day_index as problem
    from steps
    where new_users < 0 or new_converted < 0 or new_orders < 0 or new_canceled < 0 or new_late < 0

),

duplicated as (

    select variant_key, 'duplicate day ' || day_index as problem
    from daily
    group by variant_key, day_index
    having count(*) > 1

),

last_day as (

    select *
    from daily
    qualify day_index = max(day_index) over (partition by variant_key)

),

mismatched as (

    select s.variant_key, 'last day does not match the summary' as problem
    from {{ ref('mart_experiment_summary') }} as s
    full outer join last_day as d
        on s.variant_key = d.variant_key
    where s.users is distinct from d.users
       or s.converted_users is distinct from d.converted_users
       or s.orders_placed is distinct from d.orders_placed
       or s.orders_canceled is distinct from d.orders_canceled
       or s.orders_delivered is distinct from d.orders_delivered
       or s.orders_late is distinct from d.orders_late

)

select * from decreasing
union all
select * from duplicated
union all
select * from mismatched
