-- Split by variant, the data-quality counts must add up to the audit mart's totals. (Late
-- courier events are left out on purpose: the variant mart counts them for attributed orders
-- only, the audit for every order.)
with by_variant as (

    select check_name, sum(affected_rows) as affected_rows
    from {{ ref('mart_data_quality_by_variant') }}
    group by check_name

),

audit as (

    select check_name, affected_rows
    from {{ ref('mart_data_quality_audit') }}
    where check_name in ('duplicate_exposure_events', 'crossover_users', 'pre_exposure_orders')

)

select a.check_name
from audit as a
left join by_variant as v
    on a.check_name = v.check_name
where v.affected_rows is distinct from a.affected_rows
