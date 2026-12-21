-- Hand-off check between the generator and dbt: each source must hold exactly the rows the
-- manifest says were landed. A truncated file, a missing courier partition or a stale manifest
-- fails here, before any count downstream is trusted.
with claimed as (

    select 'user_exposures' as source_table, landed_user_exposures as landed_rows
    from {{ ref('stg_landing_manifest') }}
    union all
    select 'checkout_orders', landed_checkout_orders from {{ ref('stg_landing_manifest') }}
    union all
    select 'courier_deliveries', landed_courier_deliveries from {{ ref('stg_landing_manifest') }}
    union all
    select 'user_pre_experiment_history', landed_user_pre_experiment_history
    from {{ ref('stg_landing_manifest') }}

),

read_by_dbt as (

    select 'user_exposures' as source_table, count(*) as rows_read
    from {{ source('raw', 'user_exposures') }}
    union all
    select 'checkout_orders', count(*) from {{ source('raw', 'checkout_orders') }}
    union all
    select 'courier_deliveries', count(*) from {{ source('raw', 'courier_deliveries') }}
    union all
    select 'user_pre_experiment_history', count(*)
    from {{ source('raw', 'user_pre_experiment_history') }}

)

select
    claimed.source_table,
    claimed.landed_rows,
    read_by_dbt.rows_read
from claimed
full outer join read_by_dbt
    on claimed.source_table = read_by_dbt.source_table
where claimed.landed_rows is distinct from read_by_dbt.rows_read
