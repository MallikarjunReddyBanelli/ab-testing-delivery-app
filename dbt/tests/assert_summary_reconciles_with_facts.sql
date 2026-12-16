-- The variant summary must reconcile exactly with the user-level and order-level facts.
with from_users as (

    select
        variant_key,
        count(*)                as users,
        sum(conversion_flag)    as converted_users,
        sum(orders_placed)      as orders_placed,
        sum(orders_canceled)    as orders_canceled
    from {{ ref('fct_experiment_user_metrics') }}
    group by variant_key

),

from_orders as (

    select
        variant_key,
        count(*)                                    as orders_placed,
        count(*) filter (where is_canceled)         as orders_canceled
    from {{ ref('fct_orders') }}
    group by variant_key

),

summary as (

    select variant_key, users, converted_users, orders_placed, orders_canceled
    from {{ ref('mart_experiment_summary') }}

)

select s.variant_key
from summary as s
full outer join from_users as u
    on s.variant_key = u.variant_key
full outer join from_orders as o
    on s.variant_key = o.variant_key
where s.users is distinct from u.users
   or s.converted_users is distinct from u.converted_users
   or s.orders_placed is distinct from u.orders_placed
   or s.orders_placed is distinct from o.orders_placed
   or s.orders_canceled is distinct from o.orders_canceled
