-- Users must add up across the layers: everyone with an in-window exposure is in dim_users,
-- and the users the statistics run on are exactly those minus the crossovers.
with totals as (

    select
        (select count(*) from {{ ref('int_experiment_assignments') }})                      as assigned_users,
        (select count(*) from {{ ref('int_experiment_assignments') }} where is_crossover)   as crossover_users,
        (select count(*) from {{ ref('dim_users') }})                                       as dim_users,
        (select count(*) from {{ ref('fct_experiment_user_metrics') }})                     as analysed_users

)

select *
from totals
where dim_users <> assigned_users
   or analysed_users <> assigned_users - crossover_users
