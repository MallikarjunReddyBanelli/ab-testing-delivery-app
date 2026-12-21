-- Grain: one row per (experiment, user) in the experiment population, crossovers included and
-- flagged. This is every assigned user, before any exclusion; fct_experiment_user_metrics is
-- the same population minus the crossovers.
select
    assignments.user_id,
    assignments.experiment_id,
    assignments.variant,
    assignments.platform,
    assignments.city,
    assignments.app_version,
    assignments.first_exposed_at,
    assignments.is_crossover,
    pre_period.pre_experiment_orders_30d,
    pre_period.pre_experiment_net_value_30d,
    case
        when pre_period.pre_experiment_orders_30d = 0 then 'dormant'
        when pre_period.pre_experiment_orders_30d <= 3 then 'occasional'
        else 'habitual'
    end as user_segment
from {{ ref('int_experiment_assignments') }} as assignments
left join {{ ref('int_user_pre_experiment_features') }} as pre_period
    on  assignments.experiment_id = pre_period.experiment_id
    and assignments.user_id = pre_period.user_id
