-- Grain: one row per user in the experiment population (crossovers included and flagged).
select
    a.user_id,
    a.experiment_id,
    a.platform,
    a.city,
    a.app_version,
    a.first_exposed_at,
    a.is_crossover,
    p.pre_experiment_orders_30d,
    p.pre_experiment_net_value_30d,
    case
        when p.pre_experiment_orders_30d = 0 then 'dormant'
        when p.pre_experiment_orders_30d <= 3 then 'occasional'
        else 'habitual'
    end as user_segment
from {{ ref('int_experiment_assignments') }} as a
left join {{ ref('int_user_pre_experiment_features') }} as p
    on  a.experiment_id = p.experiment_id
    and a.user_id = p.user_id
