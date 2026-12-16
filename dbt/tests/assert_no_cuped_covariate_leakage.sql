-- CUPED is only unbiased if the covariate is unaffected by the treatment: no pre-period
-- feature may be computed from an order on or after the experiment start.
select p.user_id, p.last_pre_experiment_order_at
from {{ ref('int_user_pre_experiment_features') }} as p
inner join {{ ref('experiments') }} as x
    on p.experiment_id = x.experiment_id
where p.last_pre_experiment_order_at >= x.start_at
   or p.last_pre_experiment_order_at < x.start_at - to_days(x.pre_period_days)
