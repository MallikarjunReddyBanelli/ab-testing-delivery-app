-- Attribution must never credit an order placed before the user's first exposure or after the
-- experiment window closed. Returns offending orders; the test passes when it returns nothing.
select f.order_id
from {{ ref('fct_orders') }} as f
inner join {{ ref('int_experiment_assignments') }} as a
    on  f.experiment_id = a.experiment_id
    and f.user_id = a.user_id
inner join {{ ref('experiments') }} as x
    on f.experiment_id = x.experiment_id
where f.placed_at < a.first_exposed_at
   or f.placed_at >= x.end_at
   or a.is_crossover
