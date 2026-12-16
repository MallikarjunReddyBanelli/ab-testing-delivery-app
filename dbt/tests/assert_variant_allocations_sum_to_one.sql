-- The assignment service's target allocations for each experiment must sum to 100%.
select experiment_id, sum(expected_allocation) as total_allocation
from {{ ref('dim_experiment_variants') }}
group by experiment_id
having abs(sum(expected_allocation) - 1.0) > 1e-9
