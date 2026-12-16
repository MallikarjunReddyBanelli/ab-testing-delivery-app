-- Grain: one row per experiment variant (the variant dimension of the star schema).
select
    v.experiment_id || ':' || v.variant     as variant_key,
    v.experiment_id,
    x.experiment_name,
    v.variant,
    v.is_control,
    v.expected_allocation,
    v.description                           as variant_description,
    x.hypothesis,
    x.start_at,
    x.end_at,
    x.pre_period_days,
    x.randomization_unit,
    x.primary_metric
from {{ ref('experiment_variants') }} as v
inner join {{ ref('experiments') }} as x
    on v.experiment_id = x.experiment_id
