-- Grain: one row per experiment variant (the variant dimension of the star schema).
select
    {{ variant_key('variants.experiment_id', 'variants.variant') }}    as variant_key,
    variants.experiment_id,
    experiments.experiment_name,
    variants.variant,
    variants.is_control,
    variants.expected_allocation,
    variants.description                                                as variant_description,
    experiments.hypothesis,
    experiments.start_at,
    experiments.end_at,
    experiments.pre_period_days,
    experiments.randomization_unit,
    experiments.primary_metric
from {{ ref('experiment_variants') }} as variants
inner join {{ ref('experiments') }} as experiments
    on variants.experiment_id = experiments.experiment_id
