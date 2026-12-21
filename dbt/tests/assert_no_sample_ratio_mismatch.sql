-- Chi-square goodness of fit of the analysed users per variant against the registry's
-- expected allocation. Severity is `warn`: a mismatch must not stop the build, because the
-- investigation needs the marts to find out where the users went. The decision is blocked
-- downstream by src/decision_policy.py (rule `srm_failed`).
--
-- This replaces `abs(observed_allocation - expected_allocation) < 0.25`, which no scenario
-- in this repo can fail: the SRM scenario's split is 51.3 / 48.7.
{{ config(severity = 'warn') }}

with observed as (

    select
        experiment_id,
        users,
        sum(users) over (partition by experiment_id) * expected_allocation as expected_users
    from {{ ref('mart_experiment_summary') }}

)

select
    experiment_id,
    sum(power(users - expected_users, 2) / expected_users) as chi2
from observed
group by experiment_id
having sum(power(users - expected_users, 2) / expected_users) > {{ var('srm_chi2_critical') }}
